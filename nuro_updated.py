"""
CEEMDAN_enhanced — Enhanced CEEMDAN-based EEG + ET pipeline with rich features.

Replaces the GFT (Graph Fourier Transform) from Kalaganis et al. (2025)
with CEEMDAN (Colominas et al. 2014) + rich multi-domain feature extraction.

Enhancements over baseline CEEMDAN pipeline:
  • 9 features per IMF (energy, spectral, Hjorth, statistical, ZCR)
  • SHAP-based feature selection (replaces Wilcoxon rank-sum)
  • Multiple classifiers: LinearSVC, RBF-SVM, XGBoost
  • SMOTE oversampling for class imbalance (inside each LOOCV fold)
  • Tuned CEEMDAN parameters (NR=30, MAX_ITER=300)

Default (--mode hybrid): product-level CEEMDAN on concatenated gaze-aligned EEG;
ET on full-product gaze.

Strict paper (--mode paper): CEEMDAN across EEG segments per product;
duration-weighted mean of per-segment ET features.
"""

import os, glob, argparse, warnings
import multiprocessing
import numpy as np
import scipy.io
import scipy.signal as sp_signal
from scipy.interpolate import CubicSpline
from scipy.stats import ranksums, kurtosis, skew
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, f1_score
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── Optional dependencies (graceful fallback) ──
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("WARNING: xgboost not installed - XGBoost classifier unavailable.")

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("WARNING: shap not installed - falling back to Wilcoxon feature selection.")

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("WARNING: imbalanced-learn not installed - SMOTE unavailable.")

warnings.filterwarnings('ignore')

EEG_FS = 300
ET_FS = 120
MIN_EEG_SAMP = 150
MIN_EEG_SEG = 64
MIN_ET_SEG = 2
BAND_LOW = 8.0
BAND_HIGH = 30.0
N_PAGES = 6
N_PRODUCTS = 24
PAGES = [f'Page{i}' for i in range(1, N_PAGES + 1)]

IDX_LEFT_X, IDX_LEFT_Y = 0, 1
IDX_RIGHT_X, IDX_RIGHT_Y = 3, 4
VEL_THRESH = 0.05
MIN_FIX_MS = 60

# ─── CEEMDAN parameters (tuned for quality) ───
CEEMDAN_NSTD = 0.2       # noise standard deviation (fraction of signal std)
CEEMDAN_NR = 30           # noise realizations (up from 10 for stability)
CEEMDAN_MAX_ITER = 300    # max sifting iterations (up from 100 for accuracy)
CEEMDAN_MAX_IMFS = 8      # max IMFs to extract
CEEMDAN_SNR_FLAG = 1      # 1 = increasing SNR per stage (improved CEEMDAN)

# ─── Feature extraction config ───
N_FEATURES_PER_IMF = 9    # features extracted per IMF per channel
SHAP_TOP_K_PCT = 25       # top-K% features selected by SHAP importance


# ═══════════════════════════════════════════════════════════════════════════════
# EMD / CEEMDAN implementation (Python port of Colominas et al. 2014 MATLAB code)
# ═══════════════════════════════════════════════════════════════════════════════

def _get_extrema(x):
    """Find indices of local minima and maxima."""
    dx = np.diff(x)
    # Find zero crossings of the derivative
    sign_dx = np.sign(dx)
    # Remove zeros by forward-filling
    for i in range(1, len(sign_dx)):
        if sign_dx[i] == 0:
            sign_dx[i] = sign_dx[i - 1]
    sign_changes = np.diff(sign_dx)
    maxima = np.where(sign_changes < 0)[0] + 1
    minima = np.where(sign_changes > 0)[0] + 1
    return minima, maxima


def _envelope_mean(x):
    """Compute mean of upper and lower envelopes via cubic spline interpolation."""
    n = len(x)
    t = np.arange(n)
    minima, maxima = _get_extrema(x)

    if len(minima) < 2 or len(maxima) < 2:
        return x.copy(), False  # cannot decompose further

    # Mirror boundary extension for better spline behavior
    # Upper envelope
    upper_t = np.concatenate([[0], maxima, [n - 1]])
    upper_v = np.concatenate([[x[0]], x[maxima], [x[-1]]])
    cs_upper = CubicSpline(upper_t, upper_v, bc_type='clamped')
    env_upper = cs_upper(t)

    # Lower envelope
    lower_t = np.concatenate([[0], minima, [n - 1]])
    lower_v = np.concatenate([[x[0]], x[minima], [x[-1]]])
    cs_lower = CubicSpline(lower_t, lower_v, bc_type='clamped')
    env_lower = cs_lower(t)

    return (env_upper + env_lower) / 2.0, True


def _is_imf(x, tol=0.05):
    """Check if x satisfies IMF conditions (simplified Cauchy criterion)."""
    minima, maxima = _get_extrema(x)
    n_extrema = len(minima) + len(maxima)
    n_zero_crossings = np.sum(np.diff(np.sign(x)) != 0)
    return abs(n_extrema - n_zero_crossings) <= 1 and n_extrema >= 2


def _sift(x, max_iter=500):
    """Extract one IMF via the sifting process."""
    h = x.copy()
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        mean_env, can_decompose = _envelope_mean(h)
        if not can_decompose:
            break
        prev_h = h.copy()
        h = h - mean_env
        # Cauchy convergence criterion
        if np.sum(prev_h ** 2) > 1e-10:
            sd = np.sum((h - prev_h) ** 2) / np.sum(prev_h ** 2)
            if sd < 0.3 and _is_imf(h):
                break
    return h, n_iter


def emd(x, max_modes=None, max_iter=500):
    """
    Empirical Mode Decomposition.
    Returns a 2D array where each row is an IMF (last row is the residue).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    residue = x.copy()
    imfs = []
    n_modes = 0

    while True:
        if max_modes is not None and n_modes >= max_modes:
            break
        minima, maxima = _get_extrema(residue)
        if len(minima) < 2 or len(maxima) < 2:
            break

        imf, it = _sift(residue, max_iter=max_iter)
        imfs.append(imf)
        residue = residue - imf
        n_modes += 1

    imfs.append(residue)  # residue as last "mode"
    return np.array(imfs)


def ceemdan(x, Nstd=0.2, NR=50, max_iter=500, max_modes=None, snr_flag=1):
    """
    Complete Ensemble EMD with Adaptive Noise (CEEMDAN).
    Python port of ceemdan.m by Colominas et al. (2014).

    Parameters
    ----------
    x        : 1-D signal
    Nstd     : noise standard deviation (relative to signal std)
    NR       : number of noise realizations
    max_iter : max sifting iterations per mode
    max_modes: max number of IMFs (None = automatic)
    snr_flag : 1 = increasing SNR per stage; 2 = constant SNR

    Returns
    -------
    modes : 2-D array, rows = IMFs + residue
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    std_x = np.std(x)
    if std_x < 1e-10:
        return x.reshape(1, -1)
    x_norm = x / std_x

    n = len(x_norm)

    # Pre-generate white noise realizations and their EMD modes
    white_noises = [np.random.randn(n) for _ in range(NR)]
    noise_modes = [emd(wn) for wn in white_noises]

    # ── Stage 1: first mode ──
    aux = np.zeros(n)
    for i in range(NR):
        nm = noise_modes[i]
        noise_imf1 = nm[0]
        noise_std = np.std(noise_imf1)
        if noise_std < 1e-10:
            noise_std = 1.0
        xi = x_norm + Nstd * noise_imf1 / noise_std
        temp = emd(xi, max_modes=1, max_iter=max_iter)
        aux += (xi - temp[0]) / NR

    modes_list = [x_norm - aux]  # first IMF
    medias = [aux]

    # ── Subsequent stages ──
    k = 1
    while True:
        if max_modes is not None and k >= max_modes:
            break
        # Check if residue can still be decomposed
        test_emd = emd(medias[-1], max_modes=1, max_iter=max_iter)
        if len(test_emd) <= 1:
            break

        aux = np.zeros(n)
        for i in range(NR):
            nm = noise_modes[i]
            if nm.shape[0] >= k + 1:
                noise = nm[k]
                if snr_flag == 2:
                    noise_std = np.std(noise)
                    if noise_std > 1e-10:
                        noise = noise / noise_std
                noise = Nstd * noise
            else:
                noise = np.zeros(n)

            residue_std = np.std(medias[-1])
            if residue_std < 1e-10:
                break
            signal_plus_noise = medias[-1] + residue_std * noise
            temp = emd(signal_plus_noise, max_modes=1, max_iter=max_iter)
            # Use last row (in case emd returns only residue)
            aux += temp[-1] / NR

        modes_list.append(medias[-1] - aux)
        medias.append(aux)
        k += 1

        # Safety: check residue energy
        if np.std(medias[-1]) < 1e-10:
            break

    # Append final residue
    modes_list.append(medias[-1])

    modes = np.array(modes_list) * std_x
    return modes


# ═══════════════════════════════════════════════════════════════════════════════
# CEEMDAN-based EEG feature extraction — RICH multi-domain features
# ═══════════════════════════════════════════════════════════════════════════════

def _ceemdan_channel_features(channel_signal, fs=EEG_FS, n_imfs=CEEMDAN_MAX_IMFS):
    """
    Rich CEEMDAN feature extraction for a single EEG channel.

    Per IMF, extracts 9 features:
      0. Normalized energy ratio
      1. Mean frequency (spectral centroid)
      2. Spectral entropy
      3. Hjorth activity (variance)
      4. Hjorth mobility
      5. Hjorth complexity
      6. Kurtosis (Fisher)
      7. Skewness
      8. Zero-crossing rate

    Returns a vector of length n_imfs * N_FEATURES_PER_IMF.
    """
    modes = ceemdan(
        channel_signal,
        Nstd=CEEMDAN_NSTD,
        NR=CEEMDAN_NR,
        max_iter=CEEMDAN_MAX_ITER,
        max_modes=n_imfs,
        snr_flag=CEEMDAN_SNR_FLAG,
    )

    # Energy of each mode for normalization
    energies = np.array([np.sum(m ** 2) for m in modes])
    total_energy = np.sum(energies) + 1e-10

    feat = np.zeros(n_imfs * N_FEATURES_PER_IMF)

    for i, mode in enumerate(modes):
        if i >= n_imfs:
            break
        off = i * N_FEATURES_PER_IMF

        # 0. Normalized energy
        feat[off + 0] = energies[i] / total_energy

        # 1-2. Spectral features (require enough samples for Welch PSD)
        if len(mode) >= 16:
            nperseg = min(len(mode), 256)
            freqs, psd = sp_signal.welch(mode, fs=fs, nperseg=nperseg)
            psd_sum = np.sum(psd) + 1e-10
            feat[off + 1] = np.sum(freqs * psd) / psd_sum          # mean freq
            psd_norm = psd / psd_sum
            psd_pos = psd_norm[psd_norm > 1e-10]
            feat[off + 2] = -np.sum(psd_pos * np.log2(psd_pos))    # spectral entropy

        # 3-5. Hjorth parameters
        var_m = np.var(mode)
        feat[off + 3] = var_m                                       # activity
        dm = np.diff(mode)
        var_dm = np.var(dm)
        mobility = np.sqrt(var_dm / var_m) if var_m > 1e-10 else 0.0
        feat[off + 4] = mobility                                    # mobility
        d2m = np.diff(dm)
        var_d2m = np.var(d2m)
        mob_dm = np.sqrt(var_d2m / var_dm) if var_dm > 1e-10 else 0.0
        feat[off + 5] = mob_dm / mobility if mobility > 1e-10 else 0.0  # complexity

        # 6. Kurtosis (Fisher's excess kurtosis; 0 for Gaussian)
        feat[off + 6] = kurtosis(mode, fisher=True) if len(mode) > 3 else 0.0

        # 7. Skewness
        feat[off + 7] = skew(mode) if len(mode) > 2 else 0.0

        # 8. Zero-crossing rate
        feat[off + 8] = np.sum(np.diff(np.sign(mode)) != 0) / (len(mode) + 1e-10)

    return feat


def ceemdan_features_concat(eeg_data: np.ndarray, eeg_segments: list, fs: float) -> np.ndarray:
    """
    CEEMDAN on concatenated product EEG with rich feature extraction.
    Returns flattened vector: n_channels * n_imfs * N_FEATURES_PER_IMF.
    """
    n_ch = eeg_data.shape[0]
    feat_dim = n_ch * CEEMDAN_MAX_IMFS * N_FEATURES_PER_IMF
    chunks = _eeg_chunks(eeg_data, eeg_segments)
    if not chunks:
        return np.zeros(feat_dim)

    full = np.concatenate(chunks, axis=1)
    if full.shape[1] < MIN_EEG_SAMP:
        return np.zeros(feat_dim)

    # Bandpass filter (8-30 Hz alpha+beta band)
    eeg_filt = bandpass_filter(full, fs)

    # Extract rich CEEMDAN features per channel
    feats = [_ceemdan_channel_features(eeg_filt[ch], fs=fs) for ch in range(n_ch)]
    return np.concatenate(feats)


def ceemdan_features_paper(eeg_data: np.ndarray, eeg_segments: list, fs: float) -> np.ndarray:
    """
    CEEMDAN per segment with rich features, mean across segments.
    Returns flattened vector: n_channels * n_imfs * N_FEATURES_PER_IMF.
    """
    n_ch = eeg_data.shape[0]
    feat_dim = n_ch * CEEMDAN_MAX_IMFS * N_FEATURES_PER_IMF
    chunks = [c for c in _eeg_chunks(eeg_data, eeg_segments) if c.shape[1] >= MIN_EEG_SEG]
    if not chunks:
        return np.zeros(feat_dim)

    seg_features = []
    for chunk in chunks:
        eeg_filt = bandpass_filter(chunk, fs)
        feats = [_ceemdan_channel_features(eeg_filt[ch], fs=fs) for ch in range(n_ch)]
        seg_features.append(np.concatenate(feats))

    return np.mean(seg_features, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def load_subject(mat_path: str) -> dict:
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    mat = scipy.io.loadmat(mat_path, simplify_cells=False)
    S = mat[subject_id][0, 0]

    eeg_struct = S['EEG_clean'][0, 0]
    eeg_data = eeg_struct['Data'].astype(np.float64)
    eeg_fs = int(eeg_struct['Fs'].flat[0])
    chan_info = eeg_struct['chans'][0]
    chan_labels = [str(chan_info[i]['labels'][0]) for i in range(len(chan_info))]

    et_struct = S['ET_clean'][0, 0]
    et_data = et_struct['Data'].astype(np.float64)
    et_fs = int(et_struct['Fs'].flat[0])

    epochs = []
    for pg_name in PAGES:
        pg = S[pg_name][0, 0]
        for prod_idx in range(1, N_PRODUCTS + 1):
            prod = pg[f'Product{prod_idx}'][0, 0]
            pi = prod['ProductInfo'][0, 0]
            label = int(pi['Bought'].flat[0])
            raw_eeg = prod['EEG_segments']
            raw_et = prod['ET_segments']
            eeg_segs = [(int(r[0]), int(r[1])) for r in raw_eeg if int(r[1]) > int(r[0])]
            et_segs = [(int(r[0]), int(r[1])) for r in raw_et if int(r[1]) > int(r[0])]
            total_eeg = sum(e - s for s, e in eeg_segs)
            epochs.append({
                'label': label,
                'eeg_segments': eeg_segs,
                'et_segments': et_segs,
                'valid': total_eeg >= MIN_EEG_SAMP,
            })

    return dict(
        subject_id=subject_id, eeg_data=eeg_data, eeg_fs=eeg_fs,
        et_data=et_data, et_fs=et_fs, chan_labels=chan_labels, epochs=epochs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Gaze / ET helpers (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def get_gaze_segment(et_data: np.ndarray, start: int, end: int) -> np.ndarray:
    if end <= start:
        return np.full((0, 2), np.nan)
    chunk = et_data[:, start:end]
    x = np.nanmean(np.stack([chunk[IDX_LEFT_X], chunk[IDX_RIGHT_X]]), axis=0)
    y = np.nanmean(np.stack([chunk[IDX_LEFT_Y], chunk[IDX_RIGHT_Y]]), axis=0)
    return np.stack([x, y], axis=1)


def _eeg_chunks(eeg_data, segments):
    return [eeg_data[:, s:e] for s, e in segments if e - s > 0]


def bandpass_filter(eeg: np.ndarray, fs: float) -> np.ndarray:
    nyq = fs / 2.0
    b, a = sp_signal.butter(3, [BAND_LOW / nyq, BAND_HIGH / nyq], btype='bandpass')
    if eeg.shape[1] < 20:
        return eeg
    return sp_signal.filtfilt(b, a, eeg, axis=1)


def hjorth_parameters(signal_1d: np.ndarray) -> np.ndarray:
    x = signal_1d
    dx, d2x = np.diff(x), np.diff(np.diff(x))
    var_x, var_dx, var_d2 = np.var(x), np.var(dx), np.var(d2x)
    mobility = np.sqrt(var_dx / var_x) if var_x > 1e-10 else 0.0
    mob_dx = np.sqrt(var_d2 / var_dx) if var_dx > 1e-10 else 0.0
    complexity = mob_dx / mobility if mobility > 1e-10 else 0.0
    return np.array([var_x, mobility, complexity])


def _interp_gaze(xy: np.ndarray) -> np.ndarray:
    xy = xy.copy()
    for col in range(2):
        nans = np.isnan(xy[:, col])
        if nans.all():
            xy[:, col] = 0.0
        elif nans.any():
            idx = np.arange(len(xy))
            xy[:, col] = np.interp(idx, idx[~nans], xy[~nans, col])
    return xy


def behavioural_et(gaze_xy: np.ndarray) -> np.ndarray:
    if len(gaze_xy) < MIN_ET_SEG:
        return np.zeros(3)
    xy = _interp_gaze(gaze_xy)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    acc = np.concatenate([[0.0], np.cumsum(steps)])
    if acc.max() < 1e-10:
        return np.zeros(3)
    return hjorth_parameters(acc)


def marketing_et(gaze_xy: np.ndarray, et_fs: float) -> np.ndarray:
    if len(gaze_xy) < MIN_ET_SEG:
        return np.zeros(5)

    total_samp = len(gaze_xy)
    total_ms = total_samp / et_fs * 1000.0

    is_nan = np.isnan(gaze_xy[:, 0])
    blink_count, in_blink = 0, False
    for v in is_nan:
        if v and not in_blink:
            blink_count += 1
            in_blink = True
        elif not v:
            in_blink = False
    blink_rate = blink_count / (total_samp / et_fs) if total_samp > 0 else 0.0

    xy = _interp_gaze(gaze_xy)
    velocity = np.linalg.norm(np.diff(xy, axis=0), axis=1) * et_fs
    is_fix = np.concatenate([[False], velocity < VEL_THRESH])

    fixation_durations, fix_start = [], None
    for t, f in enumerate(is_fix):
        if f and fix_start is None:
            fix_start = t
        elif not f and fix_start is not None:
            dur_ms = (t - fix_start) / et_fs * 1000.0
            if dur_ms >= MIN_FIX_MS:
                fixation_durations.append(dur_ms)
            fix_start = None
    if fix_start is not None:
        dur_ms = (len(is_fix) - fix_start) / et_fs * 1000.0
        if dur_ms >= MIN_FIX_MS:
            fixation_durations.append(dur_ms)

    n_fix = len(fixation_durations)
    mean_fix_dur = float(np.mean(fixation_durations)) if fixation_durations else 0.0
    time_to_first_fix = float(np.argmax(is_fix) / et_fs * 1000.0) if is_fix.any() else total_ms
    dwell_time = float(np.sum(is_fix) / et_fs * 1000.0)
    return np.array([n_fix, mean_fix_dur, time_to_first_fix, dwell_time, blink_rate])


def et_features_concat(et_data: np.ndarray, et_segments: list, et_fs: float) -> np.ndarray:
    """Whole-product gaze trajectory (Sec. 2.3.1-2.3.2)."""
    chunks = [get_gaze_segment(et_data, s, e) for s, e in et_segments if e > s]
    if not chunks:
        return np.zeros(8)
    gaze = np.concatenate(chunks, axis=0)
    return np.concatenate([behavioural_et(gaze), marketing_et(gaze, et_fs)])


def et_features_paper(et_data: np.ndarray, et_segments: list, et_fs: float) -> np.ndarray:
    """Sec. 2.4: per-segment ET, duration-normalize counts, weighted average."""
    seg_feats, weights = [], []
    for s, e in et_segments:
        if e - s < MIN_ET_SEG:
            continue
        gaze = get_gaze_segment(et_data, s, e)
        dur = (e - s) / et_fs
        beh = behavioural_et(gaze).astype(float)
        mkt = marketing_et(gaze, et_fs).astype(float)
        beh[0] /= max(dur * dur, 1e-6)
        mkt[0] /= max(dur, 1e-6)
        mkt[3] /= max(dur * 1000.0, 1e-6)
        seg_feats.append(np.concatenate([beh, mkt]))
        weights.append(float(e - s))

    if not seg_feats:
        return np.zeros(8)
    w = np.array(weights)
    w /= w.sum()
    return np.average(np.array(seg_feats), axis=0, weights=w)


# ═══════════════════════════════════════════════════════════════════════════════
# Feature extraction dispatcher
# ═══════════════════════════════════════════════════════════════════════════════

def extract_epoch_features(epoch, eeg_data, et_data, eeg_fs, et_fs, mode='hybrid'):
    if mode == 'paper':
        eeg_feat = ceemdan_features_paper(eeg_data, epoch['eeg_segments'], eeg_fs)
        et = et_features_paper(et_data, epoch['et_segments'], et_fs)
    else:
        eeg_feat = ceemdan_features_concat(eeg_data, epoch['eeg_segments'], eeg_fs)
        et = et_features_concat(et_data, epoch['et_segments'], et_fs)
    return np.nan_to_num(np.concatenate([eeg_feat, et]), nan=0.0, posinf=0.0, neginf=0.0)


# ═══════════════════════════════════════════════════════════════════════════════
# SHAP-based feature selection (replaces Wilcoxon)
# ═══════════════════════════════════════════════════════════════════════════════

def shap_feature_selection(X_train: np.ndarray, y_train: np.ndarray,
                           top_k_pct: int = None) -> np.ndarray:
    """
    Select features using SHAP importance from a quick XGBoost model.
    Falls back to Wilcoxon rank-sum if SHAP/XGBoost are unavailable.

    1. Remove zero-variance features
    2. Train lightweight XGBoost
    3. Compute TreeExplainer SHAP values
    4. Select top-K% features by mean |SHAP|
    """
    if top_k_pct is None:
        top_k_pct = SHAP_TOP_K_PCT

    if not HAS_SHAP or not HAS_XGB:
        return _wilcoxon_fallback(X_train, y_train)

    # Pre-filter: remove zero-variance features
    variances = np.var(X_train, axis=0)
    nonzero_mask = variances > 1e-10
    if np.sum(nonzero_mask) < 5:
        return _wilcoxon_fallback(X_train, y_train)

    X_nz = X_train[:, nonzero_mask]
    nz_indices = np.where(nonzero_mask)[0]

    # Train a quick XGBoost for SHAP computation
    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    spw = n_neg / max(n_pos, 1)

    try:
        model = XGBClassifier(
            n_estimators=50, max_depth=3,
            scale_pos_weight=spw,
            random_state=42, verbosity=0,
            eval_metric='logloss',
        )
        model.fit(X_nz, y_train)

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_nz)

        # Robust handling of different SHAP output formats
        if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, -1]  # (samples, features, classes) -> class 1
        elif isinstance(shap_vals, list):
            shap_vals = shap_vals[-1]  # list of per-class arrays -> class 1
        if hasattr(shap_vals, 'values'):
            shap_vals = shap_vals.values

        mean_shap = np.mean(np.abs(shap_vals), axis=0)

        # Select top K% features
        n_select = max(10, int(len(mean_shap) * top_k_pct / 100))
        n_select = min(n_select, len(mean_shap))  # safety cap
        top_local = np.argsort(mean_shap)[-n_select:]

        return np.sort(nz_indices[top_local])

    except Exception:
        return _wilcoxon_fallback(X_train, y_train)


def _wilcoxon_fallback(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Wilcoxon rank-sum fallback when SHAP is unavailable."""
    pos, neg = X_train[y_train == 1], X_train[y_train == 0]
    p_vals = []
    for f in range(X_train.shape[1]):
        if len(pos) > 0 and len(neg) > 0 and np.std(X_train[:, f]) > 1e-10:
            _, p = ranksums(pos[:, f], neg[:, f])
        else:
            p = 1.0
        p_vals.append(p)
    p_vals = np.array(p_vals)
    sel = np.where(p_vals < 0.05)[0]
    if len(sel) == 0:
        sel = np.argsort(p_vals)[: min(10, X_train.shape[1])]
    return sel


# ═══════════════════════════════════════════════════════════════════════════════
# Classifier factory
# ═══════════════════════════════════════════════════════════════════════════════

def _make_classifier(name: str, y_train: np.ndarray, balanced: bool = True):
    """Create a classifier instance by name."""
    cw = 'balanced' if balanced else None
    if name == 'LinearSVC':
        return LinearSVC(C=1.0, max_iter=5000, dual=True, class_weight=cw)
    elif name == 'RBF-SVM':
        return SVC(kernel='rbf', C=1.0, gamma='scale', class_weight=cw)
    elif name == 'XGBoost':
        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        spw = (n_neg / max(n_pos, 1)) if balanced else 1.0
        return XGBClassifier(
            n_estimators=100, max_depth=4,
            scale_pos_weight=spw,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42, verbosity=0,
            eval_metric='logloss',
        )
    raise ValueError(f"Unknown classifier: {name}")


# ═══════════════════════════════════════════════════════════════════════════════
# LOOCV with SHAP + SMOTE + multiple classifiers
# ═══════════════════════════════════════════════════════════════════════════════

def run_loocv(features: np.ndarray, labels: np.ndarray, balanced: bool = True) -> dict:
    """
    Leave-One-Out Cross-Validation with:
      - SHAP-based feature selection (per fold)
      - SMOTE oversampling (per fold, if available)
      - Multiple classifiers: LinearSVC, RBF-SVM, XGBoost

    Returns dict of {classifier_name: {kappa, f1}}.
    """
    n = len(labels)
    clf_names = ['LinearSVC', 'RBF-SVM']
    if HAS_XGB:
        clf_names.append('XGBoost')

    predictions = {name: np.zeros(n, dtype=int) for name in clf_names}

    for test_idx in range(n):
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        X_tr, y_tr = features[mask], labels[mask]
        X_te = features[[test_idx]]
        majority = int(np.bincount(y_tr).argmax()) if len(y_tr) else 0

        if len(np.unique(y_tr)) < 2:
            for name in clf_names:
                predictions[name][test_idx] = majority
            continue

        # ── SHAP feature selection ──
        sel = shap_feature_selection(X_tr, y_tr)
        X_tr_sel, X_te_sel = X_tr[:, sel], X_te[:, sel]

        # ── Scale ──
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_sel)
        X_te_s = sc.transform(X_te_sel)

        # ── SMOTE oversampling (inside fold to avoid data leakage) ──
        X_final, y_final = X_tr_s, y_tr
        if HAS_SMOTE:
            counts = np.bincount(y_tr)
            minority_count = int(counts.min())
            if minority_count >= 2:
                k = min(5, minority_count - 1)
                try:
                    smote = SMOTE(random_state=42, k_neighbors=k)
                    X_final, y_final = smote.fit_resample(X_tr_s, y_tr)
                except Exception:
                    pass  # keep original if SMOTE fails

        # ── Train & predict with each classifier ──
        for name in clf_names:
            try:
                clf = _make_classifier(name, y_final, balanced)
                clf.fit(X_final, y_final)
                predictions[name][test_idx] = clf.predict(X_te_s)[0]
            except Exception:
                predictions[name][test_idx] = majority

    # ── Compute metrics ──
    if len(np.unique(labels)) < 2:
        return {name: dict(kappa=0.0, f1=0.0) for name in clf_names}

    results = {}
    for name in clf_names:
        results[name] = dict(
            kappa=cohen_kappa_score(labels, predictions[name]),
            f1=f1_score(labels, predictions[name], zero_division=0),
        )
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Subject processing
# ═══════════════════════════════════════════════════════════════════════════════

def run_subject(subject: dict, mode: str = 'hybrid', balanced: bool = True) -> dict:
    """Process one subject: extract features -> LOOCV -> metrics per classifier."""
    valid_epochs = [e for e in subject['epochs'] if e['valid']]
    if len(valid_epochs) < 5:
        return dict(subject_id=subject['subject_id'], skipped=True)

    labels = np.array([e['label'] for e in valid_epochs])
    X = np.array([
        extract_epoch_features(
            e, subject['eeg_data'], subject['et_data'],
            subject['eeg_fs'], subject['et_fs'], mode=mode,
        )
        for e in valid_epochs
    ])

    results = run_loocv(X, labels, balanced=balanced)

    # Print per-classifier results for this subject
    print(f"\nSubject: {subject['subject_id']} | epochs: {len(valid_epochs)} "
          f"| bought: {int(labels.sum())}/{len(labels)}")
    for clf_name, metrics in results.items():
        print(f"  {clf_name:12s}: kappa = {metrics['kappa']:+.3f} | F1 = {metrics['f1']:.3f}")

    return dict(
        subject_id=subject['subject_id'],
        skipped=False,
        results=results,
    )


def _process_file(args_tuple):
    """Worker function for parallel processing (unpacks tuple for compatibility)."""
    mat_path, mode, balanced, shap_pct = args_tuple
    # Set SHAP percentage for this worker process
    global SHAP_TOP_K_PCT
    SHAP_TOP_K_PCT = shap_pct
    return run_subject(load_subject(mat_path), mode=mode, balanced=balanced)


def main():
    parser = argparse.ArgumentParser(
        description='CEEMDAN_enhanced: rich features + SHAP + multi-classifier pipeline',
    )
    parser.add_argument('--data_dir', required=True)
    parser.add_argument(
        '--mode', choices=('hybrid', 'paper'), default='hybrid',
        help='hybrid=concat CEEMDAN+ET; paper=segment-average',
    )
    parser.add_argument(
        '--no_balanced', action='store_true',
        help='Disable class balancing (default: balanced on)',
    )
    parser.add_argument(
        '--shap_pct', type=int, default=SHAP_TOP_K_PCT,
        help=f'Top-K%% features to select via SHAP (default: {SHAP_TOP_K_PCT})',
    )
    parser.add_argument(
        '--n_jobs', type=int, default=-1,
        help='Number of parallel jobs. -1 = all cores.',
    )
    args = parser.parse_args()
    balanced = not args.no_balanced
    shap_pct = args.shap_pct

    mat_files = sorted(glob.glob(os.path.join(args.data_dir, '*.mat')))

    print(f"{'='*60}")
    print(f"  CEEMDAN Enhanced Pipeline")
    print(f"{'='*60}")
    print(f"  Subjects:    {len(mat_files)}")
    print(f"  Mode:        {args.mode}")
    print(f"  Balanced:    {balanced}")
    print(f"  CEEMDAN:     NR={CEEMDAN_NR}, MAX_ITER={CEEMDAN_MAX_ITER}")
    print(f"  Features:    {CEEMDAN_MAX_IMFS} IMFs x {N_FEATURES_PER_IMF} feat/IMF per channel")
    print(f"  Selection:   SHAP top-{shap_pct}% {'(available)' if HAS_SHAP else '(fallback: Wilcoxon)'}")
    print(f"  SMOTE:       {'ON' if HAS_SMOTE else 'OFF'}")
    print(f"  Classifiers: LinearSVC, RBF-SVM{', XGBoost' if HAS_XGB else ''}")
    print(f"{'='*60}\n")

    n_workers = multiprocessing.cpu_count() if args.n_jobs == -1 else args.n_jobs
    print(f"Using {n_workers} CPU cores for parallel processing...\n")

    # Collect per-classifier results
    all_results = {}  # clf_name -> {'kappas': [], 'f1s': []}

    # Build argument tuples for workers
    work_items = [(p, args.mode, balanced, shap_pct) for p in mat_files]

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_file, item): item[0] for item in work_items}
        for future in as_completed(futures):
            try:
                res = future.result()
            except Exception as e:
                mat_path = futures[future]
                print(f"  ERROR processing {os.path.basename(mat_path)}: {e}")
                continue

            if not res.get('skipped', True):
                for clf_name, metrics in res['results'].items():
                    if clf_name not in all_results:
                        all_results[clf_name] = {'kappas': [], 'f1s': []}
                    all_results[clf_name]['kappas'].append(metrics['kappa'])
                    all_results[clf_name]['f1s'].append(metrics['f1'])

    # ── Summary table ──
    print(f"\n{'='*60}")
    print(f"  OVERALL RESULTS")
    print(f"{'='*60}")
    print(f"  {'Classifier':12s} | {'Mean Kappa':>10s} | {'Std Kappa':>10s} | {'Mean F1':>8s} | {'Std F1':>8s}")
    print(f"  {'-'*12}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}-+-{'-'*8}")

    if all_results:
        for clf_name in ['LinearSVC', 'RBF-SVM', 'XGBoost']:
            if clf_name not in all_results:
                continue
            data = all_results[clf_name]
            mk = np.mean(data['kappas'])
            sk = np.std(data['kappas'])
            mf = np.mean(data['f1s'])
            sf = np.std(data['f1s'])
            print(f"  {clf_name:12s} | {mk:+10.3f} | {sk:10.3f} | {mf:8.3f} | {sf:8.3f}")
        print(f"  {'-'*12}-+-{'-'*10}-+-{'-'*10}-+-{'-'*8}-+-{'-'*8}")
        print(f"  {'Paper ref':12s} | {0.350:+10.3f} | {'---':>10s} | {0.540:8.3f} | {'---':>8s}")
    else:
        print("  No subjects were successfully processed.")

    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
