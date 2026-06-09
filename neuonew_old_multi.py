"""
CEEMDAN_hybrid — CEEMDAN-based EEG + behavioural/marketing ET pipeline.
NeuMa .mat pipeline: CEEMDAN EEG + behavioural/marketing ET, LOOCV, Wilcoxon, Linear SVM.

Replaces the GFT (Graph Fourier Transform) feature extraction from Kalaganis et al. (2025)
with CEEMDAN (Complete Ensemble EMD with Adaptive Noise) per Colominas et al. (2014).

Default (--mode hybrid): product-level CEEMDAN on concatenated gaze-aligned EEG;
ET on full-product gaze.

Strict paper (--mode paper): CEEMDAN across EEG segments per product;
duration-weighted mean of per-segment ET features.
"""

import os, glob, argparse, warnings
try:
    from joblib import Parallel, delayed
    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False

SUBJECT_N_JOBS = -1  # -1 = use all CPU cores
import numpy as np
import scipy.io
import scipy.signal as sp_signal
from scipy.interpolate import CubicSpline
from scipy.stats import pearsonr, ranksums
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, f1_score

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

# ─── CEEMDAN parameters ───
CEEMDAN_NSTD = 0.2       # noise standard deviation (fraction of signal std)
CEEMDAN_NR = 50           # number of noise realizations
CEEMDAN_MAX_ITER = 500    # max sifting iterations per mode
CEEMDAN_MAX_IMFS = 8      # max IMFs to extract (cap for feature dimension)
CEEMDAN_SNR_FLAG = 1      # 1 = increasing SNR per stage (improved CEEMDAN)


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
# CEEMDAN-based EEG feature extraction (replaces GFT)
# ═══════════════════════════════════════════════════════════════════════════════

def _ceemdan_channel_features(channel_signal, n_imfs=CEEMDAN_MAX_IMFS):
    """
    Run CEEMDAN on a single EEG channel and extract energy features.
    Returns a vector of length n_imfs: normalized energy of each IMF.
    """
    modes = ceemdan(
        channel_signal,
        Nstd=CEEMDAN_NSTD,
        NR=CEEMDAN_NR,
        max_iter=CEEMDAN_MAX_ITER,
        max_modes=n_imfs,
        snr_flag=CEEMDAN_SNR_FLAG,
    )
    # Compute energy of each IMF
    energies = np.array([np.sum(m ** 2) for m in modes])
    total_energy = np.sum(energies)
    if total_energy > 1e-10:
        energies = energies / total_energy  # normalized energy ratios

    # Pad or truncate to fixed size
    feat = np.zeros(n_imfs)
    n = min(len(energies), n_imfs)
    feat[:n] = energies[:n]
    return feat


def ceemdan_features_concat(eeg_data: np.ndarray, eeg_segments: list, fs: float) -> np.ndarray:
    """
    CEEMDAN on concatenated product EEG (replaces gft_features_concat).
    For each channel: run CEEMDAN, compute normalized IMF energies.
    Returns flattened feature vector: n_channels * n_imfs.
    """
    n_ch = eeg_data.shape[0]
    chunks = _eeg_chunks(eeg_data, eeg_segments)
    if not chunks:
        return np.zeros(n_ch * CEEMDAN_MAX_IMFS)

    full = np.concatenate(chunks, axis=1)
    if full.shape[1] < MIN_EEG_SAMP:
        return np.zeros(n_ch * CEEMDAN_MAX_IMFS)

    # Bandpass filter first (same 8-30 Hz band)
    eeg_filt = bandpass_filter(full, fs)

    # Extract CEEMDAN features per channel
    feats = []
    for ch in range(n_ch):
        feats.append(_ceemdan_channel_features(eeg_filt[ch]))
    return np.concatenate(feats)


def ceemdan_features_paper(eeg_data: np.ndarray, eeg_segments: list, fs: float) -> np.ndarray:
    """
    CEEMDAN per segment, mean across segments (replaces gft_features_paper).
    Mirrors Sec. 2.4 structure: compute per-segment features, then average.
    """
    n_ch = eeg_data.shape[0]
    feat_dim = n_ch * CEEMDAN_MAX_IMFS
    chunks = [c for c in _eeg_chunks(eeg_data, eeg_segments) if c.shape[1] >= MIN_EEG_SEG]
    if not chunks:
        return np.zeros(feat_dim)

    seg_features = []
    for chunk in chunks:
        eeg_filt = bandpass_filter(chunk, fs)
        feats = []
        for ch in range(n_ch):
            feats.append(_ceemdan_channel_features(eeg_filt[ch]))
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
# Feature extraction dispatcher (CEEMDAN replaces GFT)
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
# Classification pipeline (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

def wilcoxon_feature_selection(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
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
        sel = np.argsort(p_vals)[: min(5, X_train.shape[1])]
    return sel


def run_loocv(features: np.ndarray, labels: np.ndarray, balanced: bool = False) -> dict:
    n = len(labels)
    y_pred = np.zeros(n, dtype=int)

    for test_idx in range(n):
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        X_tr, y_tr = features[mask], labels[mask]
        X_te = features[[test_idx]]
        majority = int(np.bincount(y_tr).argmax()) if len(y_tr) else 0

        sel = wilcoxon_feature_selection(X_tr, y_tr)
        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr[:, sel])
        X_te_s = sc.transform(X_te[:, sel])

        if len(np.unique(y_tr)) < 2:
            y_pred[test_idx] = majority
            continue

        kw = dict(C=1.0, max_iter=5000, dual=True)
        if balanced:
            kw['class_weight'] = 'balanced'
        try:
            clf = LinearSVC(**kw)
            clf.fit(X_tr_s, y_tr)
            y_pred[test_idx] = clf.predict(X_te_s)[0]
        except Exception:
            y_pred[test_idx] = majority

    if len(np.unique(labels)) < 2:
        return dict(kappa=0.0, f1=0.0)
    return dict(
        kappa=cohen_kappa_score(labels, y_pred),
        f1=f1_score(labels, y_pred, zero_division=0),
    )


def run_subject(subject: dict, mode: str = 'hybrid', balanced: bool = False) -> dict:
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
    res = run_loocv(X, labels, balanced=balanced)
    print(
        f"Subject: {subject['subject_id']} | epochs: {len(valid_epochs)} | "
        f"kappa = {res['kappa']:+.3f} | F1 = {res['f1']:.3f}"
    )
    return dict(subject_id=subject['subject_id'], skipped=False, **res)


def _process_one_subject(mat_path, mode, balanced):
    """Module-level helper required for joblib multiprocessing pickling on Windows."""
    return run_subject(load_subject(mat_path), mode=mode, balanced=balanced)


def main():
    parser = argparse.ArgumentParser(
        description='CEEMDAN_hybrid decoder (replaces GFT with CEEMDAN)',
    )
    parser.add_argument('--data_dir', required=True)
    parser.add_argument(
        '--mode', choices=('hybrid', 'paper'), default='hybrid',
        help='hybrid=concat CEEMDAN+ET; paper=segment-average',
    )
    parser.add_argument(
        '--no_balanced', action='store_true',
        help='Disable class_weight=balanced on LinearSVM (default: balanced on)',
    )
    args = parser.parse_args()
    balanced = not args.no_balanced

    mat_files = sorted(glob.glob(os.path.join(args.data_dir, '*.mat')))
    print(f"Found {len(mat_files)} subjects | mode={args.mode} | balanced={balanced}")
    print(f"Parallelism: {'joblib subject-level (all cores)' if _HAS_JOBLIB else 'sequential'}")

    kappas, f1s = [], []
    if _HAS_JOBLIB:
        results = Parallel(n_jobs=SUBJECT_N_JOBS)(
            delayed(_process_one_subject)(p, args.mode, balanced) for p in mat_files
        )
        for res in results:
            if not res['skipped']:
                kappas.append(res['kappa'])
                f1s.append(res['f1'])
    else:
        for mat_path in mat_files:
            res = _process_one_subject(mat_path, args.mode, balanced)
            if not res['skipped']:
                kappas.append(res['kappa'])
                f1s.append(res['f1'])

    print(f"\n--- OVERALL (CEEMDAN_hybrid) ---")
    print(f"Mean kappa: {np.mean(kappas):.3f}")
    print(f"Mean F1:    {np.mean(f1s):.3f}")


if __name__ == '__main__':
    main()
