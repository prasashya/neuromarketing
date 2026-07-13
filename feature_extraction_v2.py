"""
feature_extraction_v2.py
========================
Extract rich EEG and ET features from pre-computed (7-IMF truncated) CEEMDAN
arrays and save them as per-subject .npy files for classification.

EEG Features (per channel per IMF — 10 features total):
  0  Relative Energy
  1  Differential Entropy
  2  Sample Entropy
  3  Higuchi Fractal Dimension (HFD)
  4  Katz Fractal Dimension (KFD)
  5  Hjorth Activity
  6  Hjorth Mobility
  7  Hjorth Complexity
  8  Hurst Exponent
  9  Largest Lyapunov Exponent (LLE)

  Total EEG features = n_channels × n_imfs × 10
  e.g. for 19 channels × 7 IMFs = 1330 EEG features

ET Features (per epoch — 10 features total):
  0  Fixation Count
  1  Mean Fixation Duration (ms)
  2  Total Fixation Duration (ms)
  3  Time to First Fixation (ms)
  4  Mean Saccade Amplitude (px)
  5  Mean Saccade Velocity (px/s)
  6  Scanpath Length (px)
  7  Mean Pupil Diameter (px)
  8  Pupil Diameter Variability (std, px)
  9  Dwell Time (ms)

ET channel layout in the MAT file (6 rows):
  0  left_x      1  left_y      2  left_pupil
  3  right_x     4  right_y     5  right_pupil

Outputs (saved to --out_dir):
  SXX_eeg_X.npy       float32  (n_epochs, n_ch * n_imfs * 10)
  SXX_et_X.npy        float32  (n_epochs, 10)
  SXX_y.npy           int8     (n_epochs,)
  feature_names_eeg.json
  feature_names_et.json
  subjects.txt
  extraction_meta.json

Usage
-----
    python feature_extraction_v2.py \\
        --imf_dir  imf_data_7imf \\
        --mat_dir  mat_file \\
        --out_dir  features_v2

    python feature_extraction_v2.py \\
        --imf_dir  imf_data_7imf \\
        --mat_dir  mat_file \\
        --out_dir  features_v2 \\
        --n_jobs   8
"""

import os
import glob
import json
import argparse
import warnings
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.io
import scipy.signal as sp_signal
from scipy.stats import kurtosis as scipy_kurtosis

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
EEG_FS       = 300
ET_FS        = 120
MIN_EEG_SAMP = 200      # epoch validity gate (0.67 s @ 300 Hz)
MIN_ET_SEG   = 2        # minimum ET samples to attempt feature extraction

N_PAGES    = 6
N_PRODUCTS = 24
PAGES      = [f'Page{i}' for i in range(1, N_PAGES + 1)]

# ET column indices (matches MAT file layout)
IDX_LEFT_X     = 0
IDX_LEFT_Y     = 1
IDX_LEFT_PUP   = 2
IDX_RIGHT_X    = 3
IDX_RIGHT_Y    = 4
IDX_RIGHT_PUP  = 5

# Fixation / saccade thresholds
VEL_THRESH  = 35.0      # px/s  — below = fixation, above = saccade
MIN_FIX_MS  = 60.0      # ms    — minimum fixation duration
MIN_SAC_MS  = 10.0      # ms    — minimum saccade duration

N_EEG_FEATURES_PER_IMF = 10
N_ET_FEATURES           = 10

# Feature names for documentation
EEG_FEAT_NAMES = [
    'relative_energy',
    'differential_entropy',
    'sample_entropy',
    'higuchi_fd',
    'katz_fd',
    'hjorth_activity',
    'hjorth_mobility',
    'hjorth_complexity',
    'hurst_exponent',
    'lyapunov_exponent',
]

ET_FEAT_NAMES = [
    'fixation_count',
    'mean_fixation_duration_ms',
    'total_fixation_duration_ms',
    'time_to_first_fixation_ms',
    'mean_saccade_amplitude_px',
    'mean_saccade_velocity_px_s',
    'scanpath_length_px',
    'mean_pupil_diameter_px',
    'pupil_diameter_variability_px',
    'dwell_time_ms',
]


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY: interpolate NaNs in a 1-D signal
# ═══════════════════════════════════════════════════════════════════════════════

def _interp_nan_1d(x: np.ndarray) -> np.ndarray:
    """Linear interpolation across NaN gaps; edge NaNs filled with nearest."""
    x = x.copy().astype(np.float64)
    nans = np.isnan(x)
    if nans.all():
        return np.zeros_like(x)
    if not nans.any():
        return x
    idx = np.arange(len(x))
    x[nans] = np.interp(idx[nans], idx[~nans], x[~nans])
    return x


# ═══════════════════════════════════════════════════════════════════════════════
# EEG FEATURE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _relative_energy(mode: np.ndarray, total_energy: float) -> float:
    """Fraction of total IMF energy carried by this mode."""
    return float(np.sum(mode ** 2)) / (total_energy + 1e-10)


def _differential_entropy(mode: np.ndarray, fs: float) -> float:
    """
    Differential entropy estimated via Welch PSD:
    DE = -sum(p * log2(p))  where p is the normalised PSD.
    """
    if len(mode) < 16:
        return 0.0
    nperseg = min(len(mode), 256)
    _, psd  = sp_signal.welch(mode.astype(np.float64), fs=fs, nperseg=nperseg)
    psd_sum = psd.sum() + 1e-10
    p       = psd / psd_sum
    p       = p[p > 1e-12]
    return float(-np.sum(p * np.log2(p)))


def _sample_entropy(x: np.ndarray, m: int = 2, r_frac: float = 0.2) -> float:
    """
    Sample Entropy (SampEn).  O(N²) — use short templates (m=2).
    r = r_frac * std(x)
    """
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if N < 2 * m + 4:
        return 0.0
    r = r_frac * (np.std(x) + 1e-10)

    def _count_templates(m_):
        count = 0
        for i in range(N - m_):
            template = x[i:i + m_]
            # vectorised comparison across all j != i
            diff = np.abs(x[:N - m_] - template[0])
            for k in range(1, m_):
                diff = np.maximum(diff, np.abs(x[k:N - m_ + k] - template[k]))
            matches = np.sum(diff <= r) - 1   # exclude self-match
            count  += max(matches, 0)
        return count

    A = _count_templates(m + 1)
    B = _count_templates(m)
    if B == 0:
        return 0.0
    ratio = A / B
    return float(-np.log(ratio + 1e-10))


def _higuchi_fd(x: np.ndarray, k_max: int = 6) -> float:
    """Higuchi Fractal Dimension."""
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if N < 2 * k_max:
        return 1.0
    lk = []
    for k in range(1, k_max + 1):
        lm = []
        for m in range(1, k + 1):
            # sub-sequence starting at m-1, step k
            x_m = x[m - 1::k]
            n_m = len(x_m)
            if n_m < 2:
                continue
            lm_val = (np.sum(np.abs(np.diff(x_m))) * (N - 1) /
                      (k * (n_m - 1) * k))
            lm.append(lm_val)
        if lm:
            lk.append(np.mean(lm))
    if len(lk) < 2:
        return 1.0
    k_vals = np.arange(1, len(lk) + 1, dtype=np.float64)
    log_k  = np.log(k_vals)
    log_lk = np.log(np.maximum(lk, 1e-10))
    # Linear regression slope = HFD
    slope  = np.polyfit(log_k, log_lk, 1)[0]
    return float(slope)


def _katz_fd(x: np.ndarray) -> float:
    """Katz Fractal Dimension."""
    x   = np.asarray(x, dtype=np.float64)
    n   = len(x)
    if n < 2:
        return 1.0
    diffs = np.abs(np.diff(x))
    L     = np.sum(diffs)          # total path length
    a     = np.mean(diffs)         # average step size
    d     = np.max(np.abs(x - x[0]))  # max distance from first point
    if a < 1e-10 or d < 1e-10 or L < 1e-10:
        return 1.0
    return float(np.log10(L / a) / (np.log10(d / a) + 1e-10))


def _hjorth(x: np.ndarray) -> tuple:
    """Returns (activity, mobility, complexity)."""
    x   = np.asarray(x, dtype=np.float64)
    dx  = np.diff(x)
    d2x = np.diff(dx)
    vx,  vdx, vd2 = np.var(x), np.var(dx), np.var(d2x)
    mob    = np.sqrt(vdx / vx)   if vx  > 1e-10 else 0.0
    mob_dx = np.sqrt(vd2 / vdx)  if vdx > 1e-10 else 0.0
    comp   = mob_dx / mob         if mob > 1e-10 else 0.0
    return float(vx), float(mob), float(comp)


def _hurst_exponent(x: np.ndarray) -> float:
    """
    Hurst Exponent via R/S analysis.
    Returns value in [0, 1]; 0.5 = Brownian motion.
    """
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    if N < 8:
        return 0.5
    # Use a few sub-series lengths
    min_len = max(4, N // 8)
    lengths = np.unique(np.logspace(np.log10(min_len), np.log10(N), 8).astype(int))
    rs_vals, len_vals = [], []
    for n in lengths:
        if n < 4 or n > N:
            continue
        sub = x[:n]
        mean_s = np.mean(sub)
        dev    = np.cumsum(sub - mean_s)
        R      = dev.max() - dev.min()
        S      = np.std(sub, ddof=1)
        if S > 1e-10 and R > 0:
            rs_vals.append(np.log(R / S))
            len_vals.append(np.log(n))
    if len(rs_vals) < 2:
        return 0.5
    slope = np.polyfit(len_vals, rs_vals, 1)[0]
    return float(np.clip(slope, 0.0, 2.0))


def _lyapunov_exponent(x: np.ndarray, fs: float = EEG_FS) -> float:
    """
    Largest Lyapunov Exponent via Rosenstein et al. (1993) divergence method.
    Uses delay embedding with tau=1, dim=3.
    """
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    dim, tau = 3, 1
    M = N - (dim - 1) * tau
    if M < 10:
        return 0.0

    # Build phase-space matrix
    emb = np.array([x[i * tau:i * tau + M] for i in range(dim)]).T  # (M, dim)

    # For each point find nearest neighbour (exclude temporal neighbours)
    dt  = 1.0 / fs
    min_sep = int(np.floor(1.0 / (2 * dt)))   # ~half-period exclusion
    d_log = []

    for i in range(M):
        dists = np.sum((emb - emb[i]) ** 2, axis=1)
        dists[max(0, i - min_sep):min(M, i + min_sep + 1)] = np.inf
        nn = np.argmin(dists)
        if dists[nn] == np.inf:
            continue
        # Track divergence over a short horizon
        horizon = min(20, M - max(i, nn) - 1)
        if horizon < 2:
            continue
        d_init = np.sqrt(dists[nn]) + 1e-12
        for t in range(1, horizon):
            if i + t >= M or nn + t >= M:
                break
            d_t = np.linalg.norm(emb[i + t] - emb[nn + t]) + 1e-12
            d_log.append(np.log(d_t / d_init) / (t * dt))

    return float(np.mean(d_log)) if d_log else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# MASTER: EEG features from one IMF row
# ─────────────────────────────────────────────────────────────────────────────

def eeg_imf_features(mode: np.ndarray,
                     energy_ratio: float,
                     fs: float = EEG_FS) -> np.ndarray:
    """
    Return 10-element feature vector for a single IMF waveform.
    """
    feat = np.zeros(N_EEG_FEATURES_PER_IMF, dtype=np.float32)
    mode = mode.astype(np.float64)

    # 0. Relative energy (pre-computed by caller)
    feat[0] = energy_ratio

    # 1. Differential Entropy
    feat[1] = _differential_entropy(mode, fs)

    # 2. Sample Entropy
    feat[2] = _sample_entropy(mode)

    # 3. Higuchi FD
    feat[3] = _higuchi_fd(mode)

    # 4. Katz FD
    feat[4] = _katz_fd(mode)

    # 5-7. Hjorth parameters
    act, mob, comp = _hjorth(mode)
    feat[5] = act
    feat[6] = mob
    feat[7] = comp

    # 8. Hurst Exponent
    feat[8] = _hurst_exponent(mode)

    # 9. Largest Lyapunov Exponent
    feat[9] = _lyapunov_exponent(mode, fs)

    return feat


def eeg_features_from_imfs(imfs_arr: np.ndarray, fs: float = EEG_FS) -> np.ndarray:
    """
    Compute EEG features from a stored IMF array.

    Parameters
    ----------
    imfs_arr : ndarray, shape (n_ch, n_imfs, n_samp)
    fs : float

    Returns
    -------
    feat : ndarray, shape (n_ch * n_imfs * N_EEG_FEATURES_PER_IMF,)
    """
    n_ch, n_imfs, _ = imfs_arr.shape
    all_ch_feats = []

    for ch in range(n_ch):
        ch_imfs  = imfs_arr[ch]                          # (n_imfs, n_samp)
        energies = np.array([np.sum(r ** 2) for r in ch_imfs])
        total_e  = energies.sum() + 1e-10

        ch_feat = []
        for i in range(n_imfs):
            ratio  = float(energies[i] / total_e)
            f10    = eeg_imf_features(ch_imfs[i], ratio, fs)
            ch_feat.append(f10)

        all_ch_feats.append(np.concatenate(ch_feat))

    return np.concatenate(all_ch_feats).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# ET FEATURE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def _get_avg_gaze_and_pupil(et_data: np.ndarray,
                             start: int, end: int):
    """
    Extract average left+right gaze (x, y) and pupil diameter for a segment.

    Returns
    -------
    gaze_xy : ndarray (n_samp, 2)  — averaged left+right x, y
    pupil   : ndarray (n_samp,)    — averaged left+right pupil diameter
    """
    chunk = et_data[:, start:end]
    x = np.nanmean(np.stack([chunk[IDX_LEFT_X], chunk[IDX_RIGHT_X]]), axis=0)
    y = np.nanmean(np.stack([chunk[IDX_LEFT_Y], chunk[IDX_RIGHT_Y]]), axis=0)
    p = np.nanmean(np.stack([chunk[IDX_LEFT_PUP], chunk[IDX_RIGHT_PUP]]), axis=0)
    return np.stack([x, y], axis=1), p


def et_features(et_data: np.ndarray,
                et_segments: list,
                et_fs: float) -> np.ndarray:
    """
    Extract 10 ET features for one epoch.

    Parameters
    ----------
    et_data    : ndarray (6, n_total_samples)
    et_segments: list of (start, end) integer pairs
    et_fs      : float  sampling frequency (Hz)

    Returns
    -------
    feat : ndarray shape (10,)  dtype float32
    """
    feat = np.zeros(N_ET_FEATURES, dtype=np.float64)

    # Collect valid segments
    gaze_parts   = []
    pupil_parts  = []
    for s, e in et_segments:
        if e <= s:
            continue
        g, p = _get_avg_gaze_and_pupil(et_data, s, e)
        gaze_parts.append(g)
        pupil_parts.append(p)

    if not gaze_parts:
        return feat.astype(np.float32)

    gaze  = np.concatenate(gaze_parts,  axis=0)   # (N, 2)
    pupil = np.concatenate(pupil_parts, axis=0)   # (N,)

    N      = len(gaze)
    tot_ms = N / et_fs * 1000.0

    # Interpolate NaNs
    gaze[:, 0] = _interp_nan_1d(gaze[:, 0])
    gaze[:, 1] = _interp_nan_1d(gaze[:, 1])
    pupil      = _interp_nan_1d(pupil)

    # ── Velocity (px/s) ──────────────────────────────────────────────────
    if N < 2:
        return feat.astype(np.float32)

    disp = np.linalg.norm(np.diff(gaze, axis=0), axis=1)   # (N-1,)
    vel  = disp * et_fs                                      # px/s

    # ── Classify samples as fixation / saccade ───────────────────────────
    # Append a 0-velocity dummy at the start to keep length N
    vel_full = np.concatenate([[0.0], vel])                  # (N,)
    is_fix   = vel_full < VEL_THRESH                         # bool (N,)

    # ── Extract fixation bouts ────────────────────────────────────────────
    fix_durations  = []    # ms
    fix_start_idx  = None
    first_fix_time = None  # ms from start of epoch

    for t, f in enumerate(is_fix):
        if f and fix_start_idx is None:
            fix_start_idx = t
        elif not f and fix_start_idx is not None:
            dur = (t - fix_start_idx) / et_fs * 1000.0
            if dur >= MIN_FIX_MS:
                fix_durations.append(dur)
                if first_fix_time is None:
                    first_fix_time = fix_start_idx / et_fs * 1000.0
            fix_start_idx = None

    # Close open fixation at end of epoch
    if fix_start_idx is not None:
        dur = (N - fix_start_idx) / et_fs * 1000.0
        if dur >= MIN_FIX_MS:
            fix_durations.append(dur)
            if first_fix_time is None:
                first_fix_time = fix_start_idx / et_fs * 1000.0

    # ── Extract saccade bouts ─────────────────────────────────────────────
    sac_amplitudes = []    # px
    sac_velocities = []    # mean velocity during saccade (px/s)
    sac_start_idx  = None

    for t, f in enumerate(is_fix):
        if not f and sac_start_idx is None:
            sac_start_idx = t
        elif f and sac_start_idx is not None:
            dur = (t - sac_start_idx) / et_fs * 1000.0
            if dur >= MIN_SAC_MS:
                amp = np.linalg.norm(gaze[t] - gaze[sac_start_idx])
                sac_amplitudes.append(amp)
                seg_vel = vel[sac_start_idx:t]
                if len(seg_vel) > 0:
                    sac_velocities.append(float(np.mean(seg_vel)))
            sac_start_idx = None

    if sac_start_idx is not None:
        dur = (N - sac_start_idx) / et_fs * 1000.0
        if dur >= MIN_SAC_MS:
            amp = np.linalg.norm(gaze[-1] - gaze[sac_start_idx])
            sac_amplitudes.append(amp)
            seg_vel = vel[sac_start_idx:]
            if len(seg_vel) > 0:
                sac_velocities.append(float(np.mean(seg_vel)))

    # ── Scanpath length ───────────────────────────────────────────────────
    scanpath_length = float(np.sum(disp))

    # ── Pupil statistics ──────────────────────────────────────────────────
    valid_pupil = pupil[~np.isnan(pupil)]
    if len(valid_pupil) == 0:
        valid_pupil = np.array([0.0])

    # ── Assemble feature vector ───────────────────────────────────────────
    # 0  Fixation Count
    feat[0] = len(fix_durations)
    # 1  Mean Fixation Duration (ms)
    feat[1] = float(np.mean(fix_durations)) if fix_durations else 0.0
    # 2  Total Fixation Duration (ms)
    feat[2] = float(np.sum(fix_durations))
    # 3  Time to First Fixation (ms)
    feat[3] = first_fix_time if first_fix_time is not None else tot_ms
    # 4  Mean Saccade Amplitude (px)
    feat[4] = float(np.mean(sac_amplitudes)) if sac_amplitudes else 0.0
    # 5  Mean Saccade Velocity (px/s)
    feat[5] = float(np.mean(sac_velocities)) if sac_velocities else 0.0
    # 6  Scanpath Length (px)
    feat[6] = scanpath_length
    # 7  Mean Pupil Diameter (px)
    feat[7] = float(np.mean(valid_pupil))
    # 8  Pupil Diameter Variability (std, px)
    feat[8] = float(np.std(valid_pupil))
    # 9  Dwell Time (ms) — total time spent in fixation (same as total fix dur)
    feat[9] = float(np.sum(fix_durations))

    return feat.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# MAT FILE LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_subject_meta(mat_path: str) -> dict:
    """
    Load ET data + epoch metadata (EEG validity + ET segments + labels).
    Does NOT load raw EEG (not needed — IMFs are pre-computed).
    """
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    mat = scipy.io.loadmat(mat_path, simplify_cells=False)
    S   = mat[subject_id][0, 0]

    eeg_struct = S['EEG_clean'][0, 0]
    eeg_fs_val = int(eeg_struct['Fs'].flat[0])

    et_struct  = S['ET_clean'][0, 0]
    et_data    = et_struct['Data'].astype(np.float64)   # (6, n_samp)
    et_fs_val  = int(et_struct['Fs'].flat[0])

    epochs = []
    for pg_name in PAGES:
        pg = S[pg_name][0, 0]
        for prod_idx in range(1, N_PRODUCTS + 1):
            prod  = pg[f'Product{prod_idx}'][0, 0]
            pi    = prod['ProductInfo'][0, 0]
            label = int(pi['Bought'].flat[0])
            es    = [(int(r[0]), int(r[1])) for r in prod['EEG_segments']
                     if int(r[1]) > int(r[0])]
            ets   = [(int(r[0]), int(r[1])) for r in prod['ET_segments']
                     if int(r[1]) > int(r[0])]
            total_eeg = sum(e - s for s, e in es)
            epochs.append({
                'label'       : label,
                'et_segments' : ets,
                'valid'       : total_eeg >= MIN_EEG_SAMP,
            })

    return dict(
        subject_id = subject_id,
        et_data    = et_data,
        et_fs      = et_fs_val,
        eeg_fs     = eeg_fs_val,
        epochs     = epochs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PARALLEL WORKER
# ═══════════════════════════════════════════════════════════════════════════════

def _worker(args_tuple):
    mat_path, imf_dir, out_dir = args_tuple
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]

    try:
        subj_imf_dir = os.path.join(imf_dir, subject_id)
        if not os.path.isdir(subj_imf_dir):
            return subject_id, False, 0, 0, (0, 0), f'IMF dir missing: {subj_imf_dir}'

        imf_files = sorted(glob.glob(os.path.join(subj_imf_dir, 'epoch_*_imfs.npy')))
        if not imf_files:
            return subject_id, False, 0, 0, (0, 0), 'no IMF epoch files found'

        subj = load_subject_meta(mat_path)
        valid_metas = [e for e in subj['epochs'] if e['valid']]

        n_epochs = min(len(valid_metas), len(imf_files))
        if len(valid_metas) != len(imf_files):
            print(f'  [{subject_id}] WARN: {len(imf_files)} IMF files vs '
                  f'{len(valid_metas)} valid epochs — using {n_epochs}', flush=True)

        eeg_feats  = []
        et_feats   = []
        label_list = []

        for ep_i in range(n_epochs):
            meta     = valid_metas[ep_i]
            imf_path = imf_files[ep_i]

            label_list.append(meta['label'])

            # ── EEG features ─────────────────────────────────────────────
            imfs_arr = np.load(imf_path)   # (n_ch, n_imfs, n_samp)
            eeg_f    = eeg_features_from_imfs(imfs_arr, fs=subj['eeg_fs'])
            eeg_feats.append(eeg_f)

            # ── ET features ──────────────────────────────────────────────
            et_f = et_features(subj['et_data'], meta['et_segments'], subj['et_fs'])
            et_feats.append(et_f)

        if len(eeg_feats) < 5:
            return subject_id, False, len(eeg_feats), 0, (0, 0), 'too few epochs'

        # ── Pad EEG to uniform width (different epochs may have different n_imfs) ──
        max_eeg_dim = max(len(f) for f in eeg_feats)
        X_eeg = np.zeros((len(eeg_feats), max_eeg_dim), dtype=np.float32)
        for row, f in enumerate(eeg_feats):
            X_eeg[row, :len(f)] = np.nan_to_num(f, nan=0., posinf=0., neginf=0.)

        X_et = np.array(et_feats, dtype=np.float32)
        X_et  = np.nan_to_num(X_et, nan=0., posinf=0., neginf=0.)

        labels = np.array(label_list, dtype=np.int8)

        np.save(os.path.join(out_dir, f'{subject_id}_eeg_X.npy'), X_eeg)
        np.save(os.path.join(out_dir, f'{subject_id}_et_X.npy'),  X_et)
        np.save(os.path.join(out_dir, f'{subject_id}_y.npy'),     labels)

        n_buy = int(labels.sum())
        print(
            f'  [{subject_id}]  EEG {X_eeg.shape}  ET {X_et.shape}  '
            f'Buy={n_buy}  NoBuy={len(labels)-n_buy}',
            flush=True,
        )
        return subject_id, True, len(label_list), n_buy, (X_eeg.shape[1], X_et.shape[1]), ''

    except Exception as exc:
        import traceback
        print(f'  [{subject_id}] ERROR: {exc}', flush=True)
        traceback.print_exc()
        return subject_id, False, 0, 0, (0, 0), str(exc)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Extract EEG (10 per IMF per channel) + ET (10) features '
                    'from pre-computed CEEMDAN IMF arrays.'
    )
    parser.add_argument('--imf_dir', default='imf_data_7imf',
                        help='Root directory with per-subject IMF .npy files '
                             '(default: imf_data_7imf)')
    parser.add_argument('--mat_dir', default='mat_file',
                        help='Directory containing SXX.mat files '
                             '(default: mat_file)')
    parser.add_argument('--out_dir', default='features_v2',
                        help='Output directory for .npy files (default: features_v2)')
    parser.add_argument('--n_jobs', type=int, default=-1,
                        help='Parallel workers (-1 = all CPU cores)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    mat_files = sorted(glob.glob(os.path.join(args.mat_dir, '*.mat')))
    mat_files = [p for p in mat_files
                 if os.path.isdir(os.path.join(args.imf_dir,
                                               os.path.splitext(os.path.basename(p))[0]))]

    n_workers = multiprocessing.cpu_count() if args.n_jobs == -1 else max(1, args.n_jobs)

    # Read IMF cap from metadata
    imf_cap = 7
    for meta_name in ('dataset_meta_7imf.json', 'dataset_meta.json'):
        mp = os.path.join(args.imf_dir, meta_name)
        if os.path.exists(mp):
            with open(mp) as f:
                dm = json.load(f)
            imf_cap = dm.get('max_imfs_kept', dm.get('max_imfs', 7))
            break

    print('=' * 70)
    print('  Feature Extraction v2  (EEG + ET)')
    print('=' * 70)
    print(f'  IMF directory   : {args.imf_dir}')
    print(f'  MAT directory   : {args.mat_dir}')
    print(f'  Output dir      : {args.out_dir}')
    print(f'  Max IMFs used   : {imf_cap}')
    print(f'  EEG features    : {N_EEG_FEATURES_PER_IMF} per IMF × n_ch × {imf_cap} IMFs')
    print(f'  ET  features    : {N_ET_FEATURES}')
    print(f'  Subjects found  : {len(mat_files)}')
    print(f'  CPU workers     : {n_workers}')
    print('=' * 70)

    work_items = [(p, args.imf_dir, args.out_dir) for p in mat_files]

    success_ids, meta_rows = [], []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker, item): item[0] for item in work_items}
        for future in as_completed(futures):
            sid, ok, n_valid, n_buy, fdims, err = future.result()
            meta_rows.append({
                'subject_id'   : sid,
                'success'      : ok,
                'n_epochs'     : n_valid,
                'n_buy'        : n_buy,
                'eeg_feat_dim' : fdims[0],
                'et_feat_dim'  : fdims[1],
                'error'        : err,
            })
            if ok:
                success_ids.append(sid)

    success_ids.sort()

    # ── Save feature name lists ───────────────────────────────────────────────
    # Generate EEG feature names for reference (assuming first successful subject)
    eeg_feat_names_full = []
    for ch in range(19):         # approximate; real count from meta
        for imf in range(imf_cap if isinstance(imf_cap, int) else 7):
            for fname in EEG_FEAT_NAMES:
                eeg_feat_names_full.append(f'ch{ch:02d}_imf{imf+1}_{fname}')

    with open(os.path.join(args.out_dir, 'feature_names_eeg.json'), 'w') as f:
        json.dump({'features': EEG_FEAT_NAMES,
                   'pattern': 'ch{channel:02d}_imf{imf}_{feature}',
                   'n_features_per_imf': N_EEG_FEATURES_PER_IMF,
                   'max_imfs': imf_cap,
                   'example_names_first20': eeg_feat_names_full[:20]}, f, indent=2)

    with open(os.path.join(args.out_dir, 'feature_names_et.json'), 'w') as f:
        json.dump({'features': ET_FEAT_NAMES, 'n_features': N_ET_FEATURES}, f, indent=2)

    # ── Write subjects.txt ────────────────────────────────────────────────────
    with open(os.path.join(args.out_dir, 'subjects.txt'), 'w') as f:
        f.write('\n'.join(success_ids))

    # ── Write extraction_meta.json ────────────────────────────────────────────
    meta = {
        'imf_dir'              : args.imf_dir,
        'mat_dir'              : args.mat_dir,
        'max_imfs_used'        : imf_cap,
        'n_eeg_features_per_imf': N_EEG_FEATURES_PER_IMF,
        'eeg_feature_names'    : EEG_FEAT_NAMES,
        'n_et_features'        : N_ET_FEATURES,
        'et_feature_names'     : ET_FEAT_NAMES,
        'n_jobs'               : n_workers,
        'subjects'             : meta_rows,
    }
    with open(os.path.join(args.out_dir, 'extraction_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    failed = [r for r in meta_rows if not r['success']]
    print(f'\n{"=" * 70}')
    print(f'  Done.  {len(success_ids)}/{len(mat_files)} subjects saved.')
    if failed:
        print(f'  Failed : {[r["subject_id"] for r in failed]}')
    print(f'  Output : {args.out_dir}/')
    print(f'    SXX_eeg_X.npy  — EEG features (n_epochs, n_ch*n_imfs*{N_EEG_FEATURES_PER_IMF})')
    print(f'    SXX_et_X.npy   — ET  features (n_epochs, {N_ET_FEATURES})')
    print(f'    SXX_y.npy      — Labels')
    print('=' * 70)


if __name__ == '__main__':
    multiprocessing.freeze_support()   # required on Windows
    main()
