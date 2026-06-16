"""
feature_extraction.py
=====================
Stage 1 of the CEEMDAN pipeline (Kalaganis et al. 2025 enhanced).

Loads every SXX.mat file in --data_dir, extracts EEG + ET features for each
subject in parallel (one worker per subject, all CPU cores), and saves:

    <out_dir>/
        S01_X.npy        float32 (n_valid_epochs, n_features)
        S01_y.npy        int8    (n_valid_epochs,)
        S02_X.npy
        S02_y.npy
        ...
        subjects.txt     one subject-id per line (only successfully processed)
        extraction_meta.json   run config and per-subject stats

Run
---
    python feature_extraction.py --data_dir /path/to/mat --out_dir features/
    python feature_extraction.py --data_dir /path/to/mat --out_dir features/ --mode paper
    python feature_extraction.py --data_dir /path/to/mat --out_dir features/ --n_jobs 4
"""

import os, glob, json, argparse, warnings, multiprocessing, traceback
import numpy as np
import scipy.io
import scipy.signal as sp_signal
from scipy.interpolate import CubicSpline
from scipy.stats import kurtosis, skew
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (must match classifier.py exactly)
# ─────────────────────────────────────────────────────────────────────────────
EEG_FS          = 300
ET_FS           = 120
MIN_EEG_SAMP    = 150        # 0.5 s @ 300 Hz — epoch-level validity filter
MIN_EEG_SEG     = 64         # 0.21 s — segment-level filter (paper mode)
MIN_ET_SEG      = 2
BAND_LOW        = 8.0
BAND_HIGH       = 30.0
N_PAGES         = 6
N_PRODUCTS      = 24
PAGES           = [f'Page{i}' for i in range(1, N_PAGES + 1)]

IDX_LEFT_X, IDX_LEFT_Y   = 0, 1
IDX_RIGHT_X, IDX_RIGHT_Y = 3, 4
VEL_THRESH      = 0.05
MIN_FIX_MS      = 60

CEEMDAN_NSTD     = 0.2
CEEMDAN_NR       = 30
CEEMDAN_MAX_ITER = 300
CEEMDAN_MAX_IMFS = 8
CEEMDAN_SNR_FLAG = 1

N_FEATURES_PER_IMF = 6    # per IMF per channel
# Total EEG feature dim: 19 channels × 8 IMFs × 6 feat = 912
# Total feature dim:     912 + 8 ET = 920



# ═══════════════════════════════════════════════════════════════════════════════
# EMD / CEEMDAN  (Python port of Colominas et al. 2014 MATLAB code)
# ═══════════════════════════════════════════════════════════════════════════════

def _get_extrema(x):
    dx = np.diff(x)
    sign_dx = np.sign(dx)
    for i in range(1, len(sign_dx)):
        if sign_dx[i] == 0:
            sign_dx[i] = sign_dx[i - 1]
    sign_changes = np.diff(sign_dx)
    maxima = np.where(sign_changes < 0)[0] + 1
    minima = np.where(sign_changes > 0)[0] + 1
    return minima, maxima


def _envelope_mean(x):
    n = len(x)
    t = np.arange(n)
    minima, maxima = _get_extrema(x)
    if len(minima) < 2 or len(maxima) < 2:
        return x.copy(), False

    upper_t = np.concatenate([[0], maxima, [n - 1]])
    upper_v = np.concatenate([[x[0]], x[maxima], [x[-1]]])
    cs_upper = CubicSpline(upper_t, upper_v, bc_type='clamped')
    env_upper = cs_upper(t)

    lower_t = np.concatenate([[0], minima, [n - 1]])
    lower_v = np.concatenate([[x[0]], x[minima], [x[-1]]])
    cs_lower = CubicSpline(lower_t, lower_v, bc_type='clamped')
    env_lower = cs_lower(t)

    return (env_upper + env_lower) / 2.0, True


def _is_imf(x):
    minima, maxima = _get_extrema(x)
    n_extrema = len(minima) + len(maxima)
    n_zc = np.sum(np.diff(np.sign(x)) != 0)
    return abs(n_extrema - n_zc) <= 1 and n_extrema >= 2


def _sift(x, max_iter=500):
    h = x.copy()
    for n_iter in range(1, max_iter + 1):
        mean_env, can_decompose = _envelope_mean(h)
        if not can_decompose:
            break
        prev_h = h.copy()
        h = h - mean_env
        if np.sum(prev_h ** 2) > 1e-10:
            sd = np.sum((h - prev_h) ** 2) / np.sum(prev_h ** 2)
            if sd < 0.3 and _is_imf(h):
                break
    return h


def emd(x, max_modes=None, max_iter=500):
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
        imf = _sift(residue, max_iter=max_iter)
        imfs.append(imf)
        residue = residue - imf
        n_modes += 1
    imfs.append(residue)
    return np.array(imfs)


def ceemdan(x, Nstd=0.2, NR=50, max_iter=500, max_modes=None, snr_flag=1):
    """CEEMDAN — port of ceemdan.m (Colominas et al. 2014)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    std_x = np.std(x)
    if std_x < 1e-10:
        return x.reshape(1, -1)
    x_norm = x / std_x
    n = len(x_norm)

    white_noises = [np.random.randn(n) for _ in range(NR)]
    noise_modes  = [emd(wn) for wn in white_noises]

    # Stage 1
    aux = np.zeros(n)
    for i in range(NR):
        nm = noise_modes[i]
        noise_imf1 = nm[0]
        noise_std  = np.std(noise_imf1)
        if noise_std < 1e-10:
            noise_std = 1.0
        xi   = x_norm + Nstd * noise_imf1 / noise_std
        temp = emd(xi, max_modes=1, max_iter=max_iter)
        aux += (xi - temp[0]) / NR

    modes_list = [x_norm - aux]
    medias     = [aux]

    # Subsequent stages
    k = 1
    while True:
        if max_modes is not None and k >= max_modes:
            break
        test_emd = emd(medias[-1], max_modes=1, max_iter=max_iter)
        if len(test_emd) <= 1:
            break

        aux = np.zeros(n)
        for i in range(NR):
            nm = noise_modes[i]
            if nm.shape[0] >= k + 1:
                noise = nm[k]
                if snr_flag == 2:
                    ns = np.std(noise)
                    if ns > 1e-10:
                        noise = noise / ns
                noise = Nstd * noise
            else:
                noise = np.zeros(n)

            residue_std = np.std(medias[-1])
            if residue_std < 1e-10:
                break
            signal_plus_noise = medias[-1] + residue_std * noise
            temp = emd(signal_plus_noise, max_modes=1, max_iter=max_iter)
            aux += temp[-1] / NR

        modes_list.append(medias[-1] - aux)
        medias.append(aux)
        k += 1

        if np.std(medias[-1]) < 1e-10:
            break

    modes_list.append(medias[-1])
    return np.array(modes_list) * std_x


# ═══════════════════════════════════════════════════════════════════════════════
# EEG FEATURE EXTRACTION  (rich 6-feature-per-IMF-per-channel)
# ═══════════════════════════════════════════════════════════════════════════════

def higuchi_fd(x, kmax=5):
    """Calculate Higuchi Fractal Dimension of a 1D signal."""
    N = len(x)
    if N < 2:
        return 0.0
    L = np.zeros(kmax)
    for k in range(1, kmax + 1):
        Lk = 0.0
        for m in range(k):
            idxs = np.arange(m, N, k)
            if len(idxs) > 1:
                Lmk = np.sum(np.abs(np.diff(x[idxs])))
                Lmk = Lmk * (N - 1) / ((len(idxs) - 1) * k)
                Lk += Lmk
        L[k-1] = Lk / k
    
    log_k = np.log(np.arange(1, kmax + 1))
    log_L = np.log(L)
    valid = np.isfinite(log_L) & (L > 0)
    if np.sum(valid) < 2:
        return 0.0
    
    p = np.polyfit(log_k[valid], log_L[valid], 1)
    return -p[0]


def bandpass_filter(eeg: np.ndarray, fs: float) -> np.ndarray:
    nyq  = fs / 2.0
    b, a = sp_signal.butter(3, [BAND_LOW / nyq, BAND_HIGH / nyq], btype='bandpass')
    return sp_signal.filtfilt(b, a, eeg, axis=1) if eeg.shape[1] >= 20 else eeg


def _eeg_chunks(eeg_data, segments):
    return [eeg_data[:, s:e] for s, e in segments if e - s > 0]


def _ceemdan_channel_features(channel_signal, fs=EEG_FS, n_imfs=CEEMDAN_MAX_IMFS):
    """
    6 features per IMF:
      0  Higuchi Fractal Dimension
      1  Spectral entropy
      2  IMF Energy
      3  Mean
      4  Median
      5  Standard deviation
    Returns vector of length n_imfs * N_FEATURES_PER_IMF.
    """
    modes = ceemdan(
        channel_signal,
        Nstd     = CEEMDAN_NSTD,
        NR       = CEEMDAN_NR,
        max_iter = CEEMDAN_MAX_ITER,
        max_modes= n_imfs,
        snr_flag = CEEMDAN_SNR_FLAG,
    )

    feat = np.zeros(n_imfs * N_FEATURES_PER_IMF)

    for i, mode in enumerate(modes):
        if i >= n_imfs:
            break
        off = i * N_FEATURES_PER_IMF

        # 0. Higuchi Fractal Dimension
        feat[off + 0] = higuchi_fd(mode, kmax=5)

        # 1. Spectral entropy
        if len(mode) >= 16:
            nperseg    = min(len(mode), 256)
            freqs, psd = sp_signal.welch(mode, fs=fs, nperseg=nperseg)
            psd_sum    = np.sum(psd) + 1e-10
            psd_n = psd / psd_sum
            psd_p = psd_n[psd_n > 1e-10]
            feat[off + 1] = -np.sum(psd_p * np.log2(psd_p))

        # 2. IMF Energy
        feat[off + 2] = np.sum(mode ** 2)

        # 3. Mean
        feat[off + 3] = np.mean(mode)

        # 4. Median
        feat[off + 4] = np.median(mode)

        # 5. Standard Deviation
        feat[off + 5] = np.std(mode)

    return feat


def ceemdan_features_concat(eeg_data: np.ndarray,
                             eeg_segments: list, fs: float) -> np.ndarray:
    """Single concatenated product EEG → rich CEEMDAN features."""
    n_ch     = eeg_data.shape[0]
    feat_dim = n_ch * CEEMDAN_MAX_IMFS * N_FEATURES_PER_IMF
    chunks   = _eeg_chunks(eeg_data, eeg_segments)
    if not chunks:
        return np.zeros(feat_dim)
    full = np.concatenate(chunks, axis=1)
    if full.shape[1] < MIN_EEG_SAMP:
        return np.zeros(feat_dim)
    eeg_filt = bandpass_filter(full, fs)
    feats    = [_ceemdan_channel_features(eeg_filt[ch], fs=fs) for ch in range(n_ch)]
    return np.concatenate(feats)


def ceemdan_features_paper(eeg_data: np.ndarray,
                            eeg_segments: list, fs: float) -> np.ndarray:
    """Per-segment CEEMDAN → mean across valid segments."""
    n_ch     = eeg_data.shape[0]
    feat_dim = n_ch * CEEMDAN_MAX_IMFS * N_FEATURES_PER_IMF
    chunks   = [c for c in _eeg_chunks(eeg_data, eeg_segments)
                if c.shape[1] >= MIN_EEG_SEG]
    if not chunks:
        return np.zeros(feat_dim)
    seg_features = []
    for chunk in chunks:
        eeg_filt = bandpass_filter(chunk, fs)
        feats    = [_ceemdan_channel_features(eeg_filt[ch], fs=fs) for ch in range(n_ch)]
        seg_features.append(np.concatenate(feats))
    return np.mean(seg_features, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# EYE-TRACKING FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def get_gaze_segment(et_data: np.ndarray, start: int, end: int) -> np.ndarray:
    if end <= start:
        return np.full((0, 2), np.nan)
    chunk = et_data[:, start:end]
    x = np.nanmean(np.stack([chunk[IDX_LEFT_X], chunk[IDX_RIGHT_X]]), axis=0)
    y = np.nanmean(np.stack([chunk[IDX_LEFT_Y], chunk[IDX_RIGHT_Y]]), axis=0)
    return np.stack([x, y], axis=1)


def hjorth_parameters(signal_1d: np.ndarray) -> np.ndarray:
    x  = signal_1d
    dx = np.diff(x);  d2x = np.diff(dx)
    vx, vdx, vd2 = np.var(x), np.var(dx), np.var(d2x)
    mob    = np.sqrt(vdx / vx)   if vx  > 1e-10 else 0.0
    mob_dx = np.sqrt(vd2 / vdx)  if vdx > 1e-10 else 0.0
    return np.array([vx, mob, mob_dx / mob if mob > 1e-10 else 0.0])


def _interp_gaze(xy: np.ndarray) -> np.ndarray:
    xy = xy.copy()
    for col in range(2):
        nans = np.isnan(xy[:, col])
        if nans.all():   xy[:, col] = 0.0
        elif nans.any():
            idx = np.arange(len(xy))
            xy[:, col] = np.interp(idx, idx[~nans], xy[~nans, col])
    return xy


def behavioural_et(gaze_xy: np.ndarray) -> np.ndarray:
    if len(gaze_xy) < MIN_ET_SEG:
        return np.zeros(3)
    xy  = _interp_gaze(gaze_xy)
    acc = np.concatenate([[0.0],
          np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return hjorth_parameters(acc) if acc.max() > 1e-10 else np.zeros(3)


def marketing_et(gaze_xy: np.ndarray, et_fs: float) -> np.ndarray:
    if len(gaze_xy) < MIN_ET_SEG:
        return np.zeros(5)
    n      = len(gaze_xy)
    tot_ms = n / et_fs * 1000.0

    is_nan = np.isnan(gaze_xy[:, 0])
    bl, ib = 0, False
    for v in is_nan:
        if v and not ib:  bl += 1; ib = True
        elif not v:       ib = False
    blink_rate = bl / (n / et_fs)

    xy  = _interp_gaze(gaze_xy)
    vel = np.linalg.norm(np.diff(xy, axis=0), axis=1) * et_fs
    isf = np.concatenate([[False], vel < VEL_THRESH])

    durs, fs0 = [], None
    for t, f in enumerate(isf):
        if f and fs0 is None:  fs0 = t
        elif not f and fs0 is not None:
            d = (t - fs0) / et_fs * 1000.0
            if d >= MIN_FIX_MS: durs.append(d)
            fs0 = None
    if fs0 is not None:
        d = (len(isf) - fs0) / et_fs * 1000.0
        if d >= MIN_FIX_MS: durs.append(d)

    return np.array([
        len(durs),
        float(np.mean(durs)) if durs else 0.0,
        float(np.argmax(isf) / et_fs * 1000.0) if isf.any() else tot_ms,
        float(np.sum(isf) / et_fs * 1000.0),
        blink_rate,
    ])


def et_features_concat(et_data: np.ndarray,
                        et_segments: list, et_fs: float) -> np.ndarray:
    chunks = [get_gaze_segment(et_data, s, e) for s, e in et_segments if e > s]
    if not chunks:
        return np.zeros(8)
    gaze = np.concatenate(chunks, axis=0)
    return np.concatenate([behavioural_et(gaze), marketing_et(gaze, et_fs)])


def et_features_paper(et_data: np.ndarray,
                       et_segments: list, et_fs: float) -> np.ndarray:
    seg_feats, weights = [], []
    for s, e in et_segments:
        if e - s < MIN_ET_SEG: continue
        gaze = get_gaze_segment(et_data, s, e)
        dur  = (e - s) / et_fs
        beh  = behavioural_et(gaze).astype(float)
        mkt  = marketing_et(gaze, et_fs).astype(float)
        beh[0] /= max(dur * dur, 1e-6)
        mkt[0] /= max(dur, 1e-6)
        mkt[3] /= max(dur * 1000.0, 1e-6)
        seg_feats.append(np.concatenate([beh, mkt]))
        weights.append(float(e - s))
    if not seg_feats:
        return np.zeros(8)
    w = np.array(weights); w /= w.sum()
    return np.average(np.array(seg_feats), axis=0, weights=w)


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE DISPATCHER
# ═══════════════════════════════════════════════════════════════════════════════

def extract_epoch_features(epoch, eeg_data, et_data,
                            eeg_fs, et_fs, mode='hybrid') -> np.ndarray:
    """Return flat feature vector for one epoch (product)."""
    if mode == 'paper':
        eeg_feat = ceemdan_features_paper(eeg_data, epoch['eeg_segments'], eeg_fs)
        # et_feat  = et_features_paper(et_data, epoch['et_segments'], et_fs)
    else:
        eeg_feat = ceemdan_features_concat(eeg_data, epoch['eeg_segments'], eeg_fs)
        # et_feat  = et_features_concat(et_data, epoch['et_segments'], et_fs)
    
    # combined = np.concatenate([eeg_feat, et_feat])
    combined = eeg_feat  # Only extracting EEG features for now
    return np.nan_to_num(
        combined,
        nan=0.0, posinf=0.0, neginf=0.0,
    ).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# MAT FILE LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def load_subject(mat_path: str) -> dict:
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    mat = scipy.io.loadmat(mat_path, simplify_cells=False)
    S   = mat[subject_id][0, 0]

    eeg_struct  = S['EEG_clean'][0, 0]
    eeg_data    = eeg_struct['Data'].astype(np.float64)
    eeg_fs      = int(eeg_struct['Fs'].flat[0])
    chan_info   = eeg_struct['chans'][0]
    chan_labels = [str(chan_info[i]['labels'][0]) for i in range(len(chan_info))]

    et_struct = S['ET_clean'][0, 0]
    et_data   = et_struct['Data'].astype(np.float64)
    et_fs     = int(et_struct['Fs'].flat[0])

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
                'label':        label,
                'eeg_segments': es,
                'et_segments':  ets,
                'valid':        total_eeg >= MIN_EEG_SAMP,
            })

    return dict(
        subject_id  = subject_id,
        eeg_data    = eeg_data, eeg_fs = eeg_fs,
        et_data     = et_data,  et_fs  = et_fs,
        chan_labels  = chan_labels,
        epochs      = epochs,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PARALLEL WORKER  (one process per subject)
# ═══════════════════════════════════════════════════════════════════════════════

def _worker(args_tuple):
    """
    Unpacks (mat_path, mode, out_dir, seed) → loads subject → extracts
    all epoch features → saves {sid}_X.npy and {sid}_y.npy.

    Returns (subject_id, success, n_valid, n_buy, feature_dim, error_msg).
    """
    mat_path, mode, out_dir, seed = args_tuple
    np.random.seed(seed)                 # reproducible CEEMDAN noise draws

    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    try:
        subject      = load_subject(mat_path)
        valid_epochs = [e for e in subject['epochs'] if e['valid']]

        if len(valid_epochs) < 5:
            return subject_id, False, len(valid_epochs), 0, 0, 'too few epochs'

        labels = np.array([e['label'] for e in valid_epochs], dtype=np.int8)

        X = np.array([
            extract_epoch_features(
                e,
                subject['eeg_data'], subject['et_data'],
                subject['eeg_fs'],   subject['et_fs'],
                mode=mode,
            )
            for e in valid_epochs
        ], dtype=np.float32)

        np.save(os.path.join(out_dir, f'{subject_id}_X.npy'), X)
        np.save(os.path.join(out_dir, f'{subject_id}_y.npy'), labels)

        n_buy = int(labels.sum())
        print(f'  [{subject_id}] saved  {X.shape}  Buy={n_buy}  NoBuy={len(labels)-n_buy}')
        return subject_id, True, len(valid_epochs), n_buy, X.shape[1], ''

    except Exception as exc:
        tb = traceback.format_exc()
        print(f'  [{subject_id}] ERROR: {exc}')
        return subject_id, False, 0, 0, 0, str(exc)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Stage 1: CEEMDAN feature extraction → .npy files',
    )
    parser.add_argument('--data_dir', required=True,
                        help='Folder containing SXX.mat files')
    parser.add_argument('--out_dir', default='features_new',
                        help='Output folder for .npy files (created if needed)')
    parser.add_argument('--mode', choices=('hybrid', 'paper'), default='hybrid',
                        help='hybrid=concat EEG+ET  paper=segment-average')
    parser.add_argument('--n_jobs', type=int, default=-1,
                        help='Parallel workers. -1 = all CPU cores.')
    parser.add_argument('--seed', type=int, default=42,
                        help='Base random seed (each subject gets seed+i)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mat_files  = sorted(glob.glob(os.path.join(args.data_dir, '*.mat')))
    n_workers  = multiprocessing.cpu_count() if args.n_jobs == -1 else args.n_jobs

    feat_dim_eeg = 19 * CEEMDAN_MAX_IMFS * N_FEATURES_PER_IMF
    feat_dim_et  = 0
    feat_dim     = feat_dim_eeg + feat_dim_et

    print('=' * 62)
    print('  CEEMDAN Feature Extraction — Stage 1')
    print('=' * 62)
    print(f'  Subjects    : {len(mat_files)}')
    print(f'  Mode        : {args.mode}')
    print(f'  Output dir  : {args.out_dir}')
    print(f'  CPU cores   : {n_workers}')
    print(f'  CEEMDAN     : NR={CEEMDAN_NR}  MAX_ITER={CEEMDAN_MAX_ITER}')
    print(f'  Feature dim : {feat_dim}  '
          f'({feat_dim_eeg} EEG + {feat_dim_et} ET)')
    print('=' * 62)

    # Build work items — each subject gets a unique deterministic seed
    work_items = [
        (path, args.mode, args.out_dir, args.seed + i)
        for i, path in enumerate(mat_files)
    ]

    success_ids, meta_rows = [], []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker, item): item[0] for item in work_items}
        for future in as_completed(futures):
            sid, ok, n_valid, n_buy, fdim, err = future.result()
            meta_rows.append({
                'subject_id': sid, 'success': ok,
                'n_valid': n_valid, 'n_buy': n_buy,
                'feature_dim': fdim, 'error': err,
            })
            if ok:
                success_ids.append(sid)

    # ── Write subjects.txt ─────────────────────────────────────────────────
    success_ids.sort()
    subjects_path = os.path.join(args.out_dir, 'subjects.txt')
    with open(subjects_path, 'w') as f:
        f.write('\n'.join(success_ids))
    print(f'\n  subjects.txt -> {len(success_ids)} subjects')

    # ── Write extraction_meta.json ─────────────────────────────────────────
    meta = {
        'mode':            args.mode,
        'n_jobs':          n_workers,
        'seed':            args.seed,
        'ceemdan_nr':      CEEMDAN_NR,
        'ceemdan_max_iter':CEEMDAN_MAX_ITER,
        'ceemdan_max_imfs':CEEMDAN_MAX_IMFS,
        'n_feat_per_imf':  N_FEATURES_PER_IMF,
        'feature_dim':     feat_dim,
        'subjects':        meta_rows,
    }
    meta_path = os.path.join(args.out_dir, 'extraction_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    # ── Summary ────────────────────────────────────────────────────────────
    failed = [r for r in meta_rows if not r['success']]
    print(f'\n{"=" * 62}')
    print(f'  Done. Processed: {len(success_ids)}/{len(mat_files)} subjects')
    if failed:
        print(f'  Failed subjects: {[r["subject_id"] for r in failed]}')
    print(f'  .npy files saved to: {args.out_dir}/')
    print(f'  Run classifier.py --features_dir {args.out_dir}')
    print('=' * 62)


if __name__ == '__main__':
    main()
