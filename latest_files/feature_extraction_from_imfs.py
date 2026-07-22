"""
feature_extraction_from_imfs.py
================================
Phase 2 – Feature extraction from pre-computed CEEMDAN IMF arrays.

Reads the per-epoch `.npy` files produced by ``ceemdan_decompose.py``
(and optionally truncated by ``truncate_imfs_to7.py``) and extracts:

  EEG features  — 9 features × n_channels × n_imfs  (from stored IMF arrays)
  ET  features  — 7 features (3 Hjorth + 4 marketing; from the original MAT file)
  Both          — EEG features concatenated with ET features

Unlike ``feature_extraction.py``, NO re-decomposition is done here.
The IMFs are loaded directly from disk, making this script ~100× faster.

Outputs (in --out_dir_eeg / --out_dir_et / --out_dir_eeg_et):
    SXX_X.npy         float32  (n_valid_epochs, feature_dim)
    SXX_y.npy         int8     (n_valid_epochs,)
    subjects.txt
    extraction_meta.json

IMF file layout expected in --imf_dir:
    <imf_dir>/SXX/
        epoch_XXXX_imfs.npy      float32  (n_ch, n_imfs, n_samp)
        epoch_XXXX_residual.npy  float32  (n_ch, n_samp)
        epoch_XXXX_label.npy     int8     scalar

Usage
-----
    # EEG features only (from 7-IMF truncated data)
    python feature_extraction_from_imfs.py \\
        --imf_dir imf_data_7imf \\
        --mat_dir mat_file \\
        --feature_type eeg \\
        --out_dir features_7imf_eeg

    # ET features only
    python feature_extraction_from_imfs.py \\
        --imf_dir imf_data_7imf \\
        --mat_dir mat_file \\
        --feature_type et \\
        --out_dir features_7imf_et

    # EEG + ET concatenated
    python feature_extraction_from_imfs.py \\
        --imf_dir imf_data_7imf \\
        --mat_dir mat_file \\
        --feature_type eeg_et \\
        --out_dir features_7imf_eeg_et

    # Run with 8 parallel workers
    python feature_extraction_from_imfs.py \\
        --imf_dir imf_data_7imf \\
        --mat_dir mat_file \\
        --feature_type eeg_et \\
        --out_dir features_7imf_eeg_et \\
        --n_jobs 8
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
from scipy.stats import kurtosis, skew

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (must match the original pipeline)
# ─────────────────────────────────────────────────────────────────────────────
EEG_FS       = 300
ET_FS        = 120
MIN_EEG_SAMP = 200        # 0.67 s @ 300 Hz — epoch validity gate
MIN_ET_SEG   = 2

N_PAGES    = 6
N_PRODUCTS = 24
PAGES      = [f'Page{i}' for i in range(1, N_PAGES + 1)]

# ET gaze indices in the ET data array
IDX_LEFT_X,  IDX_LEFT_Y  = 0, 1
IDX_RIGHT_X, IDX_RIGHT_Y = 3, 4
VEL_THRESH  = 0.05
MIN_FIX_MS  = 60

# EEG features
N_FEATURES_PER_IMF = 9    # per IMF per channel
N_ET_FEATURES      = 7   # 3 Hjorth + 4 marketing


# ═══════════════════════════════════════════════════════════════════════════════
# EEG FEATURE EXTRACTION FROM PRE-COMPUTED IMF ARRAYS
# ═══════════════════════════════════════════════════════════════════════════════

def _imf_channel_features(imf_row: np.ndarray, fs: float = EEG_FS) -> np.ndarray:
    """
    Extract 9 features from a single IMF waveform (1-D array).

    Features:
      0  Normalised energy ratio   (filled by caller — set to 0 here)
      1  Mean frequency (spectral centroid)
      2  Spectral entropy
      3  Hjorth activity
      4  Hjorth mobility
      5  Hjorth complexity
      6  Kurtosis (Fisher)
      7  Skewness
      8  Zero-crossing rate
    """
    feat = np.zeros(N_FEATURES_PER_IMF, dtype=np.float32)
    mode = imf_row.astype(np.float64)

    # 1-2. Spectral
    if len(mode) >= 16:
        nperseg    = min(len(mode), 256)
        freqs, psd = sp_signal.welch(mode, fs=fs, nperseg=nperseg)
        psd_sum    = np.sum(psd) + 1e-10
        feat[1]    = np.sum(freqs * psd) / psd_sum
        psd_n      = psd / psd_sum
        psd_p      = psd_n[psd_n > 1e-10]
        feat[2]    = -np.sum(psd_p * np.log2(psd_p))

    # 3-5. Hjorth
    var_m = np.var(mode)
    feat[3] = var_m
    dm      = np.diff(mode);  var_dm  = np.var(dm)
    d2m     = np.diff(dm);    var_d2m = np.var(d2m)
    mob     = np.sqrt(var_dm  / var_m)  if var_m  > 1e-10 else 0.0
    mob_dm  = np.sqrt(var_d2m / var_dm) if var_dm > 1e-10 else 0.0
    feat[4] = mob
    feat[5] = mob_dm / mob if mob > 1e-10 else 0.0

    # 6. Kurtosis
    feat[6] = kurtosis(mode, fisher=True) if len(mode) > 3 else 0.0
    # 7. Skewness
    feat[7] = skew(mode) if len(mode) > 2 else 0.0
    # 8. Zero-crossing rate
    feat[8] = np.sum(np.diff(np.sign(mode)) != 0) / (len(mode) + 1e-10)

    return feat


def eeg_features_from_imfs(imfs_arr: np.ndarray, fs: float = EEG_FS) -> np.ndarray:
    """
    Compute EEG features from a stored IMF array.

    Parameters
    ----------
    imfs_arr : ndarray, shape (n_ch, n_imfs, n_samp)
        Pre-computed (and already truncated) IMF array.
    fs : float
        EEG sampling frequency.

    Returns
    -------
    feat : ndarray, shape (n_ch * n_imfs * N_FEATURES_PER_IMF,)
    """
    n_ch, n_imfs, n_samp = imfs_arr.shape
    feat_all = []

    for ch in range(n_ch):
        ch_imfs   = imfs_arr[ch]               # (n_imfs, n_samp)
        energies  = np.array([np.sum(row**2) for row in ch_imfs])
        total_e   = energies.sum() + 1e-10

        ch_feat = np.zeros(n_imfs * N_FEATURES_PER_IMF, dtype=np.float32)
        for i in range(n_imfs):
            off           = i * N_FEATURES_PER_IMF
            f9            = _imf_channel_features(ch_imfs[i], fs=fs)
            f9[0]         = energies[i] / total_e   # normalised energy (feat 0)
            ch_feat[off:off + N_FEATURES_PER_IMF] = f9

        feat_all.append(ch_feat)

    return np.concatenate(feat_all)


# ═══════════════════════════════════════════════════════════════════════════════
# EYE-TRACKING FEATURE EXTRACTION  (identical to feature_extraction.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _interp_gaze(xy: np.ndarray) -> np.ndarray:
    xy = xy.copy()
    for col in range(2):
        nans = np.isnan(xy[:, col])
        if nans.all():   xy[:, col] = 0.0
        elif nans.any():
            idx = np.arange(len(xy))
            xy[:, col] = np.interp(idx, idx[~nans], xy[~nans, col])
    return xy


def hjorth_parameters(signal_1d: np.ndarray) -> np.ndarray:
    x   = signal_1d
    dx  = np.diff(x);  d2x = np.diff(dx)
    vx, vdx, vd2 = np.var(x), np.var(dx), np.var(d2x)
    mob    = np.sqrt(vdx / vx)   if vx  > 1e-10 else 0.0
    mob_dx = np.sqrt(vd2 / vdx)  if vdx > 1e-10 else 0.0
    return np.array([vx, mob, mob_dx / mob if mob > 1e-10 else 0.0])


def behavioural_et(gaze_xy: np.ndarray) -> np.ndarray:
    if len(gaze_xy) < MIN_ET_SEG:
        return np.zeros(3)
    xy  = _interp_gaze(gaze_xy)
    acc = np.concatenate([[0.0],
          np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return hjorth_parameters(acc) if acc.max() > 1e-10 else np.zeros(3)


def marketing_et(gaze_xy: np.ndarray, et_fs: float) -> np.ndarray:
    if len(gaze_xy) < MIN_ET_SEG:
        return np.zeros(4)
    n      = len(gaze_xy)
    tot_ms = n / et_fs * 1000.0

    xy  = _interp_gaze(gaze_xy)
    vel = np.linalg.norm(np.diff(xy, axis=0), axis=1) * et_fs
    isf = np.concatenate([[False], vel < VEL_THRESH])

    durs, fs0 = [], None
    for t, f in enumerate(isf):
        if f and fs0 is None:   fs0 = t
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
    ])


def get_gaze_segment(et_data: np.ndarray, start: int, end: int) -> np.ndarray:
    if end <= start:
        return np.full((0, 2), np.nan)
    chunk = et_data[:, start:end]
    x = np.nanmean(np.stack([chunk[IDX_LEFT_X], chunk[IDX_RIGHT_X]]), axis=0)
    y = np.nanmean(np.stack([chunk[IDX_LEFT_Y], chunk[IDX_RIGHT_Y]]), axis=0)
    return np.stack([x, y], axis=1)


def et_features_concat(et_data: np.ndarray, et_segments: list, et_fs: float) -> np.ndarray:
    chunks = [get_gaze_segment(et_data, s, e) for s, e in et_segments if e > s]
    if not chunks:
        return np.zeros(N_ET_FEATURES, dtype=np.float32)
    gaze = np.concatenate(chunks, axis=0)
    return np.concatenate([behavioural_et(gaze), marketing_et(gaze, et_fs)]).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# MAT FILE LOADER  (ET + epoch metadata only; no EEG re-decomposition)
# ═══════════════════════════════════════════════════════════════════════════════

def load_subject_et(mat_path: str) -> dict:
    """
    Load ET data and epoch metadata from a MAT file.
    Returns dict with: subject_id, et_data, et_fs, epochs
    Each epoch: {label, et_segments, eeg_total_samp (for validity gate)}
    """
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    mat = scipy.io.loadmat(mat_path, simplify_cells=False)
    S   = mat[subject_id][0, 0]

    et_struct = S['ET_clean'][0, 0]
    et_data   = et_struct['Data'].astype(np.float64)
    et_fs_val = int(et_struct['Fs'].flat[0])

    # We need EEG segment info only for the validity gate
    eeg_struct = S['EEG_clean'][0, 0]
    eeg_fs_val = int(eeg_struct['Fs'].flat[0])

    epochs = []
    for pg_name in PAGES:
        pg = S[pg_name][0, 0]
        for prod_idx in range(1, N_PRODUCTS + 1):
            prod = pg[f'Product{prod_idx}'][0, 0]
            pi   = prod['ProductInfo'][0, 0]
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
    """
    Per-subject worker.

    Loads stored IMF files for one subject, extracts EEG and/or ET features,
    saves {sid}_X.npy and {sid}_y.npy to out_dir.
    """
    mat_path, imf_dir, feature_type, out_dir = args_tuple
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]

    try:
        subj_imf_dir = os.path.join(imf_dir, subject_id)
        if not os.path.isdir(subj_imf_dir):
            return subject_id, False, 0, 0, 0, f'IMF dir not found: {subj_imf_dir}'

        # ── Discover epoch files ──────────────────────────────────────────
        imf_files = sorted(glob.glob(os.path.join(subj_imf_dir, 'epoch_*_imfs.npy')))
        if not imf_files:
            return subject_id, False, 0, 0, 0, 'no epoch_*_imfs.npy files found'

        # ── Load ET data + epoch metadata from MAT (needed for ET feat or labels)
        subject_et = load_subject_et(mat_path)
        valid_epochs_meta = [e for e in subject_et['epochs'] if e['valid']]

        if len(valid_epochs_meta) != len(imf_files):
            # Mismatch warning — use the file count as the loop bound
            n_epochs = min(len(valid_epochs_meta), len(imf_files))
            print(
                f'  [{subject_id}] WARNING: {len(imf_files)} IMF files vs '
                f'{len(valid_epochs_meta)} valid epochs in MAT — using first {n_epochs}.',
                flush=True,
            )
        else:
            n_epochs = len(imf_files)

        # ── Extract features epoch-by-epoch ───────────────────────────────
        feat_list = []
        label_list = []

        for ep_i in range(n_epochs):
            ep_meta   = valid_epochs_meta[ep_i]
            imf_path  = imf_files[ep_i]

            label_list.append(ep_meta['label'])

            # -- EEG features from stored IMFs --
            if feature_type in ('eeg', 'eeg_et'):
                imfs_arr = np.load(imf_path)          # (n_ch, n_imfs, n_samp)
                eeg_feat = eeg_features_from_imfs(imfs_arr, fs=subject_et['eeg_fs'])
            else:
                eeg_feat = np.zeros(0, dtype=np.float32)

            # -- ET features from MAT file --
            if feature_type in ('et', 'eeg_et'):
                et_feat = et_features_concat(
                    subject_et['et_data'],
                    ep_meta['et_segments'],
                    subject_et['et_fs'],
                )
            else:
                et_feat = np.zeros(0, dtype=np.float32)

            if feature_type == 'eeg':
                feat = eeg_feat
            elif feature_type == 'et':
                feat = et_feat
            else:  # eeg_et
                feat = np.concatenate([eeg_feat, et_feat])

            feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
            feat_list.append(feat.astype(np.float32))

        if len(feat_list) < 5:
            return subject_id, False, len(feat_list), 0, 0, 'too few valid epochs'

        # ── Pad to uniform width and stack ────────────────────────────────
        max_dim = max(len(f) for f in feat_list)
        X = np.zeros((len(feat_list), max_dim), dtype=np.float32)
        for row_i, f in enumerate(feat_list):
            X[row_i, :len(f)] = f

        labels = np.array(label_list, dtype=np.int8)

        np.save(os.path.join(out_dir, f'{subject_id}_X.npy'), X)
        np.save(os.path.join(out_dir, f'{subject_id}_y.npy'), labels)

        n_buy = int(labels.sum())
        print(
            f'  [{subject_id}] saved {X.shape}  '
            f'Buy={n_buy}  NoBuy={len(labels)-n_buy}',
            flush=True,
        )
        return subject_id, True, len(feat_list), n_buy, X.shape[1], ''

    except Exception as exc:
        import traceback
        print(f'  [{subject_id}] ERROR: {exc}', flush=True)
        traceback.print_exc()
        return subject_id, False, 0, 0, 0, str(exc)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Feature extraction from pre-computed CEEMDAN IMF .npy files.',
    )
    parser.add_argument('--imf_dir', required=True,
                        help='Root directory containing per-subject IMF .npy files '
                             '(e.g., imf_data_7imf)')
    parser.add_argument('--mat_dir', required=True,
                        help='Directory containing SXX.mat files '
                             '(needed for ET data and epoch metadata)')
    parser.add_argument('--feature_type', choices=('eeg', 'et', 'eeg_et'),
                        default='eeg_et',
                        help='eeg  = CEEMDAN EEG features from stored IMFs\n'
                             'et   = Eye-tracking features from MAT file\n'
                             'eeg_et = EEG + ET concatenated (default)')
    parser.add_argument('--out_dir', default=None,
                        help='Output folder for .npy files. '
                             'Defaults to features_<imf_dir_basename>_<feature_type>/')
    parser.add_argument('--n_jobs', type=int, default=-1,
                        help='Parallel workers. -1 = all CPU cores (default).')
    args = parser.parse_args()

    # Default output directory
    if args.out_dir is None:
        imf_basename = os.path.basename(args.imf_dir.rstrip('/\\'))
        args.out_dir = f'features_{imf_basename}_{args.feature_type}'

    os.makedirs(args.out_dir, exist_ok=True)

    # Discover MAT files
    mat_files = sorted(glob.glob(os.path.join(args.mat_dir, '*.mat')))

    # Only keep subjects that have an IMF directory
    mat_files = [
        p for p in mat_files
        if os.path.isdir(os.path.join(args.imf_dir,
                                      os.path.splitext(os.path.basename(p))[0]))
    ]

    n_workers = multiprocessing.cpu_count() if args.n_jobs == -1 else args.n_jobs

    # Read IMF cap from metadata if available
    imf_cap = 'unknown'
    meta_path = os.path.join(args.imf_dir, 'dataset_meta_7imf.json')
    if not os.path.exists(meta_path):
        meta_path = os.path.join(args.imf_dir, 'dataset_meta.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            dmeta = json.load(f)
        imf_cap = dmeta.get('max_imfs_kept', dmeta.get('max_imfs', 'unknown'))

    print('=' * 66)
    print(f'  Feature Extraction from Pre-computed IMFs  [{args.feature_type.upper()}]')
    print('=' * 66)
    print(f'  IMF directory  : {args.imf_dir}')
    print(f'  MAT directory  : {args.mat_dir}')
    print(f'  Feature type   : {args.feature_type}')
    print(f'  Max IMFs used  : {imf_cap}')
    print(f'  Output dir     : {args.out_dir}')
    print(f'  Subjects found : {len(mat_files)}')
    print(f'  CPU workers    : {n_workers}')
    print('=' * 66)

    work_items = [
        (path, args.imf_dir, args.feature_type, args.out_dir)
        for path in mat_files
    ]

    success_ids, meta_rows = [], []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker, item): item[0] for item in work_items}
        for future in as_completed(futures):
            sid, ok, n_valid, n_buy, fdim, err = future.result()
            meta_rows.append({
                'subject_id' : sid,
                'success'    : ok,
                'n_valid'    : n_valid,
                'n_buy'      : n_buy,
                'feature_dim': fdim,
                'error'      : err,
            })
            if ok:
                success_ids.append(sid)

    # ── Write subjects.txt ────────────────────────────────────────────────────
    success_ids.sort()
    with open(os.path.join(args.out_dir, 'subjects.txt'), 'w') as f:
        f.write('\n'.join(success_ids))
    print(f'\n  subjects.txt -> {len(success_ids)} subjects')

    # ── Write extraction_meta.json ────────────────────────────────────────────
    meta = {
        'feature_type'   : args.feature_type,
        'imf_dir'        : args.imf_dir,
        'mat_dir'        : args.mat_dir,
        'max_imfs_used'  : imf_cap,
        'n_jobs'         : n_workers,
        'n_features_eeg' : (
            f'n_ch × {imf_cap} IMFs × {N_FEATURES_PER_IMF} = variable'
            if args.feature_type in ('eeg', 'eeg_et') else 'N/A'
        ),
        'n_features_et'  : N_ET_FEATURES if args.feature_type in ('et', 'eeg_et') else 0,
        'subjects'       : meta_rows,
    }
    with open(os.path.join(args.out_dir, 'extraction_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────────
    failed = [r for r in meta_rows if not r['success']]
    print(f'\n{"=" * 66}')
    print(f'  Done.  Saved: {len(success_ids)}/{len(mat_files)} subjects')
    if failed:
        print(f'  Failed: {[r["subject_id"] for r in failed]}')
    print(f'  .npy files -> {args.out_dir}/')
    print('=' * 66)


if __name__ == '__main__':
    multiprocessing.freeze_support()   # required on Windows
    main()
