"""
ceemdan_decompose.py
====================
Phase 1 -- Dataset Characterisation via CEEMDAN Decomposition.

Loads every SXX.mat file, applies an 8-30 Hz bandpass filter
(instead of the 4-45 Hz used in feature_extraction.py), runs a
COMPLETE (uncapped) CEEMDAN decomposition on every epoch-channel
signal, and saves:

    imf_data/
        SXX/
            epoch_000_imfs.npy     float32  (n_imfs, n_samples)
            epoch_000_residual.npy float32  (n_samples,)
            epoch_000_label.npy    int8     scalar
            epoch_001_imfs.npy
            ...
        SXX_meta.json              per-epoch IMF counts, labels, validity
    imf_data/
        dataset_meta.json          run config + per-subject summary
        energy_table.csv           relative energy per IMF, averaged over
                                   all channels and subjects
        imf_energy_distribution.png  grouped-bar / violin energy plot

Bandpass: 8-30 Hz  (alpha: 8-12, beta: 12-30)
Max IMFs:  None    (complete decomposition -- all modes extracted)
NR:        100     (noise realisations -- same as feature_extraction.py)
Nstd:      0.2

Usage
-----
    python ceemdan_decompose.py --data_dir mat_file --out_dir imf_data
    python ceemdan_decompose.py --data_dir mat_file --out_dir imf_data --n_jobs 4
    python ceemdan_decompose.py --data_dir mat_file --out_dir imf_data --n_jobs -1
"""

import os
import glob
import json
import argparse
import warnings
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import scipy.io
import scipy.signal as sp_signal
from scipy.interpolate import CubicSpline


warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------
EEG_FS       = 300
MIN_EEG_SAMP = 200        # 0.67 s @ 300 Hz -- epoch validity gate

# New bandpass (alpha + beta range)
BAND_LOW  = 8.0           # Hz
BAND_HIGH = 30.0          # Hz

N_PAGES    = 6
N_PRODUCTS = 24
PAGES      = [f'Page{i}' for i in range(1, N_PAGES + 1)]

# CEEMDAN hyper-parameters (unchanged from feature_extraction.py)
CEEMDAN_NSTD     = 0.2
CEEMDAN_NR       = 100
CEEMDAN_MAX_ITER = 300
CEEMDAN_SNR_FLAG = 1
MAX_IMFS         = None   # complete decomposition -- no cap


# ===========================================================================
# EMD / CEEMDAN  (verbatim port from feature_extraction.py; Colominas 2014)
# ===========================================================================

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
    for _ in range(1, max_iter + 1):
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


def ceemdan(x, Nstd=CEEMDAN_NSTD, NR=CEEMDAN_NR,
            max_iter=CEEMDAN_MAX_ITER,
            max_modes=None, snr_flag=CEEMDAN_SNR_FLAG):
    """Complete CEEMDAN (Colominas et al. 2014). max_modes=None -> full decomposition."""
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


# ===========================================================================
# BANDPASS  (8-30 Hz -- alpha + beta range)
# ===========================================================================

def bandpass_filter(eeg: np.ndarray, fs: float = EEG_FS) -> np.ndarray:
    """4th-order Butterworth bandpass 8-30 Hz, applied via filtfilt."""
    nyq = fs / 2.0
    low  = BAND_LOW  / nyq
    high = BAND_HIGH / nyq
    # Clamp to valid range [0, 1) to avoid ValueError
    low  = max(low,  1e-4)
    high = min(high, 1.0 - 1e-4)
    b, a = sp_signal.butter(4, [low, high], btype='bandpass')
    # filtfilt needs at least 3x the filter order worth of samples
    min_samples = 3 * 4 * 3   # 3 * order * 3
    if eeg.ndim == 1:
        return sp_signal.filtfilt(b, a, eeg) if len(eeg) >= min_samples else eeg.copy()
    else:
        # eeg shape: (n_channels, n_samples)
        return sp_signal.filtfilt(b, a, eeg, axis=1) if eeg.shape[1] >= min_samples else eeg.copy()


# ===========================================================================
# MAT FILE LOADER
# ===========================================================================

def load_subject(mat_path: str) -> dict:
    """Load EEG data and epoch segment lists from a single SXX.mat file."""
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    mat = scipy.io.loadmat(mat_path, simplify_cells=False)
    S   = mat[subject_id][0, 0]

    eeg_struct  = S['EEG_clean'][0, 0]
    eeg_data    = eeg_struct['Data'].astype(np.float64)     # (n_ch, n_samples_total)
    eeg_fs      = int(eeg_struct['Fs'].flat[0])
    chan_info   = eeg_struct['chans'][0]
    chan_labels = [str(chan_info[i]['labels'][0]) for i in range(len(chan_info))]

    epochs = []
    for pg_name in PAGES:
        pg = S[pg_name][0, 0]
        for prod_idx in range(1, N_PRODUCTS + 1):
            prod  = pg[f'Product{prod_idx}'][0, 0]
            pi    = prod['ProductInfo'][0, 0]
            label = int(pi['Bought'].flat[0])
            es    = [(int(r[0]), int(r[1])) for r in prod['EEG_segments']
                     if int(r[1]) > int(r[0])]
            total_eeg = sum(e - s for s, e in es)
            epochs.append({
                'label':        label,
                'eeg_segments': es,
                'valid':        total_eeg >= MIN_EEG_SAMP,
                'total_samples': total_eeg,
            })

    return dict(
        subject_id = subject_id,
        eeg_data   = eeg_data,
        eeg_fs     = eeg_fs,
        chan_labels = chan_labels,
        epochs     = epochs,
    )


# ===========================================================================
# SINGLE-EPOCH DECOMPOSITION  (all channels)
# ===========================================================================

def decompose_epoch(eeg_data: np.ndarray,
                    eeg_segments: list,
                    fs: float,
                    seed: int = 42) -> dict:
    """
    Concatenate EEG segments for one epoch, apply 8-30 Hz bandpass,
    run CEEMDAN (complete decomposition) on every channel.

    Returns
    -------
    dict with:
        'imfs'       : list of ndarray, one per channel, shape (n_imfs_ch, n_samp)
        'residual'   : list of ndarray, one per channel, shape (n_samp,)
        'imf_counts' : list of int -- number of proper IMFs per channel
                       (excludes residual, which is the last mode)
        'n_samples'  : int -- epoch length
    """
    np.random.seed(seed)

    # Concatenate segments
    chunks = [eeg_data[:, s:e] for s, e in eeg_segments if e > s]
    if not chunks:
        return None
    epoch_eeg = np.concatenate(chunks, axis=1)   # (n_ch, n_samp)

    if epoch_eeg.shape[1] < MIN_EEG_SAMP:
        return None

    n_ch, n_samp = epoch_eeg.shape

    # 8-30 Hz bandpass
    epoch_filt = bandpass_filter(epoch_eeg, fs)

    all_imfs     = []
    all_residual = []
    all_counts   = []

    for ch in range(n_ch):
        modes = ceemdan(
            epoch_filt[ch],
            Nstd     = CEEMDAN_NSTD,
            NR       = CEEMDAN_NR,
            max_iter = CEEMDAN_MAX_ITER,
            max_modes = MAX_IMFS,          # None = complete decomposition
            snr_flag = CEEMDAN_SNR_FLAG,
        )
        # modes shape: (n_modes, n_samp)
        # By convention: last mode = residual, first n_modes-1 = proper IMFs
        n_modes = len(modes)
        n_imfs  = n_modes - 1    # all except last (residual)
        imfs    = modes[:-1]     # (n_imfs, n_samp)
        residual = modes[-1]     # (n_samp,)

        all_imfs.append(imfs.astype(np.float32))
        all_residual.append(residual.astype(np.float32))
        all_counts.append(n_imfs)

    return dict(
        imfs       = all_imfs,      # list[n_ch] of (n_imfs_ch, n_samp)
        residual   = all_residual,  # list[n_ch] of (n_samp,)
        imf_counts = all_counts,    # list[n_ch] of int
        n_samples  = n_samp,
    )


# ===========================================================================
# ENERGY COMPUTATION
# ===========================================================================

def compute_relative_energies(imfs: list, residual: list) -> dict:
    """
    Compute relative energy of each IMF (and residual) for one epoch-channel.

    Parameters
    ----------
    imfs     : list of ndarray, shape (n_imfs_ch, n_samp) per channel
    residual : list of ndarray, shape (n_samp,) per channel

    Returns
    -------
    dict with:
        'rel_energy_by_imf' : ndarray shape (n_ch, max_n_imfs+1)
                              relative energies per channel, zero-padded.
                              Last column = residual.
        'max_n_imfs'        : int -- max IMF count across channels
    """
    n_ch = len(imfs)
    # Find max IMF count across channels (excluding residual)
    max_n_imfs = max(len(ch_imfs) for ch_imfs in imfs) if imfs else 0

    # +1 for residual
    rel_e = np.zeros((n_ch, max_n_imfs + 1), dtype=np.float32)

    for ch_i in range(n_ch):
        ch_imfs = imfs[ch_i]          # (n_imfs_ch, n_samp)
        ch_res  = residual[ch_i]      # (n_samp,)

        energies = np.array([np.sum(m**2) for m in ch_imfs] + [np.sum(ch_res**2)])
        total    = energies.sum() + 1e-10
        re       = energies / total

        n_i = len(ch_imfs)
        rel_e[ch_i, :n_i]  = re[:n_i].astype(np.float32)
        rel_e[ch_i, -1]    = re[-1]   # residual always goes to last column

    return dict(rel_energy_by_imf=rel_e, max_n_imfs=max_n_imfs)


# ===========================================================================
# PER-SUBJECT WORKER
# ===========================================================================

def _worker(args_tuple):
    """
    Process one subject:
      - Load EEG from MAT file
      - Decompose every valid epoch with CEEMDAN (8-30 Hz, uncapped)
      - Save IMFs, residuals, labels to imf_data/SXX/
      - Return summary statistics for energy aggregation

    Returns
    -------
    (subject_id, success, meta_dict, energy_records, error_msg)

    meta_dict   : dict stored to SXX_meta.json
    energy_records : list of dicts {epoch_idx, channel, imf_idx, rel_energy}
    """
    mat_path, out_dir, seed = args_tuple

    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    subj_dir   = os.path.join(out_dir, subject_id)
    os.makedirs(subj_dir, exist_ok=True)

    try:
        subject      = load_subject(mat_path)
        valid_epochs = [(i, e) for i, e in enumerate(subject['epochs']) if e['valid']]

        if len(valid_epochs) < 5:
            return subject_id, False, {}, [], 'too few valid epochs'

        epoch_meta     = []
        energy_records = []   # accumulate for dataset-level energy stats
        # Aggregate relative energies: imf_num -> list of per-(epoch,ch) values
        imf_energy_agg = {}   # int imf_idx -> list of float

        for valid_i, (orig_idx, epoch) in enumerate(valid_epochs):
            ep_seed = seed + valid_i * 7

            result = decompose_epoch(
                subject['eeg_data'],
                epoch['eeg_segments'],
                subject['eeg_fs'],
                seed=ep_seed,
            )
            if result is None:
                continue

            imfs_list  = result['imfs']       # list[n_ch]
            resid_list = result['residual']   # list[n_ch]
            counts     = result['imf_counts'] # list[n_ch]
            n_ch       = len(imfs_list)

            # ------ Save per-epoch arrays ------------------------------------
            # Stack all channels into (n_ch, max_n_imfs, n_samp) -- zero-padded
            max_n_imfs_epoch = max(counts) if counts else 0
            n_samp = result['n_samples']

            # imfs: (n_ch, max_n_imfs_epoch, n_samp)
            imfs_arr = np.zeros((n_ch, max_n_imfs_epoch, n_samp), dtype=np.float32)
            for ch_i, ch_imfs in enumerate(imfs_list):
                n_i = len(ch_imfs)
                if n_i > 0:
                    imfs_arr[ch_i, :n_i, :] = ch_imfs

            # residual: (n_ch, n_samp)
            resid_arr = np.stack(resid_list, axis=0).astype(np.float32)

            prefix = f'epoch_{valid_i:04d}'
            np.save(os.path.join(subj_dir, f'{prefix}_imfs.npy'),     imfs_arr)
            np.save(os.path.join(subj_dir, f'{prefix}_residual.npy'), resid_arr)
            np.save(os.path.join(subj_dir, f'{prefix}_label.npy'),
                    np.array(epoch['label'], dtype=np.int8))

            # ------ Relative energies ----------------------------------------
            energy_info = compute_relative_energies(imfs_list, resid_list)
            rel_e = energy_info['rel_energy_by_imf']  # (n_ch, max_n_imfs_ch+1)

            for ch_i in range(n_ch):
                n_i = counts[ch_i]
                for imf_j in range(n_i):
                    imf_key = imf_j           # 0-based IMF index
                    val     = float(rel_e[ch_i, imf_j])
                    imf_energy_agg.setdefault(imf_key, []).append(val)
                    energy_records.append(dict(
                        subject_id = subject_id,
                        epoch      = valid_i,
                        channel    = ch_i,
                        imf_idx    = imf_j + 1,   # 1-based for reporting
                        rel_energy = val,
                        is_residual= False,
                    ))
                # residual
                resid_key = 'residual'
                val_r = float(rel_e[ch_i, -1])
                imf_energy_agg.setdefault(resid_key, []).append(val_r)
                energy_records.append(dict(
                    subject_id = subject_id,
                    epoch      = valid_i,
                    channel    = ch_i,
                    imf_idx    = None,
                    rel_energy = val_r,
                    is_residual= True,
                ))

            epoch_meta.append({
                'epoch_index'    : valid_i,
                'orig_epoch_idx' : orig_idx,
                'label'          : epoch['label'],
                'n_samples'      : n_samp,
                'n_channels'     : n_ch,
                'imf_counts'     : counts,         # list[n_ch] ints
                'max_imfs'       : max_n_imfs_epoch,
                'files': {
                    'imfs'    : f'{prefix}_imfs.npy',
                    'residual': f'{prefix}_residual.npy',
                    'label'   : f'{prefix}_label.npy',
                },
            })

        # ------ Subject-level energy summary ---------------------------------
        imf_energy_summary = {}
        for key, vals in imf_energy_agg.items():
            imf_energy_summary[str(key)] = {
                'mean'  : float(np.mean(vals)),
                'std'   : float(np.std(vals)),
                'median': float(np.median(vals)),
                'n'     : len(vals),
            }

        meta = {
            'subject_id'      : subject_id,
            'chan_labels'      : subject['chan_labels'],
            'eeg_fs'           : subject['eeg_fs'],
            'band_low_hz'      : BAND_LOW,
            'band_high_hz'     : BAND_HIGH,
            'ceemdan_nstd'     : CEEMDAN_NSTD,
            'ceemdan_nr'       : CEEMDAN_NR,
            'max_imfs'         : 'uncapped',
            'n_valid_epochs'   : len(epoch_meta),
            'epochs'           : epoch_meta,
            'imf_energy_summary': imf_energy_summary,
        }

        with open(os.path.join(subj_dir, f'{subject_id}_meta.json'), 'w') as jf:
            json.dump(meta, jf, indent=2)

        n_buy = sum(1 for em in epoch_meta if em['label'] == 1)
        print(f'  [{subject_id}] {len(epoch_meta)} epochs  '
              f'Buy={n_buy}  '
              f'max_IMFs={max(em["max_imfs"] for em in epoch_meta) if epoch_meta else 0}',
              flush=True)

        return subject_id, True, meta, energy_records, ''

    except Exception as exc:
        import traceback
        print(f'  [{subject_id}] ERROR: {exc}', flush=True)
        traceback.print_exc()
        return subject_id, False, {}, [], str(exc)


# ===========================================================================
# ENERGY TABLE + PLOT
# ===========================================================================

def build_energy_table(all_energy_records: list) -> dict:
    """
    Aggregate relative energy across all channels and subjects.

    Returns
    -------
    dict:
        'imf_indices' : sorted list of 1-based IMF indices (ints)
        'mean'        : ndarray  -- mean relative energy per IMF
        'std'         : ndarray
        'median'      : ndarray
        'n'           : ndarray  -- sample count
        'residual'    : dict(mean, std, median, n) for residual
    """
    from collections import defaultdict

    imf_vals  = defaultdict(list)   # imf_idx (1-based int) -> list of floats
    resid_vals = []

    for rec in all_energy_records:
        if rec['is_residual']:
            resid_vals.append(rec['rel_energy'])
        else:
            imf_vals[rec['imf_idx']].append(rec['rel_energy'])

    imf_indices = sorted(imf_vals.keys())
    means    = np.array([np.mean(imf_vals[i])   for i in imf_indices])
    stds     = np.array([np.std(imf_vals[i])    for i in imf_indices])
    medians  = np.array([np.median(imf_vals[i]) for i in imf_indices])
    counts   = np.array([len(imf_vals[i])        for i in imf_indices])

    residual = dict(
        mean   = float(np.mean(resid_vals))   if resid_vals else 0.0,
        std    = float(np.std(resid_vals))    if resid_vals else 0.0,
        median = float(np.median(resid_vals)) if resid_vals else 0.0,
        n      = len(resid_vals),
    )

    return dict(
        imf_indices = imf_indices,
        mean        = means,
        std         = stds,
        median      = medians,
        n           = counts,
        residual    = residual,
    )


def save_energy_table_csv(energy_table: dict, out_path: str):
    """Write the IMF energy table to a CSV file."""
    import csv

    rows = []
    for i, idx in enumerate(energy_table['imf_indices']):
        rows.append({
            'component' : f'IMF_{idx}',
            'imf_number': idx,
            'is_residual': False,
            'mean_rel_energy'  : f'{energy_table["mean"][i]:.6f}',
            'std_rel_energy'   : f'{energy_table["std"][i]:.6f}',
            'median_rel_energy': f'{energy_table["median"][i]:.6f}',
            'n_observations'   : int(energy_table['n'][i]),
        })
    r = energy_table['residual']
    rows.append({
        'component' : 'Residual',
        'imf_number': None,
        'is_residual': True,
        'mean_rel_energy'  : f'{r["mean"]:.6f}',
        'std_rel_energy'   : f'{r["std"]:.6f}',
        'median_rel_energy': f'{r["median"]:.6f}',
        'n_observations'   : r['n'],
    })

    fieldnames = ['component', 'imf_number', 'is_residual',
                  'mean_rel_energy', 'std_rel_energy',
                  'median_rel_energy', 'n_observations']
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f'  -> Energy table: {out_path}')


def plot_energy_distribution(energy_table: dict, out_path: str):
    """
    Two-panel figure:
      (A) Bar chart: mean relative energy per IMF (+/- 1 std)
      (B) Pie chart: average energy share of each IMF vs. residual
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print('  WARNING: matplotlib not available -- skipping energy plot.')
        return

    imf_indices = energy_table['imf_indices']
    means       = energy_table['mean']
    stds        = energy_table['std']
    resid       = energy_table['residual']

    # Show only first 15 IMFs on the bar chart (rest are typically near-zero)
    MAX_SHOW = 15
    show_idx = imf_indices[:MAX_SHOW]
    show_m   = means[:MAX_SHOW]
    show_s   = stds[:MAX_SHOW]
    x_labels = [f'IMF {i}' for i in show_idx] + ['Residual']
    x_vals   = list(show_m) + [resid['mean']]
    x_stds   = list(show_s) + [resid['std']]

    # Colour gradient: high-freq IMFs (warm) -> low-freq (cool) -> residual (grey)
    cmap   = plt.get_cmap('RdYlBu_r')
    n_bars = len(x_labels)
    colors = [cmap(i / max(n_bars - 2, 1)) for i in range(n_bars - 1)] + ['#888888']

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f'CEEMDAN Relative Energy Distribution\n'
        f'Bandpass 8-30 Hz | Complete Decomposition | '
        f'{len(imf_indices)} unique IMFs across dataset',
        fontsize=13, fontweight='bold', y=1.01,
    )

    # ---- Panel A: bar chart ------------------------------------------------
    ax = axes[0]
    xs  = range(len(x_labels))
    bars = ax.bar(xs, x_vals, yerr=x_stds, capsize=4,
                  color=colors, edgecolor='white', linewidth=0.6,
                  error_kw={'elinewidth': 1.2, 'ecolor': '#444444'})
    ax.set_xticks(list(xs))
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Mean Relative Energy (+/-1 SD)', fontsize=11)
    ax.set_xlabel('IMF / Component', fontsize=11)
    ax.set_title('(A) Mean Relative Energy per IMF', fontsize=12)
    ax.set_ylim(bottom=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Annotate bars with values
    for bar, val in zip(bars, x_vals):
        if val > 0.005:
            ax.text(bar.get_x() + bar.get_width() / 2.,
                    bar.get_height() + 0.003,
                    f'{val:.3f}', ha='center', va='bottom',
                    fontsize=7, color='#333333')

    # ---- Panel B: pie chart ------------------------------------------------
    ax2 = axes[1]

    # Group trailing IMFs (after MAX_SHOW) into "Higher IMFs" slice
    other_sum = float(np.sum(means[MAX_SHOW:]))
    pie_labels = x_labels[:-1] + ['Other IMFs', 'Residual']
    pie_vals   = list(show_m)  + [other_sum, resid['mean']]
    pie_colors = colors[:-1]   + ['#AAAAAA', '#888888']

    # Remove zero/tiny slices
    pie_filter = [(l, v, c) for l, v, c in zip(pie_labels, pie_vals, pie_colors) if v > 1e-5]
    if pie_filter:
        pie_labels, pie_vals, pie_colors = zip(*pie_filter)

    wedges, texts, autotexts = ax2.pie(
        pie_vals, labels=None, autopct='%1.1f%%',
        colors=pie_colors, startangle=90,
        pctdistance=0.82,
        wedgeprops=dict(edgecolor='white', linewidth=0.8),
    )
    for at in autotexts:
        at.set_fontsize(8)

    ax2.legend(wedges, pie_labels,
               title='Component',
               loc='lower left',
               bbox_to_anchor=(-0.15, -0.15),
               fontsize=8, title_fontsize=9)
    ax2.set_title('(B) Energy Share Distribution', fontsize=12)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> Energy plot:  {out_path}')


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Phase 1: CEEMDAN dataset characterisation (8-30 Hz, full decomposition)',
    )
    parser.add_argument('--data_dir', required=True,
                        help='Folder containing SXX.mat files')
    parser.add_argument('--out_dir', default='imf_data',
                        help='Root output folder (default: imf_data)')
    parser.add_argument('--n_jobs', type=int, default=1,
                        help='Parallel workers. -1 = all CPU cores. '
                             'Default=1 (sequential, friendlier on RAM).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Base random seed (each subject gets seed+i*13)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mat_files = sorted(glob.glob(os.path.join(args.data_dir, '*.mat')))

    n_cpu     = multiprocessing.cpu_count() or 1
    n_workers = n_cpu if args.n_jobs == -1 else max(1, args.n_jobs)
    n_workers = min(n_workers, len(mat_files))

    print('=' * 66)
    print('  CEEMDAN Dataset Characterisation -- Phase 1')
    print('=' * 66)
    print(f'  MAT files     : {len(mat_files)}')
    print(f'  Bandpass      : {BAND_LOW}-{BAND_HIGH} Hz')
    print(f'  Max IMFs      : uncapped (complete decomposition)')
    print(f'  CEEMDAN NR    : {CEEMDAN_NR}')
    print(f'  CEEMDAN Nstd  : {CEEMDAN_NSTD}')
    print(f'  Min epoch samp: {MIN_EEG_SAMP}')
    print(f'  Workers       : {n_workers}')
    print(f'  Output dir    : {args.out_dir}')
    print('=' * 66)

    t0 = time.time()

    work_items = [
        (path, args.out_dir, args.seed + i * 13)
        for i, path in enumerate(mat_files)
    ]

    success_ids    = []
    failed_ids     = []
    all_meta       = []
    all_energy_recs = []

    if n_workers == 1:
        for item in work_items:
            sid, ok, meta, energy_recs, err = _worker(item)
            if ok:
                success_ids.append(sid)
                all_meta.append(meta)
                all_energy_recs.extend(energy_recs)
            else:
                failed_ids.append((sid, err))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_worker, item): item[0] for item in work_items}
            for future in as_completed(futures):
                sid, ok, meta, energy_recs, err = future.result()
                if ok:
                    success_ids.append(sid)
                    all_meta.append(meta)
                    all_energy_recs.extend(energy_recs)
                else:
                    failed_ids.append((sid, err))

    elapsed = time.time() - t0
    success_ids.sort()

    # ---- Dataset-level energy statistics -----------------------------------
    print(f'\n  Computing energy statistics ({len(all_energy_recs):,} observations)...')
    energy_table = build_energy_table(all_energy_recs)

    csv_path  = os.path.join(args.out_dir, 'energy_table.csv')
    plot_path = os.path.join(args.out_dir, 'imf_energy_distribution.png')
    save_energy_table_csv(energy_table, csv_path)
    plot_energy_distribution(energy_table, plot_path)

    # ---- Print energy table to console ------------------------------------
    n_imfs_shown = min(15, len(energy_table['imf_indices']))
    print(f'\n  IMF Relative Energy (averaged over all channels and subjects)')
    print(f'  {"Component":>12}  {"Mean RE":>9}  {"Std RE":>8}  {"Median RE":>9}  {"N obs":>8}')
    print(f'  {"-"*12}  {"-"*9}  {"-"*8}  {"-"*9}  {"-"*8}')
    for i in range(n_imfs_shown):
        idx = energy_table['imf_indices'][i]
        print(f'  {"IMF "+str(idx):>12}  '
              f'{energy_table["mean"][i]:9.4f}  '
              f'{energy_table["std"][i]:8.4f}  '
              f'{energy_table["median"][i]:9.4f}  '
              f'{int(energy_table["n"][i]):8d}')
    if len(energy_table['imf_indices']) > n_imfs_shown:
        extra = len(energy_table['imf_indices']) - n_imfs_shown
        extra_sum = float(np.sum(energy_table['mean'][n_imfs_shown:]))
        print(f'  {"(+"+str(extra)+" more)":>12}  '
              f'{extra_sum:9.4f}  {"...":>8}  {"...":>9}')
    r = energy_table['residual']
    print(f'  {"Residual":>12}  '
          f'{r["mean"]:9.4f}  '
          f'{r["std"]:8.4f}  '
          f'{r["median"]:9.4f}  '
          f'{r["n"]:8d}')
    print()

    # ---- Write dataset_meta.json ------------------------------------------
    dataset_meta = {
        'phase'          : 'ceemdan_decomposition',
        'band_low_hz'    : BAND_LOW,
        'band_high_hz'   : BAND_HIGH,
        'ceemdan_nstd'   : CEEMDAN_NSTD,
        'ceemdan_nr'     : CEEMDAN_NR,
        'ceemdan_max_iter': CEEMDAN_MAX_ITER,
        'max_imfs'       : 'uncapped',
        'min_eeg_samples': MIN_EEG_SAMP,
        'seed'           : args.seed,
        'n_workers'      : n_workers,
        'elapsed_sec'    : round(elapsed, 1),
        'n_subjects'     : len(success_ids),
        'subjects_ok'    : success_ids,
        'subjects_failed': [{'id': s, 'error': e} for s, e in failed_ids],
        'energy_table_csv': 'energy_table.csv',
        'energy_plot_png' : 'imf_energy_distribution.png',
        'unique_imf_indices': energy_table['imf_indices'],
        'energy_summary' : {
            f'IMF_{idx}': {
                'mean'  : float(energy_table['mean'][i]),
                'std'   : float(energy_table['std'][i]),
                'median': float(energy_table['median'][i]),
                'n'     : int(energy_table['n'][i]),
            }
            for i, idx in enumerate(energy_table['imf_indices'])
        },
        'residual_energy': energy_table['residual'],
    }

    meta_path = os.path.join(args.out_dir, 'dataset_meta.json')
    with open(meta_path, 'w') as jf:
        json.dump(dataset_meta, jf, indent=2)

    # ---- Final summary -----------------------------------------------------
    print('=' * 66)
    print(f'  Done.  {len(success_ids)}/{len(mat_files)} subjects processed  '
          f'({elapsed/60:.1f} min)')
    if failed_ids:
        print(f'  Failed: {[s for s, _ in failed_ids]}')
    print(f'\n  Outputs saved to: {args.out_dir}/')
    print(f'    SXX/           -- per-epoch IMFs, residuals, labels')
    print(f'    energy_table.csv          -- IMF energy statistics')
    print(f'    imf_energy_distribution.png')
    print(f'    dataset_meta.json')
    print('=' * 66)
    print()
    print('  Next step: run feature_extraction_from_imfs.py --imf_dir', args.out_dir)


if __name__ == '__main__':
    multiprocessing.freeze_support()   # required on Windows with ProcessPoolExecutor
    main()
