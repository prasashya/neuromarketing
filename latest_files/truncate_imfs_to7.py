"""
truncate_imfs_to7.py
====================
Post-processing step: keep only the first 7 IMFs from every pre-computed
epoch file in ``imf_data/`` and write the trimmed dataset to
``imf_data_7imf/``.

File layout (unchanged from ceemdan_decompose.py):
    imf_data/SXX/
        epoch_XXXX_imfs.npy        float32  (n_ch, n_imfs, n_samp)
        epoch_XXXX_residual.npy    float32  (n_ch, n_samp)
        epoch_XXXX_label.npy       int8     scalar

After truncation the IMFs array is:
        epoch_XXXX_imfs.npy        float32  (n_ch, min(n_imfs,7), n_samp)

Residual and label files are copied verbatim (unchanged).

Also copies the per-subject *_meta.json (with updated max_imfs note),
and writes a fresh dataset_meta_7imf.json summary at the root of the
output folder.

Usage
-----
    python truncate_imfs_to7.py
    python truncate_imfs_to7.py --in_dir imf_data --out_dir imf_data_7imf --max_imfs 7
"""

import os
import glob
import json
import shutil
import argparse
import time

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT PATHS  (match your project layout)
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_IN_DIR  = 'imf_data'
DEFAULT_OUT_DIR = 'imf_data_7imf'
DEFAULT_MAX_IMFS = 7


def truncate_subject(
    subject_id: str,
    in_dir: str,
    out_dir: str,
    max_imfs: int,
) -> dict:
    """
    Truncate all epoch IMF files for one subject.

    Returns a summary dict:
        {subject_id, n_epochs, n_already_le7, n_truncated, max_imfs_before, max_imfs_after}
    """
    src_dir = os.path.join(in_dir,  subject_id)
    dst_dir = os.path.join(out_dir, subject_id)
    os.makedirs(dst_dir, exist_ok=True)

    imf_files = sorted(glob.glob(os.path.join(src_dir, 'epoch_*_imfs.npy')))
    n_epochs        = len(imf_files)
    n_already_le    = 0
    n_truncated     = 0
    max_before_list = []
    max_after_list  = []

    for imf_path in imf_files:
        basename = os.path.basename(imf_path)          # epoch_XXXX_imfs.npy
        prefix   = basename.replace('_imfs.npy', '')   # epoch_XXXX

        # ── Load IMF array ────────────────────────────────────────────────
        imfs = np.load(imf_path)          # (n_ch, n_imfs, n_samp)
        n_imfs_orig = imfs.shape[1]
        max_before_list.append(n_imfs_orig)

        if n_imfs_orig <= max_imfs:
            # Already at or below the cap — copy as-is
            trimmed = imfs
            n_already_le += 1
        else:
            trimmed = imfs[:, :max_imfs, :]
            n_truncated += 1

        max_after_list.append(trimmed.shape[1])

        # ── Save trimmed IMFs ─────────────────────────────────────────────
        np.save(os.path.join(dst_dir, f'{prefix}_imfs.npy'), trimmed)

        # ── Copy residual and label verbatim ──────────────────────────────
        for suffix in ('_residual.npy', '_label.npy'):
            src = os.path.join(src_dir, f'{prefix}{suffix}')
            dst = os.path.join(dst_dir, f'{prefix}{suffix}')
            if os.path.exists(src):
                shutil.copy2(src, dst)

    # ── Copy subject meta JSON (with an added note) ───────────────────────
    meta_src = os.path.join(src_dir, f'{subject_id}_meta.json')
    meta_dst = os.path.join(dst_dir, f'{subject_id}_meta.json')
    if os.path.exists(meta_src):
        with open(meta_src) as f:
            meta = json.load(f)
        meta['truncated_to_max_imfs'] = max_imfs
        meta['note'] = (
            f'IMF arrays truncated to first {max_imfs} IMFs by '
            f'truncate_imfs_to7.py.  Residuals are unchanged.'
        )
        with open(meta_dst, 'w') as f:
            json.dump(meta, f, indent=2)

    return dict(
        subject_id    = subject_id,
        n_epochs      = n_epochs,
        n_already_le7 = n_already_le,
        n_truncated   = n_truncated,
        max_imfs_before = int(max(max_before_list)) if max_before_list else 0,
        max_imfs_after  = int(max(max_after_list))  if max_after_list  else 0,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Truncate pre-computed CEEMDAN IMF arrays to the first N IMFs '
            'and save the result to a new directory.'
        )
    )
    parser.add_argument('--in_dir',   default=DEFAULT_IN_DIR,
                        help=f'Source IMF data directory  (default: {DEFAULT_IN_DIR})')
    parser.add_argument('--out_dir',  default=DEFAULT_OUT_DIR,
                        help=f'Destination directory       (default: {DEFAULT_OUT_DIR})')
    parser.add_argument('--max_imfs', type=int, default=DEFAULT_MAX_IMFS,
                        help=f'Maximum number of IMFs to keep (default: {DEFAULT_MAX_IMFS})')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Discover subjects: any sub-directory that starts with 'S'
    subject_dirs = sorted([
        d for d in os.listdir(args.in_dir)
        if os.path.isdir(os.path.join(args.in_dir, d))
        and d.startswith('S')
    ])

    print('=' * 64)
    print(f'  IMF Truncation  (keep first {args.max_imfs} IMFs)')
    print('=' * 64)
    print(f'  Source dir    : {args.in_dir}')
    print(f'  Dest dir      : {args.out_dir}')
    print(f'  Max IMFs kept : {args.max_imfs}')
    print(f'  Subjects found: {len(subject_dirs)}')
    print('=' * 64)

    t0 = time.time()
    summaries = []

    for sid in subject_dirs:
        print(f'  Processing {sid} ...', end=' ', flush=True)
        try:
            summary = truncate_subject(sid, args.in_dir, args.out_dir, args.max_imfs)
            summaries.append(summary)
            print(
                f'{summary["n_epochs"]} epochs  '
                f'(truncated={summary["n_truncated"]}, '
                f'already<={args.max_imfs}={summary["n_already_le7"]})  '
                f'max_imfs: {summary["max_imfs_before"]} -> {summary["max_imfs_after"]}'
            )
        except Exception as exc:
            print(f'ERROR: {exc}')

    elapsed = time.time() - t0

    # ── Copy root-level files (energy_table.csv, etc.) ─────────────────────
    for fname in ('energy_table.csv', 'imf_energy_distribution.png', 'dataset_meta.json'):
        src = os.path.join(args.in_dir, fname)
        dst = os.path.join(args.out_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)

    # ── Write a new dataset_meta_7imf.json ───────────────────────────────
    orig_meta_path = os.path.join(args.in_dir, 'dataset_meta.json')
    orig_meta = {}
    if os.path.exists(orig_meta_path):
        with open(orig_meta_path) as f:
            orig_meta = json.load(f)

    new_meta = {
        **orig_meta,
        'note'                 : (
            f'Dataset truncated to first {args.max_imfs} IMFs per epoch. '
            f'Residuals are unchanged. Generated by truncate_imfs_to7.py.'
        ),
        'max_imfs_kept'        : args.max_imfs,
        'source_dir'           : args.in_dir,
        'output_dir'           : args.out_dir,
        'truncation_elapsed_s' : round(elapsed, 2),
        'subjects_processed'   : len(summaries),
        'truncation_summary'   : summaries,
    }

    meta_out = os.path.join(args.out_dir, 'dataset_meta_7imf.json')
    with open(meta_out, 'w') as f:
        json.dump(new_meta, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────
    total_epochs     = sum(s['n_epochs']      for s in summaries)
    total_truncated  = sum(s['n_truncated']   for s in summaries)
    total_kept       = sum(s['n_already_le7'] for s in summaries)

    print()
    print('=' * 64)
    print(f'  Done in {elapsed:.1f}s')
    print(f'  Subjects processed : {len(summaries)}/{len(subject_dirs)}')
    print(f'  Total epochs       : {total_epochs}')
    print(f'  Epochs truncated   : {total_truncated}')
    print(f'  Already <= {args.max_imfs} IMFs : {total_kept}')
    print(f'  Output saved to    : {args.out_dir}/')
    print(f'  Metadata written   : {meta_out}')
    print('=' * 64)
    print()
    print(
        f'  Next step: run feature_extraction_from_imfs.py '
        f'--imf_dir {args.out_dir}'
    )


if __name__ == '__main__':
    main()
