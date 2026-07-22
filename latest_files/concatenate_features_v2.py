"""
concatenate_features_v2.py
===========================
Concatenate the per-subject EEG and ET feature files produced by
``feature_extraction_v2.py`` and save the combined arrays to a new directory.

For every subject in --feat_dir:
    SXX_eeg_X.npy   (n_epochs, 1330)
    SXX_et_X.npy    (n_epochs, 10)
    SXX_y.npy       (n_epochs,)

  →  combined directory contains:
    SXX_X.npy       (n_epochs, 1340)   [EEG | ET] concatenated
    SXX_y.npy       (n_epochs,)        (copied as-is)

Additionally writes:
    subjects.txt
    concat_meta.json    — feature dim breakdown + per-subject stats

Usage
-----
    python concatenate_features_v2.py
    python concatenate_features_v2.py --feat_dir features_v2 --out_dir features_v2_combined
"""

import os
import glob
import json
import argparse
import numpy as np

DEFAULT_FEAT_DIR = 'features_v2'
DEFAULT_OUT_DIR  = 'features_v2_combined'


def main():
    parser = argparse.ArgumentParser(
        description='Concatenate EEG + ET .npy feature files into a single matrix.'
    )
    parser.add_argument('--feat_dir', default=DEFAULT_FEAT_DIR,
                        help=f'Directory with SXX_eeg_X.npy / SXX_et_X.npy / SXX_y.npy '
                             f'(default: {DEFAULT_FEAT_DIR})')
    parser.add_argument('--out_dir', default=DEFAULT_OUT_DIR,
                        help=f'Output directory for combined .npy files '
                             f'(default: {DEFAULT_OUT_DIR})')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # ── Discover subjects from subjects.txt or from files present ────────────
    subjects_txt = os.path.join(args.feat_dir, 'subjects.txt')
    if os.path.exists(subjects_txt):
        with open(subjects_txt) as f:
            subjects = [s.strip() for s in f.read().splitlines() if s.strip()]
    else:
        # Fall back: infer from EEG files
        eeg_files = sorted(glob.glob(os.path.join(args.feat_dir, '*_eeg_X.npy')))
        subjects  = [os.path.basename(p).replace('_eeg_X.npy', '') for p in eeg_files]

    print('=' * 62)
    print('  EEG + ET Feature Concatenation')
    print('=' * 62)
    print(f'  Source dir  : {args.feat_dir}')
    print(f'  Output dir  : {args.out_dir}')
    print(f'  Subjects    : {len(subjects)}')
    print('=' * 62)

    meta_rows   = []
    success_ids = []

    for sid in subjects:
        eeg_path = os.path.join(args.feat_dir, f'{sid}_eeg_X.npy')
        et_path  = os.path.join(args.feat_dir, f'{sid}_et_X.npy')
        y_path   = os.path.join(args.feat_dir, f'{sid}_y.npy')

        missing = [p for p in [eeg_path, et_path, y_path] if not os.path.exists(p)]
        if missing:
            print(f'  [{sid}] SKIP — missing files: {[os.path.basename(p) for p in missing]}')
            meta_rows.append({'subject_id': sid, 'success': False,
                              'error': f'missing: {missing}'})
            continue

        try:
            X_eeg = np.load(eeg_path)   # (n_epochs, 1330)
            X_et  = np.load(et_path)    # (n_epochs, 10)
            y     = np.load(y_path)     # (n_epochs,)

            if X_eeg.shape[0] != X_et.shape[0]:
                raise ValueError(
                    f'Row mismatch: EEG {X_eeg.shape[0]} vs ET {X_et.shape[0]}'
                )

            # Concatenate along feature axis
            X_combined = np.concatenate([X_eeg, X_et], axis=1)   # (n_epochs, 1340)

            # Save
            np.save(os.path.join(args.out_dir, f'{sid}_X.npy'), X_combined)
            np.save(os.path.join(args.out_dir, f'{sid}_y.npy'), y)

            n_buy = int(y.sum())
            print(
                f'  [{sid}]  {X_combined.shape}  '
                f'(EEG={X_eeg.shape[1]} + ET={X_et.shape[1]})  '
                f'Buy={n_buy}  NoBuy={len(y)-n_buy}'
            )

            meta_rows.append({
                'subject_id'  : sid,
                'success'     : True,
                'n_epochs'    : int(X_combined.shape[0]),
                'eeg_feat_dim': int(X_eeg.shape[1]),
                'et_feat_dim' : int(X_et.shape[1]),
                'total_feat_dim': int(X_combined.shape[1]),
                'n_buy'       : n_buy,
                'n_nobuy'     : int(len(y) - n_buy),
                'error'       : '',
            })
            success_ids.append(sid)

        except Exception as exc:
            print(f'  [{sid}] ERROR: {exc}')
            meta_rows.append({'subject_id': sid, 'success': False, 'error': str(exc)})

    # ── Write subjects.txt ────────────────────────────────────────────────────
    with open(os.path.join(args.out_dir, 'subjects.txt'), 'w') as f:
        f.write('\n'.join(success_ids))

    # ── Read source meta for provenance ──────────────────────────────────────
    src_meta_path = os.path.join(args.feat_dir, 'extraction_meta.json')
    src_meta = {}
    if os.path.exists(src_meta_path):
        with open(src_meta_path) as f:
            src_meta = json.load(f)

    # ── Write concat_meta.json ────────────────────────────────────────────────
    ok_rows = [r for r in meta_rows if r.get('success')]
    eeg_dim = ok_rows[0]['eeg_feat_dim'] if ok_rows else 0
    et_dim  = ok_rows[0]['et_feat_dim']  if ok_rows else 0

    concat_meta = {
        'source_feat_dir'   : args.feat_dir,
        'output_dir'        : args.out_dir,
        'eeg_feat_dim'      : eeg_dim,
        'et_feat_dim'       : et_dim,
        'total_feat_dim'    : eeg_dim + et_dim,
        'eeg_feature_names' : src_meta.get('eeg_feature_names', []),
        'et_feature_names'  : src_meta.get('et_feature_names', []),
        'max_imfs_used'     : src_meta.get('max_imfs_used', 7),
        'n_subjects_total'  : len(subjects),
        'n_subjects_ok'     : len(success_ids),
        'subjects'          : meta_rows,
    }
    with open(os.path.join(args.out_dir, 'concat_meta.json'), 'w') as f:
        json.dump(concat_meta, f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    total_epochs = sum(r['n_epochs'] for r in ok_rows)
    total_buy    = sum(r['n_buy']    for r in ok_rows)
    failed = [r for r in meta_rows if not r.get('success')]

    print()
    print('=' * 62)
    print(f'  Done.  {len(success_ids)}/{len(subjects)} subjects concatenated.')
    print(f'  Total epochs  : {total_epochs}')
    print(f'  Buy / NoBuy   : {total_buy} / {total_epochs - total_buy}')
    print(f'  Feature dim   : {eeg_dim} (EEG) + {et_dim} (ET) = {eeg_dim+et_dim}')
    if failed:
        print(f'  Failed        : {[r["subject_id"] for r in failed]}')
    print(f'  Output files  : {args.out_dir}/SXX_X.npy  (n_epochs, {eeg_dim+et_dim})')
    print(f'                  {args.out_dir}/SXX_y.npy  (n_epochs,)')
    print(f'  Metadata      : {args.out_dir}/concat_meta.json')
    print('=' * 62)


if __name__ == '__main__':
    main()
