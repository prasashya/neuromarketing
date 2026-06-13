"""
classifier.py
=============
Stage 2 of the CEEMDAN pipeline (Kalaganis et al. 2025 enhanced).

Loads pre-extracted features from feature_extraction.py and runs:
  • SHAP-based feature selection (per LOOCV fold, falls back to Wilcoxon)
  • SMOTE oversampling (inside each fold to avoid data leakage)
  • Multiple classifiers: LinearSVC, RBF-SVM, XGBoost
  • Per-subject and overall Cohen's κ + F1 summary

Run
---
    python classifier.py --features_dir features/
    python classifier.py --features_dir features/ --no_balanced
    python classifier.py --features_dir features/ --shap_pct 20 --clf LinearSVC
"""

import os, glob, json, argparse, warnings
import numpy as np
from sklearn.svm import LinearSVC, SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, f1_score
from scipy.stats import ranksums

warnings.filterwarnings('ignore')

# ── Optional dependencies ──────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print('WARNING: xgboost not installed — XGBoost classifier unavailable.')

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print('WARNING: shap not installed — falling back to Wilcoxon selection.')

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print('WARNING: imbalanced-learn not installed — SMOTE unavailable.')

# ─────────────────────────────────────────────────────────────────────────────
# DEFAULTS  (can be overridden via CLI)
# ─────────────────────────────────────────────────────────────────────────────
SHAP_TOP_K_PCT = 25


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_features(features_dir: str) -> list:
    """
    Load all {subject_id}_X.npy and {subject_id}_y.npy files.
    Reads subject order from subjects.txt if present; otherwise discovers
    all *_X.npy files alphabetically.

    Returns
    -------
    List of dicts: [{'subject_id', 'X': ndarray, 'y': ndarray}, ...]
    """
    subjects_txt = os.path.join(features_dir, 'subjects.txt')
    if os.path.exists(subjects_txt):
        with open(subjects_txt) as f:
            subject_ids = [l.strip() for l in f if l.strip()]
    else:
        x_files      = sorted(glob.glob(os.path.join(features_dir, '*_X.npy')))
        subject_ids  = [os.path.basename(p).replace('_X.npy', '') for p in x_files]

    dataset = []
    for sid in subject_ids:
        x_path = os.path.join(features_dir, f'{sid}_X.npy')
        y_path = os.path.join(features_dir, f'{sid}_y.npy')
        if not os.path.exists(x_path) or not os.path.exists(y_path):
            print(f'  WARNING: missing files for {sid}, skipping.')
            continue
        X = np.load(x_path).astype(np.float32)
        y = np.load(y_path).astype(int)
        dataset.append({'subject_id': sid, 'X': X, 'y': y})

    return dataset


def load_meta(features_dir: str) -> dict:
    """Load extraction_meta.json if available, else return empty dict."""
    path = os.path.join(features_dir, 'extraction_meta.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE SELECTION
# ═══════════════════════════════════════════════════════════════════════════════

def _wilcoxon_fallback(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Wilcoxon rank-sum fallback when SHAP/XGBoost unavailable."""
    pos, neg = X_train[y_train == 1], X_train[y_train == 0]
    pv = []
    for f in range(X_train.shape[1]):
        if len(pos) > 0 and len(neg) > 0 and np.std(X_train[:, f]) > 1e-10:
            _, p = ranksums(pos[:, f], neg[:, f])
        else:
            p = 1.0
        pv.append(p)
    pv  = np.array(pv)
    sel = np.where(pv < 0.05)[0]
    return sel if len(sel) > 0 else np.argsort(pv)[:min(10, X_train.shape[1])]


def shap_feature_selection(X_train: np.ndarray, y_train: np.ndarray,
                            top_k_pct: int = None) -> np.ndarray:
    """
    Select features using SHAP importance from a quick XGBoost model.
    Falls back to Wilcoxon rank-sum if SHAP/XGBoost are unavailable.

    Steps:
      1. Remove zero-variance features
      2. Train lightweight XGBoost
      3. Compute TreeExplainer SHAP values
      4. Return indices of top-K% features by mean |SHAP|
    """
    if top_k_pct is None:
        top_k_pct = SHAP_TOP_K_PCT

    if not HAS_SHAP or not HAS_XGB:
        return _wilcoxon_fallback(X_train, y_train)

    variances    = np.var(X_train, axis=0)
    nonzero_mask = variances > 1e-10
    if np.sum(nonzero_mask) < 5:
        return _wilcoxon_fallback(X_train, y_train)

    X_nz      = X_train[:, nonzero_mask]
    nz_indices= np.where(nonzero_mask)[0]

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    spw   = n_neg / max(n_pos, 1)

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

        # Handle different SHAP output formats
        if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, -1]
        elif isinstance(shap_vals, list):
            shap_vals = shap_vals[-1]
        if hasattr(shap_vals, 'values'):
            shap_vals = shap_vals.values

        mean_shap = np.mean(np.abs(shap_vals), axis=0)
        n_select  = max(10, int(len(mean_shap) * top_k_pct / 100))
        n_select  = min(n_select, len(mean_shap))
        top_local = np.argsort(mean_shap)[-n_select:]
        return np.sort(nz_indices[top_local])

    except Exception:
        return _wilcoxon_fallback(X_train, y_train)


# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFIER FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def _make_classifier(name: str, y_train: np.ndarray, balanced: bool = True):
    cw = 'balanced' if balanced else None
    if name == 'LinearSVC':
        return LinearSVC(C=1.0, max_iter=5000, dual=True, class_weight=cw)
    elif name == 'RBF-SVM':
        return SVC(kernel='rbf', C=1.0, gamma='scale', class_weight=cw)
    elif name == 'XGBoost':
        n_pos = int(np.sum(y_train == 1))
        n_neg = int(np.sum(y_train == 0))
        spw   = (n_neg / max(n_pos, 1)) if balanced else 1.0
        return XGBClassifier(
            n_estimators=100, max_depth=4,
            scale_pos_weight=spw,
            learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0, eval_metric='logloss',
        )
    raise ValueError(f'Unknown classifier: {name}')


# ═══════════════════════════════════════════════════════════════════════════════
# LOOCV
# ═══════════════════════════════════════════════════════════════════════════════

def run_loocv(X: np.ndarray, y: np.ndarray,
              clf_names: list,
              balanced: bool = True,
              shap_pct: int  = None) -> dict:
    """
    Leave-One-Epoch-Out Cross-Validation per subject.

    Per fold:
      1. SHAP feature selection on train set only
      2. StandardScaler (fit on train)
      3. SMOTE oversampling on train set (if available)
      4. Train + predict with each requested classifier

    Returns
    -------
    dict: {clf_name: {'kappa': float, 'f1': float}}
    """
    n           = len(y)
    predictions = {name: np.zeros(n, dtype=int) for name in clf_names}

    for test_idx in range(n):
        mask = np.ones(n, dtype=bool); mask[test_idx] = False
        X_tr, y_tr = X[mask], y[mask]
        X_te        = X[[test_idx]]
        majority    = int(np.bincount(y_tr).argmax()) if len(y_tr) else 0

        if len(np.unique(y_tr)) < 2:
            for name in clf_names:
                predictions[name][test_idx] = majority
            continue

        # ── Feature selection (train set only) ──────────────────────────
        sel      = shap_feature_selection(X_tr, y_tr, top_k_pct=shap_pct)
        X_tr_sel = X_tr[:, sel]
        X_te_sel = X_te[:, sel]

        # ── Normalise ────────────────────────────────────────────────────
        sc       = StandardScaler()
        X_tr_s   = sc.fit_transform(X_tr_sel)
        X_te_s   = sc.transform(X_te_sel)

        # ── SMOTE (inside fold, no leakage) ──────────────────────────────
        X_final, y_final = X_tr_s, y_tr
        if HAS_SMOTE:
            minority_count = int(np.bincount(y_tr).min())
            if minority_count >= 2:
                k = min(5, minority_count - 1)
                try:
                    sm = SMOTE(random_state=42, k_neighbors=k)
                    X_final, y_final = sm.fit_resample(X_tr_s, y_tr)
                except Exception:
                    pass

        # ── Train & predict ──────────────────────────────────────────────
        for name in clf_names:
            try:
                clf = _make_classifier(name, y_final, balanced)
                clf.fit(X_final, y_final)
                predictions[name][test_idx] = clf.predict(X_te_s)[0]
            except Exception:
                predictions[name][test_idx] = majority

    if len(np.unique(y)) < 2:
        return {name: dict(kappa=0.0, f1=0.0) for name in clf_names}

    return {
        name: dict(
            kappa = cohen_kappa_score(y, predictions[name]),
            f1    = f1_score(y, predictions[name], zero_division=0),
        )
        for name in clf_names
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PER-SUBJECT RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_subject(subject_data: dict,
                clf_names: list,
                balanced: bool = True,
                shap_pct: int  = None) -> dict:
    """
    Run LOOCV for one subject using pre-loaded features.

    Parameters
    ----------
    subject_data : {'subject_id', 'X', 'y'}
    clf_names    : list of classifier names to evaluate
    balanced     : whether to use class_weight='balanced'
    shap_pct     : top-K% for SHAP feature selection

    Returns
    -------
    dict with subject_id, results per classifier, n_valid, n_buy
    """
    sid = subject_data['subject_id']
    X   = subject_data['X'].astype(np.float32)
    y   = subject_data['y'].astype(int)

    if len(y) < 5:
        print(f'  [{sid}] SKIP — only {len(y)} valid epochs')
        return dict(subject_id=sid, skipped=True)

    n_buy   = int(y.sum())
    n_nobuy = len(y) - n_buy

    results = run_loocv(X, y,
                        clf_names = clf_names,
                        balanced  = balanced,
                        shap_pct  = shap_pct)

    print(f'\n  {sid} | epochs={len(y)} Buy={n_buy} NoBuy={n_nobuy}')
    for name, m in results.items():
        print(f'    {name:12s}: κ = {m["kappa"]:+.3f}   F1 = {m["f1"]:.3f}')

    return dict(
        subject_id = sid,
        skipped    = False,
        n_valid    = len(y),
        n_buy      = n_buy,
        n_nobuy    = n_nobuy,
        results    = results,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Stage 2: Load .npy features and run SHAP+LOOCV classifiers',
    )
    parser.add_argument('--features_dir', required=True,
                        help='Folder with SXX_X.npy, SXX_y.npy, subjects.txt')
    parser.add_argument('--no_balanced', action='store_true',
                        help='Disable class_weight=balanced (default: on)')
    parser.add_argument('--shap_pct', type=int, default=SHAP_TOP_K_PCT,
                        help=f'Top-K%% features via SHAP (default {SHAP_TOP_K_PCT})')
    parser.add_argument('--clf', nargs='+',
                        choices=['LinearSVC', 'RBF-SVM', 'XGBoost'],
                        default=None,
                        help='Classifiers to run (default: all available)')
    args     = parser.parse_args()
    balanced = not args.no_balanced

    # Determine classifiers
    all_clf  = ['LinearSVC', 'RBF-SVM'] + (['XGBoost'] if HAS_XGB else [])
    clf_names= args.clf if args.clf else all_clf
    clf_names= [c for c in clf_names if c != 'XGBoost' or HAS_XGB]

    # Load pre-extracted features
    print('\nLoading features from:', args.features_dir)
    dataset = load_features(args.features_dir)
    meta    = load_meta(args.features_dir)

    if not dataset:
        print('ERROR: no feature files found. Run feature_extraction.py first.')
        return

    feat_dim = dataset[0]['X'].shape[1]

    print('=' * 62)
    print('  CEEMDAN Classifier — Stage 2')
    print('=' * 62)
    print(f'  Subjects    : {len(dataset)}')
    print(f'  Feature dim : {feat_dim}')
    print(f'  Classifiers : {", ".join(clf_names)}')
    print(f'  Balanced    : {balanced}')
    print(f'  SHAP top-K% : {args.shap_pct}  '
          f'{"(SHAP)" if HAS_SHAP and HAS_XGB else "(Wilcoxon fallback)"}')
    print(f'  SMOTE       : {"ON" if HAS_SMOTE else "OFF"}')
    if meta:
        print(f'  Extraction  : mode={meta.get("mode","?")}  '
              f'NR={meta.get("ceemdan_nr","?")}  '
              f'MAX_ITER={meta.get("ceemdan_max_iter","?")}')
    print('=' * 62)

    # ── Run per subject ────────────────────────────────────────────────────
    all_results = {name: {'kappas': [], 'f1s': []} for name in clf_names}

    for subj in dataset:
        res = run_subject(
            subj,
            clf_names = clf_names,
            balanced  = balanced,
            shap_pct  = args.shap_pct,
        )
        if res.get('skipped'):
            continue
        for name, m in res['results'].items():
            all_results[name]['kappas'].append(m['kappa'])
            all_results[name]['f1s'].append(m['f1'])

    # ── Summary table ──────────────────────────────────────────────────────
    n_subjects = len(all_results[clf_names[0]]['kappas']) if clf_names else 0

    print(f'\n{"=" * 62}')
    print(f'  OVERALL RESULTS  ({n_subjects} subjects)')
    print(f'{"=" * 62}')
    print(f'  {"Classifier":12s} | {"Mean κ":>8} | {"Std κ":>8} | '
          f'{"Mean F1":>8} | {"Std F1":>8}')
    print(f'  {"-" * 12}-+-{"-" * 8}-+-{"-" * 8}-+-{"-" * 8}-+-{"-" * 8}')

    for name in ['LinearSVC', 'RBF-SVM', 'XGBoost']:
        if name not in all_results or not all_results[name]['kappas']:
            continue
        d  = all_results[name]
        mk = np.mean(d['kappas']); sk = np.std(d['kappas'])
        mf = np.mean(d['f1s']);    sf = np.std(d['f1s'])
        print(f'  {name:12s} | {mk:+8.3f} | {sk:8.3f} | {mf:8.3f} | {sf:8.3f}')

    print(f'  {"-" * 12}-+-{"-" * 8}-+-{"-" * 8}-+-{"-" * 8}-+-{"-" * 8}')
    print(f'  {"Paper ref":12s} | {0.350:+8.3f} | {"---":>8} | '
          f'{0.540:8.3f} | {"---":>8}')
    print('=' * 62)


if __name__ == '__main__':
    main()
