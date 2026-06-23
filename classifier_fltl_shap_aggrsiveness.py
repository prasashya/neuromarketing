"""
classifier.py
=============
Stage 2 of the CEEMDAN pipeline (Kalaganis et al. 2025 enhanced).

Loads pre-extracted features from feature_extraction.py and runs:
  • SHAP-based feature selection (per LOOCV fold, falls back to Wilcoxon)
  • SMOTE oversampling (inside each fold to avoid data leakage)
  • Multiple classifiers: LinearSVC, RBF-SVM, XGBoost
  • Per-subject and overall Cohen's κ + F1 summary
  • Selected-feature audit saved to selected_features.csv

Run
---
    python classifier.py --features_dir features/
    python classifier.py --features_dir features/ --no_balanced
    python classifier.py --features_dir features/ --shap_pct 20 --clf LinearSVC
"""

import os, glob, json, argparse, warnings, csv
from collections import Counter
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

# ── Feature layout (must stay in sync with feature_extraction.py) ─────────────
N_IMFS             = 8      # CEEMDAN_MAX_IMFS
N_FEAT_PER_IMF     = 9      # N_FEATURES_PER_IMF
N_EEG_CHANNELS     = 19     # standard 19-channel cap
N_ET_FEATURES      = 8      # 3 behavioural + 5 marketing

_IMF_FEAT_NAMES = [
    'energy_ratio',
    'mean_frequency',
    'spectral_entropy',
    'hjorth_activity',
    'hjorth_mobility',
    'hjorth_complexity',
    'kurtosis',
    'skewness',
    'zero_crossing_rate',
]
_ET_FEAT_NAMES = [
    'hjorth_activity_gaze',
    'hjorth_mobility_gaze',
    'hjorth_complexity_gaze',
    'fixation_count',
    'mean_fixation_duration',
    'time_to_first_fixation',
    'total_fixation_duration',
    'blink_rate',
]


def decode_feature_index(idx: int) -> dict:
    """
    Map a flat feature index back to human-readable metadata.

    EEG block: indices 0 … N_EEG_CHANNELS*N_IMFS*N_FEAT_PER_IMF - 1
      Layout: channel_major → imf_major → feature
      channel = idx // (N_IMFS * N_FEAT_PER_IMF)
      imf     = (idx % (N_IMFS * N_FEAT_PER_IMF)) // N_FEAT_PER_IMF
      feat    = idx % N_FEAT_PER_IMF

    ET block: remaining indices
      No channel / IMF — labelled as 'ET' with imf=None.

    Returns
    -------
    dict with keys: feature_index, modality, channel_number, imf_number,
                    feature_name
    """
    eeg_total = N_EEG_CHANNELS * N_IMFS * N_FEAT_PER_IMF
    if idx < eeg_total:
        ch   = idx // (N_IMFS * N_FEAT_PER_IMF)
        rem  = idx % (N_IMFS * N_FEAT_PER_IMF)
        imf  = rem // N_FEAT_PER_IMF
        feat = rem % N_FEAT_PER_IMF
        return dict(
            feature_index  = idx,
            modality       = 'EEG',
            channel_number = ch + 1,          # 1-based
            imf_number     = imf + 1,         # 1-based
            feature_name   = _IMF_FEAT_NAMES[feat],
        )
    else:
        et_idx = idx - eeg_total
        name   = _ET_FEAT_NAMES[et_idx] if et_idx < len(_ET_FEAT_NAMES) else f'et_{et_idx}'
        return dict(
            feature_index  = idx,
            modality       = 'ET',
            channel_number = None,
            imf_number     = None,
            feature_name   = name,
        )


def save_selected_features_csv(subject_id: str,
                                fold_selections: list,
                                out_path: str) -> None:
    """
    Write a CSV file listing every feature selected in at least one LOOCV fold,
    along with its channel number, IMF number, feature name, and how many folds
    it was selected in.

    Parameters
    ----------
    subject_id      : e.g. 'S01'
    fold_selections : list of 1-D numpy arrays, one per fold, each containing
                      the selected feature indices for that fold.
    out_path        : full path to the output CSV file.
    """
    # Count how often each feature index was selected across folds
    counter = Counter()
    for sel in fold_selections:
        counter.update(sel.tolist())

    rows = []
    for feat_idx, n_folds in sorted(counter.items()):
        info = decode_feature_index(feat_idx)
        rows.append({
            'subject_id':     subject_id,
            'feature_index':  feat_idx,
            'modality':       info['modality'],
            'channel_number': info['channel_number'] if info['channel_number'] is not None else '',
            'imf_number':     info['imf_number']     if info['imf_number']     is not None else '',
            'feature_name':   info['feature_name'],
            'folds_selected': n_folds,
            'total_folds':    len(fold_selections),
        })

    fieldnames = [
        'subject_id', 'feature_index', 'modality',
        'channel_number', 'imf_number', 'feature_name',
        'folds_selected', 'total_folds',
    ]

    file_exists = os.path.exists(out_path)
    with open(out_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)

    print(f'  -> Selected features saved: {out_path}  '
          f'({len(rows)} unique features across {len(fold_selections)} folds)')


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
                            top_k_pct: int = None,
                            eeg_n: int = None) -> np.ndarray:
    """
    Select features using SHAP importance from a quick XGBoost model.
    Falls back to Wilcoxon rank-sum if SHAP/XGBoost are unavailable.

    Steps:
      1. Remove zero-variance features
      2. Train lightweight XGBoost
      3. Compute TreeExplainer SHAP values
      4. Return indices of top-K% features by mean |SHAP|

    Parameters
    ----------
    eeg_n : int, optional
        When provided AND the feature matrix has more columns than eeg_n,
        SHAP selection is applied **only to the first eeg_n columns** (the
        EEG block).  All remaining columns (ET features at indices eeg_n …
        n_features-1) are kept unconditionally and appended to the returned
        index array.
    """
    if top_k_pct is None:
        top_k_pct = SHAP_TOP_K_PCT

    n_total = X_train.shape[1]

    # ── EEG-only SHAP mode ─────────────────────────────────────────────
    # When eeg_n is given and the data actually contains ET features, run
    # SHAP selection only on the EEG slice then unconditionally append all
    # ET column indices.
    if eeg_n is not None and n_total > eeg_n:
        et_indices  = np.arange(eeg_n, n_total)          # always kept
        eeg_indices = shap_feature_selection(
            X_train[:, :eeg_n], y_train,
            top_k_pct=top_k_pct,
            eeg_n=None,           # no recursion on the EEG slice itself
        )
        return np.sort(np.concatenate([eeg_indices, et_indices]))

    if top_k_pct == 100:
        return np.arange(n_total)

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

def focal_loss_objective(y_true, y_pred):
    """
    Focal Loss custom objective for XGBoost.

    y_pred  : raw margin (logit) output by XGBoost — NOT a probability.
    y_true  : binary labels {0, 1}.

    Implements the exact first- and second-order derivatives of
        L = −α (1−p)^γ log(p)          for y=1
        L = −(1−α) p^γ log(1−p)        for y=0
    with respect to the raw logit z, where p = sigmoid(z), dp/dz = p(1−p).

    Derivation (negative class, the corrected one):
        dL/dz = −(1−α) d/dz [p^γ log(1−p)]
              = −(1−α) [γ p^(γ-1)·p(1-p)·log(1-p)  +  p^γ·(−p)]
              = (1−α) p^γ [p − γ(1−p) log(1−p)]

    Gradient summary:
        y=1:  α  (1−p)^γ [γ p log(p)   + p − 1]
        y=0:  (1−α) p^γ  [p − γ(1−p) log(1−p)]

    Hessian: focal factor × logistic curvature p(1−p) × (γ+1), floored at 1e-6
    (XGBoost requires strictly positive Hessian values).
    """
    gamma = 2.0
    alpha = 0.25
    eps   = 1e-7

    p = 1.0 / (1.0 + np.exp(-y_pred))          # sigmoid
    p = np.clip(p, eps, 1.0 - eps)              # numerical safety

    grad = np.zeros_like(y_pred, dtype=np.float64)
    hess = np.zeros_like(y_pred, dtype=np.float64)

    # ── Positive class (y = 1) ────────────────────────────────────────────────
    # dL/dz = α (1−p)^γ [γ p log(p) + p − 1]
    pos_mask = (y_true == 1)
    p_pos    = p[pos_mask]
    fl_pos   = (1.0 - p_pos) ** gamma
    grad[pos_mask] = alpha * fl_pos * (
        gamma * p_pos * np.log(p_pos) + p_pos - 1.0
    )
    hess[pos_mask] = np.maximum(
        alpha * fl_pos * p_pos * (1.0 - p_pos) * (gamma + 1.0),
        1e-6,
    )

    # ── Negative class (y = 0) ────────────────────────────────────────────────
    # dL/dz = (1−α) p^γ [p − γ(1−p) log(1−p)]
    # Note: log(1−p) < 0 since p ∈ (0,1), so −γ(1−p)log(1−p) > 0.
    # The gradient is therefore positive, correctly pushing p toward 0.
    neg_mask = (y_true == 0)
    p_neg    = p[neg_mask]
    fl_neg   = p_neg ** gamma
    grad[neg_mask] = (1.0 - alpha) * fl_neg * (
        p_neg - gamma * (1.0 - p_neg) * np.log(1.0 - p_neg)
    )
    hess[neg_mask] = np.maximum(
        (1.0 - alpha) * fl_neg * p_neg * (1.0 - p_neg) * (gamma + 1.0),
        1e-6,
    )

    return grad, hess


def _make_classifier(name: str, y_train: np.ndarray, balanced: bool = True):
    cw = 'balanced' if balanced else None
    if name == 'LinearSVC':
        return LinearSVC(C=1.0, max_iter=5000, dual='auto', class_weight=cw)
    elif name == 'RBF-SVM':
        return SVC(kernel='rbf', C=1.0, gamma='scale', class_weight=cw, probability=True)
    elif name == 'XGBoost':
        # NOTE: scale_pos_weight must be 1.0 when using a custom focal loss
        # objective — focal loss already handles class imbalance via alpha.
        # Setting scale_pos_weight != 1 would double-count the imbalance.
        return XGBClassifier(
            n_estimators=100, max_depth=4,
            scale_pos_weight=1.0,
            learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
            # eval_metric='error' (misclassification rate) is model-agnostic
            # and safe with a custom objective.  'logloss' would be misleading
            # because XGBoost recomputes it from raw margins assuming binary
            # cross-entropy, while we are actually minimising focal loss.
            eval_metric='error',
            objective=focal_loss_objective,
        )
    raise ValueError(f'Unknown classifier: {name}')


# ═══════════════════════════════════════════════════════════════════════════════
# LOOCV
# ═══════════════════════════════════════════════════════════════════════════════

def run_loocv(X: np.ndarray, y: np.ndarray,
              clf_names: list,
              balanced: bool = True,
              shap_pct: int  = None,
              eeg_n: int     = None) -> dict:
    """
    Leave-One-Epoch-Out Cross-Validation per subject.

    Per fold:
      1. SHAP feature selection on train set only
         (EEG-only if eeg_n is set; ET features always kept)
      2. StandardScaler (fit on train)
      3. SMOTE oversampling on train set (if available)
      4. Train + predict with each requested classifier

    Parameters
    ----------
    eeg_n : int, optional
        If provided and X has more than eeg_n columns, SHAP selection is
        applied only on the EEG block (columns 0 … eeg_n-1).  All ET
        columns (eeg_n … end) are always retained.

    Returns
    -------
    dict with keys:
      'metrics'         : {clf_name: {'kappa': float, 'f1': float}}
      'fold_selections' : list of np.ndarray — selected feature indices per fold
    """
    n              = len(y)
    predictions    = {name: np.zeros(n, dtype=int) for name in clf_names}
    fold_selections = []   # one entry per fold (even if skipped)

    for test_idx in range(n):
        mask = np.ones(n, dtype=bool); mask[test_idx] = False
        X_tr, y_tr = X[mask], y[mask]
        X_te        = X[[test_idx]]
        majority    = int(np.bincount(y_tr).argmax()) if len(y_tr) else 0

        if len(np.unique(y_tr)) < 2:
            for name in clf_names:
                predictions[name][test_idx] = majority
            fold_selections.append(np.array([], dtype=int))
            continue

        # ── Feature selection (train set only) ────────────────────────────
        sel = shap_feature_selection(
            X_tr, y_tr, top_k_pct=shap_pct, eeg_n=eeg_n
        )
        fold_selections.append(sel)            # ← record selected indices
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

                # ── Threshold Tuning ─────────────────────────────────────────
                # Score the REAL (pre-SMOTE) training samples with the trained
                # model, then tune the decision threshold to maximise F1 on
                # those real labels (y_tr).  The test point comes from the
                # real distribution, so calibrating on real samples gives a
                # threshold that generalises better than one tuned on synthetic
                # SMOTE-augmented data.
                if hasattr(clf, 'predict_proba'):
                    real_probs  = clf.predict_proba(X_tr_s)[:, 1]
                    test_prob   = clf.predict_proba(X_te_s)[0, 1]
                    default_thresh = 0.5
                else:
                    real_probs     = clf.decision_function(X_tr_s)
                    test_prob      = clf.decision_function(X_te_s)[0]
                    default_thresh = 0.0

                best_thresh = default_thresh
                best_f1     = -1.0

                # Fixed 100-point grid avoids over-fitting to individual
                # score quantiles and keeps tuning cost O(1).
                t_min, t_max = real_probs.min(), real_probs.max()
                if t_min < t_max:
                    candidate_thresholds = np.linspace(t_min, t_max, num=100)
                else:
                    candidate_thresholds = np.array([default_thresh])

                for t in candidate_thresholds:
                    preds = (real_probs >= t).astype(int)
                    # Guard: skip thresholds that collapse to a single class
                    if len(np.unique(preds)) < 2:
                        continue
                    score = f1_score(y_tr, preds, zero_division=0)
                    if score > best_f1:
                        best_f1     = score
                        best_thresh = t

                predictions[name][test_idx] = 1 if test_prob >= best_thresh else 0
            except Exception:
                predictions[name][test_idx] = majority

    if len(np.unique(y)) < 2:
        return {
            'metrics': {name: dict(kappa=0.0, f1=0.0) for name in clf_names},
            'fold_selections': fold_selections,
        }

    return {
        'metrics': {
            name: dict(
                kappa = cohen_kappa_score(y, predictions[name]),
                f1    = f1_score(y, predictions[name], zero_division=0),
            )
            for name in clf_names
        },
        'fold_selections': fold_selections,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PER-SUBJECT RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_subject(subject_data: dict,
                clf_names: list,
                balanced: bool = True,
                shap_pct: int  = None,
                eeg_n: int     = None,
                csv_path: str  = None) -> dict:
    """
    Run LOOCV for one subject using pre-loaded features.

    Parameters
    ----------
    subject_data : {'subject_id', 'X', 'y'}
    clf_names    : list of classifier names to evaluate
    balanced     : whether to use class_weight='balanced'
    shap_pct     : top-K% for SHAP feature selection
    eeg_n        : if set, SHAP selection is applied only on the first eeg_n
                   columns (EEG block); all remaining ET columns are always kept.
    csv_path     : if given, append selected features (with channel/IMF info)
                   to this CSV file after LOOCV completes.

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

    loocv_out = run_loocv(X, y,
                          clf_names = clf_names,
                          balanced  = balanced,
                          shap_pct  = shap_pct,
                          eeg_n     = eeg_n)

    metrics         = loocv_out['metrics']
    fold_selections = loocv_out['fold_selections']

    print(f'\n  {sid} | epochs={len(y)} Buy={n_buy} NoBuy={n_nobuy}')
    for name, m in metrics.items():
        print(f'    {name:12s}: K = {m["kappa"]:+.3f}   F1 = {m["f1"]:.3f}')

    # ── Save selected features to CSV ────────────────────────────────────
    if csv_path is not None:
        save_selected_features_csv(sid, fold_selections, csv_path)

    return dict(
        subject_id = sid,
        skipped    = False,
        n_valid    = len(y),
        n_buy      = n_buy,
        n_nobuy    = n_nobuy,
        results    = metrics,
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
    parser.add_argument('--out_csv', default=None,
                        help='Path for the selected-features CSV '
                             '(default: <features_dir>/selected_features.csv)')
    parser.add_argument('--eeg_shap_only', action='store_true',
                        help='Apply SHAP selection only on the EEG block '
                             '(first N_EEG_CHANNELS×N_IMFS×N_FEAT_PER_IMF columns); '
                             'all ET features are always kept. '
                             'Useful when --features_dir contains concatenated EEG+ET files.')
    args     = parser.parse_args()
    balanced = not args.no_balanced

    # Compute the EEG block boundary and resolve eeg_n
    eeg_total = N_EEG_CHANNELS * N_IMFS * N_FEAT_PER_IMF   # e.g. 19×8×9 = 1368
    eeg_n     = eeg_total if args.eeg_shap_only else None

    # Resolve CSV output path
    csv_path = args.out_csv if args.out_csv else os.path.join(
        args.features_dir, 'selected_features.csv'
    )
    # Remove stale file so we start fresh each run
    if os.path.exists(csv_path):
        os.remove(csv_path)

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
    print(f'  EEG-only SHAP: {"ON (ET features always kept)" if args.eeg_shap_only else "OFF"}')
    print(f'  SMOTE       : {"ON" if HAS_SMOTE else "OFF"}')
    if meta:
        print(f'  Extraction  : mode={meta.get("mode","?")}  '
              f'NR={meta.get("ceemdan_nr","?")}  '
              f'MAX_ITER={meta.get("ceemdan_max_iter","?")}')
    print('=' * 62)

    # ── Run per subject ────────────────────────────────────────────────────
    all_results = {name: {'kappas': [], 'f1s': []} for name in clf_names}

    print(f'\n  Selected features will be saved to: {csv_path}')

    for subj in dataset:
        res = run_subject(
            subj,
            clf_names = clf_names,
            balanced  = balanced,
            shap_pct  = args.shap_pct,
            eeg_n     = eeg_n,
            csv_path  = csv_path,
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
    print(f'  {"Classifier":12s} | {"Mean K":>8} | {"Std K":>8} | '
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
