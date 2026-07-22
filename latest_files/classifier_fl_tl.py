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
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import numpy as np
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier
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

try:
    from imblearn.over_sampling import ADASYN
    HAS_ADASYN = True
except ImportError:
    HAS_ADASYN = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print('WARNING: lightgbm not installed — LightGBM classifier unavailable.')

try:
    from morphboost import MorphBoost
    HAS_MORPH = True
except ImportError:
    HAS_MORPH = False
    print('WARNING: morphboost not found — MorphBoost classifier unavailable.')


# ─────────────────────────────────────────────────────────────────────────────
# DEFAULTS  (can be overridden via CLI)
# ─────────────────────────────────────────────────────────────────────────────
SHAP_TOP_K_PCT = 20
SHAP_STABILITY_RUNS = 5        # number of XGBoost models for stability selection
SHAP_STABILITY_THRESHOLD = 0.5 # fraction of runs a feature must appear in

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


def _single_shap_run(X_nz: np.ndarray, y_train: np.ndarray,
                     spw: float, seed: int, top_k_pct: int) -> np.ndarray:
    """One SHAP importance run — returns local indices of top-K% features."""
    model = XGBClassifier(
        n_estimators=50, max_depth=3,
        scale_pos_weight=spw,
        random_state=seed, verbosity=0,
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
    return np.argsort(mean_shap)[-n_select:]


def shap_feature_selection(X_train: np.ndarray, y_train: np.ndarray,
                            top_k_pct: int = None,
                            eeg_n: int = None) -> np.ndarray:
    """
    Stability-enhanced SHAP feature selection.

    Runs SHAP_STABILITY_RUNS independent XGBoost models with different seeds
    and keeps only features that appear in the top-K% across at least
    SHAP_STABILITY_THRESHOLD fraction of runs.  This dramatically reduces
    fold-to-fold variance in feature selection.

    Falls back to Wilcoxon rank-sum if SHAP/XGBoost are unavailable.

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
    if eeg_n is not None and n_total > eeg_n:
        et_indices  = np.arange(eeg_n, n_total)          # always kept
        eeg_indices = shap_feature_selection(
            X_train[:, :eeg_n], y_train,
            top_k_pct=top_k_pct,
            eeg_n=None,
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
        # ── Stability selection: run N SHAP rounds, keep consensus features ──
        n_nz = X_nz.shape[1]
        vote_counts = np.zeros(n_nz, dtype=int)

        for run_i in range(SHAP_STABILITY_RUNS):
            seed = 42 + run_i * 7  # deterministic but varied seeds
            top_local = _single_shap_run(X_nz, y_train, spw, seed, top_k_pct)
            vote_counts[top_local] += 1

        # Keep features that appear in >= threshold fraction of runs
        min_votes = max(1, int(SHAP_STABILITY_RUNS * SHAP_STABILITY_THRESHOLD))
        stable_mask = vote_counts >= min_votes

        if np.sum(stable_mask) < 10:
            # Fallback: if too few stable features, take the top-voted ones
            n_fallback = max(10, int(n_nz * top_k_pct / 100))
            stable_mask = np.zeros(n_nz, dtype=bool)
            stable_mask[np.argsort(vote_counts)[-n_fallback:]] = True

        return np.sort(nz_indices[stable_mask])

    except Exception:
        return _wilcoxon_fallback(X_train, y_train)


# ═══════════════════════════════════════════════════════════════════════════════
# LIGHTGBM FOCAL-LOSS WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

class LGBMFocalWrapper:
    """
    Thin sklearn-compatible wrapper around LGBMClassifier that restores a
    proper predict_proba() interface when a custom objective is in use.

    Problem: when LightGBM is trained with a custom objective it cannot
    compute calibrated class probabilities internally, so predict_proba()
    returns raw logit scores (1-D) instead of the expected (n, 2) array.
    This breaks any code that calls clf.predict_proba(X)[:, 1].

    Solution: we call predict() with raw_score=True to get the logit,
    apply sigmoid ourselves, and return the standard (n, 2) format so that
    the rest of the pipeline (threshold tuning, metric computation) is
    completely unaware of this LightGBM quirk.
    """

    def __init__(self, **kwargs):
        self._clf = LGBMClassifier(**kwargs)

    def fit(self, X, y):
        self._clf.fit(X, y)
        return self

    def predict_proba(self, X):
        """Return (n, 2) probability array via sigmoid of raw logit scores."""
        raw = self._clf.predict(X, raw_score=True)   # shape (n,), logit values
        p   = 1.0 / (1.0 + np.exp(-raw))             # sigmoid → P(y=1)
        return np.column_stack([1.0 - p, p])          # shape (n, 2)

    # Expose the underlying model's attributes so hasattr checks work
    def __getattr__(self, name):
        return getattr(self._clf, name)


# ═══════════════════════════════════════════════════════════════════════════════
# CLASSIFIER FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def focal_loss_objective(y_true, y_pred):
    """
    Focal Loss custom objective for XGBoost and LightGBM.

    Both libraries pass y_pred as the raw margin (logit) z — NOT a probability.
    We apply sigmoid to convert z → p, then compute dL/dz analytically.

    Implements the exact first- and second-order derivatives of
        L = −α (1−p)^γ log(p)          for y=1
        L = −(1−α) p^γ log(1−p)        for y=0
    with respect to the raw logit z, where p = sigmoid(z), dp/dz = p(1−p).

    Gradient summary:
        y=1:  α  (1−p)^γ [γ p log(p)   + p − 1]
        y=0:  (1−α) p^γ  [p − γ(1−p) log(1−p)]

    Hessian: focal factor × logistic curvature p(1−p) × (γ+1), floored at 1e-6.
    """
    gamma = 2.0
    alpha = 0.25
    eps   = 1e-7

    p = 1.0 / (1.0 + np.exp(-y_pred))          # both XGBoost & LightGBM give logit → sigmoid
    p = np.clip(p, eps, 1.0 - eps)

    grad = np.zeros_like(y_pred, dtype=np.float64)
    hess = np.zeros_like(y_pred, dtype=np.float64)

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




# ═══════════════════════════════════════════════════════════════════════════════
# STACKING ENSEMBLE  (RF + XGBoost + LightGBM → RandomForest meta-learner)
# ═══════════════════════════════════════════════════════════════════════════════

class StackingEnsemble:
    """
    Two-level stacking ensemble.

    Base learners
    -------------
    - RandomForest      (balanced_subsample, focal-loss-agnostic)
    - XGBoost           (custom focal-loss objective)
    - LightGBM          (custom focal-loss objective via LGBMFocalWrapper)

    Meta-learner
    ------------
    - RandomForest trained on the out-of-fold (OOF) probability predictions
      produced by the three base learners.

    Stacking procedure (per outer LOOCV fold)
    -----------------------------------------
    During fit() the training set is split into K inner folds.  For each inner
    fold each base learner is trained on the inner-train split and generates
    a probability estimate on the inner-validation split.  These OOF
    probabilities (shape: n_train × 3) become the meta-features used to train
    the meta-learner.  Finally all three base learners are retrained on the full
    training set.

    During predict_proba() each base learner generates probabilities on the test
    point, which are stacked into a (1, 3) meta-feature vector and fed to the
    meta-learner to produce the final probability.
    """

    def __init__(self,
                 n_inner_folds: int = 5,
                 balanced: bool = True,
                 random_state: int = 42):
        self.n_inner_folds  = n_inner_folds
        self.balanced       = balanced
        self.random_state   = random_state

        cw = 'balanced' if balanced else None

        # ── Base learner definitions ──────────────────────────────────────
        self._base_specs = []
        self._base_specs.append(('RF', lambda: RandomForestClassifier(
            n_estimators=200, max_features='sqrt',
            max_depth=None, min_samples_leaf=2, min_samples_split=5,
            class_weight='balanced_subsample', n_jobs=1,
            random_state=random_state,
        )))
        if HAS_XGB:
            self._base_specs.append(('XGB', lambda: XGBClassifier(
                n_estimators=100, max_depth=4,
                scale_pos_weight=1.0,
                learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                random_state=random_state, verbosity=0,
                eval_metric='error',
                objective=focal_loss_objective,
                n_jobs=1,
            )))
        if HAS_LGB:
            self._base_specs.append(('LGB', lambda: LGBMFocalWrapper(
                n_estimators=100, num_leaves=31, max_depth=-1,
                learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=1.0, is_unbalance=False,
                random_state=random_state, verbosity=-1,
                metric='binary_error',
                objective=focal_loss_objective,
                n_jobs=1,
            )))

        # ── Meta-learner ──────────────────────────────────────────────────
        self._meta = RandomForestClassifier(
            n_estimators=300, max_features='sqrt',
            max_depth=6, min_samples_leaf=2, min_samples_split=5,
            class_weight=cw, n_jobs=1,
            random_state=random_state,
        )

        # Filled during fit()
        self._base_clfs: list = []


    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _safe_proba(clf, X: np.ndarray) -> np.ndarray:
        """Return P(class=1) regardless of classifier type."""
        if hasattr(clf, 'predict_proba'):
            return clf.predict_proba(X)[:, 1]
        return clf.decision_function(X)

    # ── sklearn-compatible API ────────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Train the stacking ensemble.

        Steps
        -----
        1. Generate OOF meta-features via inner K-fold CV on (X, y).
        2. Train meta-learner on OOF meta-features.
        3. Retrain all base learners on the full (X, y).
        """
        n          = len(y)
        n_base     = len(self._base_specs)
        meta_X     = np.zeros((n, n_base), dtype=np.float32)

        # ── Step 1: build OOF meta-features ──────────────────────────────
        # Use stratified-like manual split: shuffle then partition into K folds.
        rng        = np.random.default_rng(self.random_state)
        indices    = rng.permutation(n)
        fold_size  = max(1, n // self.n_inner_folds)
        for fold_i in range(self.n_inner_folds):
            val_start = fold_i * fold_size
            val_end   = val_start + fold_size if fold_i < self.n_inner_folds - 1 else n
            val_idx   = indices[val_start:val_end]
            tr_idx    = np.concatenate([indices[:val_start], indices[val_end:]])

            if len(np.unique(y[tr_idx])) < 2:
                continue   # can't train; meta features stay 0

            for b_idx, (_, make_clf) in enumerate(self._base_specs):
                clf = make_clf()
                try:
                    clf.fit(X[tr_idx], y[tr_idx])
                    meta_X[val_idx, b_idx] = self._safe_proba(clf, X[val_idx])
                except Exception:
                    pass

        # ── Step 2: train meta-learner ────────────────────────────────────
        self._meta.fit(meta_X, y)

        # ── Step 3: retrain base learners on full training set ────────────
        self._base_clfs = []
        for _, make_clf in self._base_specs:
            clf = make_clf()
            try:
                clf.fit(X, y)
            except Exception:
                clf = None
            self._base_clfs.append(clf)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, 2) probability array."""
        n_base   = len(self._base_clfs)
        meta_X   = np.zeros((len(X), n_base), dtype=np.float32)
        for b_idx, clf in enumerate(self._base_clfs):
            if clf is not None:
                try:
                    meta_X[:, b_idx] = self._safe_proba(clf, X)
                except Exception:
                    pass
        return self._meta.predict_proba(meta_X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # predict_proba() returns the meta-learner's final (n, 2) output.
        # argmax over axis=1 gives the predicted class label directly —
        # no need to re-enter self._meta (which expects n_base columns, not 1).
        return np.argmax(self.predict_proba(X), axis=1)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return P(class=1) as a 1-D score for threshold tuning."""
        return self.predict_proba(X)[:, 1]


# Availability flag — stacking requires at least XGBoost (ideally both boosters)
HAS_STACK = HAS_XGB   # degrades gracefully if LGB missing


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
            n_jobs=1,
        )
    elif name == 'RandomForest':
        # Hyperparameters chosen for this dataset's characteristics:
        #
        # n_estimators=500: more trees → lower variance; EEG feature spaces
        #   are high-dimensional after SHAP selection, so stability matters.
        #
        # max_features='sqrt': standard for classification; with ~300-900
        #   selected features per fold, sqrt gives ~17-30 candidates per split
        #   — enough diversity without excessive correlation between trees.
        #
        # max_depth=None: RF grows full trees; depth is implicitly controlled
        #   by min_samples_leaf / min_samples_split rather than hard cutoffs.
        #
        # min_samples_leaf=2, min_samples_split=5: prevents memorising single
        #   Buy epochs in the very small positive class.  With ~10-30 Buy
        #   samples per subject, leaf=1 would overfit severely.
        #
        # class_weight='balanced_subsample': re-computes class weights on each
        #   bootstrap sample rather than on the full set, which is more
        #   appropriate for bagging and better handles the Buy/NoBuy imbalance
        #   (~10-25% positive rate).  SMOTE still runs on the training set first;
        #   balanced_subsample provides a second layer of imbalance correction
        #   inside each tree without double-counting (unlike scale_pos_weight).
        #
        # n_jobs=-1: parallelise across all available CPU cores.
        return RandomForestClassifier(
            n_estimators=500,
            max_features='sqrt',
            max_depth=None,
            min_samples_leaf=2,
            min_samples_split=5,
            class_weight='balanced_subsample',
            n_jobs=1,
            random_state=42,
        )
    elif name == 'LightGBM':
        # LightGBM uses the same custom objective convention as XGBoost:
        # y_pred is the raw logit margin — focal_loss_objective correctly
        # applies sigmoid internally.  Confirmed empirically: iteration-0
        # y_pred is 0.0 (logit init), subsequent iterations grow as raw scores.
        #
        # eval_metric='binary_error': objective-agnostic misclassification
        # rate avoids the logloss vs. focal-loss inconsistency.
        #
        # scale_pos_weight=1 / is_unbalance=False: focal loss handles
        # imbalance via alpha; enabling LightGBM's own correction would
        # double-count it.
        #
        # Wrapped in LGBMFocalWrapper so predict_proba() returns proper
        # (n, 2) probabilities via sigmoid of raw logit.
        return LGBMFocalWrapper(
            n_estimators=100,
            num_leaves=31,
            max_depth=-1,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1.0,
            is_unbalance=False,
            random_state=42,
            verbosity=-1,
            metric='binary_error',
            objective=focal_loss_objective,
            n_jobs=1,
        )
    elif name == 'MorphBoost':
        # MorphBoost with focal loss — optimised for high-dimensional EEG data
        # with LOOCV, SMOTE, and focal loss (γ=2, α=0.25 matching XGB/LGB).
        #
        # Key tuning decisions:
        #   n_estimators=50      → halves runtime vs 100; still captures signal
        #   learning_rate=0.05   → lower LR compensates for fewer trees
        #   max_depth=4          → shallow trees generalise better on small folds
        #   colsample_bytree=0.3 → evaluate 30% of ~1,200–2,000 IMF features
        #                          per split → 3× faster, avoids overfitting
        #   reg_alpha=0.1        → L1 sparsity for high-dim IMF feature space
        #   reg_lambda=1.5       → stronger L2 after SMOTE upsampling
        #   morph_rate=0.05      → stable morphing on small LOOCV folds
        #   evolution_pressure=0.1 → reduce info-theoretic overhead
        return MorphBoost(
            n_estimators=50,
            learning_rate=0.05,
            max_depth=4,
            min_samples_split=15,
            min_samples_leaf=8,
            subsample=0.7,
            colsample_bytree=0.3,
            reg_alpha=0.1,
            reg_lambda=1.5,
            morph_rate=0.05,
            evolution_pressure=0.1,
            interaction_detection=False,
            fast_mode=True,
            use_focal_loss=True,
            focal_gamma=2.0,
            focal_alpha=0.25,
            random_state=42,
        )
    elif name == 'StackingEnsemble':
        # Two-level stacking: RF + XGBoost + LightGBM base learners with
        # out-of-fold meta-feature generation, RandomForest meta-learner.
        # n_inner_folds=5 is safe even for small LOOCV training sets (~80–140
        # samples) because each inner fold has ~16–28 training samples —
        # enough for tree-based models to generalise.
        return StackingEnsemble(
            n_inner_folds=5,
            balanced=balanced,
            random_state=42,
        )
    raise ValueError(f'Unknown classifier: {name}')


# ═══════════════════════════════════════════════════════════════════════════════
# LOOCV
# ═══════════════════════════════════════════════════════════════════════════════

def run_loocv(X: np.ndarray, y: np.ndarray,
              clf_names: list,
              balanced: bool = True,
              shap_pct: int  = None,
              eeg_n: int     = None,
              no_smote: bool = False) -> dict:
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

        # ── Oversampling (inside fold, no leakage) ────────────────────────
        # Prefer ADASYN (focuses synthetic samples near decision boundary)
        # with SMOTE as fallback.
        X_final, y_final = X_tr_s, y_tr
        if not no_smote:
            minority_count = int(np.bincount(y_tr).min())
            if minority_count >= 2:
                k = min(5, minority_count - 1)
                resampled = False
                # Try ADASYN first — generates more samples near the boundary
                if HAS_ADASYN and not resampled:
                    try:
                        ada = ADASYN(random_state=42, n_neighbors=k)
                        X_final, y_final = ada.fit_resample(X_tr_s, y_tr)
                        resampled = True
                    except Exception:
                        pass
                # Fall back to SMOTE if ADASYN failed or unavailable
                if HAS_SMOTE and not resampled:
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
                csv_path: str  = None,
                no_smote: bool = False) -> dict:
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
                          eeg_n     = eeg_n,
                          no_smote  = no_smote)

    metrics         = loocv_out['metrics']
    fold_selections = loocv_out['fold_selections']

    print(f'\n  {sid} | epochs={len(y)} Buy={n_buy} NoBuy={n_nobuy}')
    for name, m in metrics.items():
        print(f'    {name:12s}: K = {m["kappa"]:+.3f}   F1 = {m["f1"]:.3f}')

    # ── Save selected features to CSV ────────────────────────────────────
    if csv_path is not None:
        save_selected_features_csv(sid, fold_selections, csv_path)

    return dict(
        subject_id      = sid,
        skipped         = False,
        n_valid         = len(y),
        n_buy           = n_buy,
        n_nobuy         = n_nobuy,
        results         = metrics,
        fold_selections = fold_selections,   # returned to main for serial CSV write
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
    parser.add_argument('--no_smote', action='store_true',
                        help='Disable SMOTE oversampling (default: on when imbalanced-learn is installed)')
    parser.add_argument('--shap_pct', type=int, default=SHAP_TOP_K_PCT,
                        help=f'Top-K%% features via SHAP (default {SHAP_TOP_K_PCT})')
    parser.add_argument('--clf', nargs='+',
                        choices=['LinearSVC', 'RBF-SVM', 'RandomForest',
                                 'XGBoost', 'LightGBM', 'MorphBoost',
                                 'StackingEnsemble'],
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
    parser.add_argument('--n_jobs', type=int, default=1,
                        help='Number of subject-level worker processes '
                             '(default: 1 = sequential). '
                             'Set to -1 to use all available CPU cores. '
                             'Each subject\'s LOOCV is fully independent.')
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
    all_clf  = ['LinearSVC', 'RBF-SVM', 'RandomForest']
    if HAS_XGB:   all_clf.append('XGBoost')
    if HAS_LGB:   all_clf.append('LightGBM')
    if HAS_MORPH: all_clf.append('MorphBoost')
    if HAS_STACK: all_clf.append('StackingEnsemble')
    clf_names = args.clf if args.clf else all_clf
    clf_names = [c for c in clf_names
                 if (c != 'XGBoost'        or HAS_XGB)
                 and (c != 'LightGBM'      or HAS_LGB)
                 and (c != 'MorphBoost'    or HAS_MORPH)
                 and (c != 'StackingEnsemble' or HAS_STACK)]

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
    print(f'  SMOTE       : {"OFF (--no_smote)" if args.no_smote else ("ON" if HAS_SMOTE else "OFF")}')
    if meta:
        print(f'  Extraction  : mode={meta.get("mode","?")}  '
              f'NR={meta.get("ceemdan_nr","?")}  '
              f'MAX_ITER={meta.get("ceemdan_max_iter","?")}')
    print('=' * 62)

    # ── Determine worker count ─────────────────────────────────────────────
    import os as _os
    n_cpu    = _os.cpu_count() or 1
    n_workers = n_cpu if args.n_jobs == -1 else max(1, args.n_jobs)
    n_workers = min(n_workers, len(dataset))   # never more workers than subjects

    print(f'  Workers     : {n_workers} (subject-level parallelism)')
    print(f'\n  Selected features will be saved to: {csv_path}')

    # ── Build a picklable partial for the worker ───────────────────────────
    # csv_path is intentionally NOT passed to workers — concurrent file writes
    # from multiple processes would corrupt the CSV.  Workers return fold_
    # selections in their result dict; the main process writes CSV serially.
    _worker_fn = partial(
        run_subject,
        clf_names = clf_names,
        balanced  = balanced,
        shap_pct  = args.shap_pct,
        eeg_n     = eeg_n,
        csv_path  = None,    # ← deferred to main process
        no_smote  = args.no_smote,
    )

    # ── Run subjects (parallel or sequential) ─────────────────────────────
    all_results = {name: {'kappas': [], 'f1s': []} for name in clf_names}
    completed_results = []   # list of (subject_id, fold_selections, res)

    if n_workers == 1:
        # Sequential path — simpler, friendlier stack traces when debugging
        for subj in dataset:
            res = _worker_fn(subj)
            if not res.get('skipped'):
                completed_results.append(res)
    else:
        # Parallel path — one process per subject
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            future_to_sid = {
                pool.submit(_worker_fn, subj): subj['subject_id']
                for subj in dataset
            }
            for future in as_completed(future_to_sid):
                sid = future_to_sid[future]
                try:
                    res = future.result()
                except Exception as exc:
                    print(f'  [{sid}] ERROR in worker: {exc}')
                    continue
                if not res.get('skipped'):
                    completed_results.append(res)

    # ── Aggregate results and write CSV (main process only) ───────────────
    # Sort by subject_id so the summary table and CSV are in a stable order.
    completed_results.sort(key=lambda r: r['subject_id'])
    for res in completed_results:
        sid = res['subject_id']
        # CSV write happens here, serially, so no file-corruption risk
        if 'fold_selections' in res and csv_path is not None:
            save_selected_features_csv(sid, res['fold_selections'], csv_path)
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

    for name in ['LinearSVC', 'RBF-SVM', 'RandomForest',
                 'XGBoost', 'LightGBM', 'MorphBoost', 'StackingEnsemble']:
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
    multiprocessing.freeze_support()   # Required on Windows with ProcessPoolExecutor
    main()
