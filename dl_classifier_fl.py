"""
dl_classifier.py
================
Deep Learning classifiers for neuromarketing buy/no-buy prediction.

Loads the same pre-extracted .npy features as classifier.py and runs:
  • 1D-CNN  – treats the 1368-dim feature vector as a 1D signal
  • MLP     – deep feed-forward with heavy regularisation
  • Attention – self-attention over feature groups for interpretability

Uses the same LOOCV protocol and metrics as classifier.py for fair comparison.

Run
---
    python dl_classifier.py --features_dir features/
    python dl_classifier.py --features_dir features/ --model CNN1D
    python dl_classifier.py --features_dir features/ --model MLP Attention
    python dl_classifier.py --features_dir features/ --shap_pct 25
    python dl_classifier.py --features_dir features/ --epochs 100 --lr 0.001
"""

import os, glob, json, argparse, warnings
import numpy as np

warnings.filterwarnings('ignore')

# ── PyTorch ────────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ── Scikit-learn (same as classifier.py) ───────────────────────────────────────
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    cohen_kappa_score, f1_score,
    accuracy_score, precision_score, recall_score, confusion_matrix,
)

# ── Optional dependencies ──────────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

# ── Reuse feature selection from classifier.py ─────────────────────────────────
from classifier import shap_feature_selection, load_features, load_meta

# ─────────────────────────────────────────────────────────────────────────────
# DEFAULTS
# ─────────────────────────────────────────────────────────────────────────────
SHAP_TOP_K_PCT = 25
DEFAULT_EPOCHS = 150
DEFAULT_LR     = 1e-3
DEFAULT_WD     = 1e-4
PATIENCE       = 15
SEED           = 42


# ═══════════════════════════════════════════════════════════════════════════════
# DEVICE SETUP
# ═══════════════════════════════════════════════════════════════════════════════

def get_device():
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    # MPS for Apple Silicon
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURES
# ═══════════════════════════════════════════════════════════════════════════════

class CNN1D(nn.Module):
    """
    1D Convolutional Network.

    Treats the flat feature vector as a 1D signal with 1 channel.
    Features have natural locality: they're grouped by [channel × IMF × feature_type],
    so adjacent features come from related brain signals.

    Architecture:
        Conv1d(16, k=7) → BN → ReLU → Dropout → MaxPool
        Conv1d(32, k=5) → BN → ReLU → Dropout → MaxPool
        Conv1d(64, k=3) → BN → ReLU → Dropout
        → Global Average Pool → Dense(64) → Dense(1)

    ~15K parameters — small enough for per-subject LOOCV with ~112 samples.
    """

    def __init__(self, input_dim: int, dropout: float = 0.4):
        super().__init__()

        self.conv_blocks = nn.Sequential(
            # Block 1
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=4, stride=4),

            # Block 2
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=4, stride=4),

            # Block 3
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Global Average Pooling → collapses spatial dim
        self.gap = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, input_dim) → (batch, 1, input_dim)
        x = x.unsqueeze(1)
        x = self.conv_blocks(x)
        x = self.gap(x).squeeze(-1)      # (batch, 64)
        return self.classifier(x)         # (batch, 1)


class MLPNet(nn.Module):
    """
    Deep MLP with aggressive regularisation.

    Architecture:
        Dense(256) → BN → ReLU → Dropout(0.5)
        Dense(128) → BN → ReLU → Dropout(0.4)
        Dense(64)  → BN → ReLU → Dropout(0.3)
        Dense(1)

    Heavy dropout compensates for the small sample size.
    BatchNorm stabilises training with full-batch gradient updates.
    """

    def __init__(self, input_dim: int, dropout: float = 0.5):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.8),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),

            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


class AttentionNet(nn.Module):
    """
    Temporal Attention Network for feature group importance.

    Reshapes the 1368-dim vector into groups (e.g. 9 features per IMF per channel),
    applies multi-head self-attention to learn which feature groups matter most,
    then classifies. Provides interpretability similar to SHAP but learned end-to-end.

    Architecture:
        Reshape → Linear projection (group_dim → 64)
        → Multi-head Self-Attention (2 heads, 1 layer)
        → Weighted average (attention pooling)
        → Dense(64) → Dense(1)
    """

    def __init__(self, input_dim: int, group_size: int = 9,
                 d_model: int = 64, n_heads: int = 2, dropout: float = 0.3):
        super().__init__()

        # If input_dim isn't divisible by group_size, pad to nearest multiple
        self.group_size = group_size
        self.n_groups   = (input_dim + group_size - 1) // group_size
        self.padded_dim = self.n_groups * group_size

        self.input_proj = nn.Sequential(
            nn.Linear(group_size, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Learnable positional encoding for feature groups
        self.pos_encoding = nn.Parameter(
            torch.randn(1, self.n_groups, d_model) * 0.02
        )

        # Self-attention layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation='relu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        # Attention pooling: learn which groups to attend to
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        batch_size = x.size(0)

        # Pad input if necessary
        if x.size(1) < self.padded_dim:
            pad = torch.zeros(batch_size, self.padded_dim - x.size(1),
                              device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)

        # Reshape into groups: (batch, n_groups, group_size)
        x = x.view(batch_size, self.n_groups, self.group_size)

        # Project each group
        x = self.input_proj(x)  # (batch, n_groups, d_model)
        x = x + self.pos_encoding

        # Self-attention
        x = self.transformer(x)  # (batch, n_groups, d_model)

        # Attention-weighted pooling
        attn_weights = torch.softmax(self.attn_pool(x), dim=1)  # (batch, n_groups, 1)
        x = (x * attn_weights).sum(dim=1)  # (batch, d_model)

        return self.classifier(x)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    'CNN1D':     CNN1D,
    'MLP':       MLPNet,
    'Attention': AttentionNet,
}


def _make_dl_model(name: str, input_dim: int, device: torch.device) -> nn.Module:
    """Create and move a model to the target device."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f'Unknown DL model: {name}. '
                         f'Available: {list(MODEL_REGISTRY.keys())}')
    model = MODEL_REGISTRY[name](input_dim=input_dim)
    return model.to(device)


class FocalLossWithLogits(nn.Module):
    """
    Focal Loss for binary classification with logits.
    Down-weights easy examples and focuses training on hard negatives/positives.
    """
    def __init__(self, gamma: float = 2.0, pos_weight: torch.Tensor = None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none', pos_weight=self.pos_weight
        )
        
        focal_weight = (1 - pt) ** self.gamma
        loss = focal_weight * bce_loss
        return loss.mean()


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING LOOP (single fold)
# ═══════════════════════════════════════════════════════════════════════════════

def train_one_fold(model: nn.Module,
                   X_train: np.ndarray, y_train: np.ndarray,
                   device: torch.device,
                   epochs: int = DEFAULT_EPOCHS,
                   lr: float = DEFAULT_LR,
                   weight_decay: float = DEFAULT_WD,
                   patience: int = PATIENCE,
                   use_focal: bool = False):
    """
    Train a model on the training fold with weighted BCE loss.

    Uses full-batch training (dataset is small), Adam optimiser,
    and early stopping on training loss (no val set in LOOCV).
    """
    model.train()

    # Class weights for imbalanced data
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)

    # Convert to tensors
    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(device)

    if use_focal:
        criterion = FocalLossWithLogits(gamma=2.0, pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss   = float('inf')
    wait        = 0
    best_state  = None

    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(X_t)
        loss   = criterion(logits, y_t)
        loss.backward()
        optimizer.step()
        scheduler.step()

        current_loss = loss.item()
        if current_loss < best_loss - 1e-5:
            best_loss  = current_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait       = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

def predict_one(model: nn.Module, X_test: np.ndarray,
                device: torch.device) -> float:
    """Predict a single sample (LOOCV test fold) probability."""
    model.eval()
    with torch.no_grad():
        X_t   = torch.tensor(X_test, dtype=torch.float32).to(device)
        logit = model(X_t)
        prob  = torch.sigmoid(logit).item()
    return prob


def find_best_threshold(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, device: torch.device) -> float:
    """Find threshold that maximizes F1 score on training data."""
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
        logits = model(X_t)
        probs = torch.sigmoid(logits).cpu().numpy().squeeze(-1)
        if probs.ndim == 0:
            probs = np.expand_dims(probs, 0)
    
    best_thresh = 0.5
    best_f1 = 0.0
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(y_train, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
    return float(best_thresh)


# ═══════════════════════════════════════════════════════════════════════════════
# LOOCV  (mirrors classifier.py exactly)
# ═══════════════════════════════════════════════════════════════════════════════

def run_loocv_dl(X: np.ndarray, y: np.ndarray,
                 model_names: list,
                 shap_pct: int = None,
                 epochs: int = DEFAULT_EPOCHS,
                 lr: float = DEFAULT_LR,
                 weight_decay: float = DEFAULT_WD,
                 tune_threshold: bool = False,
                 use_focal: bool = False,
                 device: torch.device = None) -> dict:
    """
    Leave-One-Epoch-Out Cross-Validation for deep learning models.

    Per fold (identical to classifier.py):
      1. SHAP feature selection on train set only
      2. StandardScaler (fit on train)
      3. SMOTE oversampling on train set (if available)
      4. Train fresh DL model + predict
    """
    if device is None:
        device = get_device()

    n           = len(y)
    predictions = {name: np.zeros(n, dtype=int) for name in model_names}

    for test_idx in range(n):
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        X_tr, y_tr = X[mask], y[mask]
        X_te       = X[[test_idx]]
        majority   = int(np.bincount(y_tr).argmax()) if len(y_tr) else 0

        if len(np.unique(y_tr)) < 2:
            for name in model_names:
                predictions[name][test_idx] = majority
            continue

        # ── Feature selection (train set only) ──────────────────────────
        sel      = shap_feature_selection(X_tr, y_tr, top_k_pct=shap_pct)
        X_tr_sel = X_tr[:, sel]
        X_te_sel = X_te[:, sel]

        # ── Normalise ────────────────────────────────────────────────────
        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr_sel)
        X_te_s = sc.transform(X_te_sel)

        # ── SMOTE (inside fold, no leakage) ──────────────────────────────
        X_final, y_final = X_tr_s, y_tr
        if HAS_SMOTE:
            minority_count = int(np.bincount(y_tr).min())
            if minority_count >= 2:
                k = min(5, minority_count - 1)
                try:
                    sm = SMOTE(random_state=SEED, k_neighbors=k)
                    X_final, y_final = sm.fit_resample(X_tr_s, y_tr)
                except Exception:
                    pass

        # ── Train & predict with each DL model ──────────────────────────
        input_dim = X_final.shape[1]
        for name in model_names:
            try:
                # Seed for reproducibility within each fold
                torch.manual_seed(SEED + test_idx)
                np.random.seed(SEED + test_idx)

                model = _make_dl_model(name, input_dim, device)
                model = train_one_fold(
                    model, X_final, y_final, device,
                    epochs=epochs, lr=lr, weight_decay=weight_decay,
                    use_focal=use_focal,
                )
                
                if tune_threshold:
                    thresh = find_best_threshold(model, X_tr_s, y_tr, device)
                else:
                    thresh = 0.5
                    
                prob = predict_one(model, X_te_s, device)
                predictions[name][test_idx] = int(prob >= thresh)

                # Free GPU memory
                del model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

            except Exception as e:
                predictions[name][test_idx] = majority

    # ── Compute metrics ──────────────────────────────────────────────────
    if len(np.unique(y)) < 2:
        return {
            name: dict(kappa=0.0, f1=0.0, accuracy=0.0,
                       precision=0.0, recall=0.0, specificity=0.0)
            for name in model_names
        }

    results = {}
    for name in model_names:
        preds = predictions[name]
        cm    = confusion_matrix(y, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        results[name] = dict(
            kappa       = cohen_kappa_score(y, preds),
            f1          = f1_score(y, preds, zero_division=0),
            accuracy    = accuracy_score(y, preds),
            precision   = precision_score(y, preds, zero_division=0),
            recall      = recall_score(y, preds, zero_division=0),
            specificity = specificity,
        )
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# PER-SUBJECT RUNNER
# ═══════════════════════════════════════════════════════════════════════════════

def run_subject_dl(subject_data: dict,
                   model_names: list,
                   shap_pct: int = None,
                   epochs: int = DEFAULT_EPOCHS,
                   lr: float = DEFAULT_LR,
                   weight_decay: float = DEFAULT_WD,
                   tune_threshold: bool = False,
                   use_focal: bool = False,
                   device: torch.device = None) -> dict:
    """
    Run LOOCV for one subject using DL models.

    Parameters
    ----------
    subject_data : {'subject_id', 'X', 'y'}
    model_names  : list of model names to evaluate
    shap_pct     : top-K% for SHAP feature selection (None = use default)
    epochs       : max training epochs per fold
    lr           : learning rate
    weight_decay : L2 regularisation weight
    tune_threshold : whether to tune classification threshold per fold
    use_focal    : whether to use Focal Loss instead of BCE
    device       : torch device
    """
    sid = subject_data['subject_id']
    X   = subject_data['X'].astype(np.float32)
    y   = subject_data['y'].astype(int)

    if len(y) < 5:
        print(f'  [{sid}] SKIP - only {len(y)} valid epochs')
        return dict(subject_id=sid, skipped=True)

    n_buy   = int(y.sum())
    n_nobuy = len(y) - n_buy

    results = run_loocv_dl(
        X, y,
        model_names  = model_names,
        shap_pct     = shap_pct,
        epochs       = epochs,
        lr           = lr,
        weight_decay = weight_decay,
        tune_threshold = tune_threshold,
        use_focal    = use_focal,
        device       = device,
    )

    print(f'\n  {sid} | epochs={len(y)} Buy={n_buy} NoBuy={n_nobuy}')
    for name, m in results.items():
        print(
            f'    {name:12s}: '
            f'Acc={m["accuracy"]:.3f}  '
            f'Kappa={m["kappa"]:+.3f}  '
            f'F1={m["f1"]:.3f}  '
            f'Prec={m["precision"]:.3f}  '
            f'Rec={m["recall"]:.3f}  '
            f'Spec={m["specificity"]:.3f}'
        )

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
        description='Deep Learning classifiers for neuromarketing (LOOCV)',
    )
    parser.add_argument('--features_dir', required=True,
                        help='Folder with SXX_X.npy, SXX_y.npy, subjects.txt')
    parser.add_argument('--model', nargs='+',
                        choices=list(MODEL_REGISTRY.keys()),
                        default=None,
                        help='Models to run (default: all)')
    parser.add_argument('--shap_pct', type=int, default=SHAP_TOP_K_PCT,
                        help=f'Top-K%% features via SHAP (default {SHAP_TOP_K_PCT})')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS,
                        help=f'Max training epochs per fold (default {DEFAULT_EPOCHS})')
    parser.add_argument('--lr', type=float, default=DEFAULT_LR,
                        help=f'Learning rate (default {DEFAULT_LR})')
    parser.add_argument('--wd', type=float, default=DEFAULT_WD,
                        help=f'Weight decay / L2 (default {DEFAULT_WD})')
    parser.add_argument('--seed', type=int, default=SEED,
                        help=f'Random seed (default {SEED})')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU even if GPU is available')
    parser.add_argument('--tune_threshold', action='store_true',
                        help='Tune classification threshold per fold to maximize F1')
    parser.add_argument('--focal_loss', action='store_true',
                        help='Use Focal Loss instead of BCE')
    args = parser.parse_args()

    # ── Reproducibility ───────────────────────────────────────────────────
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device      = torch.device('cpu') if args.cpu else get_device()
    model_names = args.model if args.model else list(MODEL_REGISTRY.keys())

    # ── Load features ─────────────────────────────────────────────────────
    print('\nLoading features from:', args.features_dir)
    dataset = load_features(args.features_dir)
    meta    = load_meta(args.features_dir)

    if not dataset:
        print('ERROR: no feature files found. Run feature_extraction.py first.')
        return

    feat_dim = dataset[0]['X'].shape[1]

    print('=' * 70)
    print('  Deep Learning Classifier — Neuromarketing')
    print('=' * 70)
    print(f'  Subjects     : {len(dataset)}')
    print(f'  Feature dim  : {feat_dim}')
    print(f'  Models       : {", ".join(model_names)}')
    print(f'  SHAP top-K%  : {args.shap_pct}  '
          f'{"(SHAP)" if HAS_SHAP and HAS_XGB else "(Wilcoxon fallback)"}')
    print(f'  SMOTE        : {"ON" if HAS_SMOTE else "OFF"}')
    print(f'  Max epochs   : {args.epochs}')
    print(f'  Learning rate: {args.lr}')
    print(f'  Weight decay : {args.wd}')
    print(f'  Early stop   : patience={PATIENCE}')
    print(f'  Device       : {device}')
    print(f'  Tune Thresh  : {args.tune_threshold}')
    print(f'  Focal Loss   : {args.focal_loss}')
    print(f'  Seed         : {seed}')
    if meta:
        print(f'  Features     : {meta.get("feature_type", "?")}')
    print('=' * 70)

    # ── Run per subject ───────────────────────────────────────────────────
    all_results = {
        name: {'kappas': [], 'f1s': [], 'accs': [],
               'precs': [], 'recs': [], 'specs': []}
        for name in model_names
    }

    for subj in dataset:
        res = run_subject_dl(
            subj,
            model_names  = model_names,
            shap_pct     = args.shap_pct,
            epochs       = args.epochs,
            lr           = args.lr,
            weight_decay = args.wd,
            tune_threshold = args.tune_threshold,
            use_focal    = args.focal_loss,
            device       = device,
        )
        if res.get('skipped'):
            continue
        for name, m in res['results'].items():
            all_results[name]['kappas'].append(m['kappa'])
            all_results[name]['f1s'].append(m['f1'])
            all_results[name]['accs'].append(m['accuracy'])
            all_results[name]['precs'].append(m['precision'])
            all_results[name]['recs'].append(m['recall'])
            all_results[name]['specs'].append(m['specificity'])

    # ── Summary table ─────────────────────────────────────────────────────
    n_subjects = len(all_results[model_names[0]]['kappas']) if model_names else 0
    W = 94

    print(f'\n{"=" * W}')
    print(f'  DEEP LEARNING RESULTS  ({n_subjects} subjects)')
    print(f'{"=" * W}')
    hdr = (f'  {"Model":12s} | {"Accuracy":>8} | {"Kappa":>9} '
           f'| {"F1":>8} | {"Precision":>9} | {"Recall":>8} | {"Specificity":>11}')
    print(hdr)
    sep = f'  {"-"*12}-+-{"-"*8}-+-{"-"*9}-+-{"-"*8}-+-{"-"*9}-+-{"-"*8}-+-{"-"*11}'
    print(sep)

    for name in model_names:
        if not all_results[name]['kappas']:
            continue
        d   = all_results[name]
        mac = np.mean(d['accs']);   sac = np.std(d['accs'])
        mk  = np.mean(d['kappas']); sk  = np.std(d['kappas'])
        mf  = np.mean(d['f1s']);    sf  = np.std(d['f1s'])
        mp  = np.mean(d['precs']);  sp  = np.std(d['precs'])
        mr  = np.mean(d['recs']);   sr  = np.std(d['recs'])
        ms  = np.mean(d['specs']);  ss  = np.std(d['specs'])
        print(
            f'  {name:12s} | '
            f'{mac:.3f}+/-{sac:.3f} | '
            f'{mk:+.3f}+/-{sk:.3f} | '
            f'{mf:.3f}+/-{sf:.3f} | '
            f'{mp:.3f}+/-{sp:.3f} | '
            f'{mr:.3f}+/-{sr:.3f} | '
            f'{ms:.3f}+/-{ss:.3f}'
        )

    print(sep)
    print(f'  {"Paper ref":12s} | {"---":>8} | {0.350:>+9.3f} | '
          f'{0.540:>8.3f} | {"---":>9} | {"---":>8} | {"---":>11}')
    print('=' * W)


if __name__ == '__main__':
    main()
