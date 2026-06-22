import os, argparse, warnings, gc
import numpy as np
import torch

warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    cohen_kappa_score, f1_score,
    accuracy_score, precision_score, recall_score, confusion_matrix,
)

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

from classifier import load_features, load_meta
from pytorch_tabnet.tab_model import TabNetClassifier
from pytorch_tabnet.pretraining import TabNetPretrainer

def run_loocv_tabnet(X: np.ndarray, y: np.ndarray,
                     epochs: int = 100,
                     pretrain_epochs: int = 50,
                     use_pretrain: bool = True,
                     seed: int = 42) -> dict:
    """
    Leave-One-Epoch-Out Cross-Validation using Google's TabNet.
    
    1. StandardScaler (fit on train, applied to test)
    2. SMOTE oversampling on train set
    3. (Optional) Unsupervised pretraining with TabNetPretrainer
    4. Train TabNetClassifier + predict
    """
    n = len(y)
    predictions = np.zeros(n, dtype=int)

    for test_idx in range(n):
        mask = np.ones(n, dtype=bool)
        mask[test_idx] = False
        X_tr, y_tr = X[mask], y[mask]
        X_te       = X[[test_idx]]
        majority   = int(np.bincount(y_tr).argmax()) if len(y_tr) else 0

        if len(np.unique(y_tr)) < 2:
            predictions[test_idx] = majority
            continue

        # Normalise
        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        # SMOTE
        X_final, y_final = X_tr_s, y_tr
        if HAS_SMOTE:
            minority_count = int(np.bincount(y_tr).min())
            if minority_count >= 2:
                k = min(5, minority_count - 1)
                try:
                    sm = SMOTE(random_state=seed, k_neighbors=k)
                    X_final, y_final = sm.fit_resample(X_tr_s, y_tr)
                except Exception:
                    pass

        # Determine suitable batch sizes
        ds_size = len(X_final)
        v_batch = min(16, max(1, ds_size // 4))
        b_size  = min(128, max(v_batch, ds_size // 2))

        # Unsupervised Pretraining
        unsupervised_model = None
        if use_pretrain and pretrain_epochs > 0:
            unsupervised_model = TabNetPretrainer(
                optimizer_fn=torch.optim.Adam,
                optimizer_params=dict(lr=2e-2),
                mask_type='entmax',
                verbose=0,
                seed=seed + test_idx
            )
            # We pretrain on the resampled training features
            unsupervised_model.fit(
                X_train=X_final,
                eval_set=[X_final],
                max_epochs=pretrain_epochs,
                patience=pretrain_epochs, # disable early stopping
                pretraining_ratio=0.8,
                batch_size=b_size,
                virtual_batch_size=v_batch
            )

        # Classifier
        clf = TabNetClassifier(
            optimizer_fn=torch.optim.Adam,
            optimizer_params=dict(lr=2e-2),
            scheduler_params={"step_size": 20, "gamma": 0.9},
            scheduler_fn=torch.optim.lr_scheduler.StepLR,
            mask_type='entmax',
            verbose=0,
            seed=seed + test_idx
        )

        clf.fit(
            X_train=X_final, y_train=y_final,
            eval_set=[(X_final, y_final)],
            eval_metric=['auc'],
            max_epochs=epochs,
            patience=epochs, # disable early stopping as it's LOOCV without a valid set
            from_unsupervised=unsupervised_model,
            batch_size=b_size,
            virtual_batch_size=v_batch
        )

        # Predict
        pred = clf.predict(X_te_s)
        predictions[test_idx] = int(pred[0])

    # Compute metrics
    if len(np.unique(y)) < 2:
        return dict(kappa=0.0, f1=0.0, accuracy=0.0, precision=0.0, recall=0.0, specificity=0.0)

    cm = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return dict(
        kappa=cohen_kappa_score(y, predictions),
        f1=f1_score(y, predictions, zero_division=0),
        accuracy=accuracy_score(y, predictions),
        precision=precision_score(y, predictions, zero_division=0),
        recall=recall_score(y, predictions, zero_division=0),
        specificity=specificity,
    )


def main():
    parser = argparse.ArgumentParser(description='TabNet classifier for neuromarketing')
    parser.add_argument('--features_dir', required=True, help='Folder with SXX_X.npy, etc.')
    parser.add_argument('--epochs', type=int, default=100, help='Max training epochs')
    parser.add_argument('--pretrain_epochs', type=int, default=50, help='Pretraining epochs')
    parser.add_argument('--no_pretrain', action='store_true', help='Disable unsupervised pretraining')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--subject', type=str, default=None, help='Run on a specific subject')
    args = parser.parse_args()

    print('\nLoading features from:', args.features_dir)
    dataset = load_features(args.features_dir)
    if not dataset:
        print('ERROR: no feature files found.')
        return

    print('=' * 70)
    print('  TabNet Classifier (Google) — Neuromarketing')
    print('=' * 70)
    print(f'  Subjects       : {len(dataset)}')
    print(f'  Pretraining    : {"OFF" if args.no_pretrain else "ON"} ({args.pretrain_epochs} epochs)')
    print(f'  Fine-tune ep   : {args.epochs}')
    print(f'  SMOTE          : {"ON" if HAS_SMOTE else "OFF"}')
    print('=' * 70)

    kappas, f1s, accs, precs, recs, specs = [], [], [], [], [], []

    for subj in dataset:
        sid = subj['subject_id']
        if args.subject and sid != args.subject:
            continue
            
        X = subj['X'].astype(np.float32)
        y = subj['y'].astype(int)

        if len(y) < 5:
            print(f'  [{sid}] SKIP - only {len(y)} valid epochs')
            continue

        n_buy = int(y.sum())
        n_nobuy = len(y) - n_buy

        print(f'\n  {sid} | epochs={len(y)} Buy={n_buy} NoBuy={n_nobuy}')
        
        metrics = run_loocv_tabnet(
            X, y,
            epochs=args.epochs,
            pretrain_epochs=args.pretrain_epochs,
            use_pretrain=not args.no_pretrain,
            seed=args.seed
        )

        kappas.append(metrics['kappa'])
        f1s.append(metrics['f1'])
        accs.append(metrics['accuracy'])
        precs.append(metrics['precision'])
        recs.append(metrics['recall'])
        specs.append(metrics['specificity'])

        print(
            f'    TabNet      : '
            f'Acc={metrics["accuracy"]:.3f}  '
            f'Kappa={metrics["kappa"]:+.3f}  '
            f'F1={metrics["f1"]:.3f}  '
            f'Prec={metrics["precision"]:.3f}  '
            f'Rec={metrics["recall"]:.3f}  '
            f'Spec={metrics["specificity"]:.3f}'
        )
        
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if kappas:
        print(f'\n{"=" * 70}')
        print(f'  TABNET OVERALL RESULTS  ({len(kappas)} subjects)')
        print(f'{"=" * 70}')
        print(
            f'  Acc   : {np.mean(accs):.3f} +/- {np.std(accs):.3f}\n'
            f'  Kappa : {np.mean(kappas):+.3f} +/- {np.std(kappas):.3f}\n'
            f'  F1    : {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}\n'
            f'  Prec  : {np.mean(precs):.3f} +/- {np.std(precs):.3f}\n'
            f'  Rec   : {np.mean(recs):.3f} +/- {np.std(recs):.3f}\n'
            f'  Spec  : {np.mean(specs):.3f} +/- {np.std(specs):.3f}'
        )
        print('=' * 70)


if __name__ == '__main__':
    main()
