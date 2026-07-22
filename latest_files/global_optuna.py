import optuna
import numpy as np
import argparse
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score

# Import logic from your existing classifier
from classifier_imf_ablation import (
    load_features, 
    get_imf_columns, 
    mrmr_feature_selection, 
    StackingEnsemble,
    find_optimal_threshold
)

def main():
    print("Loading dataset...")
    dataset = load_features('features_v2_combined')
    k = 7
    n_mrmr = 100
    
    cols_k = get_imf_columns(k)
    
    # Pool all subjects together
    X_pool = np.concatenate([s['X'][:, cols_k] for s in dataset], axis=0).astype(np.float32)
    y_pool = np.concatenate([s['y'] for s in dataset], axis=0).astype(int)
    
    print(f"Selecting top {n_mrmr} features globally with mRMR...")
    selected = mrmr_feature_selection(X_pool, y_pool, n_select=n_mrmr)
    X_sel = X_pool[:, selected]
    
    counts = np.bincount(y_pool)
    spw = float(counts[0]) / float(counts[1]) if counts[1] > 0 else 1.0

    print("Starting Optuna global hyperparameter tuning (this will take a few minutes)...")
    
    def objective(trial):
        hp = dict(
            rf_n_est       = trial.suggest_int('rf_n_est',    100, 600, step=100),
            rf_max_depth   = trial.suggest_categorical('rf_max_depth', [None, 8, 16, 24]),
            rf_min_leaf    = trial.suggest_int('rf_min_leaf',  1,  5),
            gb_n_est       = trial.suggest_int('gb_n_est',    100, 400, step=100),
            gb_lr          = trial.suggest_float('gb_lr',     0.01, 0.2, log=True),
            gb_max_depth   = trial.suggest_int('gb_max_depth', 2,  6),
            gb_subsample   = trial.suggest_float('gb_subsample', 0.6, 1.0),
            xgb_n_est      = trial.suggest_int('xgb_n_est',  100, 400, step=100),
            xgb_lr         = trial.suggest_float('xgb_lr',   0.01, 0.2, log=True),
            xgb_max_depth  = trial.suggest_int('xgb_max_depth', 2, 6),
            xgb_subsample  = trial.suggest_float('xgb_subsample', 0.6, 1.0),
            xgb_colsample  = trial.suggest_float('xgb_colsample', 0.6, 1.0),
        )
        
        # 5-Fold cross validation
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = []
        for tr_idx, val_idx in skf.split(X_sel, y_pool):
            X_tr, X_val = X_sel[tr_idx], X_sel[val_idx]
            y_tr, y_val = y_pool[tr_idx], y_pool[val_idx]
            
            # Scale
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            
            # SMOTE
            sm = SMOTE(random_state=42)
            X_tr_res, y_tr_res = sm.fit_resample(X_tr_s, y_tr)
            
            # Train
            clf = StackingEnsemble(
                n_inner_folds=3, 
                random_state=42, 
                scale_pos_weight=spw, 
                hp=hp
            )
            clf.fit(X_tr_res, y_tr_res)
            
            # Optimal threshold
            oof_prob = clf.oof_proba_[:len(y_tr)]
            thresh = find_optimal_threshold(y_tr, oof_prob)
            
            # Evaluate F1
            y_hat = (clf.predict_proba(X_val_s)[:, 1] >= thresh).astype(int)
            scores.append(f1_score(y_val, y_hat, zero_division=0))
            
        return np.mean(scores)

    # Save to a local database so results are never lost!
    study = optuna.create_study(direction='maximize', storage='sqlite:///optuna_global.db', study_name='global_tuning', load_if_exists=True)
    # Run for 50 trials using all CPU cores
    study.optimize(objective, n_trials=50, show_progress_bar=True, n_jobs=-1)
    
    print("\n" + "="*50)
    print("GLOBAL TUNING COMPLETE!")
    print("="*50)
    print("\nCopy and paste this dictionary into classifier_imf_ablation.py:\n")
    print("global_best_hp = {")
    for k, v in study.best_params.items():
        if isinstance(v, str):
            print(f"    '{k}': '{v}',")
        else:
            print(f"    '{k}': {v},")
    print("}")
    print("\n" + "="*50)

if __name__ == '__main__':
    main()
