"""
Experiment I-Fatigue: Comprehensive Fatigue Model Evaluation
==============================================================
2 Algorithms × 3 CV Methods × 2 Calibration = 12 configs

Algorithms: XGBoost, LightGBM
CV Methods: Stratified 10-Fold, StratifiedGroupKFold, LOSO
Calibration: None, 30s per-subject

All models tuned with Optuna (GroupKFold objective, accuracy).
Dataset: SEED-VIG (34,362 samples, 21 subjects)

Author: EEG Research Project
Date: 2026-08-01
"""

import os
import sys
import time
import json
import logging
import warnings
import numpy as np
import optuna

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedKFold, StratifiedGroupKFold, LeaveOneGroupOut
)
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, balanced_accuracy_score
)
import joblib

warnings.filterwarnings('ignore')

optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_i_fatigue.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


# =====================================================================
# UTILITIES
# =====================================================================

def calibrate_features(X, subjects, n_calib=14):
    """Per-subject calibration: subtract baseline means."""
    X_cal = np.copy(X)
    mask = np.ones(len(X), dtype=bool)
    for subj in np.unique(subjects):
        idx = np.where(subjects == subj)[0]
        nc = min(n_calib, max(1, len(idx) // 3))
        baseline = np.mean(X[idx[:nc]], axis=0)
        X_cal[idx] = X[idx] - baseline
        mask[idx[:nc]] = False
    return X_cal, mask


def evaluate_cv(pipe, X, y, subjects, cv_method, calibrate=False, n_calib=14):
    """Evaluate a pipeline with a specific CV method."""
    if cv_method == '10fold':
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        splits = list(cv.split(X, y))
    elif cv_method == 'groupkfold':
        n_subj = len(np.unique(subjects))
        cv = StratifiedGroupKFold(n_splits=min(10, n_subj), shuffle=True, random_state=42)
        splits = list(cv.split(X, y, groups=subjects))
    elif cv_method == 'loso':
        cv = LeaveOneGroupOut()
        splits = list(cv.split(X, y, groups=subjects))
    else:
        raise ValueError(f"Unknown CV: {cv_method}")

    accs, f1s = [], []
    all_true, all_pred = [], []

    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        X_tr, y_tr, s_tr = X[train_idx], y[train_idx], subjects[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        s_te = subjects[test_idx]

        if calibrate:
            X_tr_c, tr_mask = calibrate_features(X_tr, s_tr, n_calib)
            X_tr, y_tr = X_tr_c[tr_mask], y_tr[tr_mask]
            s_tr = s_tr[tr_mask]
            X_te_c, te_mask = calibrate_features(X_te, s_te, n_calib)
            X_te, y_te = X_te_c[te_mask], y_te[te_mask]

        if len(y_te) == 0:
            continue

        p = clone(pipe)
        p.fit(X_tr, y_tr)
        yp = p.predict(X_te)

        accs.append(accuracy_score(y_te, yp))
        f1s.append(f1_score(y_te, yp, average='macro', zero_division=0))
        all_true.extend(y_te)
        all_pred.extend(yp)

        if cv_method == 'loso' and (fold_idx + 1) % 7 == 0:
            logger.info(f"      LOSO progress: {fold_idx+1}/{len(splits)}")

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    cm = confusion_matrix(all_true, all_pred)
    alert_recall = cm[0, 0] / cm[0].sum() if cm[0].sum() > 0 else 0
    fat_recall = cm[1, 1] / cm[1].sum() if cm[1].sum() > 0 else 0

    return {
        'accuracy': float(accuracy_score(all_true, all_pred)),
        'f1_macro': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(all_true, all_pred)),
        'kappa': float(cohen_kappa_score(all_true, all_pred)),
        'confusion_matrix': cm.tolist(),
        'alert_recall': float(alert_recall),
        'fatigued_recall': float(fat_recall),
        'mean_fold_acc': float(np.mean(accs)),
        'std_fold_acc': float(np.std(accs)),
    }



# =====================================================================
# OPTUNA TUNING
# =====================================================================

def tune_xgboost(X, y, subjects, n_trials=50):
    from xgboost import XGBClassifier

    def objective(trial):
        model = XGBClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 10),
            gamma=trial.suggest_float('gamma', 0.0, 1.0),
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        )
        n_subj = len(np.unique(subjects))
        sgkf = StratifiedGroupKFold(n_splits=min(10, n_subj), shuffle=True, random_state=42)
        accs = []
        for tr, val in sgkf.split(X, y, groups=subjects):
            sc = StandardScaler()
            m = clone(model)
            m.fit(sc.fit_transform(X[tr]), y[tr])
            accs.append(accuracy_score(y[val], m.predict(sc.transform(X[val]))))
        return np.mean(accs)

    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study.best_params, study.best_value


def tune_lightgbm(X, y, subjects, n_trials=50):
    from lightgbm import LGBMClassifier

    def objective(trial):
        model = LGBMClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 50),
            num_leaves=trial.suggest_int('num_leaves', 16, 256),
            random_state=42, n_jobs=-1, verbose=-1
        )
        n_subj = len(np.unique(subjects))
        sgkf = StratifiedGroupKFold(n_splits=min(10, n_subj), shuffle=True, random_state=42)
        accs = []
        for tr, val in sgkf.split(X, y, groups=subjects):
            sc = StandardScaler()
            m = clone(model)
            m.fit(sc.fit_transform(X[tr]), y[tr])
            accs.append(accuracy_score(y[val], m.predict(sc.transform(X[val]))))
        return np.mean(accs)

    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    return study.best_params, study.best_value


# =====================================================================
# MAIN
# =====================================================================

def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)

    total_start = time.time()

    logger.info("=" * 70)
    logger.info("EXPERIMENT I-FATIGUE: COMPREHENSIVE FATIGUE MODEL EVALUATION")
    logger.info("2 Algorithms x 3 CV x 2 Calibration = 12 configs")
    logger.info("=" * 70)

    X = np.nan_to_num(np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy')))
    y_raw = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y = np.where(y_raw == 2, 1, 0).astype(np.int32)

    logger.info(f"\n  Dataset: {X.shape[0]:,} samples, {len(np.unique(s))} subjects")
    logger.info(f"  Alert: {np.sum(y==0):,} ({100*np.mean(y==0):.1f}%), "
                 f"Fatigued: {np.sum(y==1):,} ({100*np.mean(y==1):.1f}%)")

    N_TRIALS_ML = 50
    cv_methods = ['10fold', 'groupkfold', 'loso']

    all_results = {}
    tuned_params = {}

    # ==================================================================
    # PHASE 1: TUNE
    # ==================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("PHASE 1: HYPERPARAMETER TUNING")
    logger.info(f"{'='*60}")

    # XGBoost
    logger.info(f"\n  Tuning XGBoost...")
    t0 = time.time()
    params, score = tune_xgboost(X, y, s, N_TRIALS_ML)
    logger.info(f"    Best GroupKFold acc: {score:.4f} ({time.time()-t0:.0f}s)")
    tuned_params['xgboost'] = params

    # LightGBM
    logger.info(f"\n  Tuning LightGBM...")
    t0 = time.time()
    params, score = tune_lightgbm(X, y, s, N_TRIALS_ML)
    logger.info(f"    Best GroupKFold acc: {score:.4f} ({time.time()-t0:.0f}s)")
    tuned_params['lightgbm'] = params



    all_results['tuned_params'] = {k: {kk: (str(vv) if not isinstance(vv, (int, float, str, bool, type(None))) else vv) for kk, vv in v.items()} for k, v in tuned_params.items()}

    # ==================================================================
    # PHASE 2: EVALUATE
    # ==================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("PHASE 2: COMPREHENSIVE EVALUATION")
    logger.info(f"{'='*60}")

    # Build pipelines
    algo_configs = {
        'xgboost': {
            'pipe': Pipeline([
                ('scaler', StandardScaler()),
                ('model', XGBClassifier(
                    **tuned_params['xgboost'],
                    use_label_encoder=False, eval_metric='mlogloss',
                    random_state=42, n_jobs=-1, verbosity=0
                ))
            ]),
            'algo': 'XGBoost',
        },
        'lightgbm': {
            'pipe': Pipeline([
                ('scaler', StandardScaler()),
                ('model', LGBMClassifier(
                    **tuned_params['lightgbm'],
                    random_state=42, n_jobs=-1, verbose=-1
                ))
            ]),
            'algo': 'LightGBM',
        },
    }



    eval_results = {}
    total_configs = len(algo_configs) * len(cv_methods) * 2
    config_idx = 0

    for algo_key, algo_cfg in algo_configs.items():
        eval_results[algo_key] = {}

        for cv_method in cv_methods:
            for cal_name, do_cal in [('no_cal', False), ('30s_cal', True)]:
                config_idx += 1
                config_name = f"{algo_cfg['algo']}|{cv_method}|{cal_name}"

                logger.info(f"\n  [{config_idx}/{total_configs}] {config_name}...")
                t0 = time.time()

                try:
                    result = evaluate_cv(
                        algo_cfg['pipe'], X, y, s,
                        cv_method=cv_method,
                        calibrate=do_cal,
                    )
                    elapsed = time.time() - t0

                    rk = f"{cv_method}_{cal_name}"
                    eval_results[algo_key][rk] = result

                    logger.info(f"    Acc={result['accuracy']:.4f}, "
                                 f"F1={result['f1_macro']:.4f}, "
                                 f"BalAcc={result['balanced_accuracy']:.4f}, "
                                 f"AlertRec={result['alert_recall']:.3f}, "
                                 f"FatRec={result['fatigued_recall']:.3f} "
                                 f"({elapsed:.0f}s)")

                except Exception as e:
                    logger.error(f"    ERROR: {e}")
                    import traceback
                    traceback.print_exc()
                    eval_results[algo_key][f"{cv_method}_{cal_name}"] = {'error': str(e)}

    all_results['evaluations'] = eval_results

    # ==================================================================
    # GRAND SUMMARY
    # ==================================================================
    total_time = time.time() - total_start

    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT I-FATIGUE: GRAND SUMMARY")
    logger.info(f"{'='*70}")

    header = (f"  {'Algorithm':<14} {'CV Method':<12} {'Cal':<8} "
              f"{'Acc':<8} {'F1':<8} {'BalAcc':<8} "
              f"{'AlertRec':<10} {'FatRec'}")
    logger.info(f"\n{header}")
    logger.info(f"  {'-'*80}")

    for algo_key, algo_cfg in algo_configs.items():
        for cv_method in cv_methods:
            for cal_name in ['no_cal', '30s_cal']:
                rk = f"{cv_method}_{cal_name}"
                r = eval_results.get(algo_key, {}).get(rk, {})
                if 'error' in r or 'accuracy' not in r:
                    continue
                cal_str = 'Yes' if cal_name == '30s_cal' else 'No'
                logger.info(
                    f"  {algo_cfg['algo']:<14} {cv_method:<12} {cal_str:<8} "
                    f"{r['accuracy']:.4f}   {r['f1_macro']:.4f}   "
                    f"{r['balanced_accuracy']:.4f}   "
                    f"{r['alert_recall']:.3f}      {r['fatigued_recall']:.3f}"
                )

    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/exp_i_fatigue.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
