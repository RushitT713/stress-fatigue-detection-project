"""
Phase 4D: Hyperparameter Tuning — Unified 3-Class Model
=========================================================
Tunes XGBoost (50 trials) + LightGBM (40 trials) on the unified
50,923-sample 3-class dataset (Relaxed/Stressed/Fatigued).

Author: EEG Research Project
Date: 2026-07-25
"""

import os
import time
import json
import logging
import warnings
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, cohen_kappa_score
)
from sklearn.base import clone

import optuna
import joblib

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/phase4d_unified_tuning.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def evaluate_with_cv(name, pipe, X, y, n_folds=10, random_seed=42):
    """10-Fold CV evaluation with full metrics."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)

    fold_accs = []
    fold_f1s = []

    for train_idx, val_idx in skf.split(X, y):
        p = clone(pipe)
        p.fit(X[train_idx], y[train_idx])
        y_pred = p.predict(X[val_idx])
        fold_accs.append(accuracy_score(y[val_idx], y_pred))
        fold_f1s.append(f1_score(y[val_idx], y_pred, average='macro'))

    pipe.fit(X, y)
    y_pred_full = pipe.predict(X)

    return {
        'name': name,
        'accuracy_mean': float(np.mean(fold_accs)),
        'accuracy_std': float(np.std(fold_accs)),
        'f1_macro_mean': float(np.mean(fold_f1s)),
        'f1_macro_std': float(np.std(fold_f1s)),
        'confusion_matrix': confusion_matrix(y, y_pred_full).tolist(),
        'kappa': float(cohen_kappa_score(y, y_pred_full)),
        'fold_accuracies': [float(x) for x in fold_accs],
    }


def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    os.makedirs('results/models', exist_ok=True)

    total_start = time.time()

    logger.info("=" * 70)
    logger.info("PHASE 4D: UNIFIED 3-CLASS HYPERPARAMETER TUNING")
    logger.info("=" * 70)

    # Load unified dataset
    X = np.nan_to_num(np.load(os.path.join(features_dir, 'unified_X.npy')))
    y = np.load(os.path.join(features_dir, 'unified_y.npy'))

    logger.info(f"Dataset: {X.shape[0]:,} samples x {X.shape[1]} features")
    class_names = {0: 'Relaxed', 1: 'Stressed', 2: 'Fatigued'}
    for cls, cnt in zip(*np.unique(y, return_counts=True)):
        logger.info(f"  {class_names[cls]}: {cnt:,} ({100*cnt/len(y):.1f}%)")

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    all_results = {}

    # ==================================================================
    # Tune XGBoost (50 trials)
    # ==================================================================
    logger.info(f"\n[1/2] Tuning XGBoost (50 trials)...")

    def xgb_objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0.0, 1.0),
            'use_label_encoder': False,
            'eval_metric': 'mlogloss',
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0,
        }
        model = XGBClassifier(**params)
        pipe = Pipeline([('scaler', StandardScaler()), ('model', model)])
        scores = cross_val_score(pipe, X, y, cv=skf, scoring='accuracy', n_jobs=-1)
        return scores.mean()

    t0 = time.time()
    xgb_study = optuna.create_study(direction='maximize',
                                     sampler=optuna.samplers.TPESampler(seed=42))
    xgb_study.optimize(xgb_objective, n_trials=50, show_progress_bar=True)

    logger.info(f"  Best XGBoost accuracy: {xgb_study.best_value:.4f} (took {time.time()-t0:.0f}s)")
    logger.info(f"  Best params: {xgb_study.best_params}")

    # Full evaluation of best XGBoost
    best_xgb_params = {
        **xgb_study.best_params,
        'use_label_encoder': False, 'eval_metric': 'mlogloss',
        'random_state': 42, 'n_jobs': -1, 'verbosity': 0
    }
    xgb_pipe = Pipeline([('scaler', StandardScaler()),
                         ('model', XGBClassifier(**best_xgb_params))])
    xgb_res = evaluate_with_cv('XGBoost_Tuned', xgb_pipe, X, y)
    all_results['XGBoost_Tuned'] = xgb_res

    logger.info(f"  CV Accuracy: {xgb_res['accuracy_mean']:.4f} +/- {xgb_res['accuracy_std']:.4f}")
    logger.info(f"  F1 (macro): {xgb_res['f1_macro_mean']:.4f}")
    logger.info(f"  Confusion Matrix:")
    for row in xgb_res['confusion_matrix']:
        logger.info(f"    {row}")

    joblib.dump(xgb_pipe, 'results/models/unified_xgboost_tuned.joblib')

    # ==================================================================
    # Tune LightGBM (40 trials)
    # ==================================================================
    logger.info(f"\n[2/2] Tuning LightGBM (40 trials)...")

    def lgbm_objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 4, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
            'num_leaves': trial.suggest_int('num_leaves', 20, 200),
            'class_weight': 'balanced',
            'random_state': 42,
            'n_jobs': -1,
            'verbose': -1,
        }
        model = LGBMClassifier(**params)
        pipe = Pipeline([('scaler', StandardScaler()), ('model', model)])
        scores = cross_val_score(pipe, X, y, cv=skf, scoring='accuracy', n_jobs=-1)
        return scores.mean()

    t0 = time.time()
    lgbm_study = optuna.create_study(direction='maximize',
                                      sampler=optuna.samplers.TPESampler(seed=42))
    lgbm_study.optimize(lgbm_objective, n_trials=40, show_progress_bar=True)

    logger.info(f"  Best LightGBM accuracy: {lgbm_study.best_value:.4f} (took {time.time()-t0:.0f}s)")
    logger.info(f"  Best params: {lgbm_study.best_params}")

    best_lgbm_params = {
        **lgbm_study.best_params,
        'class_weight': 'balanced',
        'random_state': 42, 'n_jobs': -1, 'verbose': -1
    }
    lgbm_pipe = Pipeline([('scaler', StandardScaler()),
                          ('model', LGBMClassifier(**best_lgbm_params))])
    lgbm_res = evaluate_with_cv('LightGBM_Tuned', lgbm_pipe, X, y)
    all_results['LightGBM_Tuned'] = lgbm_res

    logger.info(f"  CV Accuracy: {lgbm_res['accuracy_mean']:.4f} +/- {lgbm_res['accuracy_std']:.4f}")
    logger.info(f"  F1 (macro): {lgbm_res['f1_macro_mean']:.4f}")
    logger.info(f"  Confusion Matrix:")
    for row in lgbm_res['confusion_matrix']:
        logger.info(f"    {row}")

    joblib.dump(lgbm_pipe, 'results/models/unified_lightgbm_tuned.joblib')

    # ==================================================================
    # BEFORE vs AFTER
    # ==================================================================
    total_time = time.time() - total_start

    logger.info(f"\n{'='*70}")
    logger.info("UNIFIED 3-CLASS: BEFORE vs AFTER TUNING")
    logger.info(f"{'='*70}")

    baseline_path = 'results/reports/phase4_results.json'
    if os.path.exists(baseline_path):
        with open(baseline_path, 'r') as f:
            baseline = json.load(f)

        before_xgb = baseline['XGBoost']['accuracy_mean']
        before_lgbm = baseline['LightGBM']['accuracy_mean']

        logger.info(f"\n  {'Model':<25} {'Before':<12} {'After':<12} {'Change'}")
        logger.info(f"  {'-'*55}")

        after_xgb = all_results['XGBoost_Tuned']['accuracy_mean']
        diff = after_xgb - before_xgb
        logger.info(f"  {'XGBoost':<25} {before_xgb:.4f}       {after_xgb:.4f}       {'+' if diff>0 else ''}{diff:.4f}")

        after_lgbm = all_results['LightGBM_Tuned']['accuracy_mean']
        diff2 = after_lgbm - before_lgbm
        logger.info(f"  {'LightGBM':<25} {before_lgbm:.4f}       {after_lgbm:.4f}       {'+' if diff2>0 else ''}{diff2:.4f}")

    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/phase4d_unified_tuning_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
