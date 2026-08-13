"""
Phase 4C (Fast): Hyperparameter Tuning — Streamlined
=====================================================
Uses the already-discovered best Stress params from the interrupted run,
and only tunes Fatigue (XGBoost + LightGBM, no RF).

Author: EEG Research Project
Date: 2026-07-25
"""

import os
import sys
import time
import json
import logging
import warnings
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, cohen_kappa_score
)

import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/phase4c_tuning.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def evaluate_with_cv(name, pipe, X, y, n_folds=10, random_seed=42):
    """Quick 10-Fold CV evaluation of an already-configured pipeline."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    
    fold_accs = []
    fold_f1s = []
    
    for train_idx, val_idx in skf.split(X, y):
        # Clone the pipeline by creating fresh instances
        from sklearn.base import clone
        pipe_clone = clone(pipe)
        pipe_clone.fit(X[train_idx], y[train_idx])
        y_pred = pipe_clone.predict(X[val_idx])
        
        fold_accs.append(accuracy_score(y[val_idx], y_pred))
        fold_f1s.append(f1_score(y[val_idx], y_pred, average='macro'))
    
    results = {
        'name': name,
        'accuracy_mean': float(np.mean(fold_accs)),
        'accuracy_std': float(np.std(fold_accs)),
        'f1_macro_mean': float(np.mean(fold_f1s)),
        'f1_macro_std': float(np.std(fold_f1s)),
        'fold_accuracies': [float(x) for x in fold_accs],
    }
    
    # Full-data confusion matrix
    pipe.fit(X, y)
    y_pred_full = pipe.predict(X)
    results['confusion_matrix'] = confusion_matrix(y, y_pred_full).tolist()
    results['kappa'] = float(cohen_kappa_score(y, y_pred_full))
    
    return results


def tune_model(model_class, param_space_fn, X, y, n_trials, n_folds=10,
               random_seed=42, extra_params=None):
    """Generic Optuna tuning for any sklearn model."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    def objective(trial):
        params = param_space_fn(trial)
        if extra_params:
            params.update(extra_params)
        
        model = model_class(**params)
        pipe = Pipeline([('scaler', StandardScaler()), ('model', model)])
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
        scores = cross_val_score(pipe, X, y, cv=skf, scoring='accuracy', n_jobs=-1)
        return scores.mean()
    
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=random_seed)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    
    return study


def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    os.makedirs('results/models', exist_ok=True)
    
    total_start = time.time()
    all_results = {}
    
    logger.info("=" * 70)
    logger.info("PHASE 4C: HYPERPARAMETER TUNING (Streamlined)")
    logger.info("=" * 70)
    
    # ==================================================================
    # PART 1: STRESS — Use already-found best params from previous run
    # ==================================================================
    logger.info("\n" + "=" * 60)
    logger.info("STRESS CLASSIFIER (using best params from previous run)")
    logger.info("=" * 60)
    
    X_deap = np.load(os.path.join(features_dir, 'deap_X.npy'))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    X_sam40 = np.load(os.path.join(features_dir, 'sam40_X.npy'))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    X_stress = np.nan_to_num(np.concatenate([X_deap, X_sam40], axis=0))
    y_stress = np.concatenate([y_deap, y_sam40], axis=0)
    
    logger.info(f"  Dataset: {X_stress.shape[0]:,} samples x {X_stress.shape[1]} features")
    
    # Best XGBoost params found in the completed run (trial 81, acc=0.8079)
    stress_xgb_params = {
        'n_estimators': 280, 'max_depth': 12,
        'learning_rate': 0.05634, 'subsample': 0.9277,
        'colsample_bytree': 0.5049, 'reg_alpha': 0.0395,
        'reg_lambda': 0.6125, 'min_child_weight': 1,
        'gamma': 0.4809, 'scale_pos_weight': 1.1088,
        'use_label_encoder': False, 'eval_metric': 'mlogloss',
        'random_state': 42, 'n_jobs': -1, 'verbosity': 0
    }
    
    # Best LightGBM params found (trial 59, acc=0.8038)
    stress_lgbm_params = {
        'n_estimators': 471, 'max_depth': 10,
        'learning_rate': 0.2297, 'subsample': 0.7704,
        'colsample_bytree': 0.6188, 'reg_alpha': 0.0057,
        'reg_lambda': 8.6846, 'min_child_samples': 41,
        'num_leaves': 121, 'class_weight': 'balanced',
        'random_state': 42, 'n_jobs': -1, 'verbose': -1
    }
    
    logger.info("\n  Re-evaluating Stress XGBoost (best from previous run)...")
    stress_xgb_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(**stress_xgb_params))
    ])
    t0 = time.time()
    stress_xgb_res = evaluate_with_cv('XGBoost_Tuned', stress_xgb_pipe, X_stress, y_stress)
    logger.info(f"    Accuracy: {stress_xgb_res['accuracy_mean']:.4f} +/- {stress_xgb_res['accuracy_std']:.4f}")
    logger.info(f"    F1: {stress_xgb_res['f1_macro_mean']:.4f}  Kappa: {stress_xgb_res['kappa']:.4f}")
    logger.info(f"    Confusion Matrix: {stress_xgb_res['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.1f}s")
    
    # Save model
    joblib.dump(stress_xgb_pipe, 'results/models/stress_xgboost_tuned.joblib')
    
    logger.info("\n  Re-evaluating Stress LightGBM (best from previous run)...")
    stress_lgbm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(**stress_lgbm_params))
    ])
    t0 = time.time()
    stress_lgbm_res = evaluate_with_cv('LightGBM_Tuned', stress_lgbm_pipe, X_stress, y_stress)
    logger.info(f"    Accuracy: {stress_lgbm_res['accuracy_mean']:.4f} +/- {stress_lgbm_res['accuracy_std']:.4f}")
    logger.info(f"    F1: {stress_lgbm_res['f1_macro_mean']:.4f}  Kappa: {stress_lgbm_res['kappa']:.4f}")
    logger.info(f"    Confusion Matrix: {stress_lgbm_res['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.1f}s")
    
    joblib.dump(stress_lgbm_pipe, 'results/models/stress_lightgbm_tuned.joblib')
    
    all_results['stress'] = {
        'XGBoost_Tuned': stress_xgb_res,
        'LightGBM_Tuned': stress_lgbm_res,
    }
    
    # ==================================================================
    # PART 2: FATIGUE — Tune XGBoost (50 trials) + LightGBM (40 trials)
    # ==================================================================
    logger.info("\n\n" + "=" * 60)
    logger.info("FATIGUE CLASSIFIER — TUNING (SEED-VIG raw)")
    logger.info("=" * 60)
    
    X_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy'))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    y_fatigue = np.where(y_vig == 2, 1, 0).astype(np.int32)
    X_fatigue = np.nan_to_num(X_vig)
    
    logger.info(f"  Dataset: {X_fatigue.shape[0]:,} samples x {X_fatigue.shape[1]} features")
    unique, counts = np.unique(y_fatigue, return_counts=True)
    for cls, cnt in zip(unique, counts):
        lbl = ["Alert", "Fatigued"][cls]
        logger.info(f"  {lbl}: {cnt:,} ({100*cnt/len(y_fatigue):.1f}%)")
    
    # --- Tune XGBoost ---
    logger.info("\n  [1/2] Tuning Fatigue XGBoost (50 trials)...")
    
    def xgb_params(trial):
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0.0, 1.0),
            'scale_pos_weight': trial.suggest_float('scale_pos_weight', 0.5, 3.0),
        }
    
    xgb_extra = {
        'use_label_encoder': False, 'eval_metric': 'mlogloss',
        'random_state': 42, 'n_jobs': -1, 'verbosity': 0
    }
    
    t0 = time.time()
    xgb_study = tune_model(XGBClassifier, xgb_params, X_fatigue, y_fatigue,
                           n_trials=50, extra_params=xgb_extra)
    logger.info(f"    Best accuracy: {xgb_study.best_value:.4f} (took {time.time()-t0:.0f}s)")
    logger.info(f"    Best params: {xgb_study.best_params}")
    
    # Evaluate best XGBoost
    best_xgb_params = {**xgb_study.best_params, **xgb_extra}
    fatigue_xgb_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(**best_xgb_params))
    ])
    fatigue_xgb_res = evaluate_with_cv('XGBoost_Tuned', fatigue_xgb_pipe, X_fatigue, y_fatigue)
    logger.info(f"    CV Accuracy: {fatigue_xgb_res['accuracy_mean']:.4f} +/- {fatigue_xgb_res['accuracy_std']:.4f}")
    logger.info(f"    F1: {fatigue_xgb_res['f1_macro_mean']:.4f}")
    logger.info(f"    Confusion Matrix: {fatigue_xgb_res['confusion_matrix']}")
    
    joblib.dump(fatigue_xgb_pipe, 'results/models/fatigue_raw_xgboost_tuned.joblib')
    
    # --- Tune LightGBM ---
    logger.info("\n  [2/2] Tuning Fatigue LightGBM (40 trials)...")
    
    def lgbm_params(trial):
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'class_weight': 'balanced',
        }
    
    lgbm_extra = {
        'random_state': 42, 'n_jobs': -1, 'verbose': -1
    }
    
    t0 = time.time()
    lgbm_study = tune_model(LGBMClassifier, lgbm_params, X_fatigue, y_fatigue,
                            n_trials=40, extra_params=lgbm_extra)
    logger.info(f"    Best accuracy: {lgbm_study.best_value:.4f} (took {time.time()-t0:.0f}s)")
    logger.info(f"    Best params: {lgbm_study.best_params}")
    
    # Evaluate best LightGBM
    best_lgbm_params = {**lgbm_study.best_params, **lgbm_extra}
    fatigue_lgbm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(**best_lgbm_params))
    ])
    fatigue_lgbm_res = evaluate_with_cv('LightGBM_Tuned', fatigue_lgbm_pipe, X_fatigue, y_fatigue)
    logger.info(f"    CV Accuracy: {fatigue_lgbm_res['accuracy_mean']:.4f} +/- {fatigue_lgbm_res['accuracy_std']:.4f}")
    logger.info(f"    F1: {fatigue_lgbm_res['f1_macro_mean']:.4f}")
    logger.info(f"    Confusion Matrix: {fatigue_lgbm_res['confusion_matrix']}")
    
    joblib.dump(fatigue_lgbm_pipe, 'results/models/fatigue_raw_lightgbm_tuned.joblib')
    
    all_results['fatigue_raw'] = {
        'XGBoost_Tuned': fatigue_xgb_res,
        'LightGBM_Tuned': fatigue_lgbm_res,
    }
    
    # ==================================================================
    # FINAL COMPARISON: BEFORE vs AFTER
    # ==================================================================
    total_time = time.time() - total_start
    
    logger.info(f"\n\n{'='*70}")
    logger.info("BEFORE vs AFTER TUNING")
    logger.info(f"{'='*70}")
    
    baseline_path = 'results/reports/phase4b_dual_results.json'
    if os.path.exists(baseline_path):
        with open(baseline_path, 'r') as f:
            baseline = json.load(f)
        
        logger.info(f"\n  {'Classifier':<25} {'Before (default)':<18} {'After (tuned)':<18} {'Change'}")
        logger.info(f"  {'-'*75}")
        
        # Stress
        before_stress = baseline['stress']['XGBoost']['accuracy_mean']
        after_stress = all_results['stress']['XGBoost_Tuned']['accuracy_mean']
        diff_s = after_stress - before_stress
        logger.info(f"  {'Stress (XGBoost)':<25} {before_stress:.4f}            {after_stress:.4f}            {'+' if diff_s>0 else ''}{diff_s:.4f}")
        
        # Fatigue
        before_fatigue = baseline['fatigue_raw']['XGBoost']['accuracy_mean']
        after_fatigue = all_results['fatigue_raw']['XGBoost_Tuned']['accuracy_mean']
        diff_f = after_fatigue - before_fatigue
        logger.info(f"  {'Fatigue (XGBoost)':<25} {before_fatigue:.4f}            {after_fatigue:.4f}            {'+' if diff_f>0 else ''}{diff_f:.4f}")
    
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    
    # Save
    results_path = 'results/reports/phase4c_tuning_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
