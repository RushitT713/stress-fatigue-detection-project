"""
Experiment E: Optuna Tuning with GroupKFold
============================================
Retunes XGBoost for:
  1. Stress Detection (SAM40-only, 40 subjects)
  2. Fatigue Detection (SEED-VIG, 21 subjects)

Uses StratifiedGroupKFold (grouped by subject) as the Optuna objective
instead of standard 10-Fold CV. This optimizes for cross-subject 
generalization rather than within-subject accuracy.

Author: EEG Research Project
Date: 2026-07-30
"""

import os
import time
import json
import logging
import warnings
import numpy as np
import optuna

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, cohen_kappa_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_e_groupkfold_tuning.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def grouped_cv_score(model, X, y, subjects, n_folds=10, seed=42):
    """StratifiedGroupKFold score (mean accuracy)."""
    n_subjects = len(np.unique(subjects))
    actual_folds = min(n_folds, n_subjects)
    sgkf = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)

    accs = []
    for train_idx, val_idx in sgkf.split(X, y, groups=subjects):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])

        m = clone(model)
        m.fit(X_tr, y[train_idx])
        yp = m.predict(X_val)
        accs.append(accuracy_score(y[val_idx], yp))

    return np.mean(accs)


def run_loso(pipe, X, y, subjects, class_names):
    """Full LOSO-CV for final evaluation."""
    logo = LeaveOneGroupOut()
    accs, f1s = [], []
    all_true, all_pred = [], []

    for train_idx, test_idx in logo.split(X, y, subjects):
        p = clone(pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[test_idx])
        accs.append(accuracy_score(y[test_idx], yp))
        f1s.append(f1_score(y[test_idx], yp, average='macro', zero_division=0))
        all_true.extend(y[test_idx])
        all_pred.extend(yp)

    all_true, all_pred = np.array(all_true), np.array(all_pred)

    return {
        'overall_accuracy': float(accuracy_score(all_true, all_pred)),
        'mean_subject_accuracy': float(np.mean(accs)),
        'std_subject_accuracy': float(np.std(accs)),
        'overall_f1_macro': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'kappa': float(cohen_kappa_score(all_true, all_pred)),
        'confusion_matrix': confusion_matrix(all_true, all_pred).tolist(),
    }


def tune_stress(X, y, subjects, n_trials=100):
    """Tune XGBoost for SAM40-only stress with GroupKFold objective."""

    def objective(trial):
        model = XGBClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 15),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 10),
            gamma=trial.suggest_float('gamma', 0.0, 1.0),
            scale_pos_weight=trial.suggest_float('scale_pos_weight', 1.0, 4.0),
            use_label_encoder=False,
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        return grouped_cv_score(model, X, y, subjects)

    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study


def tune_stress_lgbm(X, y, subjects, n_trials=100):
    """Tune LightGBM for SAM40-only stress with GroupKFold objective."""

    def objective(trial):
        model = LGBMClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 15),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 50),
            num_leaves=trial.suggest_int('num_leaves', 16, 256),
            class_weight=trial.suggest_categorical('class_weight', ['balanced', None]),
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        return grouped_cv_score(model, X, y, subjects)

    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study


def tune_fatigue(X, y, subjects, n_trials=100):
    """Tune XGBoost for fatigue with GroupKFold objective."""

    def objective(trial):
        model = XGBClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 15),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 10),
            gamma=trial.suggest_float('gamma', 0.0, 1.0),
            use_label_encoder=False,
            eval_metric='mlogloss',
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        return grouped_cv_score(model, X, y, subjects)

    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study


def tune_fatigue_lgbm(X, y, subjects, n_trials=100):
    """Tune LightGBM for fatigue with GroupKFold objective."""

    def objective(trial):
        model = LGBMClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 15),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 50),
            num_leaves=trial.suggest_int('num_leaves', 16, 256),
            class_weight=trial.suggest_categorical('class_weight', ['balanced', None]),
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        return grouped_cv_score(model, X, y, subjects)

    study = optuna.create_study(direction='maximize',
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    return study


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    os.makedirs('results/models', exist_ok=True)

    total_start = time.time()
    all_results = {}
    N_TRIALS = 100

    logger.info("=" * 70)
    logger.info("EXPERIMENT E: OPTUNA TUNING WITH GroupKFold OBJECTIVE")
    logger.info(f"Trials per model: {N_TRIALS}")
    logger.info("=" * 70)

    # ==================================================================
    # 1. STRESS (SAM40-only)
    # ==================================================================
    logger.info(f"\n{'='*60}")
    logger.info("PART 1: STRESS (SAM40-only) — XGBoost + LightGBM")
    logger.info(f"{'='*60}")

    X_sam40 = np.nan_to_num(np.load(os.path.join(features_dir, 'sam40_X.npy')))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    logger.info(f"  {X_sam40.shape[0]:,} samples, {len(np.unique(s_sam40))} subjects")
    for cls, cnt in zip(*np.unique(y_sam40, return_counts=True)):
        lbl = ["Relaxed", "Stressed"][cls]
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y_sam40):.1f}%)")

    # XGBoost
    logger.info(f"\n  [1/4] Tuning Stress XGBoost (GroupKFold)...")
    t0 = time.time()
    stress_xgb_study = tune_stress(X_sam40, y_sam40, s_sam40, N_TRIALS)
    logger.info(f"    Best GroupKFold accuracy: {stress_xgb_study.best_value:.4f}")
    logger.info(f"    Best params: {stress_xgb_study.best_params}")
    logger.info(f"    Time: {time.time()-t0:.0f}s")

    # Build and evaluate best XGBoost
    best_xgb_params = stress_xgb_study.best_params
    stress_xgb_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            **best_xgb_params,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])

    logger.info(f"\n  Evaluating tuned Stress XGBoost with LOSO...")
    stress_xgb_loso = run_loso(stress_xgb_pipe, X_sam40, y_sam40, s_sam40,
                                ["Relaxed", "Stressed"])
    logger.info(f"    LOSO Accuracy: {stress_xgb_loso['overall_accuracy']:.4f}")
    logger.info(f"    LOSO F1: {stress_xgb_loso['overall_f1_macro']:.4f}")
    logger.info(f"    CM: {stress_xgb_loso['confusion_matrix']}")

    # Save model
    stress_xgb_pipe_save = clone(stress_xgb_pipe)
    stress_xgb_pipe_save.fit(X_sam40, y_sam40)
    joblib.dump(stress_xgb_pipe_save, 'results/models/stress_sam40_xgb_gkf_tuned.joblib')

    all_results['stress_xgboost'] = {
        'best_groupkfold_acc': float(stress_xgb_study.best_value),
        'best_params': best_xgb_params,
        'loso': stress_xgb_loso,
    }

    # LightGBM
    logger.info(f"\n  [2/4] Tuning Stress LightGBM (GroupKFold)...")
    t0 = time.time()
    stress_lgbm_study = tune_stress_lgbm(X_sam40, y_sam40, s_sam40, N_TRIALS)
    logger.info(f"    Best GroupKFold accuracy: {stress_lgbm_study.best_value:.4f}")
    logger.info(f"    Best params: {stress_lgbm_study.best_params}")
    logger.info(f"    Time: {time.time()-t0:.0f}s")

    best_lgbm_params = stress_lgbm_study.best_params
    stress_lgbm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            **best_lgbm_params,
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    logger.info(f"\n  Evaluating tuned Stress LightGBM with LOSO...")
    stress_lgbm_loso = run_loso(stress_lgbm_pipe, X_sam40, y_sam40, s_sam40,
                                 ["Relaxed", "Stressed"])
    logger.info(f"    LOSO Accuracy: {stress_lgbm_loso['overall_accuracy']:.4f}")
    logger.info(f"    LOSO F1: {stress_lgbm_loso['overall_f1_macro']:.4f}")
    logger.info(f"    CM: {stress_lgbm_loso['confusion_matrix']}")

    stress_lgbm_pipe_save = clone(stress_lgbm_pipe)
    stress_lgbm_pipe_save.fit(X_sam40, y_sam40)
    joblib.dump(stress_lgbm_pipe_save, 'results/models/stress_sam40_lgbm_gkf_tuned.joblib')

    all_results['stress_lightgbm'] = {
        'best_groupkfold_acc': float(stress_lgbm_study.best_value),
        'best_params': best_lgbm_params,
        'loso': stress_lgbm_loso,
    }

    # ==================================================================
    # 2. FATIGUE (SEED-VIG)
    # ==================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("PART 2: FATIGUE (SEED-VIG) — XGBoost + LightGBM")
    logger.info(f"{'='*60}")

    X_vig = np.nan_to_num(np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy')))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fatigue = np.where(y_vig == 2, 1, 0).astype(np.int32)

    logger.info(f"  {X_vig.shape[0]:,} samples, {len(np.unique(s_vig))} subjects")
    for cls, cnt in zip(*np.unique(y_fatigue, return_counts=True)):
        lbl = ["Alert", "Fatigued"][cls]
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y_fatigue):.1f}%)")

    # XGBoost
    logger.info(f"\n  [3/4] Tuning Fatigue XGBoost (GroupKFold)...")
    t0 = time.time()
    fatigue_xgb_study = tune_fatigue(X_vig, y_fatigue, s_vig, N_TRIALS)
    logger.info(f"    Best GroupKFold accuracy: {fatigue_xgb_study.best_value:.4f}")
    logger.info(f"    Best params: {fatigue_xgb_study.best_params}")
    logger.info(f"    Time: {time.time()-t0:.0f}s")

    best_fat_xgb_params = fatigue_xgb_study.best_params
    fatigue_xgb_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            **best_fat_xgb_params,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])

    logger.info(f"\n  Evaluating tuned Fatigue XGBoost with LOSO...")
    fatigue_xgb_loso = run_loso(fatigue_xgb_pipe, X_vig, y_fatigue, s_vig,
                                 ["Alert", "Fatigued"])
    logger.info(f"    LOSO Accuracy: {fatigue_xgb_loso['overall_accuracy']:.4f}")
    logger.info(f"    LOSO F1: {fatigue_xgb_loso['overall_f1_macro']:.4f}")
    logger.info(f"    CM: {fatigue_xgb_loso['confusion_matrix']}")

    fatigue_xgb_pipe_save = clone(fatigue_xgb_pipe)
    fatigue_xgb_pipe_save.fit(X_vig, y_fatigue)
    joblib.dump(fatigue_xgb_pipe_save, 'results/models/fatigue_xgb_gkf_tuned.joblib')

    all_results['fatigue_xgboost'] = {
        'best_groupkfold_acc': float(fatigue_xgb_study.best_value),
        'best_params': best_fat_xgb_params,
        'loso': fatigue_xgb_loso,
    }

    # LightGBM
    logger.info(f"\n  [4/4] Tuning Fatigue LightGBM (GroupKFold)...")
    t0 = time.time()
    fatigue_lgbm_study = tune_fatigue_lgbm(X_vig, y_fatigue, s_vig, N_TRIALS)
    logger.info(f"    Best GroupKFold accuracy: {fatigue_lgbm_study.best_value:.4f}")
    logger.info(f"    Best params: {fatigue_lgbm_study.best_params}")
    logger.info(f"    Time: {time.time()-t0:.0f}s")

    best_fat_lgbm_params = fatigue_lgbm_study.best_params
    fatigue_lgbm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            **best_fat_lgbm_params,
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    logger.info(f"\n  Evaluating tuned Fatigue LightGBM with LOSO...")
    fatigue_lgbm_loso = run_loso(fatigue_lgbm_pipe, X_vig, y_fatigue, s_vig,
                                  ["Alert", "Fatigued"])
    logger.info(f"    LOSO Accuracy: {fatigue_lgbm_loso['overall_accuracy']:.4f}")
    logger.info(f"    LOSO F1: {fatigue_lgbm_loso['overall_f1_macro']:.4f}")
    logger.info(f"    CM: {fatigue_lgbm_loso['confusion_matrix']}")

    fatigue_lgbm_pipe_save = clone(fatigue_lgbm_pipe)
    fatigue_lgbm_pipe_save.fit(X_vig, y_fatigue)
    joblib.dump(fatigue_lgbm_pipe_save, 'results/models/fatigue_lgbm_gkf_tuned.joblib')

    all_results['fatigue_lightgbm'] = {
        'best_groupkfold_acc': float(fatigue_lgbm_study.best_value),
        'best_params': best_fat_lgbm_params,
        'loso': fatigue_lgbm_loso,
    }

    # ==================================================================
    # GRAND COMPARISON
    # ==================================================================
    total_time = time.time() - total_start

    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT E: GRAND COMPARISON")
    logger.info("GroupKFold-Tuned vs Previous 10Fold-Tuned vs Default")
    logger.info(f"{'='*70}")

    logger.info(f"\n  STRESS (SAM40-only) — LOSO Accuracy:")
    logger.info(f"    {'Model':<35} {'Previous LOSO':<15} {'New LOSO'}")
    logger.info(f"    {'-'*60}")
    logger.info(f"    {'XGBoost (default, Exp C)':<35} {'0.7335':<15}")
    logger.info(f"    {'XGBoost (GKF-tuned)':<35} {'':<15} {stress_xgb_loso['overall_accuracy']:.4f}")
    logger.info(f"    {'LightGBM (GKF-tuned)':<35} {'':<15} {stress_lgbm_loso['overall_accuracy']:.4f}")

    logger.info(f"\n  FATIGUE (SEED-VIG) — LOSO Accuracy:")
    logger.info(f"    {'Model':<35} {'Previous LOSO':<15} {'New LOSO'}")
    logger.info(f"    {'-'*60}")
    logger.info(f"    {'XGBoost (10F-tuned, Phase 4C)':<35} {'0.7839':<15}")
    logger.info(f"    {'LightGBM (10F-tuned, Phase 4C)':<35} {'0.7829':<15}")
    logger.info(f"    {'XGBoost (GKF-tuned)':<35} {'':<15} {fatigue_xgb_loso['overall_accuracy']:.4f}")
    logger.info(f"    {'LightGBM (GKF-tuned)':<35} {'':<15} {fatigue_lgbm_loso['overall_accuracy']:.4f}")

    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/exp_e_groupkfold_tuning.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
