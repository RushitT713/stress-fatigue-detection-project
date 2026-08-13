"""
Experiment L: Phase 4 Tuned Models -- LOSO + Cross-Dataset Evaluation
======================================================================
Takes the EXACT Phase 4 tuned hyperparameters and evaluates them with:
  1. Stratified 10-Fold CV (reproduce original numbers)
  2. LOSO-CV (true cross-subject generalization)
  3. Cross-dataset evaluation (DEAP->SAM40, SAM40->DEAP for stress)

Phase 4 Configuration:
  Stress: XGBoost (Tuned on DEAP+SAM40 combined, 10-Fold objective)
  Fatigue: LightGBM (Tuned on SEED-VIG raw, 10-Fold objective)

Author: EEG Research Project
Date: 2026-08-04
"""

import os
import sys
import time
import json
import logging
import warnings
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold, LeaveOneGroupOut
)
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, balanced_accuracy_score,
    classification_report
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('results/reports/exp_l_phase4_loso.log', mode='w', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


# =====================================================================
# EXACT PHASE 4 TUNED HYPERPARAMETERS (from tune_hyperparameters.py)
# =====================================================================

# Stress XGBoost -- tuned with 10-Fold CV on DEAP+SAM40 (80.44%)
STRESS_XGB_PARAMS = {
    'n_estimators': 280, 'max_depth': 12,
    'learning_rate': 0.05634, 'subsample': 0.9277,
    'colsample_bytree': 0.5049, 'reg_alpha': 0.0395,
    'reg_lambda': 0.6125, 'min_child_weight': 1,
    'gamma': 0.4809, 'scale_pos_weight': 1.1088,
    'use_label_encoder': False, 'eval_metric': 'mlogloss',
    'random_state': 42, 'n_jobs': -1, 'verbosity': 0
}

# Stress LightGBM -- tuned with 10-Fold CV on DEAP+SAM40
STRESS_LGBM_PARAMS = {
    'n_estimators': 471, 'max_depth': 10,
    'learning_rate': 0.2297, 'subsample': 0.7704,
    'colsample_bytree': 0.6188, 'reg_alpha': 0.0057,
    'reg_lambda': 8.6846, 'min_child_samples': 41,
    'num_leaves': 121, 'class_weight': 'balanced',
    'random_state': 42, 'n_jobs': -1, 'verbose': -1
}


def run_10fold_cv(pipe, X, y, name):
    """Stratified 10-Fold CV -- reproduce original Phase 4 numbers."""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    all_true, all_pred = [], []

    for train_idx, val_idx in skf.split(X, y):
        p = clone(pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[val_idx])
        all_true.extend(y[val_idx])
        all_pred.extend(yp)

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    acc = accuracy_score(all_true, all_pred)
    f1 = f1_score(all_true, all_pred, average='macro', zero_division=0)
    bal_acc = balanced_accuracy_score(all_true, all_pred)
    cm = confusion_matrix(all_true, all_pred)

    logger.info(f"\n  [{name}] Stratified 10-Fold CV:")
    logger.info(f"    Accuracy:  {acc:.4f}")
    logger.info(f"    F1 Macro:  {f1:.4f}")
    logger.info(f"    Bal. Acc:  {bal_acc:.4f}")
    logger.info(f"    CM: {cm.tolist()}")

    return {
        'accuracy': float(acc), 'f1_macro': float(f1),
        'balanced_accuracy': float(bal_acc),
        'confusion_matrix': cm.tolist(),
    }


def run_loso_cv(pipe, X, y, subjects, name, class_names):
    """Leave-One-Subject-Out CV."""
    logo = LeaveOneGroupOut()
    all_true, all_pred = [], []
    per_subj = {}

    for train_idx, val_idx in logo.split(X, y, groups=subjects):
        subj = subjects[val_idx[0]]
        p = clone(pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[val_idx])
        all_true.extend(y[val_idx])
        all_pred.extend(yp)
        per_subj[str(int(subj))] = float(accuracy_score(y[val_idx], yp))

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    acc = accuracy_score(all_true, all_pred)
    f1 = f1_score(all_true, all_pred, average='macro', zero_division=0)
    bal_acc = balanced_accuracy_score(all_true, all_pred)
    cm = confusion_matrix(all_true, all_pred)

    # Per-class recall
    recalls = {}
    for i, cn in enumerate(class_names):
        recalls[cn] = float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0

    logger.info(f"\n  [{name}] LOSO-CV ({len(np.unique(subjects))} subjects):")
    logger.info(f"    Accuracy:  {acc:.4f}")
    logger.info(f"    F1 Macro:  {f1:.4f}")
    logger.info(f"    Bal. Acc:  {bal_acc:.4f}")
    logger.info(f"    CM: {cm.tolist()}")
    for cn, rec in recalls.items():
        logger.info(f"    {cn} Recall: {rec:.4f}")
    logger.info(f"    Per-subject: mean={np.mean(list(per_subj.values())):.4f}, "
                 f"std={np.std(list(per_subj.values())):.4f}")

    return {
        'accuracy': float(acc), 'f1_macro': float(f1),
        'balanced_accuracy': float(bal_acc),
        'confusion_matrix': cm.tolist(),
        'class_recalls': recalls,
        'per_subject_accuracy': per_subj,
        'mean_subject_accuracy': float(np.mean(list(per_subj.values()))),
        'std_subject_accuracy': float(np.std(list(per_subj.values()))),
    }


def run_cross_dataset(pipe, X_train, y_train, X_test, y_test,
                       test_subjects, name, class_names):
    """Train on one dataset, test on another."""
    p = clone(pipe)
    p.fit(X_train, y_train)
    yp = p.predict(X_test)

    acc = accuracy_score(y_test, yp)
    f1 = f1_score(y_test, yp, average='macro', zero_division=0)
    bal_acc = balanced_accuracy_score(y_test, yp)
    cm = confusion_matrix(y_test, yp)

    recalls = {}
    for i, cn in enumerate(class_names):
        recalls[cn] = float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0

    per_subj = {}
    for subj in np.unique(test_subjects):
        mask = test_subjects == subj
        per_subj[str(int(subj))] = float(accuracy_score(y_test[mask], yp[mask]))

    logger.info(f"\n  [{name}] Cross-Dataset:")
    logger.info(f"    Train: {len(X_train):,}, Test: {len(X_test):,}")
    logger.info(f"    Accuracy:  {acc:.4f}")
    logger.info(f"    F1 Macro:  {f1:.4f}")
    logger.info(f"    Bal. Acc:  {bal_acc:.4f}")
    logger.info(f"    CM: {cm.tolist()}")
    for cn, rec in recalls.items():
        logger.info(f"    {cn} Recall: {rec:.4f}")
    logger.info(f"    Per-subject: mean={np.mean(list(per_subj.values())):.4f}, "
                 f"std={np.std(list(per_subj.values())):.4f}")

    return {
        'accuracy': float(acc), 'f1_macro': float(f1),
        'balanced_accuracy': float(bal_acc),
        'confusion_matrix': cm.tolist(),
        'class_recalls': recalls,
        'per_subject_accuracy': per_subj,
        'mean_subject_accuracy': float(np.mean(list(per_subj.values()))),
    }


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    total_start = time.time()
    all_results = {}

    logger.info("=" * 70)
    logger.info("EXPERIMENT L: PHASE 4 TUNED MODELS -- LOSO + CROSS-DATASET")
    logger.info("=" * 70)

    # ===================================================================
    # LOAD DATA
    # ===================================================================
    # DEAP
    X_deap = np.nan_to_num(np.load(os.path.join(features_dir, 'deap_X.npy')))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    s_deap = np.load(os.path.join(features_dir, 'deap_subjects.npy'))

    # SAM40
    X_sam40 = np.nan_to_num(np.load(os.path.join(features_dir, 'sam40_X.npy')))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    # DEAP+SAM40 combined (Phase 4 stress dataset)
    X_stress = np.concatenate([X_deap, X_sam40], axis=0)
    y_stress = np.concatenate([y_deap, y_sam40], axis=0)
    # Offset SAM40 subjects to avoid ID collision with DEAP (1-32)
    s_stress = np.concatenate([s_deap, s_sam40 + 100], axis=0)

    logger.info(f"\nDEAP:  {X_deap.shape[0]:,} samples, {len(np.unique(s_deap))} subjects "
                 f"(Relaxed: {(y_deap==0).sum()}, Stressed: {(y_deap==1).sum()})")
    logger.info(f"SAM40: {X_sam40.shape[0]:,} samples, {len(np.unique(s_sam40))} subjects "
                 f"(Relaxed: {(y_sam40==0).sum()}, Stressed: {(y_sam40==1).sum()})")
    logger.info(f"Combined Stress: {X_stress.shape[0]:,} samples, "
                 f"{len(np.unique(s_stress))} subjects")

    # SEED-VIG (fatigue)
    X_vig = np.nan_to_num(np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy')))
    y_vig_raw = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fatigue = np.where(y_vig_raw == 2, 1, 0).astype(np.int32)

    logger.info(f"SEED-VIG: {X_vig.shape[0]:,} samples, {len(np.unique(s_vig))} subjects "
                 f"(Alert: {(y_fatigue==0).sum()}, Fatigued: {(y_fatigue==1).sum()})")

    # ===================================================================
    # STRESS MODEL (Phase 4 XGBoost Tuned on DEAP+SAM40)
    # ===================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("STRESS: Phase 4 XGBoost (Tuned, DEAP+SAM40)")
    logger.info(f"{'='*70}")

    stress_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(**STRESS_XGB_PARAMS))
    ])

    # 1. 10-Fold CV (reproduce original 80.44%)
    stress_10f = run_10fold_cv(stress_pipe, X_stress, y_stress, "Stress XGB")
    all_results['stress_xgb_10fold'] = stress_10f

    # 2. LOSO-CV on DEAP+SAM40 combined (72 subjects)
    stress_loso = run_loso_cv(
        stress_pipe, X_stress, y_stress, s_stress,
        "Stress XGB", ['Relaxed', 'Stressed']
    )
    all_results['stress_xgb_loso_combined'] = stress_loso

    # 3. Cross-dataset: Train DEAP -> Test SAM40
    stress_deap2sam = run_cross_dataset(
        stress_pipe, X_deap, y_deap, X_sam40, y_sam40, s_sam40,
        "Stress XGB: DEAP -> SAM40", ['Relaxed', 'Stressed']
    )
    all_results['stress_xgb_deap_to_sam40'] = stress_deap2sam

    # 4. Cross-dataset: Train SAM40 -> Test DEAP
    stress_sam2deap = run_cross_dataset(
        stress_pipe, X_sam40, y_sam40, X_deap, y_deap, s_deap,
        "Stress XGB: SAM40 -> DEAP", ['Relaxed', 'Stressed']
    )
    all_results['stress_xgb_sam40_to_deap'] = stress_sam2deap

    # ===================================================================
    # ALSO: STRESS LIGHTGBM (Phase 4 Tuned)
    # ===================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("STRESS: Phase 4 LightGBM (Tuned, DEAP+SAM40)")
    logger.info(f"{'='*70}")

    stress_lgbm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(**STRESS_LGBM_PARAMS))
    ])

    stress_lgbm_10f = run_10fold_cv(stress_lgbm_pipe, X_stress, y_stress, "Stress LGBM")
    all_results['stress_lgbm_10fold'] = stress_lgbm_10f

    stress_lgbm_loso = run_loso_cv(
        stress_lgbm_pipe, X_stress, y_stress, s_stress,
        "Stress LGBM", ['Relaxed', 'Stressed']
    )
    all_results['stress_lgbm_loso_combined'] = stress_lgbm_loso

    stress_lgbm_deap2sam = run_cross_dataset(
        stress_lgbm_pipe, X_deap, y_deap, X_sam40, y_sam40, s_sam40,
        "Stress LGBM: DEAP -> SAM40", ['Relaxed', 'Stressed']
    )
    all_results['stress_lgbm_deap_to_sam40'] = stress_lgbm_deap2sam

    stress_lgbm_sam2deap = run_cross_dataset(
        stress_lgbm_pipe, X_sam40, y_sam40, X_deap, y_deap, s_deap,
        "Stress LGBM: SAM40 -> DEAP", ['Relaxed', 'Stressed']
    )
    all_results['stress_lgbm_sam40_to_deap'] = stress_lgbm_sam2deap

    # ===================================================================
    # FATIGUE MODEL (Phase 4 LightGBM Tuned on SEED-VIG)
    # ===================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("FATIGUE: Phase 4 LightGBM (Tuned, SEED-VIG raw)")
    logger.info(f"{'='*70}")

    # Load saved fatigue model to get exact params
    import joblib
    fatigue_lgbm_saved = joblib.load('results/models/fatigue_raw_lightgbm_tuned.joblib')
    lgbm_model = fatigue_lgbm_saved.named_steps['model']
    logger.info(f"  Loaded saved model params from fatigue_raw_lightgbm_tuned.joblib")
    logger.info(f"  n_estimators={lgbm_model.n_estimators}, max_depth={lgbm_model.max_depth}, "
                 f"lr={lgbm_model.learning_rate}")

    # Rebuild fresh pipeline with same params
    fatigue_pipe = clone(fatigue_lgbm_saved)

    # 1. 10-Fold CV (reproduce original 90.71%)
    fatigue_10f = run_10fold_cv(fatigue_pipe, X_vig, y_fatigue, "Fatigue LGBM")
    all_results['fatigue_lgbm_10fold'] = fatigue_10f

    # 2. LOSO-CV on SEED-VIG (21 subjects)
    fatigue_loso = run_loso_cv(
        fatigue_pipe, X_vig, y_fatigue, s_vig,
        "Fatigue LGBM", ['Alert', 'Fatigued']
    )
    all_results['fatigue_lgbm_loso'] = fatigue_loso

    # ===================================================================
    # ALSO: FATIGUE XGBOOST (Phase 4 Tuned)
    # ===================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("FATIGUE: Phase 4 XGBoost (Tuned, SEED-VIG raw)")
    logger.info(f"{'='*70}")

    fatigue_xgb_saved = joblib.load('results/models/fatigue_raw_xgboost_tuned.joblib')
    fatigue_xgb_pipe = clone(fatigue_xgb_saved)

    fatigue_xgb_10f = run_10fold_cv(fatigue_xgb_pipe, X_vig, y_fatigue, "Fatigue XGB")
    all_results['fatigue_xgb_10fold'] = fatigue_xgb_10f

    fatigue_xgb_loso = run_loso_cv(
        fatigue_xgb_pipe, X_vig, y_fatigue, s_vig,
        "Fatigue XGB", ['Alert', 'Fatigued']
    )
    all_results['fatigue_xgb_loso'] = fatigue_xgb_loso

    # ===================================================================
    # GRAND COMPARISON
    # ===================================================================
    logger.info(f"\n\n{'='*80}")
    logger.info("GRAND COMPARISON: PHASE 4 MODELS -- 10-FOLD vs LOSO vs CROSS-DATASET")
    logger.info(f"{'='*80}")

    logger.info(f"\n  {'Config':<50} {'Acc':<8} {'F1':<8} {'BalAcc':<8}")
    logger.info(f"  {'-'*80}")

    rows = [
        ("STRESS XGB | 10-Fold (DEAP+SAM40)", 'stress_xgb_10fold'),
        ("STRESS XGB | LOSO (DEAP+SAM40, 72 subj)", 'stress_xgb_loso_combined'),
        ("STRESS XGB | DEAP -> SAM40", 'stress_xgb_deap_to_sam40'),
        ("STRESS XGB | SAM40 -> DEAP", 'stress_xgb_sam40_to_deap'),
        ("", None),
        ("STRESS LGBM | 10-Fold (DEAP+SAM40)", 'stress_lgbm_10fold'),
        ("STRESS LGBM | LOSO (DEAP+SAM40, 72 subj)", 'stress_lgbm_loso_combined'),
        ("STRESS LGBM | DEAP -> SAM40", 'stress_lgbm_deap_to_sam40'),
        ("STRESS LGBM | SAM40 -> DEAP", 'stress_lgbm_sam40_to_deap'),
        ("", None),
        ("FATIGUE LGBM | 10-Fold (SEED-VIG)", 'fatigue_lgbm_10fold'),
        ("FATIGUE LGBM | LOSO (SEED-VIG, 21 subj)", 'fatigue_lgbm_loso'),
        ("", None),
        ("FATIGUE XGB | 10-Fold (SEED-VIG)", 'fatigue_xgb_10fold'),
        ("FATIGUE XGB | LOSO (SEED-VIG, 21 subj)", 'fatigue_xgb_loso'),
    ]

    for label, key in rows:
        if key is None:
            logger.info(f"  {'-'*80}")
            continue
        r = all_results.get(key, {})
        logger.info(
            f"  {label:<50} "
            f"{r.get('accuracy',0):.4f}   "
            f"{r.get('f1_macro',0):.4f}   "
            f"{r.get('balanced_accuracy',0):.4f}"
        )

    total_time = time.time() - total_start
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/exp_l_phase4_loso.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
