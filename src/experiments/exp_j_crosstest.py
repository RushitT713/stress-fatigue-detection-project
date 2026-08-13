"""
Experiment J: Cross-Dataset Validation of Winner Models on FatigueSet
======================================================================
Tests the Experiment I champion models on the unseen FatigueSet dataset
(Muse S headband, AF7/AF8 channels, 12 subjects).

Models tested:
  1. Fatigue XGBoost (Exp I winner) — trained on SEED-VIG, no cal
  2. Fatigue XGBoost (Exp I winner) — trained on SEED-VIG, 30s cal
  3. Stress LightGBM + Class Weight (Exp I winner) — trained on SAM40, 30s cal
  4. Stress LightGBM + Undersample (Exp I winner) — trained on SAM40, 30s cal

FatigueSet labels: Alert (0) vs Fatigued (1)
Stress model mapping: Alert → Relaxed (0), Fatigued → Stressed (1)

Author: EEG Research Project
Date: 2026-08-03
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
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_j_crosstest.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def calibrate_features(X, subjects, n_calib=14):
    """Per-subject calibration: subtract baseline means from first n_calib windows."""
    X_cal = np.copy(X)
    mask = np.ones(len(X), dtype=bool)
    for subj in np.unique(subjects):
        idx = np.where(subjects == subj)[0]
        nc = min(n_calib, max(1, len(idx) // 3))
        baseline = np.mean(X[idx[:nc]], axis=0)
        X_cal[idx] = X[idx] - baseline
        mask[idx[:nc]] = False
    return X_cal, mask


def undersample_by_subject(X, y, subjects):
    """Per-subject random undersampling to achieve 1:1 ratio."""
    np.random.seed(42)
    keep_indices = []
    for subj in np.unique(subjects):
        subj_mask = subjects == subj
        subj_indices = np.where(subj_mask)[0]
        subj_y = y[subj_indices]
        class_counts = np.bincount(subj_y)
        if len(class_counts) < 2 or class_counts.min() == 0:
            keep_indices.extend(subj_indices.tolist())
            continue
        min_count = class_counts.min()
        for cls in range(len(class_counts)):
            cls_indices = subj_indices[subj_y == cls]
            chosen = np.random.choice(cls_indices, size=min_count, replace=False)
            keep_indices.extend(chosen.tolist())
    keep_indices = np.array(sorted(keep_indices))
    return X[keep_indices], y[keep_indices], subjects[keep_indices]


def evaluate_model(name, y_true, y_pred, subjects, class_names):
    """Compute and log evaluation metrics."""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    logger.info(f"\n  --- {name} ---")
    logger.info(f"    Accuracy:  {acc:.4f}")
    logger.info(f"    F1 Macro:  {f1:.4f}")
    logger.info(f"    Bal. Acc:  {bal_acc:.4f}")
    logger.info(f"    Kappa:     {kappa:.4f}")
    logger.info(f"    CM: {cm.tolist()}")

    # Per-class recall
    for i, cls_name in enumerate(class_names):
        recall = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        logger.info(f"    {cls_name} Recall: {recall:.3f}")

    # Per-subject accuracy
    subj_accs = {}
    for subj in np.unique(subjects):
        mask = subjects == subj
        sa = accuracy_score(y_true[mask], y_pred[mask])
        subj_accs[str(int(subj))] = float(sa)

    logger.info(f"    Per-subject: mean={np.mean(list(subj_accs.values())):.4f}, "
                 f"std={np.std(list(subj_accs.values())):.4f}")

    return {
        'accuracy': float(acc),
        'f1_macro': float(f1),
        'balanced_accuracy': float(bal_acc),
        'kappa': float(kappa),
        'confusion_matrix': cm.tolist(),
        'class_recalls': {
            cls_name: float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0
            for i, cls_name in enumerate(class_names)
        },
        'per_subject_accuracy': subj_accs,
        'mean_subject_accuracy': float(np.mean(list(subj_accs.values()))),
        'std_subject_accuracy': float(np.std(list(subj_accs.values()))),
    }


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    total_start = time.time()

    logger.info("=" * 70)
    logger.info("EXPERIMENT J: CROSS-DATASET VALIDATION ON FATIGUESET")
    logger.info("=" * 70)

    # ===================================================================
    # LOAD DATA
    # ===================================================================

    # FatigueSet (test set)
    X_test = np.nan_to_num(np.load(os.path.join(features_dir, 'fatigueset_X.npy')))
    y_test = np.load(os.path.join(features_dir, 'fatigueset_y.npy'))
    s_test = np.load(os.path.join(features_dir, 'fatigueset_subjects.npy'))

    logger.info(f"\n  FatigueSet (TEST): {X_test.shape[0]:,} samples, "
                 f"{len(np.unique(s_test))} subjects")
    logger.info(f"  Alert: {(y_test==0).sum():,}, Fatigued: {(y_test==1).sum():,}")

    # SEED-VIG (fatigue training set)
    X_fat = np.nan_to_num(np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy')))
    y_fat_raw = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_fat = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fat = np.where(y_fat_raw == 2, 1, 0).astype(np.int32)

    logger.info(f"\n  SEED-VIG (TRAIN - Fatigue): {X_fat.shape[0]:,} samples, "
                 f"{len(np.unique(s_fat))} subjects")
    logger.info(f"  Alert: {(y_fat==0).sum():,}, Fatigued: {(y_fat==1).sum():,}")

    # SAM40 (stress training set)
    X_str = np.nan_to_num(np.load(os.path.join(features_dir, 'sam40_X.npy')))
    y_str = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_str = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    logger.info(f"\n  SAM40 (TRAIN - Stress): {X_str.shape[0]:,} samples, "
                 f"{len(np.unique(s_str))} subjects")
    logger.info(f"  Relaxed: {(y_str==0).sum():,}, Stressed: {(y_str==1).sum():,}")

    # ===================================================================
    # LOAD TUNED HYPERPARAMETERS FROM EXP I
    # ===================================================================
    with open('results/reports/exp_i_fatigue.json') as f:
        fatigue_params = json.load(f)['tuned_params']
    with open('results/reports/exp_i_stress.json') as f:
        stress_params = json.load(f)['tuned_params']

    all_results = {}

    # ===================================================================
    # MODEL 1: FATIGUE XGBOOST — NO CALIBRATION
    # ===================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("MODEL 1: Fatigue XGBoost (no calibration)")
    logger.info(f"{'='*60}")

    xgb_params = {k: v for k, v in fatigue_params['xgboost'].items()}
    # Convert string types back
    for k in ['n_estimators', 'max_depth', 'min_child_weight']:
        if k in xgb_params:
            xgb_params[k] = int(xgb_params[k])
    for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda', 'gamma']:
        if k in xgb_params:
            xgb_params[k] = float(xgb_params[k])

    pipe_fat = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            **xgb_params,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    pipe_fat.fit(X_fat, y_fat)
    y_pred_1 = pipe_fat.predict(X_test)
    all_results['fatigue_xgb_no_cal'] = evaluate_model(
        "Fatigue XGBoost (no cal)", y_test, y_pred_1, s_test,
        ['Alert', 'Fatigued']
    )

    # ===================================================================
    # MODEL 2: FATIGUE XGBOOST — 30s CALIBRATION
    # ===================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("MODEL 2: Fatigue XGBoost (30s calibration)")
    logger.info(f"{'='*60}")

    # Calibrate training data
    X_fat_cal, fat_cal_mask = calibrate_features(X_fat, s_fat, n_calib=14)
    X_fat_train = X_fat_cal[fat_cal_mask]
    y_fat_train = y_fat[fat_cal_mask]

    # Calibrate test data
    X_test_cal, test_cal_mask = calibrate_features(X_test, s_test, n_calib=14)
    X_test_cal_filtered = X_test_cal[test_cal_mask]
    y_test_cal_filtered = y_test[test_cal_mask]
    s_test_cal_filtered = s_test[test_cal_mask]

    logger.info(f"  Train after cal: {X_fat_train.shape[0]:,} (from {X_fat.shape[0]:,})")
    logger.info(f"  Test after cal:  {X_test_cal_filtered.shape[0]:,} (from {X_test.shape[0]:,})")

    pipe_fat_cal = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            **xgb_params,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    pipe_fat_cal.fit(X_fat_train, y_fat_train)
    y_pred_2 = pipe_fat_cal.predict(X_test_cal_filtered)
    all_results['fatigue_xgb_30s_cal'] = evaluate_model(
        "Fatigue XGBoost (30s cal)", y_test_cal_filtered, y_pred_2,
        s_test_cal_filtered, ['Alert', 'Fatigued']
    )

    # ===================================================================
    # MODEL 3: STRESS LIGHTGBM + CLASS WEIGHT — 30s CALIBRATION
    # ===================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("MODEL 3: Stress LightGBM + Class Weight (30s cal)")
    logger.info("  Mapping: Alert→Relaxed(0), Fatigued→Stressed(1)")
    logger.info(f"{'='*60}")

    lgbm_cw_params = {k: v for k, v in stress_params['lightgbm_class_weight'].items()}
    for k in ['n_estimators', 'max_depth', 'min_child_samples', 'num_leaves']:
        if k in lgbm_cw_params:
            lgbm_cw_params[k] = int(lgbm_cw_params[k])
    for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda']:
        if k in lgbm_cw_params:
            lgbm_cw_params[k] = float(lgbm_cw_params[k])

    # Calibrate SAM40 training data
    X_str_cal, str_cal_mask = calibrate_features(X_str, s_str, n_calib=14)
    X_str_train = X_str_cal[str_cal_mask]
    y_str_train = y_str[str_cal_mask]

    pipe_stress_cw = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            **lgbm_cw_params,
            class_weight='balanced',
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])
    pipe_stress_cw.fit(X_str_train, y_str_train)
    y_pred_3 = pipe_stress_cw.predict(X_test_cal_filtered)
    all_results['stress_lgbm_cw_30s_cal'] = evaluate_model(
        "Stress LightGBM+CW (30s cal) → FatigueSet",
        y_test_cal_filtered, y_pred_3, s_test_cal_filtered,
        ['Alert/Relaxed', 'Fatigued/Stressed']
    )

    # ===================================================================
    # MODEL 4: STRESS LIGHTGBM + UNDERSAMPLE — 30s CALIBRATION
    # ===================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("MODEL 4: Stress LightGBM + Undersample (30s cal)")
    logger.info("  Mapping: Alert→Relaxed(0), Fatigued→Stressed(1)")
    logger.info(f"{'='*60}")

    lgbm_us_params = {k: v for k, v in stress_params['lightgbm_undersample'].items()}
    for k in ['n_estimators', 'max_depth', 'min_child_samples', 'num_leaves']:
        if k in lgbm_us_params:
            lgbm_us_params[k] = int(lgbm_us_params[k])
    for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda']:
        if k in lgbm_us_params:
            lgbm_us_params[k] = float(lgbm_us_params[k])

    # Undersample SAM40 training data
    X_str_us, y_str_us, s_str_us = undersample_by_subject(
        X_str_train, y_str_train, s_str[str_cal_mask]
    )
    logger.info(f"  SAM40 after undersample: {X_str_us.shape[0]:,} "
                 f"(Relaxed: {(y_str_us==0).sum()}, Stressed: {(y_str_us==1).sum()})")

    pipe_stress_us = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            **lgbm_us_params,
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])
    pipe_stress_us.fit(X_str_us, y_str_us)
    y_pred_4 = pipe_stress_us.predict(X_test_cal_filtered)
    all_results['stress_lgbm_undersample_30s_cal'] = evaluate_model(
        "Stress LightGBM+Undersample (30s cal) → FatigueSet",
        y_test_cal_filtered, y_pred_4, s_test_cal_filtered,
        ['Alert/Relaxed', 'Fatigued/Stressed']
    )

    # ===================================================================
    # COMPARISON WITH EXP F BASELINE
    # ===================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT J: GRAND COMPARISON")
    logger.info(f"{'='*70}")

    # Load Exp F baseline if available
    exp_f_baseline = None
    try:
        with open('results/reports/exp_f_fatigueset.json') as f:
            exp_f = json.load(f)
        exp_f_baseline = exp_f['cross_dataset_evaluation'].get(
            'Fatigue XGBoost (10F-tuned)', {}
        )
    except:
        pass

    header = (f"  {'Model':<45} {'Acc':<8} {'F1':<8} {'BalAcc':<8} "
              f"{'Cls0 Rec':<10} {'Cls1 Rec'}")
    logger.info(f"\n{header}")
    logger.info(f"  {'-'*90}")

    if exp_f_baseline and 'accuracy' in exp_f_baseline:
        cm_f = exp_f_baseline.get('confusion_matrix', [[0,0],[0,0]])
        c0r = cm_f[0][0] / sum(cm_f[0]) if sum(cm_f[0]) > 0 else 0
        c1r = cm_f[1][1] / sum(cm_f[1]) if sum(cm_f[1]) > 0 else 0
        logger.info(
            f"  {'[Exp F] Fat XGB (10F-tuned, no cal)':<45} "
            f"{exp_f_baseline['accuracy']:.4f}   "
            f"{exp_f_baseline['f1_macro']:.4f}   "
            f"{'N/A':<8} "
            f"{c0r:.3f}      {c1r:.3f}"
        )

    for key, label in [
        ('fatigue_xgb_no_cal', 'Fat XGBoost (Exp I, no cal)'),
        ('fatigue_xgb_30s_cal', 'Fat XGBoost (Exp I, 30s cal)'),
        ('stress_lgbm_cw_30s_cal', 'Stress LightGBM+CW (30s cal)'),
        ('stress_lgbm_undersample_30s_cal', 'Stress LightGBM+US (30s cal)'),
    ]:
        r = all_results.get(key, {})
        if 'accuracy' in r:
            logger.info(
                f"  {label:<45} "
                f"{r['accuracy']:.4f}   "
                f"{r['f1_macro']:.4f}   "
                f"{r['balanced_accuracy']:.4f}   "
                f"{list(r['class_recalls'].values())[0]:.3f}      "
                f"{list(r['class_recalls'].values())[1]:.3f}"
            )

    total_time = time.time() - total_start
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/exp_j_crosstest.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
