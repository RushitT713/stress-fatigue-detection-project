"""
Experiment M: Cross-Dataset Evaluation of Exp I LOSO Winners
=============================================================
Tests the Experiment I LOSO champion models on cross-dataset evaluation.

Stress Models (trained on SAM40, 40 subjects) -> Tested on DEAP (32 subjects):
  1. LightGBM + Class Weight + 30s Cal   (LOSO: 74.00%)
  2. LightGBM + Undersample + 30s Cal    (LOSO: 69.72%)

Fatigue Model (trained on SEED-VIG, 21 subjects) -> Tested on DEAP:
  3. XGBoost + 30s Cal                   (LOSO: 81.44%)
  Note: DEAP has no fatigue labels, so we test fatigue detection on
        DEAP's low-arousal (arousal <= 4) as "fatigued-like" proxy.
        This is a cross-TASK test, not true cross-dataset fatigue.

Author: EEG Research Project
Date: 2026-08-05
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
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, balanced_accuracy_score
)
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('results/reports/exp_m_crossdataset.log', mode='w', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def calibrate_features(X, subjects, n_calib=14):
    """Per-subject calibration: subtract mean of first n_calib windows."""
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
    """Per-subject random undersampling to 1:1 ratio."""
    np.random.seed(42)
    keep = []
    for subj in np.unique(subjects):
        subj_mask = subjects == subj
        subj_idx = np.where(subj_mask)[0]
        subj_y = y[subj_idx]
        counts = np.bincount(subj_y)
        if len(counts) < 2 or counts.min() == 0:
            keep.extend(subj_idx.tolist())
            continue
        mc = counts.min()
        for cls in range(len(counts)):
            cls_idx = subj_idx[subj_y == cls]
            chosen = np.random.choice(cls_idx, size=mc, replace=False)
            keep.extend(chosen.tolist())
    keep = np.array(sorted(keep))
    return X[keep], y[keep], subjects[keep]


def evaluate(name, y_true, y_pred, subjects, class_names):
    """Compute and log metrics."""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    recalls = {}
    for i, cn in enumerate(class_names):
        recalls[cn] = float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0

    per_subj = {}
    for subj in np.unique(subjects):
        mask = subjects == subj
        per_subj[str(int(subj))] = float(accuracy_score(y_true[mask], y_pred[mask]))

    logger.info(f"\n  --- {name} ---")
    logger.info(f"    Accuracy:      {acc:.4f}")
    logger.info(f"    F1 Macro:      {f1:.4f}")
    logger.info(f"    Balanced Acc:  {bal_acc:.4f}")
    logger.info(f"    Kappa:         {kappa:.4f}")
    logger.info(f"    CM: {cm.tolist()}")
    for cn, rec in recalls.items():
        logger.info(f"    {cn} Recall: {rec:.4f}")
    logger.info(f"    Per-subject: mean={np.mean(list(per_subj.values())):.4f}, "
                 f"std={np.std(list(per_subj.values())):.4f}")

    return {
        'accuracy': float(acc), 'f1_macro': float(f1),
        'balanced_accuracy': float(bal_acc), 'kappa': float(kappa),
        'confusion_matrix': cm.tolist(),
        'class_recalls': recalls,
        'per_subject_accuracy': per_subj,
        'mean_subject_accuracy': float(np.mean(list(per_subj.values()))),
        'std_subject_accuracy': float(np.std(list(per_subj.values()))),
    }


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    total_start = time.time()
    all_results = {}

    logger.info("=" * 70)
    logger.info("EXPERIMENT M: CROSS-DATASET EVALUATION OF EXP I LOSO WINNERS")
    logger.info("=" * 70)

    # Load tuned hyperparameters from Exp I
    with open('results/reports/exp_i_stress.json') as f:
        stress_params = json.load(f)['tuned_params']
    with open('results/reports/exp_i_fatigue.json') as f:
        fatigue_params = json.load(f)['tuned_params']

    # ===================================================================
    # LOAD DATASETS
    # ===================================================================

    # SAM40 (stress training set)
    X_sam = np.nan_to_num(np.load(os.path.join(features_dir, 'sam40_X.npy')))
    y_sam = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    # DEAP (stress test set)
    X_deap = np.nan_to_num(np.load(os.path.join(features_dir, 'deap_X.npy')))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    s_deap = np.load(os.path.join(features_dir, 'deap_subjects.npy'))

    # SEED-VIG (fatigue training set)
    X_vig = np.nan_to_num(np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy')))
    y_vig_raw = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fat = np.where(y_vig_raw == 2, 1, 0).astype(np.int32)

    logger.info(f"\nSAM40 (TRAIN - Stress):  {X_sam.shape[0]:,} samples, "
                 f"{len(np.unique(s_sam))} subj "
                 f"(Relaxed: {(y_sam==0).sum()}, Stressed: {(y_sam==1).sum()})")
    logger.info(f"DEAP (TEST - Stress):    {X_deap.shape[0]:,} samples, "
                 f"{len(np.unique(s_deap))} subj "
                 f"(Relaxed: {(y_deap==0).sum()}, Stressed: {(y_deap==1).sum()})")
    logger.info(f"SEED-VIG (TRAIN - Fat):  {X_vig.shape[0]:,} samples, "
                 f"{len(np.unique(s_vig))} subj "
                 f"(Alert: {(y_fat==0).sum()}, Fatigued: {(y_fat==1).sum()})")

    # ===================================================================
    # CALIBRATE ALL DATASETS (30s = 14 windows)
    # ===================================================================
    logger.info(f"\nCalibrating all datasets (30s = 14 windows)...")

    X_sam_cal, sam_mask = calibrate_features(X_sam, s_sam, n_calib=14)
    X_sam_train = X_sam_cal[sam_mask]
    y_sam_train = y_sam[sam_mask]
    s_sam_train = s_sam[sam_mask]

    X_deap_cal, deap_mask = calibrate_features(X_deap, s_deap, n_calib=14)
    X_deap_test = X_deap_cal[deap_mask]
    y_deap_test = y_deap[deap_mask]
    s_deap_test = s_deap[deap_mask]

    X_vig_cal, vig_mask = calibrate_features(X_vig, s_vig, n_calib=14)
    X_vig_train = X_vig_cal[vig_mask]
    y_fat_train = y_fat[vig_mask]

    logger.info(f"  SAM40 after cal:   {X_sam_train.shape[0]:,} (from {X_sam.shape[0]:,})")
    logger.info(f"  DEAP after cal:    {X_deap_test.shape[0]:,} (from {X_deap.shape[0]:,})")
    logger.info(f"  SEED-VIG after cal: {X_vig_train.shape[0]:,} (from {X_vig.shape[0]:,})")

    # ===================================================================
    # MODEL 1: STRESS LightGBM + Class Weight (74.00% LOSO)
    #          Train: SAM40 (calibrated) -> Test: DEAP (calibrated)
    # ===================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("MODEL 1: Stress LightGBM + Class Weight + 30s Cal")
    logger.info(f"  LOSO on SAM40: 74.00% | Now testing: SAM40 -> DEAP")
    logger.info(f"{'='*60}")

    lgbm_cw_params = {k: v for k, v in stress_params['lightgbm_class_weight'].items()}
    for k in ['n_estimators', 'max_depth', 'min_child_samples', 'num_leaves']:
        if k in lgbm_cw_params: lgbm_cw_params[k] = int(lgbm_cw_params[k])
    for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda']:
        if k in lgbm_cw_params: lgbm_cw_params[k] = float(lgbm_cw_params[k])

    pipe_cw = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            **lgbm_cw_params,
            class_weight='balanced',
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])
    pipe_cw.fit(X_sam_train, y_sam_train)
    y_pred_1 = pipe_cw.predict(X_deap_test)
    all_results['stress_lgbm_cw_sam40_to_deap'] = evaluate(
        "Stress LightGBM+CW: SAM40 -> DEAP",
        y_deap_test, y_pred_1, s_deap_test,
        ['Relaxed', 'Stressed']
    )

    # ===================================================================
    # MODEL 2: STRESS LightGBM + Undersample (69.72% LOSO)
    #          Train: SAM40 undersampled (calibrated) -> Test: DEAP
    # ===================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("MODEL 2: Stress LightGBM + Undersample + 30s Cal")
    logger.info(f"  LOSO on SAM40: 69.72% | Now testing: SAM40 -> DEAP")
    logger.info(f"{'='*60}")

    lgbm_us_params = {k: v for k, v in stress_params['lightgbm_undersample'].items()}
    for k in ['n_estimators', 'max_depth', 'min_child_samples', 'num_leaves']:
        if k in lgbm_us_params: lgbm_us_params[k] = int(lgbm_us_params[k])
    for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda']:
        if k in lgbm_us_params: lgbm_us_params[k] = float(lgbm_us_params[k])

    # Undersample SAM40 training data
    X_sam_us, y_sam_us, s_sam_us = undersample_by_subject(
        X_sam_train, y_sam_train, s_sam_train
    )
    logger.info(f"  SAM40 after undersample: {X_sam_us.shape[0]:,} "
                 f"(Relaxed: {(y_sam_us==0).sum()}, Stressed: {(y_sam_us==1).sum()})")

    pipe_us = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            **lgbm_us_params,
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])
    pipe_us.fit(X_sam_us, y_sam_us)
    y_pred_2 = pipe_us.predict(X_deap_test)
    all_results['stress_lgbm_us_sam40_to_deap'] = evaluate(
        "Stress LightGBM+US: SAM40 -> DEAP",
        y_deap_test, y_pred_2, s_deap_test,
        ['Relaxed', 'Stressed']
    )

    # ===================================================================
    # MODEL 3: FATIGUE XGBoost + 30s Cal (81.44% LOSO)
    #          Train: SEED-VIG (calibrated) -> Test: DEAP
    #          DEAP Mapping: Relaxed (low arousal) -> Alert-like (0)
    #                        Stressed (high arousal) -> Fatigued-like (1)
    #          Note: This is a CROSS-TASK test, not true fatigue testing
    # ===================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("MODEL 3: Fatigue XGBoost + 30s Cal (Cross-Task)")
    logger.info(f"  LOSO on SEED-VIG: 81.44% | Now testing: SEED-VIG -> DEAP")
    logger.info(f"  DEAP has no fatigue labels. Using stress labels as proxy:")
    logger.info(f"  Relaxed(0) -> Alert-like(0), Stressed(1) -> Active/Not-Fatigued")
    logger.info(f"{'='*60}")

    xgb_params = {k: v for k, v in fatigue_params['xgboost'].items()}
    for k in ['n_estimators', 'max_depth', 'min_child_weight']:
        if k in xgb_params: xgb_params[k] = int(xgb_params[k])
    for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda', 'gamma']:
        if k in xgb_params: xgb_params[k] = float(xgb_params[k])

    pipe_fat = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            **xgb_params,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    pipe_fat.fit(X_vig_train, y_fat_train)
    y_pred_3 = pipe_fat.predict(X_deap_test)

    # Show prediction distribution on DEAP
    pred_counts = np.bincount(y_pred_3, minlength=2)
    logger.info(f"\n  Fatigue model predictions on DEAP:")
    logger.info(f"    Predicted Alert (0):    {pred_counts[0]} ({100*pred_counts[0]/len(y_pred_3):.1f}%)")
    logger.info(f"    Predicted Fatigued (1): {pred_counts[1]} ({100*pred_counts[1]/len(y_pred_3):.1f}%)")

    # Cross-tab: what does fatigue model say about DEAP's stressed vs relaxed?
    for cls, lbl in [(0, 'Relaxed'), (1, 'Stressed')]:
        mask = y_deap_test == cls
        if mask.sum() == 0:
            continue
        preds_for_cls = y_pred_3[mask]
        n_alert = (preds_for_cls == 0).sum()
        n_fat = (preds_for_cls == 1).sum()
        total = mask.sum()
        logger.info(f"    DEAP {lbl} ({total}): -> Alert: {n_alert} ({100*n_alert/total:.1f}%), "
                     f"Fatigued: {n_fat} ({100*n_fat/total:.1f}%)")

    all_results['fatigue_xgb_seedvig_to_deap'] = {
        'note': 'Cross-task test: fatigue model on stress-labeled data',
        'total_predictions': int(len(y_pred_3)),
        'predicted_alert': int(pred_counts[0]),
        'predicted_fatigued': int(pred_counts[1]),
        'deap_relaxed_predicted_alert': int((y_pred_3[y_deap_test == 0] == 0).sum()),
        'deap_relaxed_predicted_fatigued': int((y_pred_3[y_deap_test == 0] == 1).sum()),
        'deap_stressed_predicted_alert': int((y_pred_3[y_deap_test == 1] == 0).sum()),
        'deap_stressed_predicted_fatigued': int((y_pred_3[y_deap_test == 1] == 1).sum()),
    }

    # ===================================================================
    # ALSO: Compare with Phase 4 cross-dataset (Exp L results)
    # ===================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("GRAND COMPARISON: CROSS-DATASET (SAM40 -> DEAP)")
    logger.info(f"{'='*70}")

    exp_l_baseline = None
    try:
        with open('results/reports/exp_l_phase4_loso.json') as f:
            exp_l = json.load(f)
        exp_l_baseline = exp_l.get('stress_xgb_sam40_to_deap', {})
    except:
        pass

    header = f"  {'Model':<50} {'Acc':<8} {'F1':<8} {'BalAcc':<8} {'Rel.Rec':<10} {'Str.Rec'}"
    logger.info(f"\n{header}")
    logger.info(f"  {'-'*90}")

    if exp_l_baseline and 'accuracy' in exp_l_baseline:
        cr = exp_l_baseline.get('class_recalls', {})
        logger.info(
            f"  {'[Phase 4] XGB (10F-tuned, SAM40->DEAP)':<50} "
            f"{exp_l_baseline['accuracy']:.4f}   "
            f"{exp_l_baseline['f1_macro']:.4f}   "
            f"{exp_l_baseline.get('balanced_accuracy', 0):.4f}   "
            f"{cr.get('Relaxed', 0):.4f}     "
            f"{cr.get('Stressed', 0):.4f}"
        )

    for key, label in [
        ('stress_lgbm_cw_sam40_to_deap', '[Exp I] LightGBM+CW (74% LOSO, SAM40->DEAP)'),
        ('stress_lgbm_us_sam40_to_deap', '[Exp I] LightGBM+US (70% LOSO, SAM40->DEAP)'),
    ]:
        r = all_results.get(key, {})
        if 'accuracy' in r:
            cr = r.get('class_recalls', {})
            logger.info(
                f"  {label:<50} "
                f"{r['accuracy']:.4f}   "
                f"{r['f1_macro']:.4f}   "
                f"{r['balanced_accuracy']:.4f}   "
                f"{cr.get('Relaxed', 0):.4f}     "
                f"{cr.get('Stressed', 0):.4f}"
            )

    total_time = time.time() - total_start
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/exp_m_crossdataset.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
