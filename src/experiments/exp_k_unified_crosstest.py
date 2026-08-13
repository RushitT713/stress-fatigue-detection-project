"""
Experiment K: Cross-Dataset Validation of Unified 3-Class Models on FatigueSet
==============================================================================
Evaluates Unified 3-Class Models (Relaxed=0, Stressed=1, Fatigued=2)
on the unseen FatigueSet dataset (Alert=0, Fatigued=1, 7,103 samples, 12 subjects).

Evaluates:
  1. Prediction distributions (how many Alert/Fatigued are classified as 0, 1, or 2)
  2. Direct Mapping Accuracy: Alert -> 0 (Relaxed), Fatigued -> 2 (Fatigued)
  3. Fatigue Detection Binary Accuracy: Non-Fatigued (0 or 1) vs Fatigued (2)
  4. Per-subject breakdown across all 12 subjects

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
import joblib

from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, balanced_accuracy_score
)

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('results/reports/exp_k_unified_fatigueset.log', mode='w', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def evaluate_unified_on_fatigueset(model_name, model_pipe, X_test, y_test, s_test):
    """
    Evaluates a 3-class unified model on FatigueSet.
    y_test: 0 = Alert, 1 = Fatigued
    y_pred_3class: 0 = Relaxed, 1 = Stressed, 2 = Fatigued
    """
    y_pred_3class = model_pipe.predict(X_test)
    
    # 1. 3-class prediction breakdown
    total_alert = int(np.sum(y_test == 0))
    total_fatigued = int(np.sum(y_test == 1))
    
    alert_mask = (y_test == 0)
    fatigue_mask = (y_test == 1)
    
    alert_preds = np.bincount(y_pred_3class[alert_mask], minlength=3)
    fatigue_preds = np.bincount(y_pred_3class[fatigue_mask], minlength=3)
    
    # 2. Binary Reduction A: Fatigue Detection (Class 2 vs Non-2)
    # Ground Truth: Alert=0, Fatigued=1
    # Predicted: Non-Fatigued (0 or 1) -> 0, Fatigued (2) -> 1
    y_pred_bin_fatigue = np.where(y_pred_3class == 2, 1, 0)
    
    acc_bin = accuracy_score(y_test, y_pred_bin_fatigue)
    f1_bin = f1_score(y_test, y_pred_bin_fatigue, average='macro', zero_division=0)
    bal_acc_bin = balanced_accuracy_score(y_test, y_pred_bin_fatigue)
    cm_bin = confusion_matrix(y_test, y_pred_bin_fatigue)
    kappa_bin = cohen_kappa_score(y_test, y_pred_bin_fatigue)
    
    alert_recall = cm_bin[0, 0] / cm_bin[0].sum() if cm_bin[0].sum() > 0 else 0
    fatigue_recall = cm_bin[1, 1] / cm_bin[1].sum() if cm_bin[1].sum() > 0 else 0
    
    # 3. Binary Reduction B: Direct 3-Class Mapping
    # Ground Truth mapped to 3-class: Alert -> 0, Fatigued -> 2
    # Predicted is exact 3-class. If it predicts 1 (Stressed), it is an error.
    y_test_3class_target = np.where(y_test == 1, 2, 0)
    direct_acc = accuracy_score(y_test_3class_target, y_pred_3class)
    
    # Per-subject analysis
    subj_accs_bin = {}
    for subj in np.unique(s_test):
        mask = s_test == subj
        sa = accuracy_score(y_test[mask], y_pred_bin_fatigue[mask])
        subj_accs_bin[str(int(subj))] = float(sa)
        
    logger.info(f"\n============================================================")
    logger.info(f"MODEL: {model_name}")
    logger.info(f"============================================================")
    logger.info(f"  --- 3-Class Prediction Breakdown on FatigueSet ---")
    logger.info(f"    True Alert ({total_alert} windows):")
    logger.info(f"      -> Predicted Relaxed  (0): {alert_preds[0]} ({100*alert_preds[0]/total_alert:.1f}%)")
    logger.info(f"      -> Predicted Stressed (1): {alert_preds[1]} ({100*alert_preds[1]/total_alert:.1f}%)")
    logger.info(f"      -> Predicted Fatigued (2): {alert_preds[2]} ({100*alert_preds[2]/total_alert:.1f}%)")
    
    logger.info(f"    True Fatigued ({total_fatigued} windows):")
    logger.info(f"      -> Predicted Relaxed  (0): {fatigue_preds[0]} ({100*fatigue_preds[0]/total_fatigued:.1f}%)")
    logger.info(f"      -> Predicted Stressed (1): {fatigue_preds[1]} ({100*fatigue_preds[1]/total_fatigued:.1f}%)")
    logger.info(f"      -> Predicted Fatigued (2): {fatigue_preds[2]} ({100*fatigue_preds[2]/total_fatigued:.1f}%)")
    
    logger.info(f"\n  --- Fatigue Detection Metrics (Class 2 vs Non-2) ---")
    logger.info(f"    Accuracy:          {acc_bin:.4f}")
    logger.info(f"    F1 Macro:          {f1_bin:.4f}")
    logger.info(f"    Balanced Accuracy: {bal_acc_bin:.4f}")
    logger.info(f"    Alert Recall:      {alert_recall:.4f}")
    logger.info(f"    Fatigued Recall:   {fatigue_recall:.4f}")
    logger.info(f"    Kappa:             {kappa_bin:.4f}")
    logger.info(f"    Confusion Matrix:  {cm_bin.tolist()}")
    logger.info(f"    Per-Subject Acc:   mean={np.mean(list(subj_accs_bin.values())):.4f}, std={np.std(list(subj_accs_bin.values())):.4f}")
    logger.info(f"    Direct 3-Class Exact Acc: {direct_acc:.4f}")

    return {
        'prediction_breakdown': {
            'true_alert': {
                'total': total_alert,
                'pred_relaxed_0': int(alert_preds[0]),
                'pred_stressed_1': int(alert_preds[1]),
                'pred_fatigued_2': int(alert_preds[2]),
                'pct_relaxed_0': float(alert_preds[0] / total_alert),
                'pct_stressed_1': float(alert_preds[1] / total_alert),
                'pct_fatigued_2': float(alert_preds[2] / total_alert),
            },
            'true_fatigued': {
                'total': total_fatigued,
                'pred_relaxed_0': int(fatigue_preds[0]),
                'pred_stressed_1': int(fatigue_preds[1]),
                'pred_fatigued_2': int(fatigue_preds[2]),
                'pct_relaxed_0': float(fatigue_preds[0] / total_fatigued),
                'pct_stressed_1': float(fatigue_preds[1] / total_fatigued),
                'pct_fatigued_2': float(fatigue_preds[2] / total_fatigued),
            }
        },
        'fatigue_detection_binary': {
            'accuracy': float(acc_bin),
            'f1_macro': float(f1_bin),
            'balanced_accuracy': float(bal_acc_bin),
            'alert_recall': float(alert_recall),
            'fatigued_recall': float(fatigue_recall),
            'kappa': float(kappa_bin),
            'confusion_matrix': cm_bin.tolist(),
            'per_subject_accuracy': subj_accs_bin,
            'mean_subject_accuracy': float(np.mean(list(subj_accs_bin.values()))),
            'std_subject_accuracy': float(np.std(list(subj_accs_bin.values()))),
        },
        'direct_3class_exact_accuracy': float(direct_acc),
    }


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    total_start = time.time()

    logger.info("=" * 70)
    logger.info("EXPERIMENT K: UNIFIED 3-CLASS MODELS ON FATIGUESET")
    logger.info("=" * 70)

    # Load FatigueSet features
    X_test = np.nan_to_num(np.load(os.path.join(features_dir, 'fatigueset_X.npy')))
    y_test = np.load(os.path.join(features_dir, 'fatigueset_y.npy'))
    s_test = np.load(os.path.join(features_dir, 'fatigueset_subjects.npy'))

    logger.info(f"\nFatigueSet loaded: {X_test.shape[0]:,} samples, {len(np.unique(s_test))} subjects")
    logger.info(f"  Alert (0):    {(y_test==0).sum():,} ({100*(y_test==0).sum()/len(y_test):.1f}%)")
    logger.info(f"  Fatigued (1): {(y_test==1).sum():,} ({100*(y_test==1).sum()/len(y_test):.1f}%)")

    # Unified models list
    models_to_test = [
        ('Unified LightGBM (Tuned)', 'results/models/unified_lightgbm_tuned.joblib'),
        ('Unified XGBoost (Tuned)', 'results/models/unified_xgboost_tuned.joblib'),
        ('Unified LightGBM (Default)', 'results/models/lightgbm_model.joblib'),
        ('Unified XGBoost (Default)', 'results/models/xgboost_model.joblib'),
        ('Unified RandomForest (Default)', 'results/models/randomforest_model.joblib'),
        ('Unified SVM (Default)', 'results/models/svm_model.joblib'),
    ]

    all_results = {}

    for name, path in models_to_test:
        if not os.path.exists(path):
            logger.warning(f"Model file not found: {path}, skipping...")
            continue

        try:
            pipe = joblib.load(path)
            res = evaluate_unified_on_fatigueset(name, pipe, X_test, y_test, s_test)
            all_results[name] = res
        except Exception as e:
            logger.error(f"Error evaluating {name}: {e}")
            import traceback
            traceback.print_exc()

    # Grand Comparison Table
    logger.info(f"\n\n{'='*80}")
    logger.info("GRAND COMPARISON: UNIFIED 3-CLASS MODELS ON FATIGUESET")
    logger.info(f"{'='*80}")
    header = f"  {'Model':<32} {'Bin Acc':<10} {'Bal Acc':<10} {'F1':<10} {'Alert Rec':<12} {'Fatigue Rec':<12} {'Exact 3C'}"
    logger.info(header)
    logger.info(f"  {'-'*88}")

    for name, res in all_results.items():
        bin_res = res['fatigue_detection_binary']
        logger.info(
            f"  {name:<32} "
            f"{bin_res['accuracy']:.4f}     "
            f"{bin_res['balanced_accuracy']:.4f}     "
            f"{bin_res['f1_macro']:.4f}     "
            f"{bin_res['alert_recall']:.4f}       "
            f"{bin_res['fatigued_recall']:.4f}       "
            f"{res['direct_3class_exact_accuracy']:.4f}"
        )

    # Add Dedicated Fatigue model baseline for comparison
    try:
        with open('results/reports/exp_f_fatigueset.json') as f:
            exp_f = json.load(f)
        f_base = exp_f['cross_dataset_evaluation'].get('Fatigue XGBoost (10F-tuned)', {})
        if 'accuracy' in f_base:
            cm = f_base['confusion_matrix']
            r0 = cm[0][0] / sum(cm[0])
            r1 = cm[1][1] / sum(cm[1])
            logger.info(f"  {'-'*88}")
            logger.info(
                f"  {'[Baseline] Dedicated Fat XGB':<32} "
                f"{f_base['accuracy']:.4f}     "
                f"{'N/A':<10} "
                f"{f_base['f1_macro']:.4f}     "
                f"{r0:.4f}       "
                f"{r1:.4f}       "
                f"{f_base['accuracy']:.4f}"
            )
    except Exception:
        pass

    total_time = time.time() - total_start
    logger.info(f"\nTotal time: {total_time:.1f}s")

    results_path = 'results/reports/exp_k_unified_fatigueset.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
