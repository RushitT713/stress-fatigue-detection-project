"""
Experiment G: Per-Subject Calibration Baseline
================================================
Simulates a real-world calibration phase:
  1. First N seconds of each subject's data → compute baseline feature means
  2. Subtract baseline from ALL subsequent features for that subject
  3. Train/evaluate with calibrated features using LOSO-CV

This targets the enormous per-subject LOSO variance (7%-95%) by removing
individual baseline differences in resting-state brain activity.

Calibration settings:
  - 30 seconds = ~14 windows (4s window, 50% overlap)
  - Also tests 15s and 60s calibration for comparison

Author: EEG Research Project
Date: 2026-08-01
"""

import os
import time
import json
import logging
import warnings
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, classification_report
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_g_calibration.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def calibrate_features(X, subjects, n_calib_windows=14):
    """
    Per-subject calibration: subtract each subject's baseline feature means.
    
    For each subject:
      1. Take the first `n_calib_windows` as calibration
      2. Compute mean feature values from calibration windows
      3. Subtract calibration mean from ALL of that subject's windows
      4. Return calibrated features and mask of non-calibration samples
    
    Args:
        X: Feature matrix (n_samples, n_features)
        subjects: Subject IDs (n_samples,)
        n_calib_windows: Number of windows to use for calibration
    
    Returns:
        X_calibrated: Calibrated feature matrix (same shape as X)
        calib_mask: Boolean mask, True for NON-calibration samples (usable for eval)
        calib_stats: Dict with per-subject calibration info
    """
    X_calibrated = np.copy(X)
    calib_mask = np.ones(len(X), dtype=bool)
    calib_stats = {}
    
    for subj in np.unique(subjects):
        subj_mask = subjects == subj
        subj_indices = np.where(subj_mask)[0]
        n_subj_samples = len(subj_indices)
        
        # Determine calibration size (don't use more than 30% of subject's data)
        actual_calib = min(n_calib_windows, max(1, n_subj_samples // 3))
        
        # First `actual_calib` windows are calibration
        calib_indices = subj_indices[:actual_calib]
        eval_indices = subj_indices[actual_calib:]
        
        # Compute baseline means
        baseline_mean = np.mean(X[calib_indices], axis=0)
        baseline_std = np.std(X[calib_indices], axis=0)
        baseline_std[baseline_std == 0] = 1.0  # Avoid division by zero
        
        # Calibrate ALL of this subject's windows (subtract baseline mean)
        X_calibrated[subj_indices] = X[subj_indices] - baseline_mean
        
        # Mark calibration windows as not usable for evaluation
        calib_mask[calib_indices] = False
        
        calib_stats[int(subj)] = {
            'total_windows': n_subj_samples,
            'calib_windows': actual_calib,
            'eval_windows': len(eval_indices),
        }
    
    return X_calibrated, calib_mask, calib_stats


def run_loso_calibrated(name, model_pipe, X, y, subjects, class_names, n_calib_windows=14):
    """
    LOSO-CV with per-subject calibration.
    
    For each test subject:
      1. Calibrate test subject's features using their first N windows
      2. Calibrate each training subject's features similarly
      3. Train on calibrated training data
      4. Evaluate on calibrated test data (excluding calibration windows)
    """
    logo = LeaveOneGroupOut()
    unique_subjects = np.unique(subjects)
    n_subjects = len(unique_subjects)
    
    subj_accs, subj_f1s = [], []
    all_true, all_pred = [], []
    subj_details = {}
    
    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, subjects)):
        test_subj = subjects[test_idx[0]]
        
        # --- Calibrate TRAINING subjects ---
        X_train_raw = X[train_idx]
        y_train_raw = y[train_idx]
        s_train_raw = subjects[train_idx]
        
        X_train_cal, train_mask, _ = calibrate_features(
            X_train_raw, s_train_raw, n_calib_windows
        )
        
        # Use only non-calibration samples for training
        X_train = X_train_cal[train_mask]
        y_train = y_train_raw[train_mask]
        
        # --- Calibrate TEST subject ---
        X_test_raw = X[test_idx]
        y_test_raw = y[test_idx]
        s_test_raw = subjects[test_idx]
        
        X_test_cal, test_mask, test_stats = calibrate_features(
            X_test_raw, s_test_raw, n_calib_windows
        )
        
        # Evaluate only on non-calibration samples
        X_test = X_test_cal[test_mask]
        y_test = y_test_raw[test_mask]
        
        if len(y_test) == 0:
            continue
        
        # Train and predict
        p = clone(model_pipe)
        p.fit(X_train, y_train)
        yp = p.predict(X_test)
        
        acc = accuracy_score(y_test, yp)
        f1 = f1_score(y_test, yp, average='macro', zero_division=0)
        subj_accs.append(acc)
        subj_f1s.append(f1)
        all_true.extend(y_test)
        all_pred.extend(yp)
        
        subj_details[int(test_subj)] = {
            'accuracy': float(acc),
            'f1': float(f1),
            'n_eval_samples': len(y_test),
            'n_calib_used': test_stats[int(test_subj)]['calib_windows'],
        }
        
        if (fold_idx + 1) % 10 == 0 or (fold_idx + 1) == n_subjects:
            logger.info(f"      Subject {fold_idx+1}/{n_subjects} (ID={test_subj}): "
                         f"acc={acc:.4f}, f1={f1:.4f} "
                         f"(eval={len(y_test)}, calib={test_stats[int(test_subj)]['calib_windows']})")
    
    all_true, all_pred = np.array(all_true), np.array(all_pred)
    cm = confusion_matrix(all_true, all_pred)
    
    return {
        'overall_accuracy': float(accuracy_score(all_true, all_pred)),
        'mean_subject_accuracy': float(np.mean(subj_accs)),
        'std_subject_accuracy': float(np.std(subj_accs)),
        'overall_f1_macro': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'kappa': float(cohen_kappa_score(all_true, all_pred)),
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(
            all_true, all_pred, target_names=class_names,
            output_dict=True, zero_division=0
        ),
        'min_subject_acc': float(np.min(subj_accs)),
        'max_subject_acc': float(np.max(subj_accs)),
        'n_subjects': n_subjects,
        'subject_accuracies': [float(x) for x in subj_accs],
        'subject_details': subj_details,
    }


def run_loso_uncalibrated(model_pipe, X, y, subjects, class_names):
    """Standard LOSO-CV without calibration (for comparison)."""
    logo = LeaveOneGroupOut()
    accs, f1s = [], []
    all_true, all_pred = [], []
    
    for train_idx, test_idx in logo.split(X, y, subjects):
        p = clone(model_pipe)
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
        'min_subject_acc': float(np.min(accs)),
        'max_subject_acc': float(np.max(accs)),
    }


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    
    total_start = time.time()
    all_results = {}
    
    logger.info("=" * 70)
    logger.info("EXPERIMENT G: PER-SUBJECT CALIBRATION BASELINE")
    logger.info("Simulating real-world 30-second calibration on startup")
    logger.info("=" * 70)
    
    # Calibration durations to test
    # 4s window, 50% overlap = 2s stride -> N windows = duration / 2s
    calib_configs = {
        '15s': 7,     # ~7 windows
        '30s': 14,    # ~14 windows (primary)
        '60s': 29,    # ~29 windows
    }
    
    # ==================================================================
    # PART 1: FATIGUE (SEED-VIG) — Most promising for calibration
    # ==================================================================
    logger.info(f"\n{'='*60}")
    logger.info("PART 1: FATIGUE (SEED-VIG) — Per-Subject Calibration")
    logger.info(f"{'='*60}")
    
    X_vig = np.nan_to_num(np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy')))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fatigue = np.where(y_vig == 2, 1, 0).astype(np.int32)
    
    logger.info(f"  {X_vig.shape[0]:,} samples, {len(np.unique(s_vig))} subjects")
    for cls, cnt in zip(*np.unique(y_fatigue, return_counts=True)):
        lbl = ["Alert", "Fatigued"][cls]
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y_fatigue):.1f}%)")
    
    # Best fatigue model (GKF-tuned XGBoost from Exp E)
    fatigue_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=294, max_depth=6, learning_rate=0.0188,
            subsample=0.638, colsample_bytree=0.513,
            reg_alpha=0.077, reg_lambda=0.000248,
            min_child_weight=10, gamma=0.631,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    # Uncalibrated baseline
    logger.info(f"\n  [Baseline] LOSO without calibration...")
    t0 = time.time()
    uncal_fat = run_loso_uncalibrated(fatigue_pipe, X_vig, y_fatigue, s_vig,
                                       ["Alert", "Fatigued"])
    logger.info(f"    Accuracy: {uncal_fat['overall_accuracy']:.4f}")
    logger.info(f"    F1: {uncal_fat['overall_f1_macro']:.4f}")
    logger.info(f"    Std: {uncal_fat['std_subject_accuracy']:.4f}")
    logger.info(f"    Range: [{uncal_fat['min_subject_acc']:.4f}, {uncal_fat['max_subject_acc']:.4f}]")
    logger.info(f"    Time: {time.time()-t0:.0f}s")
    
    all_results['fatigue_uncalibrated'] = uncal_fat
    
    # Calibrated with different durations
    fatigue_cal_results = {}
    for duration_name, n_windows in calib_configs.items():
        logger.info(f"\n  [{duration_name} calibration] LOSO with {n_windows}-window calibration...")
        t0 = time.time()
        cal_res = run_loso_calibrated(
            f"Fatigue ({duration_name} cal)", fatigue_pipe,
            X_vig, y_fatigue, s_vig,
            ["Alert", "Fatigued"],
            n_calib_windows=n_windows
        )
        logger.info(f"    Accuracy: {cal_res['overall_accuracy']:.4f} "
                     f"(delta: {cal_res['overall_accuracy'] - uncal_fat['overall_accuracy']:+.4f})")
        logger.info(f"    F1: {cal_res['overall_f1_macro']:.4f}")
        logger.info(f"    Std: {cal_res['std_subject_accuracy']:.4f} "
                     f"(was: {uncal_fat['std_subject_accuracy']:.4f})")
        logger.info(f"    Range: [{cal_res['min_subject_acc']:.4f}, {cal_res['max_subject_acc']:.4f}]")
        logger.info(f"    CM: {cal_res['confusion_matrix']}")
        logger.info(f"    Time: {time.time()-t0:.0f}s")
        
        fatigue_cal_results[duration_name] = cal_res
    
    all_results['fatigue_calibrated'] = fatigue_cal_results
    
    # ==================================================================
    # PART 2: STRESS (SAM40) — Calibration
    # ==================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("PART 2: STRESS (SAM40) — Per-Subject Calibration")
    logger.info(f"{'='*60}")
    
    X_sam40 = np.nan_to_num(np.load(os.path.join(features_dir, 'sam40_X.npy')))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))
    
    logger.info(f"  {X_sam40.shape[0]:,} samples, {len(np.unique(s_sam40))} subjects")
    for cls, cnt in zip(*np.unique(y_sam40, return_counts=True)):
        lbl = ["Relaxed", "Stressed"][cls]
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y_sam40):.1f}%)")
    
    # SAM40: each subject has 132 windows (4 tasks x 3 trials x 11 windows)
    # 30s calibration = 14 windows out of 132 (~10.6%)
    
    # Best stress model (GKF-tuned XGBoost from Exp E)
    stress_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=466, max_depth=4, learning_rate=0.0102,
            subsample=0.853, colsample_bytree=0.425,
            reg_alpha=0.483, reg_lambda=0.015,
            min_child_weight=1, gamma=0.803,
            scale_pos_weight=1.328,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    # Uncalibrated baseline
    logger.info(f"\n  [Baseline] LOSO without calibration...")
    t0 = time.time()
    uncal_str = run_loso_uncalibrated(stress_pipe, X_sam40, y_sam40, s_sam40,
                                       ["Relaxed", "Stressed"])
    logger.info(f"    Accuracy: {uncal_str['overall_accuracy']:.4f}")
    logger.info(f"    F1: {uncal_str['overall_f1_macro']:.4f}")
    logger.info(f"    Std: {uncal_str['std_subject_accuracy']:.4f}")
    logger.info(f"    Range: [{uncal_str['min_subject_acc']:.4f}, {uncal_str['max_subject_acc']:.4f}]")
    logger.info(f"    Time: {time.time()-t0:.0f}s")
    
    all_results['stress_uncalibrated'] = uncal_str
    
    # Calibrated
    stress_cal_results = {}
    for duration_name, n_windows in calib_configs.items():
        logger.info(f"\n  [{duration_name} calibration] LOSO with {n_windows}-window calibration...")
        t0 = time.time()
        cal_res = run_loso_calibrated(
            f"Stress ({duration_name} cal)", stress_pipe,
            X_sam40, y_sam40, s_sam40,
            ["Relaxed", "Stressed"],
            n_calib_windows=n_windows
        )
        logger.info(f"    Accuracy: {cal_res['overall_accuracy']:.4f} "
                     f"(delta: {cal_res['overall_accuracy'] - uncal_str['overall_accuracy']:+.4f})")
        logger.info(f"    F1: {cal_res['overall_f1_macro']:.4f}")
        logger.info(f"    Std: {cal_res['std_subject_accuracy']:.4f} "
                     f"(was: {uncal_str['std_subject_accuracy']:.4f})")
        logger.info(f"    Range: [{cal_res['min_subject_acc']:.4f}, {cal_res['max_subject_acc']:.4f}]")
        logger.info(f"    CM: {cal_res['confusion_matrix']}")
        logger.info(f"    Time: {time.time()-t0:.0f}s")
        
        stress_cal_results[duration_name] = cal_res
    
    all_results['stress_calibrated'] = stress_cal_results
    
    # ==================================================================
    # GRAND SUMMARY
    # ==================================================================
    total_time = time.time() - total_start
    
    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT G: GRAND SUMMARY")
    logger.info(f"{'='*70}")
    
    logger.info(f"\n  FATIGUE (SEED-VIG, XGBoost GKF-tuned):")
    logger.info(f"  {'Setting':<25} {'LOSO Acc':<12} {'F1':<10} {'Std':<10} {'Min-Max'}")
    logger.info(f"  {'-'*70}")
    logger.info(f"  {'No calibration':<25} {uncal_fat['overall_accuracy']:.4f}       "
                 f"{uncal_fat['overall_f1_macro']:.4f}     {uncal_fat['std_subject_accuracy']:.4f}     "
                 f"[{uncal_fat['min_subject_acc']:.2f}, {uncal_fat['max_subject_acc']:.2f}]")
    for dur, r in fatigue_cal_results.items():
        delta = r['overall_accuracy'] - uncal_fat['overall_accuracy']
        logger.info(f"  {dur + ' calibration':<25} {r['overall_accuracy']:.4f}       "
                     f"{r['overall_f1_macro']:.4f}     {r['std_subject_accuracy']:.4f}     "
                     f"[{r['min_subject_acc']:.2f}, {r['max_subject_acc']:.2f}] ({delta:+.4f})")
    
    logger.info(f"\n  STRESS (SAM40, XGBoost GKF-tuned):")
    logger.info(f"  {'Setting':<25} {'LOSO Acc':<12} {'F1':<10} {'Std':<10} {'Min-Max'}")
    logger.info(f"  {'-'*70}")
    logger.info(f"  {'No calibration':<25} {uncal_str['overall_accuracy']:.4f}       "
                 f"{uncal_str['overall_f1_macro']:.4f}     {uncal_str['std_subject_accuracy']:.4f}     "
                 f"[{uncal_str['min_subject_acc']:.2f}, {uncal_str['max_subject_acc']:.2f}]")
    for dur, r in stress_cal_results.items():
        delta = r['overall_accuracy'] - uncal_str['overall_accuracy']
        logger.info(f"  {dur + ' calibration':<25} {r['overall_accuracy']:.4f}       "
                     f"{r['overall_f1_macro']:.4f}     {r['std_subject_accuracy']:.4f}     "
                     f"[{r['min_subject_acc']:.2f}, {r['max_subject_acc']:.2f}] ({delta:+.4f})")
    
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    
    results_path = 'results/reports/exp_g_calibration.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
