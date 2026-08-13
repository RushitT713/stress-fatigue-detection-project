"""
Phase 5B: Subject-Wise Z-Score Normalization + LOSO Re-evaluation
==================================================================
1) Applies per-subject z-score normalization to all feature sets
2) Re-runs LOSO-CV on normalized features using the best model configs
3) Compares Before (raw) vs After (normalized) LOSO accuracy

Subject normalization removes between-subject variance (different baseline
amplitudes, resting alpha power, etc.) and forces the model to learn
mental-state patterns instead of subject-identity patterns.

Author: EEG Research Project
Date: 2026-07-26
"""

import os
import time
import json
import logging
import warnings
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, cohen_kappa_score, classification_report,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.base import clone

import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/phase5b_normalized.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def subject_zscore_normalize(X, subjects):
    """
    Apply per-subject z-score normalization.
    
    For each subject, independently standardize their features to
    mean=0, std=1. This removes between-subject baseline differences
    while preserving within-subject mental-state variations.
    """
    X_norm = np.copy(X).astype(np.float64)
    unique_subjects = np.unique(subjects)
    
    for subj in unique_subjects:
        mask = subjects == subj
        subj_data = X_norm[mask]
        
        # Per-subject z-score
        mean = np.mean(subj_data, axis=0)
        std = np.std(subj_data, axis=0)
        
        # Avoid division by zero (constant features for this subject)
        std[std < 1e-10] = 1.0
        
        X_norm[mask] = (subj_data - mean) / std
    
    # Replace any remaining NaN/Inf
    X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)
    
    return X_norm


def run_loso_cv(model_pipe, X, y, subjects, class_names):
    """LOSO-CV with full metrics (same as Phase 5)."""
    logo = LeaveOneGroupOut()
    unique_subjects = np.unique(subjects)
    n_subjects = len(unique_subjects)
    
    subject_accs = []
    subject_f1s = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    per_subject = {}
    
    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, subjects)):
        subj_id = subjects[test_idx[0]]
        
        pipe = clone(model_pipe)
        pipe.fit(X[train_idx], y[train_idx])
        y_pred = pipe.predict(X[test_idx])
        
        try:
            y_prob = pipe.predict_proba(X[test_idx])
            all_y_prob.append(y_prob)
        except Exception:
            pass
        
        acc = accuracy_score(y[test_idx], y_pred)
        f1 = f1_score(y[test_idx], y_pred, average='macro', zero_division=0)
        
        subject_accs.append(acc)
        subject_f1s.append(f1)
        all_y_true.extend(y[test_idx])
        all_y_pred.extend(y_pred)
        
        per_subject[int(subj_id)] = {
            'accuracy': float(acc), 'f1': float(f1),
            'n_samples': int(len(test_idx))
        }
        
        if (fold_idx + 1) % 10 == 0 or (fold_idx + 1) == n_subjects:
            logger.info(f"      Subject {fold_idx+1}/{n_subjects} (ID={subj_id}): "
                         f"acc={acc:.4f}, f1={f1:.4f}")
    
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    
    overall_acc = accuracy_score(all_y_true, all_y_pred)
    overall_f1 = f1_score(all_y_true, all_y_pred, average='macro', zero_division=0)
    overall_kappa = cohen_kappa_score(all_y_true, all_y_pred)
    cm = confusion_matrix(all_y_true, all_y_pred)
    
    auc = None
    if len(all_y_prob) > 0:
        try:
            all_probs = np.vstack(all_y_prob)
            if all_probs.shape[1] == 2:
                auc = float(roc_auc_score(all_y_true, all_probs[:, 1]))
            else:
                auc = float(roc_auc_score(all_y_true, all_probs, multi_class='ovr', average='macro'))
        except Exception:
            pass
    
    return {
        'overall_accuracy': float(overall_acc),
        'mean_subject_accuracy': float(np.mean(subject_accs)),
        'std_subject_accuracy': float(np.std(subject_accs)),
        'overall_f1_macro': float(overall_f1),
        'overall_precision_macro': float(precision_score(all_y_true, all_y_pred, average='macro', zero_division=0)),
        'overall_recall_macro': float(recall_score(all_y_true, all_y_pred, average='macro', zero_division=0)),
        'overall_kappa': float(overall_kappa),
        'auc': auc,
        'confusion_matrix': cm.tolist(),
        'per_subject_results': per_subject,
        'subject_accuracies': [float(x) for x in subject_accs],
        'min_subject_accuracy': float(np.min(subject_accs)),
        'max_subject_accuracy': float(np.max(subject_accs)),
        'n_subjects': int(n_subjects),
    }


def evaluate_normalized(name, model_pipe, X_raw, y, subjects, class_names):
    """Run LOSO-CV on both raw and normalized features, compare."""
    logger.info(f"\n{'='*60}")
    logger.info(f"  {name}")
    logger.info(f"  {X_raw.shape[0]:,} samples x {X_raw.shape[1]} features, "
                 f"{len(np.unique(subjects))} subjects")
    for cls, cnt in zip(*np.unique(y, return_counts=True)):
        lbl = class_names[cls] if cls < len(class_names) else f"Class {cls}"
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y):.1f}%)")
    logger.info(f"{'='*60}")
    
    X_raw_clean = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    
    # --- LOSO on RAW features ---
    logger.info(f"\n  [1/2] LOSO-CV on RAW features...")
    t0 = time.time()
    raw_results = run_loso_cv(model_pipe, X_raw_clean, y, subjects, class_names)
    logger.info(f"    Raw LOSO Accuracy:  {raw_results['overall_accuracy']:.4f} "
                 f"(F1={raw_results['overall_f1_macro']:.4f}, time={time.time()-t0:.0f}s)")
    logger.info(f"    Confusion Matrix: {raw_results['confusion_matrix']}")
    
    # --- Subject normalization ---
    logger.info(f"\n  Applying subject-wise z-score normalization...")
    X_norm = subject_zscore_normalize(X_raw_clean, subjects)
    
    # --- LOSO on NORMALIZED features ---
    logger.info(f"  [2/2] LOSO-CV on NORMALIZED features...")
    t0 = time.time()
    norm_results = run_loso_cv(model_pipe, X_norm, y, subjects, class_names)
    logger.info(f"    Normalized LOSO Accuracy:  {norm_results['overall_accuracy']:.4f} "
                 f"(F1={norm_results['overall_f1_macro']:.4f}, time={time.time()-t0:.0f}s)")
    logger.info(f"    Confusion Matrix: {norm_results['confusion_matrix']}")
    
    # --- Comparison ---
    diff = norm_results['overall_accuracy'] - raw_results['overall_accuracy']
    logger.info(f"\n    BEFORE vs AFTER:")
    logger.info(f"      Raw LOSO:        {raw_results['overall_accuracy']:.4f} acc, "
                 f"F1={raw_results['overall_f1_macro']:.4f}")
    logger.info(f"      Normalized LOSO: {norm_results['overall_accuracy']:.4f} acc, "
                 f"F1={norm_results['overall_f1_macro']:.4f}")
    logger.info(f"      Change:          {'+' if diff>0 else ''}{diff:.4f} accuracy")
    
    if norm_results['auc'] is not None:
        logger.info(f"      AUC (norm):      {norm_results['auc']:.4f}")
    
    return {
        'raw_loso': raw_results,
        'normalized_loso': norm_results,
        'improvement': float(diff),
    }


def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    
    total_start = time.time()
    all_results = {}
    
    logger.info("=" * 70)
    logger.info("PHASE 5B: SUBJECT-WISE Z-SCORE NORMALIZATION")
    logger.info("Testing if per-subject normalization improves LOSO-CV")
    logger.info("=" * 70)
    
    # ==================================================================
    # 1. UNIFIED 3-CLASS (LightGBM Tuned — best unified model)
    # ==================================================================
    X_uni = np.load(os.path.join(features_dir, 'unified_X.npy'))
    y_uni = np.load(os.path.join(features_dir, 'unified_y.npy'))
    s_uni = np.load(os.path.join(features_dir, 'unified_subjects.npy'))
    
    unified_pipe = joblib.load('results/models/unified_lightgbm_tuned.joblib')
    
    all_results['unified_lightgbm'] = evaluate_normalized(
        "Unified 3-Class (LightGBM Tuned)",
        unified_pipe, X_uni, y_uni, s_uni,
        class_names=["Relaxed", "Stressed", "Fatigued"]
    )
    
    # ==================================================================
    # 2. STRESS BINARY (XGBoost Tuned)
    # ==================================================================
    X_deap = np.load(os.path.join(features_dir, 'deap_X.npy'))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    s_deap = np.load(os.path.join(features_dir, 'deap_subjects.npy'))
    
    X_sam40 = np.load(os.path.join(features_dir, 'sam40_X.npy'))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))
    
    s_sam40_offset = s_sam40 + 100
    X_stress = np.concatenate([X_deap, X_sam40], axis=0)
    y_stress = np.concatenate([y_deap, y_sam40], axis=0)
    s_stress = np.concatenate([s_deap, s_sam40_offset], axis=0)
    
    stress_pipe = joblib.load('results/models/stress_xgboost_tuned.joblib')
    
    all_results['stress_xgboost'] = evaluate_normalized(
        "Stress Binary (XGBoost Tuned)",
        stress_pipe, X_stress, y_stress, s_stress,
        class_names=["Relaxed", "Stressed"]
    )
    
    # ==================================================================
    # 3. FATIGUE BINARY (XGBoost Tuned)
    # ==================================================================
    X_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy'))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fatigue = np.where(y_vig == 2, 1, 0).astype(np.int32)
    
    fatigue_pipe = joblib.load('results/models/fatigue_raw_xgboost_tuned.joblib')
    
    all_results['fatigue_xgboost'] = evaluate_normalized(
        "Fatigue Binary (XGBoost Tuned)",
        fatigue_pipe, X_vig, y_fatigue, s_vig,
        class_names=["Alert", "Fatigued"]
    )
    
    # ==================================================================
    # GRAND COMPARISON
    # ==================================================================
    total_time = time.time() - total_start
    
    logger.info(f"\n\n{'='*70}")
    logger.info("PHASE 5B COMPLETE -- NORMALIZATION IMPACT")
    logger.info(f"{'='*70}")
    
    logger.info(f"\n  {'Classifier':<30} {'Raw LOSO':<12} {'Norm LOSO':<12} {'Change'}")
    logger.info(f"  {'-'*65}")
    
    for key, res in all_results.items():
        raw_acc = res['raw_loso']['overall_accuracy']
        norm_acc = res['normalized_loso']['overall_accuracy']
        diff = res['improvement']
        label = key.replace('_', ' ').title()
        sign = '+' if diff > 0 else ''
        logger.info(f"  {label:<30} {raw_acc:.4f}       {norm_acc:.4f}       {sign}{diff:.4f}")
    
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    
    results_path = 'results/reports/phase5b_normalized_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
