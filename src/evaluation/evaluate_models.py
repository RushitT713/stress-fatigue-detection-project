"""
Phase 5: Rigorous Evaluation — LOSO-CV + 10-Fold CV
=====================================================
Evaluates the best models using:
  1) LOSO-CV (Leave-One-Subject-Out) — the gold standard for EEG papers
  2) 10-Fold Stratified CV — already done, included for comparison

Evaluates on:
  - Unified 3-class (LightGBM Tuned + XGBoost Tuned)
  - Stress binary (XGBoost Tuned)
  - Fatigue binary (LightGBM Tuned + XGBoost Tuned)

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
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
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
        logging.FileHandler('results/reports/phase5_evaluation.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def run_loso_cv(model_pipe, X, y, subjects, class_names):
    """
    Leave-One-Subject-Out Cross Validation.

    For each unique subject, train on all other subjects and test on
    the held-out subject. This is the gold standard for EEG research
    because it proves the model generalizes to unseen people.
    """
    logo = LeaveOneGroupOut()
    unique_subjects = np.unique(subjects)
    n_subjects = len(unique_subjects)

    logger.info(f"    LOSO-CV: {n_subjects} subjects (folds)")

    subject_accs = []
    subject_f1s = []
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    per_subject_results = {}

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, subjects)):
        subj_id = subjects[test_idx[0]]
        n_test = len(test_idx)

        pipe = clone(model_pipe)
        pipe.fit(X[train_idx], y[train_idx])
        y_pred = pipe.predict(X[test_idx])

        # Get probabilities if available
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

        per_subject_results[int(subj_id)] = {
            'accuracy': float(acc),
            'f1_macro': float(f1),
            'n_samples': int(n_test),
        }

        if (fold_idx + 1) % 10 == 0 or (fold_idx + 1) == n_subjects:
            logger.info(f"      Subject {fold_idx+1}/{n_subjects} (ID={subj_id}): "
                         f"acc={acc:.4f}, f1={f1:.4f} ({n_test} samples)")

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    # Overall metrics (aggregated across all subjects)
    overall_acc = accuracy_score(all_y_true, all_y_pred)
    overall_f1_macro = f1_score(all_y_true, all_y_pred, average='macro', zero_division=0)
    overall_f1_weighted = f1_score(all_y_true, all_y_pred, average='weighted', zero_division=0)
    overall_precision = precision_score(all_y_true, all_y_pred, average='macro', zero_division=0)
    overall_recall = recall_score(all_y_true, all_y_pred, average='macro', zero_division=0)
    overall_kappa = cohen_kappa_score(all_y_true, all_y_pred)
    cm = confusion_matrix(all_y_true, all_y_pred)

    # AUC (if binary or probabilities available)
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

    results = {
        'overall_accuracy': float(overall_acc),
        'mean_subject_accuracy': float(np.mean(subject_accs)),
        'std_subject_accuracy': float(np.std(subject_accs)),
        'overall_f1_macro': float(overall_f1_macro),
        'overall_f1_weighted': float(overall_f1_weighted),
        'mean_subject_f1': float(np.mean(subject_f1s)),
        'std_subject_f1': float(np.std(subject_f1s)),
        'overall_precision_macro': float(overall_precision),
        'overall_recall_macro': float(overall_recall),
        'overall_kappa': float(overall_kappa),
        'auc': auc,
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(
            all_y_true, all_y_pred,
            target_names=class_names, output_dict=True, zero_division=0
        ),
        'per_subject_results': per_subject_results,
        'subject_accuracies': [float(x) for x in subject_accs],
        'n_subjects': int(n_subjects),
        'n_samples': int(len(all_y_true)),
        'min_subject_accuracy': float(np.min(subject_accs)),
        'max_subject_accuracy': float(np.max(subject_accs)),
    }

    return results


def run_stratified_kfold(model_pipe, X, y, class_names, n_folds=10, random_seed=42):
    """Standard Stratified 10-Fold CV for comparison."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)

    all_y_true = []
    all_y_pred = []
    fold_accs = []
    fold_f1s = []

    for train_idx, val_idx in skf.split(X, y):
        pipe = clone(model_pipe)
        pipe.fit(X[train_idx], y[train_idx])
        y_pred = pipe.predict(X[val_idx])

        fold_accs.append(accuracy_score(y[val_idx], y_pred))
        fold_f1s.append(f1_score(y[val_idx], y_pred, average='macro', zero_division=0))
        all_y_true.extend(y[val_idx])
        all_y_pred.extend(y_pred)

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    return {
        'accuracy_mean': float(np.mean(fold_accs)),
        'accuracy_std': float(np.std(fold_accs)),
        'f1_macro_mean': float(np.mean(fold_f1s)),
        'f1_macro_std': float(np.std(fold_f1s)),
        'confusion_matrix': confusion_matrix(all_y_true, all_y_pred).tolist(),
        'kappa': float(cohen_kappa_score(all_y_true, all_y_pred)),
    }


def evaluate_classifier(name, model_pipe, X, y, subjects, class_names):
    """Run both LOSO-CV and 10-Fold CV for a single classifier."""
    logger.info(f"\n{'='*60}")
    logger.info(f"  EVALUATING: {name}")
    logger.info(f"  {X.shape[0]:,} samples x {X.shape[1]} features, "
                 f"{len(np.unique(subjects))} subjects")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        lbl = class_names[cls] if cls < len(class_names) else f"Class {cls}"
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y):.1f}%)")
    logger.info(f"{'='*60}")

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # --- LOSO-CV ---
    logger.info(f"\n  [1/2] Running LOSO-CV...")
    t0 = time.time()
    loso_results = run_loso_cv(model_pipe, X, y, subjects, class_names)
    loso_time = time.time() - t0

    logger.info(f"\n    LOSO-CV Results:")
    logger.info(f"      Overall Accuracy:     {loso_results['overall_accuracy']:.4f}")
    logger.info(f"      Mean Subject Acc:     {loso_results['mean_subject_accuracy']:.4f} "
                 f"+/- {loso_results['std_subject_accuracy']:.4f}")
    logger.info(f"      F1 (macro):           {loso_results['overall_f1_macro']:.4f}")
    logger.info(f"      Precision (macro):    {loso_results['overall_precision_macro']:.4f}")
    logger.info(f"      Recall (macro):       {loso_results['overall_recall_macro']:.4f}")
    logger.info(f"      Kappa:                {loso_results['overall_kappa']:.4f}")
    if loso_results['auc'] is not None:
        logger.info(f"      AUC:                  {loso_results['auc']:.4f}")
    logger.info(f"      Best subject:         {loso_results['max_subject_accuracy']:.4f}")
    logger.info(f"      Worst subject:        {loso_results['min_subject_accuracy']:.4f}")
    logger.info(f"      Time:                 {loso_time:.1f}s")
    logger.info(f"      Confusion Matrix:")
    for row in loso_results['confusion_matrix']:
        logger.info(f"        {row}")

    # --- 10-Fold CV ---
    logger.info(f"\n  [2/2] Running Stratified 10-Fold CV...")
    t0 = time.time()
    kfold_results = run_stratified_kfold(model_pipe, X, y, class_names)
    kfold_time = time.time() - t0

    logger.info(f"\n    10-Fold CV Results:")
    logger.info(f"      Accuracy:  {kfold_results['accuracy_mean']:.4f} "
                 f"+/- {kfold_results['accuracy_std']:.4f}")
    logger.info(f"      F1 (macro): {kfold_results['f1_macro_mean']:.4f}")
    logger.info(f"      Time:       {kfold_time:.1f}s")

    # --- Side by Side ---
    logger.info(f"\n    COMPARISON ({name}):")
    logger.info(f"      {'Method':<20} {'Accuracy':<20} {'F1 (macro)'}")
    logger.info(f"      {'-'*50}")
    logger.info(f"      {'10-Fold CV':<20} {kfold_results['accuracy_mean']:.4f}               "
                 f"{kfold_results['f1_macro_mean']:.4f}")
    logger.info(f"      {'LOSO-CV':<20} {loso_results['overall_accuracy']:.4f}               "
                 f"{loso_results['overall_f1_macro']:.4f}")
    gap = kfold_results['accuracy_mean'] - loso_results['overall_accuracy']
    logger.info(f"      Gap (10F - LOSO):   {gap:+.4f}")

    return {
        'loso': loso_results,
        'kfold_10': kfold_results,
        'loso_time_sec': float(loso_time),
        'kfold_time_sec': float(kfold_time),
    }


def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)

    total_start = time.time()
    all_eval_results = {}

    logger.info("=" * 70)
    logger.info("PHASE 5: RIGOROUS EVALUATION (LOSO-CV + 10-Fold CV)")
    logger.info("=" * 70)

    # ==================================================================
    # Load best tuned model params
    # ==================================================================

    # Best Unified params (from Phase 4D)
    unified_tuned_path = 'results/reports/phase4d_unified_tuning_results.json'
    with open(unified_tuned_path, 'r') as f:
        unified_tuned = json.load(f)

    # Best Stress params (from Phase 4C)
    stress_tuned_path = 'results/reports/phase4c_tuning_results.json'
    with open(stress_tuned_path, 'r') as f:
        stress_tuned = json.load(f)

    # ==================================================================
    # EVAL 1: Unified 3-Class — LightGBM Tuned (best: 87.61%)
    # ==================================================================
    logger.info("\n\nLoading Unified dataset...")
    X_uni = np.load(os.path.join(features_dir, 'unified_X.npy'))
    y_uni = np.load(os.path.join(features_dir, 'unified_y.npy'))
    s_uni = np.load(os.path.join(features_dir, 'unified_subjects.npy'))

    # Load the saved tuned pipeline directly
    unified_lgbm_pipe = joblib.load('results/models/unified_lightgbm_tuned.joblib')

    all_eval_results['unified_lightgbm'] = evaluate_classifier(
        "Unified 3-Class (LightGBM Tuned)",
        unified_lgbm_pipe, X_uni, y_uni, s_uni,
        class_names=["Relaxed", "Stressed", "Fatigued"]
    )

    # Also evaluate XGBoost Tuned on unified
    unified_xgb_pipe = joblib.load('results/models/unified_xgboost_tuned.joblib')

    all_eval_results['unified_xgboost'] = evaluate_classifier(
        "Unified 3-Class (XGBoost Tuned)",
        unified_xgb_pipe, X_uni, y_uni, s_uni,
        class_names=["Relaxed", "Stressed", "Fatigued"]
    )

    # ==================================================================
    # EVAL 2: Stress Binary — XGBoost Tuned (best: 80.44%)
    # ==================================================================
    logger.info("\n\nLoading Stress dataset (DEAP + SAM40)...")
    X_deap = np.load(os.path.join(features_dir, 'deap_X.npy'))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    s_deap = np.load(os.path.join(features_dir, 'deap_subjects.npy'))

    X_sam40 = np.load(os.path.join(features_dir, 'sam40_X.npy'))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    # Offset SAM40 subject IDs so they don't collide with DEAP
    s_sam40_offset = s_sam40 + 100

    X_stress = np.concatenate([X_deap, X_sam40], axis=0)
    y_stress = np.concatenate([y_deap, y_sam40], axis=0)
    s_stress = np.concatenate([s_deap, s_sam40_offset], axis=0)

    stress_xgb_pipe = joblib.load('results/models/stress_xgboost_tuned.joblib')

    all_eval_results['stress_xgboost'] = evaluate_classifier(
        "Stress Binary (XGBoost Tuned)",
        stress_xgb_pipe, X_stress, y_stress, s_stress,
        class_names=["Relaxed", "Stressed"]
    )

    # ==================================================================
    # EVAL 3: Fatigue Binary — XGBoost + LightGBM (SEED-VIG raw)
    # ==================================================================
    logger.info("\n\nLoading Fatigue dataset (SEED-VIG raw)...")
    X_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy'))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fatigue = np.where(y_vig == 2, 1, 0).astype(np.int32)

    # XGBoost tuned
    fatigue_xgb_pipe = joblib.load('results/models/fatigue_raw_xgboost_tuned.joblib')

    all_eval_results['fatigue_xgboost'] = evaluate_classifier(
        "Fatigue Binary (XGBoost Tuned)",
        fatigue_xgb_pipe, X_vig, y_fatigue, s_vig,
        class_names=["Alert", "Fatigued"]
    )

    # LightGBM tuned
    fatigue_lgbm_pipe = joblib.load('results/models/fatigue_raw_lightgbm_tuned.joblib')

    all_eval_results['fatigue_lightgbm'] = evaluate_classifier(
        "Fatigue Binary (LightGBM Tuned)",
        fatigue_lgbm_pipe, X_vig, y_fatigue, s_vig,
        class_names=["Alert", "Fatigued"]
    )

    # ==================================================================
    # GRAND SUMMARY
    # ==================================================================
    total_time = time.time() - total_start

    logger.info(f"\n\n{'='*70}")
    logger.info("PHASE 5 COMPLETE -- GRAND SUMMARY")
    logger.info(f"{'='*70}")

    logger.info(f"\n  {'Classifier':<35} {'10-Fold CV':<15} {'LOSO-CV':<15} {'Gap'}")
    logger.info(f"  {'-'*75}")

    for key, res in all_eval_results.items():
        kf_acc = res['kfold_10']['accuracy_mean']
        loso_acc = res['loso']['overall_accuracy']
        gap = kf_acc - loso_acc
        label = key.replace('_', ' ').title()
        logger.info(f"  {label:<35} {kf_acc:.4f}          {loso_acc:.4f}          {gap:+.4f}")

    logger.info(f"\n  LOSO-CV is the paper-ready metric (tests on unseen subjects).")
    logger.info(f"  Total evaluation time: {total_time:.0f}s ({total_time/60:.1f} min)")

    # Save
    results_path = 'results/reports/phase5_evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_eval_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
