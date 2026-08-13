"""
Experiment C: Drop DEAP + SAM40-only LOSO
==========================================
1) Unified without DEAP: SAM40 + SEED-VIG only (3-class)
   - Evaluated with StratifiedGroupKFold and LOSO-CV
2) SAM40-only Stress: Full LOSO-CV (40 subjects)

Author: EEG Research Project
Date: 2026-07-30
"""

import os
import time
import json
import logging
import warnings
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedGroupKFold, StratifiedKFold, LeaveOneGroupOut
)
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, cohen_kappa_score, roc_auc_score,
    classification_report
)

import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_c_drop_deap.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def run_loso(name, model_pipe, X, y, subjects, class_names):
    """Full LOSO-CV."""
    logo = LeaveOneGroupOut()
    unique_subjects = np.unique(subjects)
    n_subjects = len(unique_subjects)

    logger.info(f"    LOSO-CV: {n_subjects} subjects")

    subj_accs, subj_f1s = [], []
    all_true, all_pred, all_prob = [], [], []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, subjects)):
        subj_id = subjects[test_idx[0]]
        p = clone(model_pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[test_idx])

        try:
            all_prob.append(p.predict_proba(X[test_idx]))
        except Exception:
            pass

        acc = accuracy_score(y[test_idx], yp)
        f1 = f1_score(y[test_idx], yp, average='macro', zero_division=0)
        subj_accs.append(acc)
        subj_f1s.append(f1)
        all_true.extend(y[test_idx])
        all_pred.extend(yp)

        if (fold_idx + 1) % 10 == 0 or (fold_idx + 1) == n_subjects:
            logger.info(f"      Subject {fold_idx+1}/{n_subjects} (ID={subj_id}): "
                         f"acc={acc:.4f}, f1={f1:.4f} ({len(test_idx)} samples)")

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    cm = confusion_matrix(all_true, all_pred)

    auc = None
    if len(all_prob) > 0:
        try:
            probs = np.vstack(all_prob)
            if probs.shape[1] == 2:
                auc = float(roc_auc_score(all_true, probs[:, 1]))
            else:
                auc = float(roc_auc_score(all_true, probs, multi_class='ovr', average='macro'))
        except Exception:
            pass

    return {
        'overall_accuracy': float(accuracy_score(all_true, all_pred)),
        'mean_subject_accuracy': float(np.mean(subj_accs)),
        'std_subject_accuracy': float(np.std(subj_accs)),
        'overall_f1_macro': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'overall_precision': float(precision_score(all_true, all_pred, average='macro', zero_division=0)),
        'overall_recall': float(recall_score(all_true, all_pred, average='macro', zero_division=0)),
        'kappa': float(cohen_kappa_score(all_true, all_pred)),
        'auc': auc,
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(
            all_true, all_pred, target_names=class_names,
            output_dict=True, zero_division=0
        ),
        'min_subject_acc': float(np.min(subj_accs)),
        'max_subject_acc': float(np.max(subj_accs)),
        'n_subjects': n_subjects,
        'subject_accuracies': [float(x) for x in subj_accs],
    }


def run_grouped_cv(name, model_pipe, X, y, subjects, class_names, n_folds=10, seed=42):
    """StratifiedGroupKFold."""
    n_subjects = len(np.unique(subjects))
    actual_folds = min(n_folds, n_subjects)
    sgkf = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)

    accs, f1s = [], []
    all_true, all_pred = [], []

    for train_idx, val_idx in sgkf.split(X, y, groups=subjects):
        p = clone(model_pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[val_idx])
        accs.append(accuracy_score(y[val_idx], yp))
        f1s.append(f1_score(y[val_idx], yp, average='macro', zero_division=0))
        all_true.extend(y[val_idx])
        all_pred.extend(yp)

    all_true, all_pred = np.array(all_true), np.array(all_pred)

    return {
        'accuracy_mean': float(np.mean(accs)),
        'accuracy_std': float(np.std(accs)),
        'f1_macro_mean': float(np.mean(f1s)),
        'confusion_matrix': confusion_matrix(all_true, all_pred).tolist(),
        'kappa': float(cohen_kappa_score(all_true, all_pred)),
    }


def run_standard_cv(model_pipe, X, y, n_folds=10, seed=42):
    """Standard Stratified KFold."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    accs, f1s = [], []

    for train_idx, val_idx in skf.split(X, y):
        p = clone(model_pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[val_idx])
        accs.append(accuracy_score(y[val_idx], yp))
        f1s.append(f1_score(y[val_idx], yp, average='macro', zero_division=0))

    return {
        'accuracy_mean': float(np.mean(accs)),
        'accuracy_std': float(np.std(accs)),
        'f1_macro_mean': float(np.mean(f1s)),
    }


def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)

    total_start = time.time()
    all_results = {}

    logger.info("=" * 70)
    logger.info("EXPERIMENT C: DROP DEAP + SAM40-ONLY LOSO")
    logger.info("=" * 70)

    # Load all datasets
    X_deap = np.load(os.path.join(features_dir, 'deap_X.npy'))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    s_deap = np.load(os.path.join(features_dir, 'deap_subjects.npy'))

    X_sam40 = np.load(os.path.join(features_dir, 'sam40_X.npy'))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    X_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy'))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))

    # ==================================================================
    # PART 1: UNIFIED WITHOUT DEAP (SAM40 + SEED-VIG)
    # ==================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("PART 1: UNIFIED 3-CLASS WITHOUT DEAP (SAM40 + SEED-VIG)")
    logger.info(f"{'='*60}")

    # Build SAM40 + SEED-VIG unified dataset
    # SAM40: class 0 (Relaxed), class 1 (Stressed)
    # SEED-VIG: class 0 -> 0 (Alert/Relaxed), class 2 stays 2 (Fatigued)
    s_sam40_offset = s_sam40 + 100
    s_vig_offset = s_vig + 200

    X_no_deap = np.nan_to_num(np.concatenate([X_sam40, X_vig], axis=0))
    y_no_deap = np.concatenate([y_sam40, y_vig], axis=0)
    s_no_deap = np.concatenate([s_sam40_offset, s_vig_offset], axis=0)

    logger.info(f"  Dataset: {X_no_deap.shape[0]:,} samples x {X_no_deap.shape[1]} features")
    logger.info(f"  Subjects: {len(np.unique(s_no_deap))} (SAM40: 40 + SEED-VIG: 21)")
    class_names_3 = ["Relaxed", "Stressed", "Fatigued"]
    for cls, cnt in zip(*np.unique(y_no_deap, return_counts=True)):
        logger.info(f"    {class_names_3[cls]}: {cnt:,} ({100*cnt/len(y_no_deap):.1f}%)")

    # Use LightGBM (same tuned params as best unified model)
    lgbm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            n_estimators=270, max_depth=11, learning_rate=0.209,
            subsample=0.697, colsample_bytree=0.795, reg_alpha=0.022,
            reg_lambda=0.002, min_child_samples=13, num_leaves=154,
            class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    # Also XGBoost
    xgb_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=422, max_depth=8, learning_rate=0.174,
            subsample=0.764, colsample_bytree=0.830, reg_alpha=0.145,
            reg_lambda=0.425, min_child_weight=1, gamma=0.013,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])

    no_deap_results = {}

    for model_name, pipe in [("LightGBM", lgbm_pipe), ("XGBoost", xgb_pipe)]:
        logger.info(f"\n  --- {model_name} ---")

        # Standard 10-Fold
        logger.info(f"  [1/3] Standard 10-Fold CV...")
        t0 = time.time()
        std_res = run_standard_cv(pipe, X_no_deap, y_no_deap)
        logger.info(f"    Accuracy: {std_res['accuracy_mean']:.4f} +/- {std_res['accuracy_std']:.4f}")
        logger.info(f"    F1: {std_res['f1_macro_mean']:.4f} (time: {time.time()-t0:.0f}s)")

        # GroupKFold
        logger.info(f"  [2/3] StratifiedGroupKFold (by subject)...")
        t0 = time.time()
        grp_res = run_grouped_cv(model_name, pipe, X_no_deap, y_no_deap,
                                  s_no_deap, class_names_3)
        logger.info(f"    Accuracy: {grp_res['accuracy_mean']:.4f} +/- {grp_res['accuracy_std']:.4f}")
        logger.info(f"    F1: {grp_res['f1_macro_mean']:.4f}")
        logger.info(f"    CM: {grp_res['confusion_matrix']} (time: {time.time()-t0:.0f}s)")

        # LOSO
        logger.info(f"  [3/3] LOSO-CV...")
        t0 = time.time()
        loso_res = run_loso(model_name, pipe, X_no_deap, y_no_deap,
                            s_no_deap, class_names_3)
        logger.info(f"    Accuracy: {loso_res['overall_accuracy']:.4f}")
        logger.info(f"    F1: {loso_res['overall_f1_macro']:.4f}")
        logger.info(f"    Kappa: {loso_res['kappa']:.4f}")
        if loso_res['auc']:
            logger.info(f"    AUC: {loso_res['auc']:.4f}")
        logger.info(f"    CM: {loso_res['confusion_matrix']} (time: {time.time()-t0:.0f}s)")

        no_deap_results[model_name] = {
            'standard_10fold': std_res,
            'grouped_kfold': grp_res,
            'loso': loso_res,
        }

    all_results['unified_no_deap'] = no_deap_results

    # ==================================================================
    # PART 2: SAM40-ONLY STRESS — FULL LOSO (40 subjects)
    # ==================================================================
    logger.info(f"\n\n{'='*60}")
    logger.info("PART 2: SAM40-ONLY STRESS - FULL LOSO-CV (40 subjects)")
    logger.info(f"{'='*60}")

    X_s40 = np.nan_to_num(X_sam40)
    logger.info(f"  Dataset: {X_s40.shape[0]:,} samples x {X_s40.shape[1]} features, 40 subjects")
    for cls, cnt in zip(*np.unique(y_sam40, return_counts=True)):
        lbl = ["Relaxed", "Stressed"][cls]
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y_sam40):.1f}%)")

    # XGBoost default (won in Exp A)
    xgb_stress_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])

    # LightGBM
    lgbm_stress_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    sam40_results = {}

    for model_name, pipe in [("XGBoost", xgb_stress_pipe), ("LightGBM", lgbm_stress_pipe)]:
        logger.info(f"\n  --- {model_name} ---")

        # Standard 10-Fold
        logger.info(f"  [1/3] Standard 10-Fold CV...")
        t0 = time.time()
        std_res = run_standard_cv(pipe, X_s40, y_sam40)
        logger.info(f"    Accuracy: {std_res['accuracy_mean']:.4f} (time: {time.time()-t0:.0f}s)")

        # GroupKFold
        logger.info(f"  [2/3] StratifiedGroupKFold...")
        t0 = time.time()
        grp_res = run_grouped_cv(model_name, pipe, X_s40, y_sam40, s_sam40,
                                  ["Relaxed", "Stressed"])
        logger.info(f"    Accuracy: {grp_res['accuracy_mean']:.4f}")
        logger.info(f"    CM: {grp_res['confusion_matrix']} (time: {time.time()-t0:.0f}s)")

        # LOSO
        logger.info(f"  [3/3] LOSO-CV (40 subjects)...")
        t0 = time.time()
        loso_res = run_loso(model_name, pipe, X_s40, y_sam40, s_sam40,
                            ["Relaxed", "Stressed"])
        logger.info(f"    Accuracy: {loso_res['overall_accuracy']:.4f}")
        logger.info(f"    F1: {loso_res['overall_f1_macro']:.4f}")
        logger.info(f"    Kappa: {loso_res['kappa']:.4f}")
        if loso_res['auc']:
            logger.info(f"    AUC: {loso_res['auc']:.4f}")
        logger.info(f"    CM: {loso_res['confusion_matrix']}")
        logger.info(f"    Best subject: {loso_res['max_subject_acc']:.4f}")
        logger.info(f"    Worst subject: {loso_res['min_subject_acc']:.4f}")
        logger.info(f"    Time: {time.time()-t0:.0f}s")

        sam40_results[model_name] = {
            'standard_10fold': std_res,
            'grouped_kfold': grp_res,
            'loso': loso_res,
        }

    all_results['sam40_stress'] = sam40_results

    # ==================================================================
    # GRAND COMPARISON
    # ==================================================================
    total_time = time.time() - total_start

    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT C: GRAND COMPARISON")
    logger.info(f"{'='*70}")

    logger.info(f"\n  PART 1: Unified 3-Class — With vs Without DEAP")
    logger.info(f"  {'Approach':<40} {'10-Fold':<10} {'GroupKF':<10} {'LOSO'}")
    logger.info(f"  {'-'*70}")
    logger.info(f"  {'With DEAP (LightGBM, Phase 4D)':<40} {'0.8761':<10} {'0.7092':<10} {'0.7083'}")
    logger.info(f"  {'With DEAP (XGBoost, Phase 4D)':<40} {'0.8734':<10} {'0.7108':<10} {'0.7079'}")

    for m in ['LightGBM', 'XGBoost']:
        r = no_deap_results[m]
        s = r['standard_10fold']['accuracy_mean']
        g = r['grouped_kfold']['accuracy_mean']
        l = r['loso']['overall_accuracy']
        logger.info(f"  {'WITHOUT DEAP (' + m + ')':<40} {s:.4f}     {g:.4f}     {l:.4f}")

    logger.info(f"\n  PART 2: Stress Binary — SAM40-only LOSO")
    logger.info(f"  {'Approach':<40} {'10-Fold':<10} {'GroupKF':<10} {'LOSO'}")
    logger.info(f"  {'-'*70}")
    logger.info(f"  {'DEAP+SAM40 (Phase 4C/5)':<40} {'0.8044':<10} {'0.5533':<10} {'0.5524'}")

    for m in ['XGBoost', 'LightGBM']:
        r = sam40_results[m]
        s = r['standard_10fold']['accuracy_mean']
        g = r['grouped_kfold']['accuracy_mean']
        l = r['loso']['overall_accuracy']
        logger.info(f"  {'SAM40-only (' + m + ')':<40} {s:.4f}     {g:.4f}     {l:.4f}")

    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/exp_c_drop_deap.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
