"""
Experiment B: StratifiedGroupKFold Evaluation (Grouped by Subject)
===================================================================
Re-evaluates best models using StratifiedGroupKFold where groups=subjects.
This ensures NO subject appears in both train and test within any fold.

Sits between our current results:
  - Stratified 10-Fold CV (87.6% unified) — allows subject leakage
  - LOSO-CV (70.8% unified) — one subject per fold, very strict

StratifiedGroupKFold gives a realistic estimate without being as
computationally expensive as LOSO-CV.

Evaluates on:
  - Unified 3-class (LightGBM + XGBoost tuned)
  - Stress binary (XGBoost tuned, also per-dataset)
  - Fatigue binary (XGBoost + LightGBM tuned)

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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, roc_auc_score
)

import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_b_grouped_cv.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def run_both_cv(name, model_pipe, X, y, subjects, class_names, n_folds=10, seed=42):
    """
    Run both standard Stratified KFold and StratifiedGroupKFold
    on the same data for direct comparison.
    """
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    n_subjects = len(np.unique(subjects))
    
    logger.info(f"\n{'='*60}")
    logger.info(f"  {name}")
    logger.info(f"  {X.shape[0]:,} samples x {X.shape[1]} features, {n_subjects} subjects")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        lbl = class_names[cls] if cls < len(class_names) else f"Class {cls}"
        logger.info(f"    {lbl}: {cnt:,} ({100*cnt/len(y):.1f}%)")
    logger.info(f"{'='*60}")
    
    results = {}
    
    # --- Standard Stratified KFold (baseline, allows subject leakage) ---
    logger.info(f"\n  [1/2] Stratified 10-Fold CV (standard, subject leakage possible)...")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    std_accs, std_f1s = [], []
    std_true, std_pred = [], []
    
    t0 = time.time()
    for train_idx, val_idx in skf.split(X, y):
        p = clone(model_pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[val_idx])
        std_accs.append(accuracy_score(y[val_idx], yp))
        std_f1s.append(f1_score(y[val_idx], yp, average='macro'))
        std_true.extend(y[val_idx])
        std_pred.extend(yp)
    
    std_true, std_pred = np.array(std_true), np.array(std_pred)
    
    results['stratified_kfold'] = {
        'accuracy_mean': float(np.mean(std_accs)),
        'accuracy_std': float(np.std(std_accs)),
        'f1_macro_mean': float(np.mean(std_f1s)),
        'confusion_matrix': confusion_matrix(std_true, std_pred).tolist(),
        'kappa': float(cohen_kappa_score(std_true, std_pred)),
    }
    
    logger.info(f"    Accuracy: {results['stratified_kfold']['accuracy_mean']:.4f} "
                 f"+/- {results['stratified_kfold']['accuracy_std']:.4f}")
    logger.info(f"    F1: {results['stratified_kfold']['f1_macro_mean']:.4f}")
    logger.info(f"    CM: {results['stratified_kfold']['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.1f}s")
    
    # --- StratifiedGroupKFold (grouped by subject, no leakage) ---
    # Determine n_splits: can't have more folds than subjects
    actual_folds = min(n_folds, n_subjects)
    
    logger.info(f"\n  [2/2] StratifiedGroupKFold ({actual_folds} folds, grouped by subject)...")
    sgkf = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
    
    grp_accs, grp_f1s = [], []
    grp_true, grp_pred = [], []
    grp_probs = []
    
    t0 = time.time()
    for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups=subjects)):
        p = clone(model_pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[val_idx])
        
        try:
            yprob = p.predict_proba(X[val_idx])
            grp_probs.append(yprob)
        except Exception:
            pass
        
        acc = accuracy_score(y[val_idx], yp)
        f1 = f1_score(y[val_idx], yp, average='macro')
        grp_accs.append(acc)
        grp_f1s.append(f1)
        grp_true.extend(y[val_idx])
        grp_pred.extend(yp)
        
        # Show subjects in this test fold
        test_subjects = np.unique(subjects[val_idx])
        n_test_samples = len(val_idx)
        logger.info(f"    Fold {fold_idx+1}/{actual_folds}: "
                     f"acc={acc:.4f}, f1={f1:.4f}, "
                     f"{len(test_subjects)} subjects, {n_test_samples} samples")
    
    grp_true, grp_pred = np.array(grp_true), np.array(grp_pred)
    
    # AUC
    auc = None
    if len(grp_probs) > 0:
        try:
            all_probs = np.vstack(grp_probs)
            if all_probs.shape[1] == 2:
                auc = float(roc_auc_score(grp_true, all_probs[:, 1]))
            else:
                auc = float(roc_auc_score(grp_true, all_probs, multi_class='ovr', average='macro'))
        except Exception:
            pass
    
    results['stratified_group_kfold'] = {
        'accuracy_mean': float(np.mean(grp_accs)),
        'accuracy_std': float(np.std(grp_accs)),
        'f1_macro_mean': float(np.mean(grp_f1s)),
        'f1_macro_std': float(np.std(grp_f1s)),
        'confusion_matrix': confusion_matrix(grp_true, grp_pred).tolist(),
        'kappa': float(cohen_kappa_score(grp_true, grp_pred)),
        'auc': auc,
        'n_folds': actual_folds,
        'fold_accuracies': [float(x) for x in grp_accs],
    }
    
    logger.info(f"\n    Accuracy: {results['stratified_group_kfold']['accuracy_mean']:.4f} "
                 f"+/- {results['stratified_group_kfold']['accuracy_std']:.4f}")
    logger.info(f"    F1: {results['stratified_group_kfold']['f1_macro_mean']:.4f}")
    logger.info(f"    Kappa: {results['stratified_group_kfold']['kappa']:.4f}")
    if auc:
        logger.info(f"    AUC: {auc:.4f}")
    logger.info(f"    CM: {results['stratified_group_kfold']['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.1f}s")
    
    # --- Side by side ---
    std_acc = results['stratified_kfold']['accuracy_mean']
    grp_acc = results['stratified_group_kfold']['accuracy_mean']
    gap = std_acc - grp_acc
    
    logger.info(f"\n    COMPARISON ({name}):")
    logger.info(f"      Standard 10-Fold:      {std_acc:.4f}")
    logger.info(f"      GroupKFold (subject):   {grp_acc:.4f}")
    logger.info(f"      Gap:                   {gap:+.4f}")
    
    results['gap'] = float(gap)
    
    return results


def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    
    total_start = time.time()
    all_results = {}
    
    logger.info("=" * 70)
    logger.info("EXPERIMENT B: StratifiedGroupKFold (Grouped by Subject)")
    logger.info("Comparing standard 10-Fold vs subject-grouped 10-Fold")
    logger.info("=" * 70)
    
    # ==================================================================
    # 1. UNIFIED 3-CLASS — LightGBM Tuned
    # ==================================================================
    X_uni = np.load(os.path.join(features_dir, 'unified_X.npy'))
    y_uni = np.load(os.path.join(features_dir, 'unified_y.npy'))
    s_uni = np.load(os.path.join(features_dir, 'unified_subjects.npy'))
    
    unified_pipe = joblib.load('results/models/unified_lightgbm_tuned.joblib')
    
    all_results['unified_lightgbm'] = run_both_cv(
        "Unified 3-Class (LightGBM Tuned)",
        unified_pipe, X_uni, y_uni, s_uni,
        class_names=["Relaxed", "Stressed", "Fatigued"]
    )
    
    # ==================================================================
    # 2. UNIFIED 3-CLASS — XGBoost Tuned
    # ==================================================================
    unified_xgb_pipe = joblib.load('results/models/unified_xgboost_tuned.joblib')
    
    all_results['unified_xgboost'] = run_both_cv(
        "Unified 3-Class (XGBoost Tuned)",
        unified_xgb_pipe, X_uni, y_uni, s_uni,
        class_names=["Relaxed", "Stressed", "Fatigued"]
    )
    
    # ==================================================================
    # 3. STRESS — XGBoost Tuned (Combined DEAP + SAM40)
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
    
    all_results['stress_combined'] = run_both_cv(
        "Stress Binary (XGBoost Tuned, DEAP+SAM40)",
        stress_pipe, X_stress, y_stress, s_stress,
        class_names=["Relaxed", "Stressed"]
    )
    
    # ==================================================================
    # 4. STRESS — DEAP only
    # ==================================================================
    stress_default_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    all_results['stress_deap_only'] = run_both_cv(
        "Stress Binary (XGBoost Default, DEAP Only)",
        stress_default_pipe, X_deap, y_deap, s_deap,
        class_names=["Relaxed", "Stressed"]
    )
    
    # ==================================================================
    # 5. STRESS — SAM40 only
    # ==================================================================
    all_results['stress_sam40_only'] = run_both_cv(
        "Stress Binary (XGBoost Default, SAM40 Only)",
        stress_default_pipe, X_sam40, y_sam40, s_sam40,
        class_names=["Relaxed", "Stressed"]
    )
    
    # ==================================================================
    # 6. FATIGUE — XGBoost Tuned
    # ==================================================================
    X_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy'))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fatigue = np.where(y_vig == 2, 1, 0).astype(np.int32)
    
    fatigue_pipe = joblib.load('results/models/fatigue_raw_xgboost_tuned.joblib')
    
    all_results['fatigue_xgboost'] = run_both_cv(
        "Fatigue Binary (XGBoost Tuned, SEED-VIG)",
        fatigue_pipe, X_vig, y_fatigue, s_vig,
        class_names=["Alert", "Fatigued"]
    )
    
    # ==================================================================
    # 7. FATIGUE — LightGBM Tuned
    # ==================================================================
    fatigue_lgbm_pipe = joblib.load('results/models/fatigue_raw_lightgbm_tuned.joblib')
    
    all_results['fatigue_lightgbm'] = run_both_cv(
        "Fatigue Binary (LightGBM Tuned, SEED-VIG)",
        fatigue_lgbm_pipe, X_vig, y_fatigue, s_vig,
        class_names=["Alert", "Fatigued"]
    )
    
    # ==================================================================
    # GRAND SUMMARY
    # ==================================================================
    total_time = time.time() - total_start
    
    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT B: GRAND COMPARISON")
    logger.info(f"{'='*70}")
    
    logger.info(f"\n  {'Classifier':<45} {'Std 10F':<10} {'GroupKF':<10} {'LOSO*':<10} {'Gap(S-G)'}")
    logger.info(f"  {'-'*85}")
    
    # Load LOSO results for comparison
    loso_map = {}
    loso_path = 'results/reports/phase5_evaluation_results.json'
    if os.path.exists(loso_path):
        with open(loso_path, 'r') as f:
            loso_data = json.load(f)
        for k, v in loso_data.items():
            loso_map[k] = v['loso']['overall_accuracy']
    
    loso_lookup = {
        'unified_lightgbm': loso_map.get('unified_lightgbm', None),
        'unified_xgboost': loso_map.get('unified_xgboost', None),
        'stress_combined': loso_map.get('stress_xgboost', None),
        'fatigue_xgboost': loso_map.get('fatigue_xgboost', None),
        'fatigue_lightgbm': loso_map.get('fatigue_lightgbm', None),
    }
    
    for key, res in all_results.items():
        std = res['stratified_kfold']['accuracy_mean']
        grp = res['stratified_group_kfold']['accuracy_mean']
        gap = res['gap']
        loso = loso_lookup.get(key)
        loso_str = f"{loso:.4f}" if loso else "N/A"
        label = key.replace('_', ' ').title()
        logger.info(f"  {label:<45} {std:.4f}     {grp:.4f}     {loso_str:<10} {gap:+.4f}")
    
    logger.info(f"\n  * LOSO from Phase 5 (shown for reference)")
    logger.info(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    
    results_path = 'results/reports/exp_b_grouped_cv.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
