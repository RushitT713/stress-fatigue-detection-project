"""
Experiment A: Per-Dataset Stress Detection
============================================
Trains XGBoost and LightGBM on DEAP-only and SAM40-only
to see if cross-dataset domain shift is hurting stress accuracy.

Compares:
  - DEAP only (11,281 samples, 32 subjects)
  - SAM40 only (5,280 samples, 40 subjects)
  - DEAP + SAM40 combined (16,561 samples, 72 subjects)  [baseline]

Uses Stratified 10-Fold CV for fair comparison with Phase 4B/4C.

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
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, classification_report
)

import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_a_per_dataset_stress.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def evaluate_cv(name, model_pipe, X, y, n_folds=10, seed=42):
    """Stratified 10-Fold CV with full metrics."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    fold_accs, fold_f1s = [], []
    all_true, all_pred = [], []
    
    for train_idx, val_idx in skf.split(X, y):
        p = clone(model_pipe)
        p.fit(X[train_idx], y[train_idx])
        yp = p.predict(X[val_idx])
        
        fold_accs.append(accuracy_score(y[val_idx], yp))
        fold_f1s.append(f1_score(y[val_idx], yp, average='macro'))
        all_true.extend(y[val_idx])
        all_pred.extend(yp)
    
    all_true, all_pred = np.array(all_true), np.array(all_pred)
    
    return {
        'name': name,
        'accuracy_mean': float(np.mean(fold_accs)),
        'accuracy_std': float(np.std(fold_accs)),
        'f1_macro_mean': float(np.mean(fold_f1s)),
        'f1_macro_std': float(np.std(fold_f1s)),
        'confusion_matrix': confusion_matrix(all_true, all_pred).tolist(),
        'kappa': float(cohen_kappa_score(all_true, all_pred)),
        'classification_report': classification_report(
            all_true, all_pred, target_names=["Relaxed", "Stressed"],
            output_dict=True, zero_division=0
        ),
        'fold_accuracies': [float(x) for x in fold_accs],
    }


def run_experiment(dataset_name, X, y, n_subjects, class_dist):
    """Run XGBoost + LightGBM on a single dataset."""
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    
    logger.info(f"\n{'='*60}")
    logger.info(f"  {dataset_name}")
    logger.info(f"  {X.shape[0]:,} samples x {X.shape[1]} features, {n_subjects} subjects")
    logger.info(f"  Class distribution: {class_dist}")
    logger.info(f"{'='*60}")
    
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    results = {}
    
    # XGBoost (same tuned params from Phase 4C for combined model)
    xgb_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=280, max_depth=12, learning_rate=0.0563,
            subsample=0.928, colsample_bytree=0.505, reg_alpha=0.040,
            reg_lambda=0.613, min_child_weight=1, gamma=0.481,
            scale_pos_weight=1.109, use_label_encoder=False,
            eval_metric='mlogloss', random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    logger.info(f"\n  Training XGBoost...")
    t0 = time.time()
    xgb_res = evaluate_cv(f'{dataset_name} XGBoost', xgb_pipe, X, y)
    logger.info(f"    Accuracy: {xgb_res['accuracy_mean']:.4f} +/- {xgb_res['accuracy_std']:.4f}")
    logger.info(f"    F1: {xgb_res['f1_macro_mean']:.4f}, Kappa: {xgb_res['kappa']:.4f}")
    logger.info(f"    CM: {xgb_res['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.1f}s")
    results['XGBoost'] = xgb_res
    
    # LightGBM
    lgbm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            n_estimators=471, max_depth=10, learning_rate=0.230,
            subsample=0.770, colsample_bytree=0.619, reg_alpha=0.006,
            reg_lambda=8.685, min_child_samples=41, num_leaves=121,
            class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1
        ))
    ])
    
    logger.info(f"\n  Training LightGBM...")
    t0 = time.time()
    lgbm_res = evaluate_cv(f'{dataset_name} LightGBM', lgbm_pipe, X, y)
    logger.info(f"    Accuracy: {lgbm_res['accuracy_mean']:.4f} +/- {lgbm_res['accuracy_std']:.4f}")
    logger.info(f"    F1: {lgbm_res['f1_macro_mean']:.4f}, Kappa: {lgbm_res['kappa']:.4f}")
    logger.info(f"    CM: {lgbm_res['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.1f}s")
    results['LightGBM'] = lgbm_res
    
    # Also try with default params (not tuned for combined dataset)
    xgb_default_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    logger.info(f"\n  Training XGBoost (default params)...")
    t0 = time.time()
    xgb_def_res = evaluate_cv(f'{dataset_name} XGBoost_Default', xgb_default_pipe, X, y)
    logger.info(f"    Accuracy: {xgb_def_res['accuracy_mean']:.4f} +/- {xgb_def_res['accuracy_std']:.4f}")
    logger.info(f"    F1: {xgb_def_res['f1_macro_mean']:.4f}")
    logger.info(f"    CM: {xgb_def_res['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.1f}s")
    results['XGBoost_Default'] = xgb_def_res
    
    return results


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    
    total_start = time.time()
    all_results = {}
    
    logger.info("=" * 70)
    logger.info("EXPERIMENT A: PER-DATASET STRESS DETECTION")
    logger.info("Comparing DEAP-only vs SAM40-only vs Combined")
    logger.info("=" * 70)
    
    # Load datasets
    X_deap = np.load(os.path.join(features_dir, 'deap_X.npy'))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    s_deap = np.load(os.path.join(features_dir, 'deap_subjects.npy'))
    
    X_sam40 = np.load(os.path.join(features_dir, 'sam40_X.npy'))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))
    
    # 1. DEAP only
    unique_d, counts_d = np.unique(y_deap, return_counts=True)
    all_results['deap_only'] = run_experiment(
        "DEAP Only", X_deap, y_deap,
        n_subjects=len(np.unique(s_deap)),
        class_dist=dict(zip(['Relaxed', 'Stressed'], counts_d.tolist()))
    )
    
    # 2. SAM40 only
    unique_s, counts_s = np.unique(y_sam40, return_counts=True)
    all_results['sam40_only'] = run_experiment(
        "SAM40 Only", X_sam40, y_sam40,
        n_subjects=len(np.unique(s_sam40)),
        class_dist=dict(zip(['Relaxed', 'Stressed'], counts_s.tolist()))
    )
    
    # 3. Combined (baseline from Phase 4C)
    X_combined = np.concatenate([X_deap, X_sam40], axis=0)
    y_combined = np.concatenate([y_deap, y_sam40], axis=0)
    all_results['combined'] = run_experiment(
        "DEAP + SAM40 Combined", X_combined, y_combined,
        n_subjects=len(np.unique(s_deap)) + len(np.unique(s_sam40)),
        class_dist={
            'Relaxed': int(np.sum(y_combined == 0)),
            'Stressed': int(np.sum(y_combined == 1))
        }
    )
    
    # Final comparison
    total_time = time.time() - total_start
    
    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT A: FINAL COMPARISON")
    logger.info(f"{'='*70}")
    
    logger.info(f"\n  {'Dataset':<25} {'XGBoost':<15} {'LightGBM':<15} {'XGB Default'}")
    logger.info(f"  {'-'*65}")
    
    for ds, res in all_results.items():
        xgb = res['XGBoost']['accuracy_mean']
        lgbm = res['LightGBM']['accuracy_mean']
        xgb_d = res['XGBoost_Default']['accuracy_mean']
        logger.info(f"  {ds:<25} {xgb:.4f}          {lgbm:.4f}          {xgb_d:.4f}")
    
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    
    results_path = 'results/reports/exp_a_per_dataset_stress.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
