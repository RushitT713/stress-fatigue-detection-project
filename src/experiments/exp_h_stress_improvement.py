"""
Experiment H: Stress Model Improvement
========================================
Tackles the 75/25 class imbalance in SAM40 stress detection.

Strategies:
  1. Optuna tuning with F1-macro objective (not accuracy)
  2. Random undersampling of Stressed to 1:1
  3. Combination: undersampling + F1-tuning
  4. Best strategy + 30s calibration

Uses StratifiedGroupKFold (grouped by subject) for tuning,
and LOSO-CV for final evaluation.

Author: EEG Research Project
Date: 2026-08-01
"""

import os
import time
import json
import logging
import warnings
import numpy as np
import optuna

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedGroupKFold, LeaveOneGroupOut
)
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, classification_report,
    balanced_accuracy_score
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_h_stress_improvement.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def undersample_by_subject(X, y, subjects, target_ratio=1.0, seed=42):
    """
    Undersample the majority class (Stressed=1) PER SUBJECT
    to achieve target_ratio (minority:majority).
    
    This ensures each subject contributes proportionally and
    we don't accidentally remove entire subjects.
    """
    rng = np.random.RandomState(seed)
    keep_indices = []
    
    for subj in np.unique(subjects):
        subj_mask = subjects == subj
        subj_indices = np.where(subj_mask)[0]
        
        subj_y = y[subj_indices]
        n_minority = np.sum(subj_y == 0)  # Relaxed
        n_majority = np.sum(subj_y == 1)  # Stressed
        
        minority_idx = subj_indices[subj_y == 0]
        majority_idx = subj_indices[subj_y == 1]
        
        # Keep all minority samples
        keep_indices.extend(minority_idx)
        
        # Undersample majority to match minority * target_ratio
        n_keep = min(int(n_minority * target_ratio), n_majority)
        if n_keep > 0 and n_majority > 0:
            sampled = rng.choice(majority_idx, size=n_keep, replace=False)
            keep_indices.extend(sampled)
        else:
            keep_indices.extend(majority_idx)
    
    keep_indices = sorted(keep_indices)
    return X[keep_indices], y[keep_indices], subjects[keep_indices]


def grouped_cv_f1(model, X, y, subjects, n_folds=10, seed=42, undersample=False):
    """StratifiedGroupKFold returning F1-macro score."""
    n_subjects = len(np.unique(subjects))
    actual_folds = min(n_folds, n_subjects)
    sgkf = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
    
    f1s = []
    for train_idx, val_idx in sgkf.split(X, y, groups=subjects):
        X_tr, y_tr, s_tr = X[train_idx], y[train_idx], subjects[train_idx]
        
        # Undersample training data if requested
        if undersample:
            X_tr, y_tr, s_tr = undersample_by_subject(X_tr, y_tr, s_tr)
        
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_val_s = scaler.transform(X[val_idx])
        
        m = clone(model)
        m.fit(X_tr_s, y_tr)
        yp = m.predict(X_val_s)
        f1s.append(f1_score(y[val_idx], yp, average='macro', zero_division=0))
    
    return np.mean(f1s)


def calibrate_features(X, subjects, n_calib_windows=14):
    """Per-subject calibration: subtract baseline means."""
    X_cal = np.copy(X)
    calib_mask = np.ones(len(X), dtype=bool)
    
    for subj in np.unique(subjects):
        idx = np.where(subjects == subj)[0]
        n = len(idx)
        actual_calib = min(n_calib_windows, max(1, n // 3))
        
        calib_idx = idx[:actual_calib]
        baseline_mean = np.mean(X[calib_idx], axis=0)
        X_cal[idx] = X[idx] - baseline_mean
        calib_mask[calib_idx] = False
    
    return X_cal, calib_mask


def run_loso_full(name, pipe, X, y, subjects, class_names,
                   undersample_train=False, calibrate=False, n_calib=14):
    """Full LOSO-CV with optional undersampling and calibration."""
    logo = LeaveOneGroupOut()
    
    accs, f1s, bal_accs = [], [], []
    all_true, all_pred = [], []
    subj_details = {}
    
    for train_idx, test_idx in logo.split(X, y, subjects):
        test_subj = subjects[test_idx[0]]
        
        X_tr, y_tr, s_tr = X[train_idx], y[train_idx], subjects[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        
        if calibrate:
            # Calibrate training subjects
            X_tr_cal, tr_mask = calibrate_features(X_tr, s_tr, n_calib)
            X_tr, y_tr = X_tr_cal[tr_mask], y_tr[tr_mask]
            s_tr = s_tr[tr_mask]
            
            # Calibrate test subject
            X_te_raw = X[test_idx]
            s_te = subjects[test_idx]
            X_te_cal, te_mask = calibrate_features(X_te_raw, s_te, n_calib)
            X_te, y_te = X_te_cal[te_mask], y_te[te_mask]
        
        if len(y_te) == 0:
            continue
        
        # Undersample training data
        if undersample_train:
            X_tr, y_tr, s_tr = undersample_by_subject(X_tr, y_tr, s_tr)
        
        p = clone(pipe)
        p.fit(X_tr, y_tr)
        yp = p.predict(X_te)
        
        acc = accuracy_score(y_te, yp)
        f1 = f1_score(y_te, yp, average='macro', zero_division=0)
        bal = balanced_accuracy_score(y_te, yp)
        
        accs.append(acc)
        f1s.append(f1)
        bal_accs.append(bal)
        all_true.extend(y_te)
        all_pred.extend(yp)
        
        subj_details[int(test_subj)] = {
            'accuracy': float(acc), 'f1': float(f1),
            'balanced_accuracy': float(bal),
            'n_samples': len(y_te),
        }
    
    all_true, all_pred = np.array(all_true), np.array(all_pred)
    cm = confusion_matrix(all_true, all_pred)
    
    # Per-class recall
    relaxed_recall = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if cm[0].sum() > 0 else 0
    stressed_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if cm[1].sum() > 0 else 0
    
    return {
        'overall_accuracy': float(accuracy_score(all_true, all_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(all_true, all_pred)),
        'overall_f1_macro': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'kappa': float(cohen_kappa_score(all_true, all_pred)),
        'confusion_matrix': cm.tolist(),
        'relaxed_recall': float(relaxed_recall),
        'stressed_recall': float(stressed_recall),
        'mean_subject_accuracy': float(np.mean(accs)),
        'std_subject_accuracy': float(np.std(accs)),
        'mean_subject_f1': float(np.mean(f1s)),
        'min_subject_acc': float(np.min(accs)),
        'max_subject_acc': float(np.max(accs)),
        'classification_report': classification_report(
            all_true, all_pred, target_names=class_names,
            output_dict=True, zero_division=0
        ),
        'subject_details': subj_details,
    }


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    os.makedirs('results/models', exist_ok=True)
    
    total_start = time.time()
    all_results = {}
    
    logger.info("=" * 70)
    logger.info("EXPERIMENT H: STRESS MODEL IMPROVEMENT")
    logger.info("F1-macro tuning + Undersampling + Calibration")
    logger.info("=" * 70)
    
    X = np.nan_to_num(np.load(os.path.join(features_dir, 'sam40_X.npy')))
    y = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))
    
    logger.info(f"\n  Dataset: {X.shape[0]:,} samples, {len(np.unique(s))} subjects")
    logger.info(f"  Relaxed: {np.sum(y==0):,} (25%), Stressed: {np.sum(y==1):,} (75%)")
    
    # ==================================================================
    # STRATEGY 1: Optuna with F1-macro objective (no undersampling)
    # ==================================================================
    logger.info(f"\n{'='*60}")
    logger.info("STRATEGY 1: Optuna F1-macro objective (full data)")
    logger.info(f"{'='*60}")
    
    N_TRIALS = 100
    
    def objective_f1(trial):
        model = XGBClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 10),
            gamma=trial.suggest_float('gamma', 0.0, 1.0),
            scale_pos_weight=trial.suggest_float('scale_pos_weight', 1.0, 5.0),
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        )
        return grouped_cv_f1(model, X, y, s, undersample=False)
    
    logger.info(f"  Tuning XGBoost ({N_TRIALS} trials, F1-macro objective)...")
    t0 = time.time()
    study1 = optuna.create_study(direction='maximize',
                                  sampler=optuna.samplers.TPESampler(seed=42))
    study1.optimize(objective_f1, n_trials=N_TRIALS, show_progress_bar=True)
    logger.info(f"  Best F1: {study1.best_value:.4f}, Time: {time.time()-t0:.0f}s")
    logger.info(f"  Best params: {study1.best_params}")
    
    # Evaluate
    s1_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            **study1.best_params,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    s1_loso = run_loso_full("S1: F1-tuned", s1_pipe, X, y, s, ["Relaxed", "Stressed"])
    logger.info(f"  LOSO: acc={s1_loso['overall_accuracy']:.4f}, "
                 f"F1={s1_loso['overall_f1_macro']:.4f}, "
                 f"bal_acc={s1_loso['balanced_accuracy']:.4f}")
    logger.info(f"  Relaxed recall: {s1_loso['relaxed_recall']:.4f}, "
                 f"Stressed recall: {s1_loso['stressed_recall']:.4f}")
    logger.info(f"  CM: {s1_loso['confusion_matrix']}")
    all_results['s1_f1_tuned'] = {'params': study1.best_params, 'loso': s1_loso}
    
    # ==================================================================
    # STRATEGY 2: Optuna F1-macro + undersampling during training
    # ==================================================================
    logger.info(f"\n{'='*60}")
    logger.info("STRATEGY 2: Optuna F1-macro + undersampling (1:1)")
    logger.info(f"{'='*60}")
    
    def objective_f1_us(trial):
        model = XGBClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_weight=trial.suggest_int('min_child_weight', 1, 10),
            gamma=trial.suggest_float('gamma', 0.0, 1.0),
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        )
        return grouped_cv_f1(model, X, y, s, undersample=True)
    
    logger.info(f"  Tuning XGBoost ({N_TRIALS} trials, F1 + undersampling)...")
    t0 = time.time()
    study2 = optuna.create_study(direction='maximize',
                                  sampler=optuna.samplers.TPESampler(seed=42))
    study2.optimize(objective_f1_us, n_trials=N_TRIALS, show_progress_bar=True)
    logger.info(f"  Best F1: {study2.best_value:.4f}, Time: {time.time()-t0:.0f}s")
    logger.info(f"  Best params: {study2.best_params}")
    
    s2_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            **study2.best_params,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    s2_loso = run_loso_full("S2: F1+US", s2_pipe, X, y, s, ["Relaxed", "Stressed"],
                             undersample_train=True)
    logger.info(f"  LOSO: acc={s2_loso['overall_accuracy']:.4f}, "
                 f"F1={s2_loso['overall_f1_macro']:.4f}, "
                 f"bal_acc={s2_loso['balanced_accuracy']:.4f}")
    logger.info(f"  Relaxed recall: {s2_loso['relaxed_recall']:.4f}, "
                 f"Stressed recall: {s2_loso['stressed_recall']:.4f}")
    logger.info(f"  CM: {s2_loso['confusion_matrix']}")
    all_results['s2_f1_undersample'] = {'params': study2.best_params, 'loso': s2_loso}
    
    # ==================================================================
    # STRATEGY 3: LightGBM F1-macro + balanced class weight
    # ==================================================================
    logger.info(f"\n{'='*60}")
    logger.info("STRATEGY 3: LightGBM F1-macro + class_weight=balanced")
    logger.info(f"{'='*60}")
    
    def objective_lgbm_f1(trial):
        model = LGBMClassifier(
            n_estimators=trial.suggest_int('n_estimators', 100, 500),
            max_depth=trial.suggest_int('max_depth', 3, 12),
            learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            subsample=trial.suggest_float('subsample', 0.5, 1.0),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.3, 1.0),
            reg_alpha=trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
            reg_lambda=trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
            min_child_samples=trial.suggest_int('min_child_samples', 5, 50),
            num_leaves=trial.suggest_int('num_leaves', 16, 256),
            class_weight='balanced',
            random_state=42, n_jobs=-1, verbose=-1
        )
        return grouped_cv_f1(model, X, y, s, undersample=False)
    
    logger.info(f"  Tuning LightGBM ({N_TRIALS} trials, F1 + balanced)...")
    t0 = time.time()
    study3 = optuna.create_study(direction='maximize',
                                  sampler=optuna.samplers.TPESampler(seed=42))
    study3.optimize(objective_lgbm_f1, n_trials=N_TRIALS, show_progress_bar=True)
    logger.info(f"  Best F1: {study3.best_value:.4f}, Time: {time.time()-t0:.0f}s")
    logger.info(f"  Best params: {study3.best_params}")
    
    s3_params = {k: v for k, v in study3.best_params.items()}
    s3_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            **s3_params, class_weight='balanced',
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])
    
    s3_loso = run_loso_full("S3: LGBM+bal", s3_pipe, X, y, s, ["Relaxed", "Stressed"])
    logger.info(f"  LOSO: acc={s3_loso['overall_accuracy']:.4f}, "
                 f"F1={s3_loso['overall_f1_macro']:.4f}, "
                 f"bal_acc={s3_loso['balanced_accuracy']:.4f}")
    logger.info(f"  Relaxed recall: {s3_loso['relaxed_recall']:.4f}, "
                 f"Stressed recall: {s3_loso['stressed_recall']:.4f}")
    logger.info(f"  CM: {s3_loso['confusion_matrix']}")
    all_results['s3_lgbm_balanced'] = {'params': study3.best_params, 'loso': s3_loso}
    
    # ==================================================================
    # STRATEGY 4: Best F1 model + 30s calibration
    # ==================================================================
    logger.info(f"\n{'='*60}")
    logger.info("STRATEGY 4: Best models + 30s calibration")
    logger.info(f"{'='*60}")
    
    # Test S1 + calibration
    logger.info(f"\n  S1 (F1-tuned XGBoost) + 30s calibration...")
    s4a_loso = run_loso_full("S4a: F1+cal", s1_pipe, X, y, s, ["Relaxed", "Stressed"],
                              calibrate=True, n_calib=14)
    logger.info(f"  LOSO: acc={s4a_loso['overall_accuracy']:.4f}, "
                 f"F1={s4a_loso['overall_f1_macro']:.4f}, "
                 f"bal_acc={s4a_loso['balanced_accuracy']:.4f}")
    logger.info(f"  Relaxed recall: {s4a_loso['relaxed_recall']:.4f}, "
                 f"Stressed recall: {s4a_loso['stressed_recall']:.4f}")
    logger.info(f"  CM: {s4a_loso['confusion_matrix']}")
    all_results['s4a_f1_calibrated'] = {'loso': s4a_loso}
    
    # Test S2 + calibration
    logger.info(f"\n  S2 (F1+undersample XGBoost) + 30s calibration...")
    s4b_loso = run_loso_full("S4b: F1+US+cal", s2_pipe, X, y, s, ["Relaxed", "Stressed"],
                              undersample_train=True, calibrate=True, n_calib=14)
    logger.info(f"  LOSO: acc={s4b_loso['overall_accuracy']:.4f}, "
                 f"F1={s4b_loso['overall_f1_macro']:.4f}, "
                 f"bal_acc={s4b_loso['balanced_accuracy']:.4f}")
    logger.info(f"  Relaxed recall: {s4b_loso['relaxed_recall']:.4f}, "
                 f"Stressed recall: {s4b_loso['stressed_recall']:.4f}")
    logger.info(f"  CM: {s4b_loso['confusion_matrix']}")
    all_results['s4b_f1_us_calibrated'] = {'loso': s4b_loso}
    
    # Test S3 + calibration
    logger.info(f"\n  S3 (LGBM balanced) + 30s calibration...")
    s4c_loso = run_loso_full("S4c: LGBM+bal+cal", s3_pipe, X, y, s, ["Relaxed", "Stressed"],
                              calibrate=True, n_calib=14)
    logger.info(f"  LOSO: acc={s4c_loso['overall_accuracy']:.4f}, "
                 f"F1={s4c_loso['overall_f1_macro']:.4f}, "
                 f"bal_acc={s4c_loso['balanced_accuracy']:.4f}")
    logger.info(f"  Relaxed recall: {s4c_loso['relaxed_recall']:.4f}, "
                 f"Stressed recall: {s4c_loso['stressed_recall']:.4f}")
    logger.info(f"  CM: {s4c_loso['confusion_matrix']}")
    all_results['s4c_lgbm_bal_calibrated'] = {'loso': s4c_loso}
    
    # ==================================================================
    # SAVE BEST MODEL
    # ==================================================================
    # Find best by F1
    all_strats = {
        'S1: F1-tuned': (s1_loso, s1_pipe, False),
        'S2: F1+undersample': (s2_loso, s2_pipe, True),
        'S3: LGBM balanced': (s3_loso, s3_pipe, False),
        'S4a: F1+cal': (s4a_loso, s1_pipe, False),
        'S4b: F1+US+cal': (s4b_loso, s2_pipe, True),
        'S4c: LGBM+bal+cal': (s4c_loso, s3_pipe, False),
    }
    
    best_name = max(all_strats.keys(), key=lambda k: all_strats[k][0]['overall_f1_macro'])
    best_loso, best_pipe, best_us = all_strats[best_name]
    
    logger.info(f"\n  Best strategy by F1: {best_name}")
    logger.info(f"  Saving best model...")
    
    if best_us:
        X_train, y_train, _ = undersample_by_subject(X, y, s)
    else:
        X_train, y_train = X, y
    
    best_pipe_save = clone(best_pipe)
    best_pipe_save.fit(X_train, y_train)
    joblib.dump(best_pipe_save, 'results/models/stress_sam40_best_f1.joblib')
    
    # ==================================================================
    # GRAND SUMMARY
    # ==================================================================
    total_time = time.time() - total_start
    
    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT H: GRAND SUMMARY")
    logger.info(f"{'='*70}")
    
    logger.info(f"\n  {'Strategy':<30} {'Acc':<8} {'F1':<8} {'Bal Acc':<8} "
                 f"{'Rel.Recall':<12} {'Str.Recall'}")
    logger.info(f"  {'-'*80}")
    
    # Baseline from Exp E
    logger.info(f"  {'[Baseline] GKF-tuned':<30} {'0.7515':<8} {'0.5338':<8} "
                 f"{'N/A':<8} {'0.136':<12} {'0.957'}")
    
    for name, (loso, _, _) in all_strats.items():
        logger.info(f"  {name:<30} {loso['overall_accuracy']:.4f}   "
                     f"{loso['overall_f1_macro']:.4f}   "
                     f"{loso['balanced_accuracy']:.4f}   "
                     f"{loso['relaxed_recall']:.4f}       "
                     f"{loso['stressed_recall']:.4f}")
    
    logger.info(f"\n  Winner: {best_name} (F1={best_loso['overall_f1_macro']:.4f})")
    logger.info(f"  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    
    results_path = 'results/reports/exp_h_stress_improvement.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
