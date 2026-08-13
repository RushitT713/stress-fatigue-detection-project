"""
Experiment D: Validity Checks
===============================
1) Dataset Origin Classifier — Can the model distinguish SAM40 vs SEED-VIG
   from the 84 features? If yes, the unified 3-class accuracy is inflated
   by domain/hardware differences, not mental-state patterns.

2) Class Weighting — Apply balanced class weights to SAM40-only stress
   and unified (no-DEAP) to fix the 75/25 imbalance.

3) Feature Importance — Extract and rank the top features for all models
   to see if channel-specific or band-specific features dominate.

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
    accuracy_score, f1_score, confusion_matrix,
    cohen_kappa_score, classification_report
)

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_d_validity.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


def run_cv(pipe, X, y, groups=None, n_folds=10, seed=42):
    """Run StratifiedGroupKFold if groups given, else StratifiedKFold."""
    if groups is not None:
        n_groups = len(np.unique(groups))
        actual_folds = min(n_folds, n_groups)
        cv = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
        splits = cv.split(X, y, groups=groups)
    else:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = cv.split(X, y)

    accs, f1s = [], []
    all_true, all_pred = [], []

    for train_idx, val_idx in splits:
        p = clone(pipe)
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


def run_loso(pipe, X, y, subjects, class_names):
    """Full LOSO-CV."""
    logo = LeaveOneGroupOut()
    accs, f1s = [], []
    all_true, all_pred = [], []

    for train_idx, test_idx in logo.split(X, y, subjects):
        p = clone(pipe)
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
        'classification_report': classification_report(
            all_true, all_pred, target_names=class_names,
            output_dict=True, zero_division=0
        ),
    }


def main():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)

    # Load feature names
    with open(os.path.join(features_dir, 'deap_feature_names.txt')) as f:
        feature_names = [l.strip() for l in f.readlines()]

    total_start = time.time()
    all_results = {}

    # Load datasets
    X_sam40 = np.load(os.path.join(features_dir, 'sam40_X.npy'))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam40 = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    X_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy'))
    y_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fatigue = np.where(y_vig == 2, 1, 0).astype(np.int32)

    # Build unified no-DEAP
    s_sam40_off = s_sam40 + 100
    s_vig_off = s_vig + 200
    X_uni = np.nan_to_num(np.concatenate([X_sam40, X_vig], axis=0))
    y_uni = np.concatenate([y_sam40, y_vig], axis=0)
    s_uni = np.concatenate([s_sam40_off, s_vig_off], axis=0)

    # Dataset origin labels: 0=SAM40, 1=SEED-VIG
    d_sam40 = np.zeros(len(X_sam40), dtype=np.int32)
    d_vig = np.ones(len(X_vig), dtype=np.int32)
    d_origin = np.concatenate([d_sam40, d_vig], axis=0)

    # ==================================================================
    # CHECK 1: DATASET ORIGIN CLASSIFIER
    # ==================================================================
    logger.info("=" * 70)
    logger.info("CHECK 1: DATASET ORIGIN CLASSIFIER (Domain Leakage Test)")
    logger.info("Can the 84 features distinguish SAM40 vs SEED-VIG?")
    logger.info("If accuracy > 95%, the unified model has a shortcut.")
    logger.info("=" * 70)

    logger.info(f"\n  SAM40: {len(X_sam40):,} samples")
    logger.info(f"  SEED-VIG: {len(X_vig):,} samples")
    logger.info(f"  Total: {len(X_uni):,} samples")

    origin_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbosity=0,
            use_label_encoder=False, eval_metric='mlogloss'
        ))
    ])

    # Standard 10-Fold
    logger.info(f"\n  [1/2] Standard 10-Fold CV on dataset origin...")
    t0 = time.time()
    origin_std = run_cv(origin_pipe, X_uni, d_origin)
    logger.info(f"    Accuracy: {origin_std['accuracy_mean']:.4f} +/- {origin_std['accuracy_std']:.4f}")
    logger.info(f"    CM: {origin_std['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.0f}s")

    # GroupKFold (by subject — stricter test)
    logger.info(f"\n  [2/2] StratifiedGroupKFold on dataset origin (by subject)...")
    t0 = time.time()
    origin_grp = run_cv(origin_pipe, X_uni, d_origin, groups=s_uni)
    logger.info(f"    Accuracy: {origin_grp['accuracy_mean']:.4f} +/- {origin_grp['accuracy_std']:.4f}")
    logger.info(f"    CM: {origin_grp['confusion_matrix']}")
    logger.info(f"    Time: {time.time()-t0:.0f}s")

    if origin_grp['accuracy_mean'] > 0.95:
        logger.info(f"\n  ⚠️  WARNING: Domain classifier accuracy is {origin_grp['accuracy_mean']:.1%}!")
        logger.info(f"  The features CAN distinguish datasets — unified accuracy is partly inflated.")
    elif origin_grp['accuracy_mean'] > 0.85:
        logger.info(f"\n  ⚠️  CAUTION: Domain classifier accuracy is {origin_grp['accuracy_mean']:.1%}.")
        logger.info(f"  Moderate domain leakage detected.")
    else:
        logger.info(f"\n  ✅  Domain classifier accuracy is only {origin_grp['accuracy_mean']:.1%}.")
        logger.info(f"  Features do NOT strongly encode dataset origin.")

    # Feature importance for domain classifier (what features leak domain?)
    logger.info(f"\n  Training full domain classifier for feature importance...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_uni)
    domain_model = XGBClassifier(
        n_estimators=200, max_depth=8, learning_rate=0.1,
        random_state=42, n_jobs=-1, verbosity=0,
        use_label_encoder=False, eval_metric='mlogloss'
    )
    domain_model.fit(X_scaled, d_origin)
    domain_importance = domain_model.feature_importances_
    domain_top_idx = np.argsort(domain_importance)[::-1][:20]

    logger.info(f"\n  Top 20 features for DOMAIN classification (SAM40 vs SEED-VIG):")
    domain_feature_ranking = []
    for rank, idx in enumerate(domain_top_idx):
        logger.info(f"    {rank+1:>2}. {feature_names[idx]:<35} importance={domain_importance[idx]:.4f}")
        domain_feature_ranking.append({
            'rank': rank + 1,
            'feature': feature_names[idx],
            'importance': float(domain_importance[idx])
        })

    all_results['domain_leakage'] = {
        'standard_10fold': origin_std,
        'grouped_kfold': origin_grp,
        'top_features': domain_feature_ranking,
    }

    # ==================================================================
    # CHECK 2: CLASS WEIGHTING — SAM40-only Stress
    # ==================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("CHECK 2: CLASS WEIGHTING — SAM40-only Stress")
    logger.info("SAM40 is 75% Stressed / 25% Relaxed — testing balanced weights")
    logger.info(f"{'='*70}")

    X_s40 = np.nan_to_num(X_sam40)

    # Without class weight (baseline)
    xgb_no_weight = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])

    # With balanced class weight (scale_pos_weight = n_neg/n_pos = 3960/1320 = 3.0)
    xgb_weighted = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=3.0,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])

    lgbm_weighted = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            class_weight='balanced',
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    stress_weight_results = {}

    for name, pipe in [
        ("XGBoost (no weight)", xgb_no_weight),
        ("XGBoost (balanced)", xgb_weighted),
        ("LightGBM (balanced)", lgbm_weighted),
    ]:
        logger.info(f"\n  --- {name} ---")

        # GroupKFold
        logger.info(f"  GroupKFold...")
        grp = run_cv(pipe, X_s40, y_sam40, groups=s_sam40)
        logger.info(f"    Accuracy: {grp['accuracy_mean']:.4f}, F1: {grp['f1_macro_mean']:.4f}")
        logger.info(f"    CM: {grp['confusion_matrix']}")

        # LOSO
        logger.info(f"  LOSO-CV...")
        loso = run_loso(pipe, X_s40, y_sam40, s_sam40, ["Relaxed", "Stressed"])
        logger.info(f"    Accuracy: {loso['overall_accuracy']:.4f}, F1: {loso['overall_f1_macro']:.4f}")
        logger.info(f"    CM: {loso['confusion_matrix']}")
        logger.info(f"    Per-class: Relaxed={loso['classification_report']['Relaxed']['f1-score']:.4f}, "
                     f"Stressed={loso['classification_report']['Stressed']['f1-score']:.4f}")

        stress_weight_results[name] = {
            'grouped_kfold': grp,
            'loso': loso,
        }

    all_results['stress_class_weighting'] = stress_weight_results

    # ==================================================================
    # CHECK 2B: CLASS WEIGHTING — Unified (no DEAP)
    # ==================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("CHECK 2B: CLASS WEIGHTING — Unified (no DEAP)")
    logger.info(f"Class distribution: Relaxed={np.sum(y_uni==0)}, "
                 f"Stressed={np.sum(y_uni==1)}, Fatigued={np.sum(y_uni==2)}")
    logger.info(f"{'='*70}")

    # Compute sample weights for XGBoost (multi-class)
    from sklearn.utils.class_weight import compute_sample_weight

    lgbm_uni_weighted = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            n_estimators=270, max_depth=11, learning_rate=0.209,
            subsample=0.697, colsample_bytree=0.795, reg_alpha=0.022,
            reg_lambda=0.002, min_child_samples=13, num_leaves=154,
            class_weight='balanced',
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    lgbm_uni_no_weight = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LGBMClassifier(
            n_estimators=270, max_depth=11, learning_rate=0.209,
            subsample=0.697, colsample_bytree=0.795, reg_alpha=0.022,
            reg_lambda=0.002, min_child_samples=13, num_leaves=154,
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    uni_weight_results = {}

    for name, pipe in [
        ("LightGBM (no weight)", lgbm_uni_no_weight),
        ("LightGBM (balanced)", lgbm_uni_weighted),
    ]:
        logger.info(f"\n  --- {name} ---")

        # GroupKFold
        logger.info(f"  GroupKFold...")
        grp = run_cv(pipe, X_uni, y_uni, groups=s_uni)
        logger.info(f"    Accuracy: {grp['accuracy_mean']:.4f}, F1: {grp['f1_macro_mean']:.4f}")
        logger.info(f"    CM: {grp['confusion_matrix']}")

        # LOSO
        logger.info(f"  LOSO-CV...")
        loso = run_loso(pipe, X_uni, y_uni, s_uni,
                        ["Relaxed", "Stressed", "Fatigued"])
        logger.info(f"    Accuracy: {loso['overall_accuracy']:.4f}, F1: {loso['overall_f1_macro']:.4f}")
        logger.info(f"    CM: {loso['confusion_matrix']}")

        uni_weight_results[name] = {
            'grouped_kfold': grp,
            'loso': loso,
        }

    all_results['unified_class_weighting'] = uni_weight_results

    # ==================================================================
    # CHECK 3: FEATURE IMPORTANCE — All best models
    # ==================================================================
    logger.info(f"\n\n{'='*70}")
    logger.info("CHECK 3: FEATURE IMPORTANCE")
    logger.info(f"{'='*70}")

    import joblib

    fi_results = {}

    # List of (name, model_path_or_pipe, X, y) for feature importance
    models_to_check = [
        ("Unified LightGBM (no DEAP)", lgbm_uni_no_weight, X_uni, y_uni),
        ("Stress XGBoost (SAM40)", xgb_no_weight, X_s40, y_sam40),
        ("Fatigue XGBoost", 'results/models/fatigue_raw_xgboost_tuned.joblib',
         np.nan_to_num(X_vig), y_fatigue),
    ]

    for name, model_or_path, X, y in models_to_check:
        logger.info(f"\n  --- {name} ---")

        if isinstance(model_or_path, str):
            pipe = joblib.load(model_or_path)
        else:
            pipe = clone(model_or_path)
            pipe.fit(X, y)

        # Get the actual model from pipeline
        if hasattr(pipe, 'named_steps'):
            model = pipe.named_steps.get('model', pipe[-1])
        else:
            model = pipe

        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            logger.info(f"    No feature_importances_ available, skipping.")
            continue

        top_idx = np.argsort(importances)[::-1][:20]
        feat_ranking = []

        logger.info(f"  Top 20 features:")
        for rank, idx in enumerate(top_idx):
            fname = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            logger.info(f"    {rank+1:>2}. {fname:<40} importance={importances[idx]:.4f}")
            feat_ranking.append({
                'rank': rank + 1,
                'feature': fname,
                'importance': float(importances[idx]),
            })

        fi_results[name] = feat_ranking

    all_results['feature_importance'] = fi_results

    # ==================================================================
    # SUMMARY
    # ==================================================================
    total_time = time.time() - total_start

    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT D: SUMMARY")
    logger.info(f"{'='*70}")

    domain_acc = all_results['domain_leakage']['grouped_kfold']['accuracy_mean']
    logger.info(f"\n  1. DOMAIN LEAKAGE: {domain_acc:.1%} (GroupKFold)")
    if domain_acc > 0.95:
        logger.info(f"     ⚠️  CONFIRMED: Features strongly encode dataset origin.")
        logger.info(f"     The unified 3-class accuracy is INFLATED by domain differences.")
    elif domain_acc > 0.85:
        logger.info(f"     ⚠️  MODERATE leakage detected.")
    else:
        logger.info(f"     ✅  No significant domain leakage.")

    logger.info(f"\n  2. CLASS WEIGHTING (SAM40 Stress LOSO):")
    for name, r in stress_weight_results.items():
        acc = r['loso']['overall_accuracy']
        f1 = r['loso']['overall_f1_macro']
        logger.info(f"     {name:<30} acc={acc:.4f}  F1={f1:.4f}")

    logger.info(f"\n  3. CLASS WEIGHTING (Unified no-DEAP LOSO):")
    for name, r in uni_weight_results.items():
        acc = r['loso']['overall_accuracy']
        f1 = r['loso']['overall_f1_macro']
        logger.info(f"     {name:<30} acc={acc:.4f}  F1={f1:.4f}")

    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/exp_d_validity.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
