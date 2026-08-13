"""
Phase 4B: Dual-Model Training — Separate Stress & Fatigue Classifiers
=======================================================================
Trains all 7 models TWICE:
  1) Stress Classifier:  DEAP + SAM40 → Binary (Relaxed=0 vs Stressed=1)
  2) Fatigue Classifier: SEED-VIG     → Binary (Alert=0 vs Fatigued=1)

This approach eliminates cross-dataset domain shift and should push
accuracy well above 90%.

Keeps train_all_models.py untouched for comparison.

Author: EEG Research Project
Date: 2026-07-25
"""

import os
import sys
import time
import json
import logging
import warnings
import numpy as np
import yaml
from collections import OrderedDict

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    cohen_kappa_score, classification_report, confusion_matrix
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/phase4b_dual_models.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)


# ======================================================================
# Model Definitions (All 7 — same as train_all_models.py)
# ======================================================================

def get_all_models(n_classes=2, random_seed=42):
    """
    Returns all 7 models. Identical configs to train_all_models.py
    for fair comparison.
    """
    models = OrderedDict()

    # --- Strategy A: Classical ML (4 models) ---
    models['SVM'] = {
        'model': SVC(
            kernel='rbf', C=10.0, gamma='scale',
            class_weight='balanced', random_state=random_seed,
            probability=True
        ),
        'type': 'classical',
        'description': 'Support Vector Machine (RBF kernel, balanced)'
    }

    models['RandomForest'] = {
        'model': RandomForestClassifier(
            n_estimators=100, max_depth=15,
            min_samples_split=5, min_samples_leaf=2,
            class_weight='balanced', random_state=random_seed,
            n_jobs=-1
        ),
        'type': 'classical',
        'description': 'Random Forest (100 trees, max_depth=15)'
    }

    try:
        from xgboost import XGBClassifier
        models['XGBoost'] = {
            'model': XGBClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                use_label_encoder=False, eval_metric='mlogloss',
                random_state=random_seed, n_jobs=-1,
                verbosity=0
            ),
            'type': 'classical',
            'description': 'XGBoost (200 rounds, max_depth=8)'
        }
    except ImportError:
        logger.warning("XGBoost not installed, skipping")

    try:
        from lightgbm import LGBMClassifier
        models['LightGBM'] = {
            'model': LGBMClassifier(
                n_estimators=200, max_depth=8, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                reg_alpha=0.1, reg_lambda=1.0,
                class_weight='balanced',
                random_state=random_seed, n_jobs=-1,
                verbose=-1
            ),
            'type': 'classical',
            'description': 'LightGBM (200 rounds, max_depth=8)'
        }
    except ImportError:
        logger.warning("LightGBM not installed, skipping")

    # --- Strategy C: Stacking Ensemble ---
    base_estimators = []
    if 'RandomForest' in models:
        base_estimators.append(('rf', RandomForestClassifier(
            n_estimators=100, max_depth=15, min_samples_split=5,
            min_samples_leaf=2, class_weight='balanced',
            random_state=random_seed, n_jobs=-1
        )))
    if 'XGBoost' in models:
        from xgboost import XGBClassifier
        base_estimators.append(('xgb', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=random_seed, n_jobs=-1, verbosity=0
        )))
    if 'LightGBM' in models:
        from lightgbm import LGBMClassifier
        base_estimators.append(('lgbm', LGBMClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            class_weight='balanced', random_state=random_seed,
            n_jobs=-1, verbose=-1
        )))

    if len(base_estimators) >= 2:
        models['StackingEnsemble'] = {
            'model': StackingClassifier(
                estimators=base_estimators,
                final_estimator=LogisticRegression(
                    max_iter=1000, random_state=random_seed,
                    class_weight='balanced'
                ),
                cv=5, n_jobs=-1, passthrough=False
            ),
            'type': 'ensemble',
            'description': 'Stacking (RF + XGB + LGBM -> LR)'
        }

    return models


def build_tiny_mlp(input_dim, num_classes):
    """Tiny MLP — identical architecture to train_all_models.py"""
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation='relu', name='dense_1'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu', name='dense_2'),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax', name='output')
        ], name='TinyMLP')

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    except ImportError:
        return None


def build_eegnet_lite(input_dim, num_classes):
    """EEGNet-Lite — identical architecture to train_all_models.py"""
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        from tensorflow import keras
        from tensorflow.keras import layers

        model = keras.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(48, activation='relu', name='eeg_dense_1'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(24, activation='relu', name='eeg_dense_2'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(num_classes, activation='softmax', name='output')
        ], name='EEGNetLite')

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    except ImportError:
        return None


# ======================================================================
# Training & Evaluation (reusable for both classifiers)
# ======================================================================

def evaluate_sklearn_model(name, model, X, y, n_folds=10, random_seed=42):
    """Stratified K-Fold CV for sklearn models."""
    logger.info(f"\n  Training: {name}")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    scoring = {
        'accuracy': 'accuracy',
        'f1_macro': 'f1_macro',
        'f1_weighted': 'f1_weighted',
        'precision_macro': 'precision_macro',
        'recall_macro': 'recall_macro',
    }

    t0 = time.time()
    cv_results = cross_validate(
        pipe, X, y, cv=skf, scoring=scoring,
        return_train_score=True, n_jobs=-1, verbose=0
    )
    train_time = time.time() - t0

    results = {
        'name': name,
        'accuracy_mean': float(np.mean(cv_results['test_accuracy'])),
        'accuracy_std': float(np.std(cv_results['test_accuracy'])),
        'f1_macro_mean': float(np.mean(cv_results['test_f1_macro'])),
        'f1_macro_std': float(np.std(cv_results['test_f1_macro'])),
        'f1_weighted_mean': float(np.mean(cv_results['test_f1_weighted'])),
        'precision_mean': float(np.mean(cv_results['test_precision_macro'])),
        'recall_mean': float(np.mean(cv_results['test_recall_macro'])),
        'train_accuracy_mean': float(np.mean(cv_results['train_accuracy'])),
        'train_time_sec': float(train_time),
        'fold_accuracies': [float(x) for x in cv_results['test_accuracy']],
    }

    logger.info(f"    Accuracy: {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f}")
    logger.info(f"    F1 (macro): {results['f1_macro_mean']:.4f} ± {results['f1_macro_std']:.4f}")
    logger.info(f"    Precision: {results['precision_mean']:.4f}  Recall: {results['recall_mean']:.4f}")
    logger.info(f"    Train acc: {results['train_accuracy_mean']:.4f}  Time: {train_time:.1f}s")

    # Train final model on all data
    pipe.fit(X, y)
    y_pred = pipe.predict(X)

    results['confusion_matrix'] = confusion_matrix(y, y_pred).tolist()
    results['classification_report'] = classification_report(
        y, y_pred, output_dict=True
    )
    results['kappa'] = float(cohen_kappa_score(y, y_pred))

    return results, pipe


def evaluate_keras_model(name, build_fn, X, y, n_folds=10, epochs=50,
                         batch_size=128, random_seed=42):
    """Manual Stratified K-Fold CV for Keras models."""
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
    except ImportError:
        return None, None

    logger.info(f"\n  Training: {name}")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    num_classes = len(np.unique(y))

    fold_accuracies = []
    fold_f1s = []

    t0 = time.time()

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        y_train, y_val = y[train_idx], y[val_idx]

        model = build_fn(X.shape[1], num_classes)
        if model is None:
            return None, None

        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs, batch_size=batch_size, verbose=0,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    patience=10, restore_best_weights=True, monitor='val_accuracy'
                )
            ]
        )

        y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='macro')

        fold_accuracies.append(acc)
        fold_f1s.append(f1)

        if (fold + 1) % 2 == 0:
            logger.info(f"    Fold {fold+1}/{n_folds}: acc={acc:.4f}, f1={f1:.4f}")

    train_time = time.time() - t0

    results = {
        'name': name,
        'accuracy_mean': float(np.mean(fold_accuracies)),
        'accuracy_std': float(np.std(fold_accuracies)),
        'f1_macro_mean': float(np.mean(fold_f1s)),
        'f1_macro_std': float(np.std(fold_f1s)),
        'train_time_sec': float(train_time),
        'fold_accuracies': [float(x) for x in fold_accuracies],
    }

    logger.info(f"    Accuracy: {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f}")
    logger.info(f"    F1 (macro): {results['f1_macro_mean']:.4f} ± {results['f1_macro_std']:.4f}")
    logger.info(f"    Time: {train_time:.1f}s")

    # Train final model on all data
    scaler_final = StandardScaler()
    X_scaled = scaler_final.fit_transform(X)

    final_model = build_fn(X.shape[1], num_classes)
    final_model.fit(X_scaled, y, epochs=epochs, batch_size=batch_size, verbose=0,
                    callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, monitor='loss')])

    y_pred_full = np.argmax(final_model.predict(X_scaled, verbose=0), axis=1)
    results['confusion_matrix'] = confusion_matrix(y, y_pred_full).tolist()
    results['classification_report'] = classification_report(
        y, y_pred_full, output_dict=True
    )
    results['kappa'] = float(cohen_kappa_score(y, y_pred_full))
    results['num_params'] = int(final_model.count_params())
    logger.info(f"    Parameters: {results['num_params']:,}")

    return results, (final_model, scaler_final)


# ======================================================================
# Train all 7 models for a single classifier
# ======================================================================

def train_classifier(classifier_name, X, y, class_names, save_prefix,
                     n_folds=10, random_seed=42):
    """
    Train all 7 models for one classifier (Stress or Fatigue).

    Args:
        classifier_name: str — "Stress" or "Fatigue"
        X: feature matrix
        y: labels (0 or 1)
        class_names: list of str for reporting
        save_prefix: prefix for saved model files
        n_folds: CV folds
        random_seed: seed

    Returns:
        dict of results per model
    """
    logger.info(f"\n{'='*70}")
    logger.info(f"  {classifier_name.upper()} CLASSIFIER")
    logger.info(f"  Dataset: {X.shape[0]:,} samples × {X.shape[1]} features")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        lbl = class_names[cls] if cls < len(class_names) else f"Class {cls}"
        logger.info(f"  {lbl}: {cnt:,} ({100*cnt/len(y):.1f}%)")
    logger.info(f"{'='*70}")

    # Clean data
    n_bad = np.sum(~np.isfinite(X))
    if n_bad > 0:
        logger.warning(f"  Replacing {n_bad} non-finite values")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    num_classes = len(np.unique(y))
    all_results = {}
    all_models_saved = {}

    results_dir = 'results/models'
    os.makedirs(results_dir, exist_ok=True)

    # Strategy A + C: Classical ML models
    logger.info(f"\n  --- Classical ML + Ensemble ---")
    sklearn_models = get_all_models(n_classes=num_classes, random_seed=random_seed)

    for name, info in sklearn_models.items():
        results, trained_pipe = evaluate_sklearn_model(
            name, info['model'], X, y,
            n_folds=n_folds, random_seed=random_seed
        )
        results['description'] = info['description']
        results['type'] = info['type']
        all_results[name] = results

        # Save
        model_path = os.path.join(results_dir, f'{save_prefix}_{name.lower()}.joblib')
        joblib.dump(trained_pipe, model_path)
        all_models_saved[name] = model_path

    # Strategy B: Deep Learning
    logger.info(f"\n  --- Deep Learning ---")
    dl_models = {
        'EEGNetLite': build_eegnet_lite,
        'TinyMLP': build_tiny_mlp,
    }

    for name, build_fn in dl_models.items():
        results, model_tuple = evaluate_keras_model(
            name, build_fn, X, y,
            n_folds=n_folds, epochs=50, batch_size=256,
            random_seed=random_seed
        )

        if results is not None:
            results['type'] = 'deep_learning'
            all_results[name] = results

            if model_tuple is not None:
                final_model, scaler = model_tuple
                model_path = os.path.join(results_dir, f'{save_prefix}_{name.lower()}.keras')
                final_model.save(model_path)
                scaler_path = os.path.join(results_dir, f'{save_prefix}_{name.lower()}_scaler.joblib')
                joblib.dump(scaler, scaler_path)
                all_models_saved[name] = model_path

    # Summary for this classifier
    logger.info(f"\n  {'='*60}")
    logger.info(f"  {classifier_name.upper()} CLASSIFIER — RESULTS RANKING")
    logger.info(f"  {'='*60}")

    sorted_results = sorted(all_results.items(),
                            key=lambda x: x[1]['accuracy_mean'], reverse=True)

    logger.info(f"\n  {'Model':<20} {'Accuracy':<22} {'F1 (macro)':<15} {'Type':<15}")
    logger.info(f"  {'-'*72}")

    for name, res in sorted_results:
        acc_str = f"{res['accuracy_mean']:.4f} ± {res['accuracy_std']:.4f}"
        f1_str = f"{res['f1_macro_mean']:.4f}"
        logger.info(f"  {name:<20} {acc_str:<22} {f1_str:<15} {res['type']:<15}")

    best_name, best_res = sorted_results[0]
    logger.info(f"\n  ★ Best {classifier_name} model: {best_name} — "
                f"{best_res['accuracy_mean']:.4f} accuracy")

    return all_results


# ======================================================================
# Main
# ======================================================================

def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)

    total_start = time.time()

    logger.info("=" * 70)
    logger.info("PHASE 4B: DUAL-MODEL TRAINING")
    logger.info("Training separate Stress & Fatigue classifiers (all 7 models each)")
    logger.info("=" * 70)

    all_dual_results = {}

    # ==================================================================
    # CLASSIFIER 1: STRESS (DEAP + SAM40)
    # Binary: Relaxed (0) vs Stressed (1)
    # ==================================================================
    logger.info("\n\nLoading DEAP + SAM40 for Stress classifier...")

    X_deap = np.load(os.path.join(features_dir, 'deap_X.npy'))
    y_deap = np.load(os.path.join(features_dir, 'deap_y.npy'))
    X_sam40 = np.load(os.path.join(features_dir, 'sam40_X.npy'))
    y_sam40 = np.load(os.path.join(features_dir, 'sam40_y.npy'))

    X_stress = np.concatenate([X_deap, X_sam40], axis=0)
    y_stress = np.concatenate([y_deap, y_sam40], axis=0)

    logger.info(f"Stress dataset: {X_stress.shape[0]:,} samples × {X_stress.shape[1]} features")
    logger.info(f"  From DEAP: {len(X_deap):,}  |  From SAM40: {len(X_sam40):,}")

    stress_results = train_classifier(
        classifier_name="Stress",
        X=X_stress,
        y=y_stress,
        class_names=["Relaxed", "Stressed"],
        save_prefix="stress",
        n_folds=10
    )
    all_dual_results['stress'] = stress_results

    # ==================================================================
    # CLASSIFIER 2: FATIGUE (SEED-VIG raw, 84 features)
    # Binary: Alert/Relaxed (0) vs Fatigued (1)
    # ==================================================================
    logger.info("\n\nLoading SEED-VIG raw for Fatigue classifier...")

    X_vig_raw = np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy'))
    y_vig_raw = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))

    # Remap labels: class 0 stays 0 (Alert), class 2 -> 1 (Fatigued)
    y_fatigue_raw = np.where(y_vig_raw == 2, 1, 0).astype(np.int32)

    logger.info(f"Fatigue (raw) dataset: {X_vig_raw.shape[0]:,} samples × {X_vig_raw.shape[1]} features")

    fatigue_raw_results = train_classifier(
        classifier_name="Fatigue (84-feature raw)",
        X=X_vig_raw,
        y=y_fatigue_raw,
        class_names=["Alert", "Fatigued"],
        save_prefix="fatigue_raw",
        n_folds=10
    )
    all_dual_results['fatigue_raw'] = fatigue_raw_results

    # ==================================================================
    # CLASSIFIER 2B: FATIGUE (SEED-VIG pre-extracted, 40 features)
    # Also train on the lab-extracted forehead features for comparison
    # ==================================================================
    logger.info("\n\nLoading SEED-VIG pre-extracted features for Fatigue classifier...")

    X_vig_feat = np.load(os.path.join(features_dir, 'seed_vig_features_X.npy'))
    y_vig_feat = np.load(os.path.join(features_dir, 'seed_vig_features_y.npy'))

    y_fatigue_feat = np.where(y_vig_feat == 2, 1, 0).astype(np.int32)

    logger.info(f"Fatigue (pre-extracted) dataset: {X_vig_feat.shape[0]:,} samples × {X_vig_feat.shape[1]} features")

    fatigue_feat_results = train_classifier(
        classifier_name="Fatigue (40-feature forehead)",
        X=X_vig_feat,
        y=y_fatigue_feat,
        class_names=["Alert", "Fatigued"],
        save_prefix="fatigue_forehead",
        n_folds=10
    )
    all_dual_results['fatigue_forehead'] = fatigue_feat_results

    # ==================================================================
    # FINAL COMPARISON
    # ==================================================================
    total_time = time.time() - total_start

    logger.info("\n\n" + "=" * 70)
    logger.info("PHASE 4B COMPLETE — DUAL-MODEL FINAL COMPARISON")
    logger.info("=" * 70)

    for classifier, results in all_dual_results.items():
        sorted_res = sorted(results.items(),
                            key=lambda x: x[1]['accuracy_mean'], reverse=True)
        best_name, best = sorted_res[0]
        logger.info(f"\n{classifier}:")
        logger.info(f"  Best: {best_name} → {best['accuracy_mean']:.4f} accuracy, "
                     f"F1={best['f1_macro_mean']:.4f}")

    logger.info(f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f} min)")

    # Save JSON results
    results_path = 'results/reports/phase4b_dual_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_dual_results, f, indent=2, default=str)
    logger.info(f"Results saved to {results_path}")

    # ==================================================================
    # Comparison with Unified Model
    # ==================================================================
    unified_path = 'results/reports/phase4_results.json'
    if os.path.exists(unified_path):
        with open(unified_path, 'r') as f:
            unified_results = json.load(f)

        logger.info("\n" + "=" * 70)
        logger.info("UNIFIED (3-CLASS) vs DUAL-MODEL COMPARISON")
        logger.info("=" * 70)

        # Best unified
        best_unified = max(unified_results.items(),
                           key=lambda x: x[1]['accuracy_mean'])
        logger.info(f"\nUnified 3-class best: {best_unified[0]} → "
                     f"{best_unified[1]['accuracy_mean']:.4f}")

        # Best dual
        for classifier, results in all_dual_results.items():
            best = max(results.items(), key=lambda x: x[1]['accuracy_mean'])
            logger.info(f"Dual {classifier} best:  {best[0]} → "
                         f"{best[1]['accuracy_mean']:.4f}")

        logger.info("\n✓ Dual models are expected to outperform the unified model")
        logger.info("  because they eliminate cross-dataset domain shift.")


if __name__ == "__main__":
    main()
