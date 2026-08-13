"""
Phase 4: Model Training — All 7 Models on Unified 3-Class Dataset
===================================================================
Trains and evaluates:
  Strategy A (Classical ML): SVM, Random Forest, XGBoost, LightGBM
  Strategy B (Deep Learning): EEGNet-Lite, Tiny MLP
  Strategy C (Ensemble):      Stacking (RF + XGB + LGBM -> LR)

Evaluation: Stratified 10-Fold CV (fast iteration), with LOSO-CV available.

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

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    cohen_kappa_score, classification_report, confusion_matrix,
    make_scorer
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ======================================================================
# Model Definitions
# ======================================================================

def get_models(random_seed=42):
    """
    Returns an OrderedDict of all 7 models to train.
    Each value is a dict with 'model', 'type', and 'description'.
    """
    models = OrderedDict()
    
    # Strategy A: Classical ML
    models['SVM'] = {
        'model': SVC(
            kernel='rbf', C=10.0, gamma='scale',
            class_weight='balanced', random_state=random_seed,
            probability=True
        ),
        'type': 'classical',
        'description': 'Support Vector Machine (RBF kernel, balanced classes)'
    }
    
    models['RandomForest'] = {
        'model': RandomForestClassifier(
            n_estimators=100, max_depth=15,
            min_samples_split=5, min_samples_leaf=2,
            class_weight='balanced', random_state=random_seed,
            n_jobs=-1
        ),
        'type': 'classical',
        'description': 'Random Forest (100 trees, max_depth=15, balanced)'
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
            'description': 'LightGBM (200 rounds, max_depth=8, balanced)'
        }
    except ImportError:
        logger.warning("LightGBM not installed, skipping")
    
    # Strategy B: Deep Learning (sklearn-compatible wrappers)
    # EEGNet-Lite and Tiny MLP are handled separately below
    
    # Strategy C: Stacking Ensemble
    base_estimators = []
    if 'RandomForest' in models:
        base_estimators.append(('rf', models['RandomForest']['model']))
    if 'XGBoost' in models:
        base_estimators.append(('xgb', models['XGBoost']['model']))
    if 'LightGBM' in models:
        base_estimators.append(('lgbm', models['LightGBM']['model']))
    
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
            'description': f'Stacking Ensemble ({"+".join([n for n, _ in base_estimators])} -> LR)'
        }
    
    return models


def build_tiny_mlp(input_dim, num_classes):
    """
    Build a Tiny MLP using TensorFlow/Keras.
    Architecture: Input -> Dense(64, ReLU) -> Dropout -> Dense(32, ReLU) -> Dropout -> Dense(num_classes, Softmax)
    ~3K-6K parameters, fits easily on ESP32.
    """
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
        logger.warning("TensorFlow not installed, skipping Tiny MLP")
        return None


def build_eegnet_lite(input_dim, num_classes):
    """
    Build an EEGNet-inspired lightweight model for tabular features.
    Since our input is already extracted features (not raw EEG), this is
    adapted as a feature-based network with similar design philosophy.
    
    Architecture: Input -> Dense(48, ReLU) -> BN -> Dense(24, ReLU) -> BN -> Dense(num_classes)
    ~2K-4K parameters.
    """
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
        logger.warning("TensorFlow not installed, skipping EEGNet-Lite")
        return None


# ======================================================================
# Training & Evaluation
# ======================================================================

def evaluate_sklearn_model(name, model, X, y, n_folds=10, random_seed=42):
    """
    Evaluate a sklearn-compatible model using Stratified K-Fold CV.
    Returns a dict of metrics.
    """
    logger.info(f"\n{'='*50}")
    logger.info(f"Training: {name}")
    logger.info(f"{'='*50}")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    
    # Create pipeline with scaling
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    
    # Metrics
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
    
    logger.info(f"  Accuracy: {results['accuracy_mean']:.4f} +/- {results['accuracy_std']:.4f}")
    logger.info(f"  F1 (macro): {results['f1_macro_mean']:.4f} +/- {results['f1_macro_std']:.4f}")
    logger.info(f"  Precision (macro): {results['precision_mean']:.4f}")
    logger.info(f"  Recall (macro): {results['recall_mean']:.4f}")
    logger.info(f"  Train accuracy: {results['train_accuracy_mean']:.4f}")
    logger.info(f"  Time: {results['train_time_sec']:.1f}s")
    
    # Train final model on full data for confusion matrix and saving
    pipe.fit(X, y)
    y_pred = pipe.predict(X)
    
    results['confusion_matrix'] = confusion_matrix(y, y_pred).tolist()
    results['classification_report'] = classification_report(
        y, y_pred, target_names=['Relaxed', 'Stressed', 'Fatigued'], output_dict=True
    )
    results['kappa'] = float(cohen_kappa_score(y, y_pred))
    
    return results, pipe


def evaluate_keras_model(name, build_fn, X, y, n_folds=10, epochs=50,
                         batch_size=128, random_seed=42):
    """
    Evaluate a Keras model using manual Stratified K-Fold CV.
    """
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
    except ImportError:
        logger.warning("TensorFlow not installed, skipping")
        return None, None
    
    logger.info(f"\n{'='*50}")
    logger.info(f"Training: {name}")
    logger.info(f"{'='*50}")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_seed)
    
    fold_accuracies = []
    fold_f1s = []
    
    t0 = time.time()
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        # Scale
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Build fresh model each fold
        model = build_fn(X.shape[1], len(np.unique(y)))
        if model is None:
            return None, None
        
        # Train
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs, batch_size=batch_size,
            verbose=0,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    patience=10, restore_best_weights=True, monitor='val_accuracy'
                )
            ]
        )
        
        # Evaluate
        y_pred = np.argmax(model.predict(X_val, verbose=0), axis=1)
        acc = accuracy_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred, average='macro')
        
        fold_accuracies.append(acc)
        fold_f1s.append(f1)
        
        if (fold + 1) % 2 == 0:
            logger.info(f"  Fold {fold+1}/{n_folds}: acc={acc:.4f}, f1={f1:.4f}")
    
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
    
    logger.info(f"  Accuracy: {results['accuracy_mean']:.4f} +/- {results['accuracy_std']:.4f}")
    logger.info(f"  F1 (macro): {results['f1_macro_mean']:.4f} +/- {results['f1_macro_std']:.4f}")
    logger.info(f"  Time: {results['train_time_sec']:.1f}s")
    
    # Train final model on all data
    scaler_final = StandardScaler()
    X_scaled = scaler_final.fit_transform(X)
    
    final_model = build_fn(X.shape[1], len(np.unique(y)))
    final_model.fit(X_scaled, y, epochs=epochs, batch_size=batch_size, verbose=0,
                    callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, monitor='loss')])
    
    y_pred_full = np.argmax(final_model.predict(X_scaled, verbose=0), axis=1)
    results['confusion_matrix'] = confusion_matrix(y, y_pred_full).tolist()
    results['classification_report'] = classification_report(
        y, y_pred_full, target_names=['Relaxed', 'Stressed', 'Fatigued'], output_dict=True
    )
    results['kappa'] = float(cohen_kappa_score(y, y_pred_full))
    
    # Count parameters
    results['num_params'] = int(final_model.count_params())
    logger.info(f"  Parameters: {results['num_params']:,}")
    
    return results, (final_model, scaler_final)


# ======================================================================
# Main Training Pipeline
# ======================================================================

def run_phase4(features_dir="data/features", results_dir="results",
               n_folds=10, random_seed=42):
    """
    Run Phase 4: Train all 7 models on the unified 3-class dataset.
    """
    os.makedirs(os.path.join(results_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(results_dir, 'reports'), exist_ok=True)
    
    # Load unified dataset
    logger.info("Loading unified dataset...")
    X = np.load(os.path.join(features_dir, 'unified_X.npy'))
    y = np.load(os.path.join(features_dir, 'unified_y.npy'))
    subjects = np.load(os.path.join(features_dir, 'unified_subjects.npy'))
    dataset_ids = np.load(os.path.join(features_dir, 'unified_dataset_ids.npy'))
    
    logger.info(f"Dataset: X={X.shape}, y={y.shape}")
    logger.info(f"Classes: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    # Clean data: replace NaN/Inf
    n_bad = np.sum(~np.isfinite(X))
    if n_bad > 0:
        logger.warning(f"Found {n_bad} non-finite values, replacing with 0")
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    all_results = {}
    all_models = {}
    
    # ================================================================
    # Strategy A: Classical ML (SVM, RF, XGBoost, LightGBM)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("STRATEGY A: CLASSICAL ML MODELS")
    logger.info("=" * 60)
    
    sklearn_models = get_models(random_seed)
    
    for name, info in sklearn_models.items():
        results, trained_pipe = evaluate_sklearn_model(
            name, info['model'], X, y,
            n_folds=n_folds, random_seed=random_seed
        )
        results['description'] = info['description']
        results['type'] = info['type']
        all_results[name] = results
        all_models[name] = trained_pipe
        
        # Save model
        model_path = os.path.join(results_dir, 'models', f'{name.lower()}_model.joblib')
        joblib.dump(trained_pipe, model_path)
        logger.info(f"  Saved model to {model_path}")
    
    # ================================================================
    # Strategy B: Deep Learning (EEGNet-Lite, Tiny MLP)
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("STRATEGY B: DEEP LEARNING MODELS")
    logger.info("=" * 60)
    
    dl_models = {
        'EEGNetLite': (build_eegnet_lite, 'Purpose-built lightweight EEG network'),
        'TinyMLP': (build_tiny_mlp, 'Tiny MLP for edge deployment'),
    }
    
    for name, (build_fn, desc) in dl_models.items():
        results, model_tuple = evaluate_keras_model(
            name, build_fn, X, y,
            n_folds=n_folds, epochs=50, batch_size=256,
            random_seed=random_seed
        )
        
        if results is not None:
            results['description'] = desc
            results['type'] = 'deep_learning'
            all_results[name] = results
            
            if model_tuple is not None:
                final_model, scaler = model_tuple
                # Save Keras model
                model_path = os.path.join(results_dir, 'models', f'{name.lower()}_model.keras')
                final_model.save(model_path)
                # Save scaler
                scaler_path = os.path.join(results_dir, 'models', f'{name.lower()}_scaler.joblib')
                joblib.dump(scaler, scaler_path)
                logger.info(f"  Saved model to {model_path}")
    
    # ================================================================
    # RESULTS SUMMARY
    # ================================================================
    logger.info("\n" + "=" * 70)
    logger.info("PHASE 4 RESULTS SUMMARY — ALL 7 MODELS")
    logger.info("=" * 70)
    
    # Sort by accuracy
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['accuracy_mean'], reverse=True)
    
    logger.info(f"\n{'Model':<20} {'Accuracy':<15} {'F1 (macro)':<15} {'Type':<15} {'Time':<10}")
    logger.info("-" * 75)
    
    for name, res in sorted_results:
        acc_str = f"{res['accuracy_mean']:.4f} +/- {res['accuracy_std']:.4f}"
        f1_str = f"{res['f1_macro_mean']:.4f}"
        logger.info(f"{name:<20} {acc_str:<15} {f1_str:<15} {res['type']:<15} {res['train_time_sec']:.1f}s")
    
    # Save all results as JSON
    results_path = os.path.join(results_dir, 'reports', 'phase4_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nDetailed results saved to {results_path}")
    
    # Print best model
    best_name, best_res = sorted_results[0]
    logger.info(f"\nBest model: {best_name} with {best_res['accuracy_mean']:.4f} accuracy")
    
    return all_results, all_models


if __name__ == "__main__":
    results, models = run_phase4()
