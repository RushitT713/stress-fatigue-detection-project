"""
Unified Dataset Builder
========================
Merges DEAP, SAM40, and SEED-VIG (raw) feature matrices into a single
unified 3-class dataset for model training.

All three datasets share the same 84-feature format from our pipeline.

Classes:
    0 = Relaxed  (from DEAP + SAM40 + SEED-VIG)
    1 = Stressed (from DEAP + SAM40)
    2 = Fatigued (from SEED-VIG)

Author: EEG Research Project
Date: 2026-07-25
"""

import os
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_unified_dataset(features_dir="data/features", save=True):
    """
    Load individual dataset features and merge into unified 3-class dataset.
    
    Also adds a 'dataset_id' column:
        0 = DEAP
        1 = SAM40
        2 = SEED-VIG
    
    Returns:
        X: np.ndarray (N, 84) — feature matrix
        y: np.ndarray (N,) — labels {0, 1, 2}
        subjects: np.ndarray (N,) — subject/session IDs (unique within dataset)
        dataset_ids: np.ndarray (N,) — which dataset each sample came from
        feature_names: list of str
    """
    datasets = {}
    
    # Load each dataset
    for name in ['deap', 'sam40', 'seed_vig_raw']:
        x_path = os.path.join(features_dir, f'{name}_X.npy')
        y_path = os.path.join(features_dir, f'{name}_y.npy')
        s_path = os.path.join(features_dir, f'{name}_subjects.npy')
        
        if not os.path.exists(x_path):
            logger.warning(f"Missing {x_path}, skipping {name}")
            continue
        
        X = np.load(x_path)
        y = np.load(y_path)
        s = np.load(s_path)
        
        datasets[name] = (X, y, s)
        logger.info(f"Loaded {name}: X={X.shape}, y={y.shape}, "
                     f"classes={dict(zip(*np.unique(y, return_counts=True)))}")
    
    if not datasets:
        raise FileNotFoundError(f"No feature files found in {features_dir}")
    
    # Load feature names (should be identical for all 84-feature datasets)
    fn_path = os.path.join(features_dir, 'deap_feature_names.txt')
    with open(fn_path, 'r') as f:
        feature_names = [line.strip() for line in f.readlines()]
    
    # Verify feature dimensions match
    n_features = None
    for name, (X, y, s) in datasets.items():
        if n_features is None:
            n_features = X.shape[1]
        else:
            assert X.shape[1] == n_features, \
                f"{name} has {X.shape[1]} features, expected {n_features}"
    
    # Make subject IDs globally unique by offsetting
    # DEAP subjects: 1-32, SAM40: 1-40, SEED-VIG: session IDs
    # We offset to avoid collisions
    dataset_map = {'deap': 0, 'sam40': 1, 'seed_vig_raw': 2}
    subject_offsets = {'deap': 0, 'sam40': 100, 'seed_vig_raw': 200}
    
    X_parts = []
    y_parts = []
    s_parts = []
    d_parts = []
    
    for name, (X, y, s) in datasets.items():
        X_parts.append(X)
        y_parts.append(y)
        s_parts.append(s + subject_offsets[name])
        d_parts.append(np.full(len(y), dataset_map[name], dtype=np.int32))
    
    X_unified = np.concatenate(X_parts, axis=0)
    y_unified = np.concatenate(y_parts, axis=0)
    s_unified = np.concatenate(s_parts, axis=0)
    d_unified = np.concatenate(d_parts, axis=0)
    
    logger.info(f"\nUnified dataset:")
    logger.info(f"  Shape: X={X_unified.shape}, y={y_unified.shape}")
    logger.info(f"  Subjects: {len(np.unique(s_unified))}")
    
    class_names = {0: 'Relaxed', 1: 'Stressed', 2: 'Fatigued'}
    unique, counts = np.unique(y_unified, return_counts=True)
    for cls, cnt in zip(unique, counts):
        logger.info(f"  Class {cls} ({class_names[cls]}): {cnt} ({100*cnt/len(y_unified):.1f}%)")
    
    dataset_names = {0: 'DEAP', 1: 'SAM40', 2: 'SEED-VIG'}
    unique_d, counts_d = np.unique(d_unified, return_counts=True)
    for ds, cnt in zip(unique_d, counts_d):
        logger.info(f"  Dataset {dataset_names[ds]}: {cnt} samples")
    
    if save:
        os.makedirs(features_dir, exist_ok=True)
        np.save(os.path.join(features_dir, 'unified_X.npy'), X_unified)
        np.save(os.path.join(features_dir, 'unified_y.npy'), y_unified)
        np.save(os.path.join(features_dir, 'unified_subjects.npy'), s_unified)
        np.save(os.path.join(features_dir, 'unified_dataset_ids.npy'), d_unified)
        
        with open(os.path.join(features_dir, 'unified_feature_names.txt'), 'w') as f:
            f.write('\n'.join(feature_names))
        
        logger.info(f"\nSaved unified dataset to {features_dir}/unified_*.npy")
    
    return X_unified, y_unified, s_unified, d_unified, feature_names


if __name__ == "__main__":
    X, y, subjects, dataset_ids, feature_names = build_unified_dataset()
    
    print(f"\nFinal unified dataset ready for Phase 4 model training:")
    print(f"  Samples: {X.shape[0]:,}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Classes: 3 (Relaxed/Stressed/Fatigued)")
    print(f"  Unique subjects: {len(np.unique(subjects))}")
