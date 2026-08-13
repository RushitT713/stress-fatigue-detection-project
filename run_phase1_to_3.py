"""
Master Pipeline Script — Phases 1, 2 & 3
==========================================
Runs the complete Data Loading -> Preprocessing -> Feature Extraction pipeline.

Usage:
    python run_phase1_to_3.py
    python run_phase1_to_3.py --dataset deap       # Process only DEAP
    python run_phase1_to_3.py --dataset sam40       # Process only SAM40
    python run_phase1_to_3.py --dataset seed_vig    # Process only SEED-VIG
    python run_phase1_to_3.py --skip-seed-raw       # Skip SEED-VIG raw (slow)

Author: EEG Research Project
Date: 2026-07-25
"""

import os
import sys
import time
import argparse
import logging
import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/pipeline_phase1_3.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessing.data_loader import (
    load_deap, load_sam40, load_seed_vig_raw, load_seed_vig_features
)
from src.preprocessing.filters import preprocess_trial
from src.features.feature_pipeline import extract_features_batch


def process_dataset_trials(X_raw, y_raw, subj_raw, orig_fs, config, dataset_name):
    """
    Process a set of raw EEG trials: preprocess + segment + extract features.
    
    Args:
        X_raw: np.ndarray (N_trials, channels, time) — raw EEG data
        y_raw: np.ndarray (N_trials,) — labels
        subj_raw: np.ndarray (N_trials,) — subject IDs
        orig_fs: int — original sampling rate
        config: dict — project configuration
        dataset_name: str — for logging
    
    Returns:
        X_features, y, subjects, feature_names
    """
    target_fs = config['preprocessing']['target_fs']
    
    all_windows = []
    all_labels = []
    all_subjects = []
    
    logger.info(f"[{dataset_name}] Preprocessing {len(X_raw)} trials...")
    t0 = time.time()
    
    for i in range(len(X_raw)):
        trial_data = X_raw[i]  # (channels, time)
        segments = preprocess_trial(trial_data, orig_fs, config)
        
        if segments.shape[0] > 0:
            all_windows.append(segments)
            n_segs = segments.shape[0]
            all_labels.extend([y_raw[i]] * n_segs)
            all_subjects.extend([subj_raw[i]] * n_segs)
        
        if (i + 1) % max(1, len(X_raw) // 5) == 0:
            logger.info(f"  Preprocessing: {i+1}/{len(X_raw)} trials")
    
    windows = np.concatenate(all_windows, axis=0)
    labels = np.array(all_labels, dtype=np.int32)
    subjects = np.array(all_subjects, dtype=np.int32)
    
    t1 = time.time()
    logger.info(f"[{dataset_name}] Preprocessed: {len(X_raw)} trials -> {windows.shape[0]} windows ({t1-t0:.1f}s)")
    
    # Feature extraction
    logger.info(f"[{dataset_name}] Extracting features...")
    X_features, feature_names = extract_features_batch(windows, target_fs, config)
    
    t2 = time.time()
    logger.info(f"[{dataset_name}] Features extracted: {X_features.shape} ({t2-t1:.1f}s)")
    
    return X_features, labels, subjects, feature_names


def process_seed_vig_epochs(X_raw_list, y_raw, subj_raw, orig_fs, config):
    """
    Process SEED-VIG raw epochs (list of variable-shape arrays).
    """
    target_fs = config['preprocessing']['target_fs']
    
    all_windows = []
    all_labels = []
    all_subjects = []
    
    logger.info(f"[SEED-VIG raw] Preprocessing {len(X_raw_list)} epochs...")
    t0 = time.time()
    
    for i in range(len(X_raw_list)):
        epoch_data = X_raw_list[i]
        segments = preprocess_trial(epoch_data, orig_fs, config)
        
        if segments.shape[0] > 0:
            all_windows.append(segments)
            n_segs = segments.shape[0]
            all_labels.extend([y_raw[i]] * n_segs)
            all_subjects.extend([subj_raw[i]] * n_segs)
        
        if (i + 1) % 2000 == 0:
            logger.info(f"  Progress: {i+1}/{len(X_raw_list)} epochs")
    
    if not all_windows:
        logger.warning("[SEED-VIG raw] No windows produced!")
        return None
    
    windows = np.concatenate(all_windows, axis=0)
    labels = np.array(all_labels, dtype=np.int32)
    subjects = np.array(all_subjects, dtype=np.int32)
    
    t1 = time.time()
    logger.info(f"[SEED-VIG raw] Preprocessed: {len(X_raw_list)} epochs -> {windows.shape[0]} windows ({t1-t0:.1f}s)")
    
    logger.info(f"[SEED-VIG raw] Extracting features...")
    X_features, feature_names = extract_features_batch(windows, target_fs, config)
    
    t2 = time.time()
    logger.info(f"[SEED-VIG raw] Features extracted: {X_features.shape} ({t2-t1:.1f}s)")
    
    return X_features, labels, subjects, feature_names


def save_results(results, save_dir):
    """Save all feature matrices to disk."""
    os.makedirs(save_dir, exist_ok=True)
    
    for name, data in results.items():
        if data is None:
            continue
        X_f, y_f, s_f, fn = data
        
        np.save(os.path.join(save_dir, f'{name}_X.npy'), X_f)
        np.save(os.path.join(save_dir, f'{name}_y.npy'), y_f)
        np.save(os.path.join(save_dir, f'{name}_subjects.npy'), s_f)
        
        with open(os.path.join(save_dir, f'{name}_feature_names.txt'), 'w') as f:
            f.write('\n'.join(fn))
        
        logger.info(f"  Saved {name}: X={X_f.shape}, y={y_f.shape}, "
                     f"classes={dict(zip(*np.unique(y_f, return_counts=True)))}")


def main():
    parser = argparse.ArgumentParser(description="EEG Feature Extraction Pipeline (Phases 1-3)")
    parser.add_argument('--dataset', type=str, default='all',
                        choices=['all', 'deap', 'sam40', 'seed_vig'],
                        help='Which dataset to process')
    parser.add_argument('--skip-seed-raw', action='store_true',
                        help='Skip SEED-VIG raw processing (slow, ~11K epochs)')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Ensure output directories exist
    os.makedirs(config['paths']['features'], exist_ok=True)
    os.makedirs(config['paths']['figures'], exist_ok=True)
    os.makedirs('results/reports', exist_ok=True)
    
    results = {}
    total_start = time.time()
    
    logger.info("=" * 70)
    logger.info("EEG STRESS & FATIGUE DETECTION — PHASES 1, 2 & 3")
    logger.info("=" * 70)
    
    # ================================================================
    # DEAP
    # ================================================================
    if args.dataset in ['all', 'deap']:
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: Loading DEAP dataset")
        logger.info("=" * 60)
        
        X, y, subj = load_deap(config)
        
        logger.info("\nPHASE 2 & 3: Preprocessing + Feature Extraction (DEAP)")
        results['deap'] = process_dataset_trials(
            X, y, subj,
            config['datasets']['deap']['sampling_rate'],
            config, 'DEAP'
        )
    
    # ================================================================
    # SAM40
    # ================================================================
    if args.dataset in ['all', 'sam40']:
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: Loading SAM40 dataset")
        logger.info("=" * 60)
        
        X, y, subj = load_sam40(config)
        
        logger.info("\nPHASE 2 & 3: Preprocessing + Feature Extraction (SAM40)")
        results['sam40'] = process_dataset_trials(
            X, y, subj,
            config['datasets']['sam40']['sampling_rate'],
            config, 'SAM40'
        )
    
    # ================================================================
    # SEED-VIG (raw)
    # ================================================================
    if args.dataset in ['all', 'seed_vig'] and not args.skip_seed_raw:
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: Loading SEED-VIG raw dataset")
        logger.info("=" * 60)
        
        X_list, y, subj = load_seed_vig_raw(config)
        
        logger.info("\nPHASE 2 & 3: Preprocessing + Feature Extraction (SEED-VIG raw)")
        results['seed_vig_raw'] = process_seed_vig_epochs(
            X_list, y, subj,
            config['datasets']['seed_vig']['sampling_rate'],
            config
        )
    
    # ================================================================
    # SEED-VIG (pre-extracted features — already done by BCMI lab)
    # ================================================================
    if args.dataset in ['all', 'seed_vig']:
        logger.info("\n" + "=" * 60)
        logger.info("PHASE 1: Loading SEED-VIG pre-extracted features")
        logger.info("=" * 60)
        
        X, y, subj = load_seed_vig_features(config)
        
        feat_names = []
        for ch in range(4):
            for band in ['delta', 'theta', 'alpha', 'beta', 'gamma']:
                feat_names.append(f'forehead_ch{ch}_{band}_de')
        for ch in range(4):
            for band in ['delta', 'theta', 'alpha', 'beta', 'gamma']:
                feat_names.append(f'forehead_ch{ch}_{band}_psd')
        
        results['seed_vig_features'] = (X, y, subj, feat_names)
    
    # ================================================================
    # SAVE ALL RESULTS
    # ================================================================
    logger.info("\n" + "=" * 60)
    logger.info("SAVING RESULTS")
    logger.info("=" * 60)
    
    save_results(results, config['paths']['features'])
    
    total_time = time.time() - total_start
    
    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETE - SUMMARY")
    logger.info("=" * 70)
    
    for name, data in results.items():
        if data is None:
            continue
        X_f, y_f, s_f, fn = data
        logger.info(f"\n{name}:")
        logger.info(f"  Feature matrix: {X_f.shape}")
        logger.info(f"  Features per window: {X_f.shape[1] if X_f.ndim > 1 else 'N/A'}")
        logger.info(f"  Subjects: {len(np.unique(s_f))}")
        
        unique, counts = np.unique(y_f, return_counts=True)
        class_names = {0: 'Relaxed', 1: 'Stressed', 2: 'Fatigued'}
        for cls, cnt in zip(unique, counts):
            logger.info(f"  Class {cls} ({class_names.get(cls, '?')}): {cnt} samples ({100*cnt/len(y_f):.1f}%)")
    
    logger.info(f"\nTotal time: {total_time:.1f}s ({total_time/60:.1f} min)")
    logger.info(f"Features saved to: {config['paths']['features']}/")


if __name__ == "__main__":
    main()
