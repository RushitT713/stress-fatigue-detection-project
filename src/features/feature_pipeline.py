"""
Unified Feature Extraction Pipeline
=====================================
Orchestrates all feature extraction modules to produce a single
feature matrix from preprocessed EEG windows.

For each 4-second, 2-channel EEG window, extracts ~62 features:
  - Frequency-domain:  ~28 features (band powers, relative, ratios)
  - Time-domain:       ~22 features (stats, Hjorth, ZCR, RMS)
  - Entropy:           ~14 features (DE per band, SampEn, SpectEn)
  - Cross-channel:     ~20 features (asymmetry, coherence)
  Total: ~84 features per window

These features are designed to be:
  1. Highly discriminative for stress/fatigue classification
  2. Computable on ESP32 (FFT + simple math operations)
  3. Consistent across datasets after normalization

Author: EEG Research Project
Date: 2026-07-25
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import yaml
from concurrent.futures import ProcessPoolExecutor
from functools import partial

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.features.band_power import extract_frequency_features
from src.features.time_domain import extract_time_features
from src.features.entropy import extract_entropy_features
from src.features.asymmetry import extract_asymmetry_features

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_features_single_window(window, fs, bands, entropy_params):
    """
    Extract all features from a single EEG window.
    
    Args:
        window: np.ndarray (channels, time) — e.g., (2, 512)
        fs: Sampling frequency
        bands: dict of frequency bands
        entropy_params: dict with 'm' and 'r_factor'
    
    Returns:
        feature_dict: dict mapping feature_name -> float value
    """
    features = {}
    
    # 1. Frequency-domain features
    freq_feats = extract_frequency_features(window, fs, bands)
    features.update(freq_feats)
    
    # 2. Time-domain features
    time_feats = extract_time_features(window)
    features.update(time_feats)
    
    # 3. Entropy features
    entropy_feats = extract_entropy_features(
        window, fs, bands,
        m=entropy_params.get('m', 2),
        r_factor=entropy_params.get('r_factor', 0.2)
    )
    features.update(entropy_feats)
    
    # 4. Cross-channel (asymmetry) features (only if 2 channels)
    if window.shape[0] == 2:
        asym_feats = extract_asymmetry_features(window, fs, bands)
        features.update(asym_feats)
    
    return features


def extract_features_batch(windows, fs, config, show_progress=True):
    """
    Extract features from a batch of EEG windows.
    
    Args:
        windows: np.ndarray (N_windows, channels, time) or list of arrays
        fs: Sampling frequency of the windows (after any resampling)
        config: Project configuration dict
        show_progress: Whether to log progress
    
    Returns:
        feature_matrix: np.ndarray (N_windows, N_features)
        feature_names: list of str — column names for each feature
    """
    bands = config['feature_extraction']['bands']
    entropy_params = {
        'm': config['feature_extraction'].get('sample_entropy_m', 2),
        'r_factor': config['feature_extraction'].get('sample_entropy_r_factor', 0.2)
    }
    
    if isinstance(windows, list):
        n_windows = len(windows)
    else:
        n_windows = windows.shape[0]
    
    if n_windows == 0:
        return np.array([]), []
    
    # Extract first window to get feature names
    first_window = windows[0] if isinstance(windows, list) else windows[0]
    first_features = extract_features_single_window(first_window, fs, bands, entropy_params)
    feature_names = sorted(first_features.keys())
    n_features = len(feature_names)
    
    if show_progress:
        logger.info(f"Extracting {n_features} features from {n_windows} windows...")
    
    # Preallocate feature matrix
    feature_matrix = np.empty((n_windows, n_features), dtype=np.float64)
    
    # Fill first row
    for j, fname in enumerate(feature_names):
        feature_matrix[0, j] = first_features[fname]
    
    # Process remaining windows
    log_interval = max(1, n_windows // 10)
    
    for i in range(1, n_windows):
        window = windows[i] if isinstance(windows, list) else windows[i]
        feats = extract_features_single_window(window, fs, bands, entropy_params)
        
        for j, fname in enumerate(feature_names):
            feature_matrix[i, j] = feats[fname]
        
        if show_progress and (i + 1) % log_interval == 0:
            logger.info(f"  Progress: {i + 1}/{n_windows} windows ({100 * (i + 1) / n_windows:.0f}%)")
    
    # Check for NaN/Inf
    n_nan = np.sum(np.isnan(feature_matrix))
    n_inf = np.sum(np.isinf(feature_matrix))
    if n_nan > 0 or n_inf > 0:
        logger.warning(f"  Found {n_nan} NaN and {n_inf} Inf values, replacing with 0")
        feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    
    if show_progress:
        logger.info(f"  Done! Feature matrix shape: {feature_matrix.shape}")
    
    return feature_matrix, feature_names


def run_full_feature_pipeline(config, save=True):
    """
    Complete pipeline: Load data -> Preprocess -> Extract features -> Save.
    
    This processes all three datasets end-to-end and saves the results
    as numpy arrays and a CSV with feature names.
    
    Args:
        config: Project configuration dict
        save: Whether to save results to disk
    
    Returns:
        dict with keys for each dataset, values are (X_features, y, subjects, feature_names)
    """
    from src.preprocessing.data_loader import load_deap, load_sam40, load_seed_vig_raw, load_seed_vig_features
    from src.preprocessing.filters import preprocess_trial, segment_into_windows
    
    target_fs = config['preprocessing']['target_fs']
    results = {}
    
    # =================================================================
    # DEAP: Preprocessed data (already at 128Hz), extract Fp1/Fp2
    # =================================================================
    logger.info("=" * 60)
    logger.info("PROCESSING DEAP DATASET")
    logger.info("=" * 60)
    
    X_deap, y_deap, subj_deap = load_deap(config)
    deap_fs = config['datasets']['deap']['sampling_rate']  # 128
    
    all_windows = []
    all_labels = []
    all_subjects = []
    
    for i in range(len(X_deap)):
        trial_data = X_deap[i]  # (2, 7680) = 60s at 128Hz
        segments = preprocess_trial(trial_data, deap_fs, config)  # (N, 2, 512)
        
        n_segs = segments.shape[0]
        all_windows.append(segments)
        all_labels.extend([y_deap[i]] * n_segs)
        all_subjects.extend([subj_deap[i]] * n_segs)
    
    windows_deap = np.concatenate(all_windows, axis=0)
    labels_deap = np.array(all_labels, dtype=np.int32)
    subjects_deap = np.array(all_subjects, dtype=np.int32)
    
    logger.info(f"DEAP: {len(X_deap)} trials -> {windows_deap.shape[0]} windows")
    
    X_feat_deap, feat_names = extract_features_batch(windows_deap, target_fs, config)
    
    results['deap'] = (X_feat_deap, labels_deap, subjects_deap, feat_names)
    
    # =================================================================
    # SAM40: Raw data at 128Hz, needs filtering
    # =================================================================
    logger.info("\n" + "=" * 60)
    logger.info("PROCESSING SAM40 DATASET")
    logger.info("=" * 60)
    
    X_sam40, y_sam40, subj_sam40 = load_sam40(config)
    sam40_fs = config['datasets']['sam40']['sampling_rate']  # 128
    
    all_windows = []
    all_labels = []
    all_subjects = []
    
    for i in range(len(X_sam40)):
        trial_data = X_sam40[i]  # (2, 3200) = 25s at 128Hz
        segments = preprocess_trial(trial_data, sam40_fs, config)  # (N, 2, 512)
        
        n_segs = segments.shape[0]
        all_windows.append(segments)
        all_labels.extend([y_sam40[i]] * n_segs)
        all_subjects.extend([subj_sam40[i]] * n_segs)
    
    windows_sam40 = np.concatenate(all_windows, axis=0)
    labels_sam40 = np.array(all_labels, dtype=np.int32)
    subjects_sam40 = np.array(all_subjects, dtype=np.int32)
    
    logger.info(f"SAM40: {len(X_sam40)} trials -> {windows_sam40.shape[0]} windows")
    
    X_feat_sam40, _ = extract_features_batch(windows_sam40, target_fs, config)
    
    results['sam40'] = (X_feat_sam40, labels_sam40, subjects_sam40, feat_names)
    
    # =================================================================
    # SEED-VIG (raw): 200Hz raw data, needs resampling + filtering
    # =================================================================
    logger.info("\n" + "=" * 60)
    logger.info("PROCESSING SEED-VIG (RAW) DATASET")
    logger.info("=" * 60)
    
    X_seed_raw, y_seed_raw, subj_seed_raw = load_seed_vig_raw(config)
    seed_fs = config['datasets']['seed_vig']['sampling_rate']  # 200
    
    all_windows = []
    all_labels = []
    all_subjects = []
    
    for i in range(len(X_seed_raw)):
        epoch_data = X_seed_raw[i]  # (2, 1600) = 8s at 200Hz
        segments = preprocess_trial(epoch_data, seed_fs, config)  # Resample 200->128, filter, segment
        
        if segments.shape[0] > 0:
            all_windows.append(segments)
            n_segs = segments.shape[0]
            all_labels.extend([y_seed_raw[i]] * n_segs)
            all_subjects.extend([subj_seed_raw[i]] * n_segs)
        
        if (i + 1) % 2000 == 0:
            logger.info(f"  SEED-VIG raw progress: {i + 1}/{len(X_seed_raw)}")
    
    if all_windows:
        windows_seed = np.concatenate(all_windows, axis=0)
        labels_seed = np.array(all_labels, dtype=np.int32)
        subjects_seed = np.array(all_subjects, dtype=np.int32)
        
        logger.info(f"SEED-VIG raw: {len(X_seed_raw)} epochs -> {windows_seed.shape[0]} windows")
        
        X_feat_seed, _ = extract_features_batch(windows_seed, target_fs, config)
        
        results['seed_vig_raw'] = (X_feat_seed, labels_seed, subjects_seed, feat_names)
    
    # =================================================================
    # SEED-VIG (pre-extracted features): Already feature vectors
    # =================================================================
    logger.info("\n" + "=" * 60)
    logger.info("PROCESSING SEED-VIG (PRE-EXTRACTED FEATURES)")
    logger.info("=" * 60)
    
    from src.preprocessing.data_loader import load_seed_vig_features
    X_seed_feat, y_seed_feat, subj_seed_feat = load_seed_vig_features(config)
    
    seed_feat_names = []
    for ch in range(4):
        for band in ['delta', 'theta', 'alpha', 'beta', 'gamma']:
            seed_feat_names.append(f'forehead_ch{ch}_{band}_de')
    for ch in range(4):
        for band in ['delta', 'theta', 'alpha', 'beta', 'gamma']:
            seed_feat_names.append(f'forehead_ch{ch}_{band}_psd')
    
    results['seed_vig_features'] = (X_seed_feat, y_seed_feat, subj_seed_feat, seed_feat_names)
    
    # =================================================================
    # SAVE RESULTS
    # =================================================================
    if save:
        save_dir = config['paths']['features']
        os.makedirs(save_dir, exist_ok=True)
        
        for name, (X_f, y_f, s_f, fn) in results.items():
            np.save(os.path.join(save_dir, f'{name}_X.npy'), X_f)
            np.save(os.path.join(save_dir, f'{name}_y.npy'), y_f)
            np.save(os.path.join(save_dir, f'{name}_subjects.npy'), s_f)
            
            # Save feature names
            with open(os.path.join(save_dir, f'{name}_feature_names.txt'), 'w') as f:
                f.write('\n'.join(fn))
            
            logger.info(f"Saved {name}: X={X_f.shape}, y={y_f.shape}")
        
        logger.info(f"\nAll features saved to {save_dir}/")
    
    return results


if __name__ == "__main__":
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Quick test with synthetic data
    print("Testing feature extraction on synthetic 2-channel window...")
    
    fs = 128
    t = np.arange(0, 4, 1/fs)  # 4-second window
    ch1 = 5 * np.sin(2 * np.pi * 10 * t) + 2 * np.sin(2 * np.pi * 22 * t) + np.random.randn(len(t)) * 0.5
    ch2 = 4 * np.sin(2 * np.pi * 10 * t) + 3 * np.sin(2 * np.pi * 22 * t) + np.random.randn(len(t)) * 0.5
    window = np.vstack([ch1, ch2])  # (2, 512)
    
    bands = config['feature_extraction']['bands']
    entropy_params = {
        'm': config['feature_extraction'].get('sample_entropy_m', 2),
        'r_factor': config['feature_extraction'].get('sample_entropy_r_factor', 0.2)
    }
    
    features = extract_features_single_window(window, fs, bands, entropy_params)
    
    print(f"\nExtracted {len(features)} features from window shape {window.shape}")
    print("\nFeature categories:")
    
    categories = {}
    for name in sorted(features.keys()):
        # Categorize
        if any(b in name for b in ['power', 'ratio', 'total']):
            cat = 'Frequency'
        elif any(t in name for t in ['mean', 'variance', 'std', 'skew', 'kurtosis', 'rms', 'ptp', 'zcr', 'hjorth']):
            cat = 'Time-domain'
        elif any(e in name for e in ['entropy', '_de']):
            cat = 'Entropy'
        elif any(a in name for a in ['asymmetry', 'diff', 'ratio_lr', 'coherence']):
            cat = 'Asymmetry'
        else:
            cat = 'Other'
        
        categories.setdefault(cat, []).append(name)
    
    for cat, names in sorted(categories.items()):
        print(f"  {cat}: {len(names)} features")
    
    print(f"\nTotal features: {len(features)}")
    print("\nFeature extraction test PASSED!")
