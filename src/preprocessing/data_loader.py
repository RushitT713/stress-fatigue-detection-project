"""
Data Loader Module for EEG Stress & Fatigue Detection
=====================================================
Handles loading and initial label mapping for three datasets:
  - DEAP:     Preprocessed EEG for stress classification
  - SAM40:    Raw EEG from cognitive stress tasks
  - SEED-VIG: Fatigue detection from driving vigilance experiments

All loaders extract frontal channels (Fp1, Fp2) where available,
and return data with consistent label encoding:
  0 = Relaxed
  1 = Stressed
  2 = Fatigued

Author: EEG Research Project
Date: 2026-07-25
"""

import os
import re
import glob
import pickle
import logging
import numpy as np
import scipy.io as sio
import yaml

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_config(config_path="configs/config.yaml"):
    """Load and return the project configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ======================================================================
# DEAP DATASET LOADER
# ======================================================================
def load_deap(config, verbose=True):
    """
    Load DEAP dataset (preprocessed .dat files).
    
    Data format per subject file:
        data:   (40 trials, 40 channels, 8064 samples) at 128 Hz
        labels: (40 trials, 4) — [valence, arousal, dominance, liking], 1-9 scale
    
    Label mapping:
        Stressed: valence <= 4 AND arousal >= 5  → label 1
        Relaxed:  valence >= 5 AND arousal <= 4  → label 0
        Ambiguous trials are discarded.
    
    Channel extraction:
        Fp1 (index 0), Fp2 (index 16)
    
    Baseline removal:
        First 3 seconds (384 samples at 128Hz) are removed from each trial.
    
    Returns:
        X: np.ndarray of shape (N_trials, 2, 7680) — frontal EEG data
        y: np.ndarray of shape (N_trials,) — labels (0 or 1)
        subject_ids: np.ndarray of shape (N_trials,) — subject ID for each trial
    """
    cfg = config['datasets']['deap']
    raw_root = config['paths']['raw_data']
    data_path = os.path.join(raw_root, cfg['path'])
    
    ch_idx = cfg['frontal_channel_indices']  # [0, 16] for Fp1, Fp2
    baseline_samples = cfg['baseline_seconds'] * cfg['sampling_rate']  # 3 * 128 = 384
    
    X_all, y_all, subj_ids = [], [], []
    
    files = sorted(glob.glob(os.path.join(data_path, "s*.dat")))
    if not files:
        raise FileNotFoundError(f"No .dat files found in {data_path}")
    
    for fpath in files:
        fname = os.path.basename(fpath)
        # Extract subject number from filename (e.g., 's01.dat' → 1)
        subj_num = int(re.search(r's(\d+)', fname).group(1))
        
        with open(fpath, 'rb') as f:
            subject_data = pickle.load(f, encoding='latin1')
        
        data = subject_data['data']      # (40, 40, 8064)
        labels = subject_data['labels']  # (40, 4)
        
        # Extract frontal channels: (40, 2, 8064)
        frontal = data[:, ch_idx, :]
        
        # Remove 3-second baseline: keep samples from index 384 onwards
        # 8064 - 384 = 7680 samples = 60 seconds at 128Hz
        frontal = frontal[:, :, baseline_samples:]
        
        for trial_idx in range(labels.shape[0]):
            valence = labels[trial_idx, 0]
            arousal = labels[trial_idx, 1]
            
            if valence <= 4 and arousal >= 5:
                X_all.append(frontal[trial_idx])
                y_all.append(1)  # Stressed
                subj_ids.append(subj_num)
            elif valence >= 5 and arousal <= 4:
                X_all.append(frontal[trial_idx])
                y_all.append(0)  # Relaxed
                subj_ids.append(subj_num)
    
    X = np.array(X_all, dtype=np.float64)
    y = np.array(y_all, dtype=np.int32)
    subjects = np.array(subj_ids, dtype=np.int32)
    
    if verbose:
        n_stressed = np.sum(y == 1)
        n_relaxed = np.sum(y == 0)
        logger.info(f"DEAP loaded: {len(y)} trials from {len(files)} subjects")
        logger.info(f"  Shape: X={X.shape}, y={y.shape}")
        logger.info(f"  Stressed: {n_stressed}, Relaxed: {n_relaxed}")
        logger.info(f"  Channels: {cfg['frontal_channel_names']}")
        logger.info(f"  Sampling rate: {cfg['sampling_rate']} Hz")
        logger.info(f"  Trial duration: {X.shape[2] / cfg['sampling_rate']:.1f}s (baseline removed)")
    
    return X, y, subjects


# ======================================================================
# SAM40 DATASET LOADER
# ======================================================================
def load_sam40(config, verbose=True):
    """
    Load SAM40 dataset (raw .mat files).
    
    Data format per file:
        'Data': (32 channels, 3200 samples) at 128 Hz = 25 seconds
    
    File naming: {Task}_sub_{SubjectID}_trial{TrialNum}.mat
        Tasks: Arithmetic, Mirror_image, Stroop, Relax
        40 subjects × 4 tasks × 3 trials = 480 files
    
    Label mapping:
        Relax              → label 0 (Relaxed)
        Arithmetic/Stroop/Mirror_image → label 1 (Stressed)
    
    Channel extraction (from Coordinates.locs):
        Fp1 (index 2), Fp2 (index 31)
    
    Returns:
        X: np.ndarray of shape (480, 2, 3200) — frontal EEG data
        y: np.ndarray of shape (480,) — labels (0 or 1)
        subject_ids: np.ndarray of shape (480,) — subject ID for each trial
    """
    cfg = config['datasets']['sam40']
    raw_root = config['paths']['raw_data']
    data_path = os.path.join(raw_root, cfg['path'])
    
    ch_idx = cfg['frontal_channel_indices']  # [2, 31] for Fp1, Fp2
    
    X_all, y_all, subj_ids = [], [], []
    errors = []
    
    files = sorted(glob.glob(os.path.join(data_path, "*.mat")))
    if not files:
        raise FileNotFoundError(f"No .mat files found in {data_path}")
    
    for fpath in files:
        fname = os.path.basename(fpath)
        fname_lower = fname.lower()
        
        # Parse subject ID from filename
        match = re.search(r'sub_(\d+)', fname_lower)
        if match:
            subj_num = int(match.group(1))
        else:
            logger.warning(f"Could not parse subject ID from {fname}, skipping")
            continue
        
        # Determine label from task name
        if "relax" in fname_lower:
            label = 0  # Relaxed
        elif any(task in fname_lower for task in ["arithmetic", "stroop", "mirror"]):
            label = 1  # Stressed
        else:
            logger.warning(f"Unknown task in {fname}, skipping")
            continue
        
        try:
            mat = sio.loadmat(fpath)
            data = mat['Data']  # (32, 3200)
            
            if data.shape[0] != 32:
                logger.warning(f"Unexpected channel count {data.shape[0]} in {fname}")
                continue
            
            frontal = data[ch_idx, :]  # (2, 3200)
            
            X_all.append(frontal)
            y_all.append(label)
            subj_ids.append(subj_num)
            
        except Exception as e:
            errors.append((fname, str(e)))
    
    X = np.array(X_all, dtype=np.float64)
    y = np.array(y_all, dtype=np.int32)
    subjects = np.array(subj_ids, dtype=np.int32)
    
    if verbose:
        n_stressed = np.sum(y == 1)
        n_relaxed = np.sum(y == 0)
        logger.info(f"SAM40 loaded: {len(y)} trials from {len(np.unique(subjects))} subjects")
        logger.info(f"  Shape: X={X.shape}, y={y.shape}")
        logger.info(f"  Stressed: {n_stressed}, Relaxed: {n_relaxed}")
        logger.info(f"  Channels: {cfg['frontal_channel_names']}")
        logger.info(f"  Sampling rate: {cfg['sampling_rate']} Hz")
        logger.info(f"  Trial duration: {X.shape[2] / cfg['sampling_rate']:.1f}s")
        if errors:
            logger.warning(f"  {len(errors)} files failed to load")
    
    return X, y, subjects


# ======================================================================
# SEED-VIG DATASET LOADER
# ======================================================================
def load_seed_vig_raw(config, verbose=True):
    """
    Load SEED-VIG raw EEG data (17 temporal/posterior channels).
    
    NOTE: SEED-VIG raw data does NOT contain frontal channels (Fp1/Fp2).
    The 17 channels are: FT7, FT8, T7, T8, TP7, TP8, CP1, CP2,
                          P1, PZ, P2, PO3, POZ, PO4, O1, OZ, O2
    
    Each .mat file contains an EEG struct:
        EEG.data:        (N_samples, 17) at 200 Hz
        EEG.sample_rate: 200
    
    PERCLOS labels: (885, 1) continuous values [0, 1]
        885 epochs × 8 seconds/epoch = 7080 seconds per session
    
    Label mapping:
        PERCLOS <= 0.35  → label 0 (Relaxed/Alert)
        PERCLOS >= 0.70  → label 2 (Fatigued)
        Middle range discarded for clean classification.
    
    We take FT7 and FT8 (indices 0, 1) as the closest-to-frontal channels
    available, to maintain a 2-channel paradigm.
    
    Returns:
        X: list of np.ndarray, each (2, epoch_samples) — 2 channel EEG epochs
        y: np.ndarray of shape (N_epochs,) — labels (0 or 2)
        subject_ids: np.ndarray — session ID for each epoch
    """
    cfg = config['datasets']['seed_vig']
    raw_root = config['paths']['raw_data']
    raw_path = os.path.join(raw_root, cfg['raw_data_path'])
    labels_path = os.path.join(raw_root, cfg['perclos_labels_path'])
    
    # Use FT7 (index 0) and FT8 (index 1) as the closest to frontal
    ch_idx = [0, 1]
    srate = cfg['sampling_rate']  # 200 Hz
    epoch_sec = cfg['epoch_duration_sec']  # 8 seconds
    samples_per_epoch = srate * epoch_sec  # 1600
    
    X_all, y_all, subj_ids = [], [], []
    
    data_files = sorted(glob.glob(os.path.join(raw_path, "*.mat")))
    if not data_files:
        raise FileNotFoundError(f"No .mat files found in {raw_path}")
    
    for fpath in data_files:
        fname = os.path.basename(fpath)
        label_fpath = os.path.join(labels_path, fname)
        
        if not os.path.exists(label_fpath):
            logger.warning(f"No label file for {fname}, skipping")
            continue
        
        # Extract session ID from filename (e.g., '10_20151125_noon.mat' → 10)
        session_id = int(fname.split('_')[0])
        
        try:
            # Load EEG data
            mat = sio.loadmat(fpath)
            eeg_struct = mat['EEG']
            data = eeg_struct['data'][0, 0]           # (N_samples, 17)
            sr = int(eeg_struct['sample_rate'][0, 0][0, 0])
            
            if sr != srate:
                logger.warning(f"  {fname}: sample_rate={sr}, expected {srate}")
            
            # Load PERCLOS labels
            lmat = sio.loadmat(label_fpath)
            perclos = lmat['perclos'].flatten()  # (885,)
            
            n_epochs = perclos.shape[0]
            
            for i in range(n_epochs):
                start = i * samples_per_epoch
                end = start + samples_per_epoch
                
                if end > data.shape[0]:
                    break
                
                p_val = perclos[i]
                
                if p_val <= 0.35:
                    epoch = data[start:end, ch_idx].T  # (2, 1600)
                    X_all.append(epoch)
                    y_all.append(0)  # Alert/Relaxed
                    subj_ids.append(session_id)
                elif p_val >= 0.70:
                    epoch = data[start:end, ch_idx].T  # (2, 1600)
                    X_all.append(epoch)
                    y_all.append(2)  # Fatigued
                    subj_ids.append(session_id)
                    
        except Exception as e:
            logger.error(f"Error processing {fname}: {e}")
    
    y = np.array(y_all, dtype=np.int32)
    subjects = np.array(subj_ids, dtype=np.int32)
    
    if verbose:
        n_alert = np.sum(y == 0)
        n_fatigued = np.sum(y == 2)
        logger.info(f"SEED-VIG (raw) loaded: {len(y)} epochs from {len(np.unique(subjects))} sessions")
        logger.info(f"  Epochs: {len(X_all)}, each shape: {X_all[0].shape if X_all else 'N/A'}")
        logger.info(f"  Alert: {n_alert}, Fatigued: {n_fatigued}")
        logger.info(f"  Channels: FT7, FT8 (closest to frontal available)")
        logger.info(f"  Sampling rate: {srate} Hz, Epoch duration: {epoch_sec}s")
    
    return X_all, y, subjects


def load_seed_vig_features(config, verbose=True):
    """
    Load SEED-VIG pre-extracted Forehead EEG features.
    
    These are PSD and DE features from 4 forehead electrodes,
    pre-computed by the BCMI lab, which is the closest match
    to our 2-electrode frontal headband scenario.
    
    Data format per session:
        de_LDS:         (4 channels, 885 epochs, 5 bands)
        psd_LDS:        (4 channels, 885 epochs, 5 bands)
        de_movingAve:   (4 channels, 885 epochs, 5 bands)
        psd_movingAve:  (4 channels, 885 epochs, 5 bands)
    
    Bands: [delta, theta, alpha, beta, gamma]
    
    We use de_LDS (Differential Entropy with Linear Dynamic System smoothing)
    as it is the most commonly used and best-performing feature in SEED literature.
    
    Returns:
        X: np.ndarray (N_epochs, 40) — 4 channels × 5 bands × 2 features (PSD+DE)
        y: np.ndarray (N_epochs,) — labels (0=Alert, 2=Fatigued)
        subject_ids: np.ndarray — session IDs
    """
    cfg = config['datasets']['seed_vig']
    raw_root = config['paths']['raw_data']
    feat_path = os.path.join(raw_root, cfg['forehead_features_path'])
    labels_path = os.path.join(raw_root, cfg['perclos_labels_path'])
    
    X_all, y_all, subj_ids = [], [], []
    
    feat_files = sorted(glob.glob(os.path.join(feat_path, "*.mat")))
    if not feat_files:
        raise FileNotFoundError(f"No .mat files found in {feat_path}")
    
    for fpath in feat_files:
        fname = os.path.basename(fpath)
        label_fpath = os.path.join(labels_path, fname)
        
        if not os.path.exists(label_fpath):
            logger.warning(f"No label file for {fname}, skipping")
            continue
        
        session_id = int(fname.split('_')[0])
        
        try:
            # Load features
            fmat = sio.loadmat(fpath)
            de_lds = fmat['de_LDS']          # (4, 885, 5)
            psd_lds = fmat['psd_LDS']        # (4, 885, 5)
            
            # Load labels
            lmat = sio.loadmat(label_fpath)
            perclos = lmat['perclos'].flatten()  # (885,)
            
            n_epochs = perclos.shape[0]
            
            for i in range(n_epochs):
                p_val = perclos[i]
                
                if p_val <= 0.35:
                    label = 0   # Alert/Relaxed
                elif p_val >= 0.70:
                    label = 2   # Fatigued
                else:
                    continue    # Skip ambiguous
                
                # Flatten: 4 channels × 5 bands for DE + 4 channels × 5 bands for PSD = 40 features
                de_flat = de_lds[:, i, :].flatten()    # (20,)
                psd_flat = psd_lds[:, i, :].flatten()  # (20,)
                feature_vec = np.concatenate([de_flat, psd_flat])  # (40,)
                
                X_all.append(feature_vec)
                y_all.append(label)
                subj_ids.append(session_id)
                
        except Exception as e:
            logger.error(f"Error processing {fname}: {e}")
    
    X = np.array(X_all, dtype=np.float64)
    y = np.array(y_all, dtype=np.int32)
    subjects = np.array(subj_ids, dtype=np.int32)
    
    if verbose:
        n_alert = np.sum(y == 0)
        n_fatigued = np.sum(y == 2)
        logger.info(f"SEED-VIG (features) loaded: {len(y)} epochs from {len(np.unique(subjects))} sessions")
        logger.info(f"  Shape: X={X.shape}, y={y.shape}")
        logger.info(f"  Alert: {n_alert}, Fatigued: {n_fatigued}")
        logger.info(f"  Feature vector: 4ch × 5bands × 2(DE+PSD) = 40 features per epoch")
    
    return X, y, subjects


# ======================================================================
# UNIFIED LOADER
# ======================================================================
def load_all_datasets(config, verbose=True):
    """
    Load all three datasets and return them in a dictionary.
    
    Returns:
        dict with keys 'deap', 'sam40', 'seed_vig_raw', 'seed_vig_features'
        Each value is a tuple (X, y, subject_ids)
    """
    results = {}
    
    logger.info("Loading DEAP dataset...")
    results['deap'] = load_deap(config, verbose)
    
    logger.info("\nLoading SAM40 dataset...")
    results['sam40'] = load_sam40(config, verbose)
    
    logger.info("\nLoading SEED-VIG raw data...")
    results['seed_vig_raw'] = load_seed_vig_raw(config, verbose)
    
    logger.info("\nLoading SEED-VIG pre-extracted features...")
    results['seed_vig_features'] = load_seed_vig_features(config, verbose)
    
    return results


if __name__ == "__main__":
    config = load_config()
    datasets = load_all_datasets(config)
    
    print("\n" + "=" * 60)
    print("DATASET LOADING SUMMARY")
    print("=" * 60)
    for name, (X, y, subj) in datasets.items():
        if isinstance(X, list):
            print(f"\n{name}:")
            print(f"  Samples: {len(X)}")
            if X:
                print(f"  Sample shape: {X[0].shape}")
        else:
            print(f"\n{name}:")
            print(f"  X shape: {X.shape}")
        print(f"  y shape: {y.shape}")
        print(f"  Classes: {dict(zip(*np.unique(y, return_counts=True)))}")
        print(f"  Subjects: {len(np.unique(subj))}")
