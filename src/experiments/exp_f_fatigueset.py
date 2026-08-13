"""
Experiment F: FatigueSet Cross-Dataset Validation
===================================================
Processes FatigueSet EEG data through the same pipeline used for SEED-VIG
and evaluates the trained fatigue model on this completely unseen dataset.

FatigueSet Details:
  - 12 subjects, 3 sessions each (low/med/high intensity tasks)
  - Muse S headband: TP9, AF7, AF8, TP10 at ~256 Hz
  - We use AF7 + AF8 (frontal channels, closest to Fp1/Fp2)
  - Labels from mentalFatigueScore: low (<30) = Alert, high (>50) = Fatigued
  - EEG segments from baseline period = Alert, fatigue period = Fatigued

If our SEED-VIG-trained model generalizes to FatigueSet, it proves we
learned REAL fatigue biomarkers, not dataset-specific artifacts.

Author: EEG Research Project
Date: 2026-07-30
"""

import os
import sys
import time
import json
import logging
import warnings
import numpy as np
import pandas as pd
import yaml

from scipy.signal import butter, filtfilt, iirnotch, resample

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('results/reports/exp_f_fatigueset.log', mode='w')
    ]
)
logger = logging.getLogger(__name__)

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Apply bandpass filter."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    # Clamp to valid range
    low = max(low, 0.001)
    high = min(high, 0.999)
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=-1)


def notch_filter(data, freq, fs, Q=30):
    """Apply notch filter."""
    b, a = iirnotch(freq, Q, fs)
    return filtfilt(b, a, data, axis=-1)


def load_fatigueset_session(subj_dir, sess_dir):
    """
    Load EEG and labels from one FatigueSet session.
    
    Returns:
        eeg_data: np.ndarray (2, n_samples) — AF7 and AF8 channels
        markers: pd.DataFrame with event markers
        fatigue_scores: dict with mental fatigue scores
        fs: sampling rate
    """
    sess_path = os.path.join(subj_dir, sess_dir)
    
    # Load raw EEG
    eeg_path = os.path.join(sess_path, 'forehead_eeg_raw.csv')
    if not os.path.exists(eeg_path):
        return None, None, None, None
    
    eeg_df = pd.read_csv(eeg_path)
    
    # Use AF7 and AF8 (frontal channels)
    af7 = eeg_df['AF7'].values.astype(np.float64)
    af8 = eeg_df['AF8'].values.astype(np.float64)
    timestamps = eeg_df['timestamp'].values
    
    # Calculate actual sampling rate
    duration_ms = timestamps[-1] - timestamps[0]
    fs = len(timestamps) / (duration_ms / 1000.0)
    
    eeg_data = np.vstack([af7, af8])  # (2, n_samples)
    
    # Load markers
    markers_path = os.path.join(sess_path, 'exp_markers.csv')
    markers = pd.read_csv(markers_path)
    
    # Load fatigue scores
    fatigue_path = os.path.join(sess_path, 'exp_fatigue.csv')
    fatigue_df = pd.read_csv(fatigue_path)
    fatigue_scores = {
        'mental': fatigue_df['mentalFatigueScore'].values,
        'physical': fatigue_df['physicalFatigueScore'].values,
    }
    
    return eeg_data, markers, fatigue_scores, fs, timestamps


def extract_segment_by_markers(eeg_data, timestamps, markers, start_marker, end_marker):
    """Extract EEG segment between two markers."""
    start_row = markers[markers['eventMarker'] == start_marker]
    end_row = markers[markers['eventMarker'] == end_marker]
    
    if start_row.empty or end_row.empty:
        return None
    
    start_time = start_row['utcTime'].values[0]
    end_time = end_row['utcTime'].values[0]
    
    # Find closest indices in timestamps
    # Timestamps are in ms, marker times are also in ms
    start_idx = np.searchsorted(timestamps, start_time)
    end_idx = np.searchsorted(timestamps, end_time)
    
    if start_idx >= end_idx or end_idx > eeg_data.shape[1]:
        return None
    
    return eeg_data[:, start_idx:end_idx]


def process_segment(segment, original_fs, target_fs, config):
    """
    Process an EEG segment: resample, filter, window.
    
    Returns:
        windows: np.ndarray (n_windows, 2, window_samples)
    """
    # Resample to target_fs
    n_samples_original = segment.shape[1]
    n_samples_target = int(n_samples_original * target_fs / original_fs)
    
    resampled = np.zeros((2, n_samples_target))
    for ch in range(2):
        resampled[ch] = resample(segment[ch], n_samples_target)
    
    # Bandpass filter
    lowcut = config['preprocessing']['bandpass']['lowcut']
    highcut = config['preprocessing']['bandpass']['highcut']
    order = config['preprocessing']['bandpass']['order']
    filtered = bandpass_filter(resampled, lowcut, highcut, target_fs, order)
    
    # Notch filter
    notch_freq = config['preprocessing']['notch']
    if notch_freq < target_fs / 2:
        filtered = notch_filter(filtered, notch_freq, target_fs)
    
    # Window
    window_samples = int(config['preprocessing']['window_size_sec'] * target_fs)  # 512
    stride_samples = int(window_samples * (1 - config['preprocessing']['overlap_ratio']))  # 256
    
    n_windows = max(0, (filtered.shape[1] - window_samples) // stride_samples + 1)
    
    if n_windows == 0:
        return np.array([])
    
    windows = np.zeros((n_windows, 2, window_samples))
    for w in range(n_windows):
        start = w * stride_samples
        end = start + window_samples
        windows[w] = filtered[:, start:end]
    
    return windows


def main():
    from src.features.feature_pipeline import extract_features_batch
    import joblib
    from sklearn.metrics import (
        accuracy_score, f1_score, confusion_matrix,
        cohen_kappa_score, classification_report
    )
    
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    target_fs = config['preprocessing']['target_fs']  # 128
    fatigueset_dir = "data/raw/fatigueset"
    os.makedirs('results/reports', exist_ok=True)
    
    total_start = time.time()
    all_results = {}
    
    logger.info("=" * 70)
    logger.info("EXPERIMENT F: FATIGUESET CROSS-DATASET VALIDATION")
    logger.info("=" * 70)
    
    # ==================================================================
    # STEP 1: LOAD AND PROCESS FATIGUESET
    # ==================================================================
    logger.info(f"\nStep 1: Loading and processing FatigueSet...")
    
    all_windows = []
    all_labels = []
    all_subjects = []
    
    subject_stats = []
    
    for subj_id_str in sorted(os.listdir(fatigueset_dir)):
        subj_path = os.path.join(fatigueset_dir, subj_id_str)
        if not os.path.isdir(subj_path) or not subj_id_str.isdigit():
            continue
        
        subj_id = int(subj_id_str)
        
        for sess_id_str in sorted(os.listdir(subj_path)):
            sess_path = os.path.join(subj_path, sess_id_str)
            if not os.path.isdir(sess_path):
                continue
            
            logger.info(f"\n  Subject {subj_id_str}, Session {sess_id_str}...")
            
            try:
                result = load_fatigueset_session(subj_path, sess_id_str)
                if result[0] is None:
                    logger.info(f"    Skipped (no EEG data)")
                    continue
                
                eeg_data, markers, fatigue_scores, fs, timestamps = result
                
                logger.info(f"    EEG: {eeg_data.shape}, fs={fs:.1f} Hz, "
                             f"duration={eeg_data.shape[1]/fs:.0f}s")
                logger.info(f"    Mental fatigue scores: {fatigue_scores['mental']}")
                
                # Strategy: Use baseline period as "Alert" and fatigue period as "Fatigued"
                # Baseline: start_baseline to end_baseline (pre-task rest)
                # Fatigue: start_fatigue to end_fatigue (post-activity fatigue induction)
                
                # Extract baseline segment (Alert)
                baseline_seg = extract_segment_by_markers(
                    eeg_data, timestamps, markers,
                    'start_baseline', 'end_baseline'
                )
                
                if baseline_seg is not None and baseline_seg.shape[1] > 0:
                    baseline_duration = baseline_seg.shape[1] / fs
                    logger.info(f"    Baseline: {baseline_duration:.0f}s")
                    
                    baseline_windows = process_segment(baseline_seg, fs, target_fs, config)
                    
                    if len(baseline_windows) > 0:
                        all_windows.append(baseline_windows)
                        all_labels.extend([0] * len(baseline_windows))  # Alert
                        all_subjects.extend([subj_id] * len(baseline_windows))
                        logger.info(f"    -> {len(baseline_windows)} Alert windows")
                
                # Extract fatigue segment (Fatigued)
                fatigue_seg = extract_segment_by_markers(
                    eeg_data, timestamps, markers,
                    'start_fatigue', 'end_fatigue'
                )
                
                if fatigue_seg is not None and fatigue_seg.shape[1] > 0:
                    fatigue_duration = fatigue_seg.shape[1] / fs
                    logger.info(f"    Fatigue period: {fatigue_duration:.0f}s")
                    
                    fatigue_windows = process_segment(fatigue_seg, fs, target_fs, config)
                    
                    if len(fatigue_windows) > 0:
                        all_windows.append(fatigue_windows)
                        all_labels.extend([1] * len(fatigue_windows))  # Fatigued
                        all_subjects.extend([subj_id] * len(fatigue_windows))
                        logger.info(f"    -> {len(fatigue_windows)} Fatigued windows")
                
                # Also try: use mental fatigue score to validate
                # Score at measurement 0 (pre-task) = baseline state
                # Score at measurement 2 (post-fatigue) = fatigued state
                pre_score = fatigue_scores['mental'][0]
                post_score = fatigue_scores['mental'][-1]
                logger.info(f"    Fatigue score change: {pre_score:.1f} -> {post_score:.1f} "
                             f"(delta={post_score - pre_score:+.1f})")
                
                subject_stats.append({
                    'subject': subj_id,
                    'session': int(sess_id_str),
                    'pre_fatigue_score': float(pre_score),
                    'post_fatigue_score': float(post_score),
                    'delta_score': float(post_score - pre_score),
                })
                
            except Exception as e:
                logger.error(f"    ERROR: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    if not all_windows:
        logger.error("No windows extracted from FatigueSet!")
        return
    
    X_windows = np.concatenate(all_windows, axis=0)
    y_labels = np.array(all_labels, dtype=np.int32)
    s_subjects = np.array(all_subjects, dtype=np.int32)
    
    logger.info(f"\n  TOTAL: {X_windows.shape[0]} windows, {len(np.unique(s_subjects))} subjects")
    for cls, cnt in zip(*np.unique(y_labels, return_counts=True)):
        lbl = ["Alert", "Fatigued"][cls]
        logger.info(f"    {lbl}: {cnt} ({100*cnt/len(y_labels):.1f}%)")
    
    # ==================================================================
    # STEP 2: EXTRACT FEATURES
    # ==================================================================
    logger.info(f"\n\nStep 2: Extracting 84 features from {X_windows.shape[0]} windows...")
    t0 = time.time()
    X_features, feat_names = extract_features_batch(X_windows, target_fs, config)
    X_features = np.nan_to_num(X_features, nan=0.0, posinf=0.0, neginf=0.0)
    logger.info(f"  Feature matrix: {X_features.shape}, Time: {time.time()-t0:.0f}s")
    
    # Save for future use
    features_dir = "data/features"
    np.save(os.path.join(features_dir, 'fatigueset_X.npy'), X_features)
    np.save(os.path.join(features_dir, 'fatigueset_y.npy'), y_labels)
    np.save(os.path.join(features_dir, 'fatigueset_subjects.npy'), s_subjects)
    logger.info(f"  Saved to {features_dir}/fatigueset_*.npy")
    
    # ==================================================================
    # STEP 3: EVALUATE TRAINED FATIGUE MODELS
    # ==================================================================
    logger.info(f"\n\nStep 3: Evaluating trained fatigue models on FatigueSet...")
    
    model_files = [
        ('Fatigue XGBoost (10F-tuned)', 'results/models/fatigue_raw_xgboost_tuned.joblib'),
        ('Fatigue LightGBM (10F-tuned)', 'results/models/fatigue_raw_lightgbm_tuned.joblib'),
    ]
    
    # Also check for GroupKFold-tuned models
    gkf_models = [
        ('Fatigue XGBoost (GKF-tuned)', 'results/models/fatigue_xgb_gkf_tuned.joblib'),
        ('Fatigue LightGBM (GKF-tuned)', 'results/models/fatigue_lgbm_gkf_tuned.joblib'),
    ]
    
    for name, path in gkf_models:
        if os.path.exists(path):
            model_files.append((name, path))
    
    eval_results = {}
    
    for name, model_path in model_files:
        if not os.path.exists(model_path):
            logger.info(f"\n  {name}: Model not found at {model_path}, skipping")
            continue
        
        logger.info(f"\n  --- {name} ---")
        
        pipe = joblib.load(model_path)
        
        # Predict on FatigueSet
        y_pred = pipe.predict(X_features)
        
        try:
            y_prob = pipe.predict_proba(X_features)
        except Exception:
            y_prob = None
        
        acc = accuracy_score(y_labels, y_pred)
        f1 = f1_score(y_labels, y_pred, average='macro', zero_division=0)
        cm = confusion_matrix(y_labels, y_pred)
        kappa = cohen_kappa_score(y_labels, y_pred)
        
        logger.info(f"    Accuracy: {acc:.4f}")
        logger.info(f"    F1 (macro): {f1:.4f}")
        logger.info(f"    Kappa: {kappa:.4f}")
        logger.info(f"    CM: {cm.tolist()}")
        logger.info(f"    {classification_report(y_labels, y_pred, target_names=['Alert', 'Fatigued'], zero_division=0)}")
        
        # Per-subject accuracy
        subj_accs = []
        for subj in np.unique(s_subjects):
            mask = s_subjects == subj
            subj_acc = accuracy_score(y_labels[mask], y_pred[mask])
            subj_accs.append(subj_acc)
            logger.info(f"    Subject {subj:02d}: {subj_acc:.4f} ({mask.sum()} samples)")
        
        eval_results[name] = {
            'accuracy': float(acc),
            'f1_macro': float(f1),
            'kappa': float(kappa),
            'confusion_matrix': cm.tolist(),
            'per_subject_accuracy': {
                str(s): float(accuracy_score(y_labels[s_subjects==s], y_pred[s_subjects==s]))
                for s in np.unique(s_subjects)
            },
            'mean_subject_accuracy': float(np.mean(subj_accs)),
            'std_subject_accuracy': float(np.std(subj_accs)),
        }
    
    all_results['cross_dataset_evaluation'] = eval_results
    all_results['fatigueset_stats'] = {
        'total_windows': int(len(y_labels)),
        'n_subjects': int(len(np.unique(s_subjects))),
        'alert_windows': int(np.sum(y_labels == 0)),
        'fatigued_windows': int(np.sum(y_labels == 1)),
        'subject_session_stats': subject_stats,
    }
    
    # ==================================================================
    # STEP 4: WITHIN-DATASET EVALUATION (Sanity check)
    # ==================================================================
    logger.info(f"\n\nStep 4: Within-dataset evaluation (train+test on FatigueSet)...")
    
    from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.base import clone
    from xgboost import XGBClassifier
    
    within_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', XGBClassifier(
            n_estimators=200, max_depth=8, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1, verbosity=0
        ))
    ])
    
    # GroupKFold (within FatigueSet)
    n_subj = len(np.unique(s_subjects))
    actual_folds = min(10, n_subj)
    sgkf = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=42)
    
    grp_accs = []
    grp_true, grp_pred = [], []
    
    for train_idx, val_idx in sgkf.split(X_features, y_labels, groups=s_subjects):
        p = clone(within_pipe)
        p.fit(X_features[train_idx], y_labels[train_idx])
        yp = p.predict(X_features[val_idx])
        grp_accs.append(accuracy_score(y_labels[val_idx], yp))
        grp_true.extend(y_labels[val_idx])
        grp_pred.extend(yp)
    
    grp_true, grp_pred = np.array(grp_true), np.array(grp_pred)
    within_grp_acc = accuracy_score(grp_true, grp_pred)
    within_grp_f1 = f1_score(grp_true, grp_pred, average='macro', zero_division=0)
    
    logger.info(f"  FatigueSet Within-Dataset GroupKFold:")
    logger.info(f"    Accuracy: {within_grp_acc:.4f} (+/- {np.std(grp_accs):.4f})")
    logger.info(f"    F1: {within_grp_f1:.4f}")
    logger.info(f"    CM: {confusion_matrix(grp_true, grp_pred).tolist()}")
    
    all_results['within_dataset'] = {
        'grouped_kfold_accuracy': float(within_grp_acc),
        'grouped_kfold_f1': float(within_grp_f1),
        'grouped_kfold_cm': confusion_matrix(grp_true, grp_pred).tolist(),
    }
    
    # ==================================================================
    # SUMMARY
    # ==================================================================
    total_time = time.time() - total_start
    
    logger.info(f"\n\n{'='*70}")
    logger.info("EXPERIMENT F: SUMMARY")
    logger.info(f"{'='*70}")
    
    logger.info(f"\n  FatigueSet: {len(y_labels)} windows, {len(np.unique(s_subjects))} subjects")
    logger.info(f"  Channels: AF7 + AF8 (Muse S frontal)")
    
    logger.info(f"\n  Cross-Dataset Evaluation (trained on SEED-VIG, tested on FatigueSet):")
    logger.info(f"  {'Model':<40} {'Accuracy':<12} {'F1'}")
    logger.info(f"  {'-'*60}")
    for name, r in eval_results.items():
        logger.info(f"  {name:<40} {r['accuracy']:.4f}       {r['f1_macro']:.4f}")
    
    logger.info(f"\n  Within-Dataset (FatigueSet only, GroupKFold):")
    logger.info(f"    Accuracy: {within_grp_acc:.4f}")
    
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")
    
    results_path = 'results/reports/exp_f_fatigueset.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
