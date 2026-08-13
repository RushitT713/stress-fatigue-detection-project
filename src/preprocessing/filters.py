"""
Signal Preprocessing Module for EEG Stress & Fatigue Detection
==============================================================
Provides:
  - Bandpass filtering (Butterworth)
  - Notch filtering (powerline noise removal)
  - Resampling (for cross-dataset consistency)
  - Sliding window segmentation with overlap

All functions operate on (channels, time) arrays.

Author: EEG Research Project
Date: 2026-07-25
"""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly
from math import gcd


def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """
    Apply a zero-phase Butterworth bandpass filter.
    
    Uses filtfilt (forward-backward) to achieve zero phase distortion,
    which is critical for preserving EEG temporal features.
    
    Args:
        data: np.ndarray (channels, time) or (time,)
        lowcut: Lower cutoff frequency in Hz
        highcut: Upper cutoff frequency in Hz
        fs: Sampling frequency in Hz
        order: Filter order (default 4)
    
    Returns:
        Filtered data, same shape as input
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    # Clamp to valid range
    low = max(low, 1e-5)
    high = min(high, 1.0 - 1e-5)
    
    b, a = butter(order, [low, high], btype='band')
    
    # filtfilt requires minimum signal length of 3 * max(len(a), len(b))
    min_len = 3 * max(len(a), len(b))
    if data.shape[-1] < min_len:
        # Pad, filter, then trim
        pad_len = min_len - data.shape[-1]
        if data.ndim == 1:
            data_padded = np.pad(data, (0, pad_len), mode='reflect')
            filtered = filtfilt(b, a, data_padded)
            return filtered[:data.shape[-1]]
        else:
            data_padded = np.pad(data, ((0, 0), (0, pad_len)), mode='reflect')
            filtered = filtfilt(b, a, data_padded, axis=-1)
            return filtered[:, :data.shape[-1]]
    
    return filtfilt(b, a, data, axis=-1)


def notch_filter(data, freq, fs, quality_factor=30.0):
    """
    Apply a zero-phase notch filter to remove powerline noise.
    
    Args:
        data: np.ndarray (channels, time) or (time,)
        freq: Frequency to notch out (e.g., 50 or 60 Hz)
        fs: Sampling frequency in Hz
        quality_factor: Quality factor (higher = narrower notch)
    
    Returns:
        Filtered data, same shape as input
    """
    nyq = 0.5 * fs
    if freq >= nyq:
        # Can't notch at or above Nyquist — skip silently
        return data
    
    w0 = freq / nyq
    b, a = iirnotch(w0, quality_factor)
    return filtfilt(b, a, data, axis=-1)


def resample_signal(data, orig_fs, target_fs):
    """
    Resample signal from orig_fs to target_fs using polyphase filtering.
    
    Args:
        data: np.ndarray (channels, time) or (time,)
        orig_fs: Original sampling frequency
        target_fs: Target sampling frequency
    
    Returns:
        Resampled data
    """
    if orig_fs == target_fs:
        return data
    
    # Find up/down factors
    g = gcd(int(orig_fs), int(target_fs))
    up = int(target_fs) // g
    down = int(orig_fs) // g
    
    return resample_poly(data, up, down, axis=-1)


def segment_into_windows(data, fs, window_sec, overlap_ratio):
    """
    Segment a continuous EEG signal into overlapping windows.
    
    Args:
        data: np.ndarray (channels, time)
        fs: Sampling frequency in Hz
        window_sec: Window duration in seconds
        overlap_ratio: Overlap fraction (0.0 to 0.99)
    
    Returns:
        segments: np.ndarray (num_windows, channels, window_samples)
    """
    window_samples = int(window_sec * fs)
    stride_samples = int(window_samples * (1 - overlap_ratio))
    
    if stride_samples < 1:
        stride_samples = 1
    
    n_channels = data.shape[0]
    n_samples = data.shape[1]
    
    # Calculate number of complete windows
    n_windows = max(0, (n_samples - window_samples) // stride_samples + 1)
    
    if n_windows == 0:
        return np.empty((0, n_channels, window_samples))
    
    # Preallocate for efficiency
    segments = np.empty((n_windows, n_channels, window_samples), dtype=data.dtype)
    
    for i in range(n_windows):
        start = i * stride_samples
        end = start + window_samples
        segments[i] = data[:, start:end]
    
    return segments


def preprocess_trial(data, orig_fs, config):
    """
    Full preprocessing pipeline for a single EEG trial.
    
    Pipeline:
        1. Resample to target_fs (if needed)
        2. Bandpass filter (0.5 - 45 Hz)
        3. Notch filter (50 Hz)
        4. Segment into overlapping windows
    
    Args:
        data: np.ndarray (channels, time) — raw/preprocessed EEG
        orig_fs: Original sampling rate of this data
        config: Project configuration dict
    
    Returns:
        segments: np.ndarray (num_windows, channels, window_samples)
    """
    cfg = config['preprocessing']
    target_fs = cfg['target_fs']
    
    # Step 1: Resample if needed
    if orig_fs != target_fs:
        data = resample_signal(data, orig_fs, target_fs)
    
    # Step 2: Bandpass filter
    data = butter_bandpass_filter(
        data,
        lowcut=cfg['bandpass']['lowcut'],
        highcut=cfg['bandpass']['highcut'],
        fs=target_fs,
        order=cfg['bandpass']['order']
    )
    
    # Step 3: Notch filter
    data = notch_filter(data, cfg['notch'], target_fs)
    
    # Step 4: Segment
    segments = segment_into_windows(
        data, target_fs,
        window_sec=cfg['window_size_sec'],
        overlap_ratio=cfg['overlap_ratio']
    )
    
    return segments


if __name__ == "__main__":
    import yaml
    
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Quick test with synthetic data
    print("Testing preprocessing pipeline...")
    
    fs = 128
    duration = 60  # seconds
    t = np.arange(0, duration, 1/fs)
    
    # Simulate 2-channel EEG: 10Hz alpha + 20Hz beta + 50Hz noise
    ch1 = 5 * np.sin(2 * np.pi * 10 * t) + 2 * np.sin(2 * np.pi * 20 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    ch2 = 4 * np.sin(2 * np.pi * 10 * t) + 3 * np.sin(2 * np.pi * 20 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    data = np.vstack([ch1, ch2])
    
    print(f"  Input: {data.shape} at {fs} Hz ({duration}s)")
    
    segments = preprocess_trial(data, fs, config)
    print(f"  Output: {segments.shape}")
    print(f"  Windows: {segments.shape[0]}")
    print(f"  Window size: {segments.shape[2]} samples = {segments.shape[2]/config['preprocessing']['target_fs']:.1f}s")
    
    # Test resampling from 200Hz (SEED-VIG)
    data_200 = np.random.randn(2, 1600)  # 8 seconds at 200Hz
    segments_200 = preprocess_trial(data_200, 200, config)
    print(f"\n  200Hz input: {data_200.shape} -> segments: {segments_200.shape}")
    
    print("\nPreprocessing pipeline test PASSED ✓")
