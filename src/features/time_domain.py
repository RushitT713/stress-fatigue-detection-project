"""
Time-Domain Feature Extraction Module
======================================
Computes statistical and Hjorth parameter features from EEG signals:
  - Mean, Variance, Standard Deviation
  - Skewness, Kurtosis
  - Hjorth Activity, Mobility, Complexity
  - Zero-crossing rate
  - Peak-to-peak amplitude
  - Root Mean Square (RMS)

Author: EEG Research Project
Date: 2026-07-25
"""

import numpy as np
from scipy.stats import skew, kurtosis


def hjorth_parameters(data):
    """
    Compute Hjorth parameters for each channel.
    
    Hjorth parameters characterize the signal in terms of:
      - Activity:   Variance of the signal (signal power)
      - Mobility:   Mean frequency (sqrt of variance of first derivative / variance)
      - Complexity: Bandwidth (change in frequency)
    
    Args:
        data: np.ndarray (channels, time)
    
    Returns:
        activity:   np.ndarray (channels,)
        mobility:   np.ndarray (channels,)
        complexity: np.ndarray (channels,)
    """
    eps = 1e-10
    
    # Activity = variance of signal
    activity = np.var(data, axis=1)
    
    # First derivative
    d1 = np.diff(data, axis=1)
    var_d1 = np.var(d1, axis=1)
    
    # Second derivative
    d2 = np.diff(d1, axis=1)
    var_d2 = np.var(d2, axis=1)
    
    # Mobility = sqrt(var(d1) / var(signal))
    mobility = np.sqrt(var_d1 / (activity + eps))
    
    # Complexity = mobility(d1) / mobility(signal)
    mobility_d1 = np.sqrt(var_d2 / (var_d1 + eps))
    complexity = mobility_d1 / (mobility + eps)
    
    return activity, mobility, complexity


def zero_crossing_rate(data):
    """
    Compute zero-crossing rate for each channel.
    
    Zero-crossing rate correlates with the dominant frequency
    of the signal and is useful for distinguishing relaxation
    (lower frequency) from stress (higher frequency).
    
    Args:
        data: np.ndarray (channels, time)
    
    Returns:
        zcr: np.ndarray (channels,) — zero crossings per sample
    """
    n_samples = data.shape[1]
    # Count sign changes
    signs = np.sign(data)
    sign_changes = np.abs(np.diff(signs, axis=1))
    zcr = np.sum(sign_changes > 0, axis=1) / (n_samples - 1)
    return zcr


def extract_time_features(data):
    """
    Extract all time-domain features for a single window.
    
    Args:
        data: np.ndarray (channels, time)
    
    Returns:
        features: dict mapping feature_name -> float
    """
    n_channels = data.shape[0]
    features = {}
    
    # Statistical features per channel
    means = np.mean(data, axis=1)
    variances = np.var(data, axis=1)
    stds = np.std(data, axis=1)
    skewnesses = skew(data, axis=1)
    kurtoses = kurtosis(data, axis=1)
    rms_vals = np.sqrt(np.mean(data ** 2, axis=1))
    ptp_vals = np.ptp(data, axis=1)  # peak-to-peak
    zcr_vals = zero_crossing_rate(data)
    
    # Hjorth parameters
    activity, mobility, complexity = hjorth_parameters(data)
    
    for ch in range(n_channels):
        features[f'ch{ch}_mean'] = means[ch]
        features[f'ch{ch}_variance'] = variances[ch]
        features[f'ch{ch}_std'] = stds[ch]
        features[f'ch{ch}_skewness'] = skewnesses[ch]
        features[f'ch{ch}_kurtosis'] = kurtoses[ch]
        features[f'ch{ch}_rms'] = rms_vals[ch]
        features[f'ch{ch}_ptp'] = ptp_vals[ch]
        features[f'ch{ch}_zcr'] = zcr_vals[ch]
        features[f'ch{ch}_hjorth_activity'] = activity[ch]
        features[f'ch{ch}_hjorth_mobility'] = mobility[ch]
        features[f'ch{ch}_hjorth_complexity'] = complexity[ch]
    
    return features
