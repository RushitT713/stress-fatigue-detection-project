"""
Cross-Channel (Asymmetry) Feature Extraction Module
=====================================================
Computes inter-hemispheric features from 2-channel frontal EEG:
  - Frontal Alpha Asymmetry (FAA) — emotional valence/stress marker
  - Frontal Beta Asymmetry — stress lateralization
  - Band power differences between hemispheres
  - Inter-channel coherence

These features exploit the fact that left/right frontal cortex
activity differs under stress vs. relaxation (Davidson's model).

Author: EEG Research Project
Date: 2026-07-25
"""

import numpy as np
from scipy.signal import welch, coherence, butter, filtfilt


def frontal_asymmetry(data, fs, bands):
    """
    Compute frontal asymmetry features.
    
    Frontal Alpha Asymmetry (FAA) = log(alpha_right) - log(alpha_left)
    - Positive FAA (right > left): associated with withdrawal, negative affect, stress
    - Negative FAA (left > right): associated with approach, positive affect, relaxation
    
    For our 2-channel setup: ch0 = Fp1 (left), ch1 = Fp2 (right)
    
    Args:
        data: np.ndarray (2, time) — [Fp1/left, Fp2/right]
        fs: Sampling frequency
        bands: dict mapping band_name -> (low, high)
    
    Returns:
        features: dict mapping feature_name -> float
    """
    features = {}
    eps = 1e-10
    
    # Compute PSD for both channels
    nperseg = min(int(2 * fs), data.shape[-1])
    freqs, psd = welch(data, fs=fs, nperseg=nperseg, axis=-1)
    freq_res = freqs[1] - freqs[0]
    
    for band_name, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        
        power_left = np.sum(psd[0, idx]) * freq_res    # ch0 = Fp1 (left)
        power_right = np.sum(psd[1, idx]) * freq_res   # ch1 = Fp2 (right)
        
        # Log asymmetry: log(right) - log(left)
        log_asym = np.log(power_right + eps) - np.log(power_left + eps)
        features[f'{band_name}_asymmetry'] = log_asym
        
        # Absolute difference
        features[f'{band_name}_diff'] = power_right - power_left
        
        # Ratio
        features[f'{band_name}_ratio_lr'] = power_left / (power_right + eps)
    
    return features


def inter_channel_coherence(data, fs, bands):
    """
    Compute coherence between the two frontal channels.
    
    Coherence measures the linear relationship between two signals
    at each frequency — it's a frequency-domain measure of connectivity.
    High coherence in alpha band suggests synchronized hemispheric activity.
    
    Args:
        data: np.ndarray (2, time) — [ch0, ch1]
        fs: Sampling frequency
        bands: dict mapping band_name -> (low, high)
    
    Returns:
        features: dict mapping 'coherence_{band}' -> float
    """
    features = {}
    
    nperseg = min(int(2 * fs), data.shape[-1])
    
    try:
        freqs, coh = coherence(data[0], data[1], fs=fs, nperseg=nperseg)
        
        for band_name, (low, high) in bands.items():
            idx = np.logical_and(freqs >= low, freqs <= high)
            if np.any(idx):
                features[f'coherence_{band_name}'] = np.mean(coh[idx])
            else:
                features[f'coherence_{band_name}'] = 0.0
    except Exception:
        for band_name in bands:
            features[f'coherence_{band_name}'] = 0.0
    
    return features


def extract_asymmetry_features(data, fs, bands):
    """
    Extract all cross-channel features for a 2-channel window.
    
    Args:
        data: np.ndarray (2, time)
        fs: Sampling frequency
        bands: dict mapping band_name -> (low, high)
    
    Returns:
        features: dict mapping feature_name -> float
    """
    features = {}
    
    if data.shape[0] != 2:
        raise ValueError(f"Expected 2 channels, got {data.shape[0]}")
    
    # Frontal asymmetry (all bands)
    asym_feats = frontal_asymmetry(data, fs, bands)
    features.update(asym_feats)
    
    # Inter-channel coherence (all bands)
    coh_feats = inter_channel_coherence(data, fs, bands)
    features.update(coh_feats)
    
    return features
