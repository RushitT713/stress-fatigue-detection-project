"""
Band Power Feature Extraction Module
=====================================
Computes frequency-domain features from EEG signals:
  - Absolute band power (delta, theta, alpha, beta, gamma)
  - Relative band power (normalized to total power)
  - Band power ratios (alpha/beta, theta/alpha, theta/beta)

Uses Welch's method for PSD estimation.

Author: EEG Research Project
Date: 2026-07-25
"""

import numpy as np
from scipy.signal import welch


def compute_psd(data, fs, nperseg=None):
    """
    Compute Power Spectral Density using Welch's method.
    
    Args:
        data: np.ndarray (channels, time) or (time,)
        fs: Sampling frequency in Hz
        nperseg: Length of each Welch segment (default: 2*fs for 0.5Hz resolution)
    
    Returns:
        freqs: Frequency array
        psd: PSD array, same leading dims as data
    """
    if nperseg is None:
        nperseg = min(int(2 * fs), data.shape[-1])
    
    freqs, psd = welch(data, fs=fs, nperseg=nperseg, noverlap=nperseg // 2,
                       window='hann', axis=-1)
    return freqs, psd


def compute_band_powers(data, fs, bands, nperseg=None):
    """
    Compute absolute power in specified frequency bands.
    
    Args:
        data: np.ndarray (channels, time)
        fs: Sampling frequency
        bands: dict mapping band_name -> (low_freq, high_freq)
    
    Returns:
        band_powers: dict mapping band_name -> np.ndarray (channels,)
        total_power: np.ndarray (channels,) — total power across all bands
    """
    freqs, psd = compute_psd(data, fs, nperseg)
    freq_res = freqs[1] - freqs[0]
    
    band_powers = {}
    total_power = np.zeros(data.shape[0])
    
    for band_name, (low, high) in bands.items():
        idx = np.logical_and(freqs >= low, freqs <= high)
        # Integrate PSD: sum(PSD * freq_resolution) ≈ band power
        bp = np.sum(psd[:, idx], axis=1) * freq_res
        band_powers[band_name] = bp
        total_power += bp
    
    return band_powers, total_power


def compute_relative_band_powers(band_powers, total_power):
    """
    Compute relative (normalized) band powers.
    
    Args:
        band_powers: dict from compute_band_powers
        total_power: np.ndarray (channels,)
    
    Returns:
        relative_powers: dict mapping band_name -> np.ndarray (channels,)
    """
    eps = 1e-10
    relative = {}
    for band_name, bp in band_powers.items():
        relative[band_name] = bp / (total_power + eps)
    return relative


def compute_band_ratios(band_powers):
    """
    Compute common EEG band power ratios.
    
    Ratios computed:
        alpha/beta:  ↓ indicates stress, ↑ indicates relaxation
        theta/alpha: ↑ indicates fatigue/drowsiness
        theta/beta:  ↑ indicates drowsiness, ↓ indicates alertness
    
    Args:
        band_powers: dict from compute_band_powers
    
    Returns:
        ratios: dict mapping ratio_name -> np.ndarray (channels,)
    """
    eps = 1e-10
    ratios = {}
    
    if 'alpha' in band_powers and 'beta' in band_powers:
        ratios['alpha_beta_ratio'] = band_powers['alpha'] / (band_powers['beta'] + eps)
    
    if 'theta' in band_powers and 'alpha' in band_powers:
        ratios['theta_alpha_ratio'] = band_powers['theta'] / (band_powers['alpha'] + eps)
    
    if 'theta' in band_powers and 'beta' in band_powers:
        ratios['theta_beta_ratio'] = band_powers['theta'] / (band_powers['beta'] + eps)
    
    return ratios


def extract_frequency_features(data, fs, bands, nperseg=None):
    """
    Extract all frequency-domain features for a single window.
    
    Args:
        data: np.ndarray (channels, time)
        fs: Sampling frequency
        bands: dict mapping band_name -> (low, high)
    
    Returns:
        features: dict mapping feature_name -> float or np.ndarray
    """
    n_channels = data.shape[0]
    band_powers, total_power = compute_band_powers(data, fs, bands, nperseg)
    relative_powers = compute_relative_band_powers(band_powers, total_power)
    ratios = compute_band_ratios(band_powers)
    
    features = {}
    
    # Absolute band powers per channel
    for band_name, bp in band_powers.items():
        for ch in range(n_channels):
            features[f'ch{ch}_{band_name}_power'] = bp[ch]
    
    # Relative band powers per channel
    for band_name, rbp in relative_powers.items():
        for ch in range(n_channels):
            features[f'ch{ch}_{band_name}_rel_power'] = rbp[ch]
    
    # Ratios per channel
    for ratio_name, rv in ratios.items():
        for ch in range(n_channels):
            features[f'ch{ch}_{ratio_name}'] = rv[ch]
    
    # Total power per channel
    for ch in range(n_channels):
        features[f'ch{ch}_total_power'] = total_power[ch]
    
    return features
