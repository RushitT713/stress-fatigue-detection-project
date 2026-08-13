"""
Entropy Feature Extraction Module
==================================
Computes information-theoretic features from EEG signals:
  - Differential Entropy (DE)
  - Sample Entropy (SampEn)
  - Spectral Entropy

These features capture signal complexity and irregularity,
which are known markers of mental state changes.

Author: EEG Research Project
Date: 2026-07-25
"""

import numpy as np
from scipy.signal import welch


def differential_entropy(data, fs, bands):
    """
    Compute Differential Entropy (DE) for each frequency band.
    
    DE is defined as: DE = 0.5 * log(2 * pi * e * variance)
    For a Gaussian signal, this equals: 0.5 * log(2 * pi * e * band_power)
    
    DE is the most commonly used feature in the SEED/SEED-VIG literature
    and has been shown to outperform PSD for emotion/vigilance classification.
    
    Args:
        data: np.ndarray (channels, time)
        fs: Sampling frequency
        bands: dict mapping band_name -> (low, high)
    
    Returns:
        de_features: dict mapping 'ch{i}_{band}_de' -> float
    """
    from scipy.signal import butter, filtfilt
    
    n_channels = data.shape[0]
    features = {}
    
    for band_name, (low, high) in bands.items():
        nyq = 0.5 * fs
        low_n = max(low / nyq, 1e-5)
        high_n = min(high / nyq, 1.0 - 1e-5)
        
        b, a = butter(4, [low_n, high_n], btype='band')
        
        # Filter to isolate band
        try:
            band_signal = filtfilt(b, a, data, axis=-1)
        except ValueError:
            # Signal too short for filter
            band_signal = data
        
        # DE = 0.5 * log(2 * pi * e * var)
        band_var = np.var(band_signal, axis=1)
        de = 0.5 * np.log(2 * np.pi * np.e * (band_var + 1e-10))
        
        for ch in range(n_channels):
            features[f'ch{ch}_{band_name}_de'] = de[ch]
    
    return features


def sample_entropy(signal_1d, m=2, r_factor=0.2):
    """
    Compute Sample Entropy for a 1D signal.
    
    Sample Entropy measures the irregularity/complexity of a time series.
    Higher values indicate more irregular (complex) signals.
    Lower values indicate more regular (predictable) signals.
    
    Stress and fatigue are associated with changes in signal regularity:
    - Fatigue tends to increase regularity (lower SampEn)
    - Stress may increase or decrease depending on cognitive load
    
    Args:
        signal_1d: 1D numpy array
        m: Embedding dimension (template length)
        r_factor: Tolerance factor (r = r_factor * std(signal))
    
    Returns:
        float: Sample entropy value
    """
    N = len(signal_1d)
    if N < m + 2:
        return 0.0
    
    r = r_factor * np.std(signal_1d)
    if r < 1e-10:
        return 0.0
    
    def count_matches(template_len):
        """Count template matches of given length."""
        count = 0
        templates = np.array([signal_1d[i:i + template_len] for i in range(N - template_len)])
        n_templates = len(templates)
        
        for i in range(n_templates):
            # Chebyshev distance (max absolute difference)
            dists = np.max(np.abs(templates[i + 1:] - templates[i]), axis=1)
            count += np.sum(dists <= r)
        
        return count
    
    A = count_matches(m + 1)
    B = count_matches(m)
    
    if B == 0:
        return 0.0
    
    return -np.log((A + 1e-10) / (B + 1e-10))


def spectral_entropy(data, fs, nperseg=None):
    """
    Compute Spectral Entropy for each channel.
    
    Spectral entropy measures the "flatness" of the power spectrum.
    - High spectral entropy = broad, flat spectrum (noise-like, complex)
    - Low spectral entropy = peaked spectrum (dominated by few frequencies)
    
    Args:
        data: np.ndarray (channels, time)
        fs: Sampling frequency
    
    Returns:
        se: np.ndarray (channels,)
    """
    if nperseg is None:
        nperseg = min(int(2 * fs), data.shape[-1])
    
    freqs, psd = welch(data, fs=fs, nperseg=nperseg, axis=-1)
    
    # Normalize PSD to form a probability distribution
    eps = 1e-10
    psd_norm = psd / (np.sum(psd, axis=-1, keepdims=True) + eps)
    
    # Shannon entropy
    se = -np.sum(psd_norm * np.log2(psd_norm + eps), axis=-1)
    
    # Normalize by log2(N) to get value in [0, 1]
    max_entropy = np.log2(psd.shape[-1])
    se = se / (max_entropy + eps)
    
    return se


def extract_entropy_features(data, fs, bands, m=2, r_factor=0.2):
    """
    Extract all entropy features for a single window.
    
    Args:
        data: np.ndarray (channels, time)
        fs: Sampling frequency
        bands: dict mapping band_name -> (low, high)
        m: Sample entropy embedding dimension
        r_factor: Sample entropy tolerance factor
    
    Returns:
        features: dict mapping feature_name -> float
    """
    n_channels = data.shape[0]
    features = {}
    
    # Differential Entropy per band per channel
    de_feats = differential_entropy(data, fs, bands)
    features.update(de_feats)
    
    # Sample Entropy per channel (computed on full signal, not per-band, for speed)
    # NOTE: Sample entropy is computationally expensive. For a 512-sample window
    # with m=2, it's manageable. For larger windows, consider downsampling first.
    for ch in range(n_channels):
        # Downsample to 64Hz for speed if window is large
        signal = data[ch, :]
        if len(signal) > 256:
            # Take every other sample (crude downsample for speed)
            signal_ds = signal[::2]
        else:
            signal_ds = signal
        features[f'ch{ch}_sample_entropy'] = sample_entropy(signal_ds, m, r_factor)
    
    # Spectral Entropy per channel
    se = spectral_entropy(data, fs)
    for ch in range(n_channels):
        features[f'ch{ch}_spectral_entropy'] = se[ch]
    
    return features
