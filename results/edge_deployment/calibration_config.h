// EEG Calibration Configuration
// Auto-generated — DO NOT EDIT
#ifndef CALIBRATION_CONFIG_H
#define CALIBRATION_CONFIG_H

// Sampling parameters
#define EEG_SAMPLE_RATE       128    // Hz
#define EEG_WINDOW_SECONDS    4      // seconds per window
#define EEG_WINDOW_SAMPLES    512    // samples per window
#define EEG_OVERLAP_RATIO     0.5f   // 50% overlap
#define EEG_N_CHANNELS        2      // Fp1, Fp2

// Calibration parameters
#define CALIB_N_WINDOWS       14     // ~30 seconds of calibration
#define CALIB_N_FEATURES      84     // features per window

// Feature groups per channel (42 features x 2 channels = 84)
// Band powers: delta, theta, alpha, beta, gamma (5)
// Relative band powers: (5)
// Band ratios: theta/alpha, theta/beta, alpha/beta (3)
// Spectral: centroid, entropy, edge_freq (3)
// Hjorth: activity, mobility, complexity (3)
// Time domain: mean, std, skew, kurt, rms, zcr, ptp (7)
// Entropy: sample, approx, perm (3)
// Asymmetry: Fp1-Fp2 per band (alpha, beta, theta, delta, gamma) (5)
// Coherence: Fp1-Fp2 per band (5)
// PSD features: mean, std, max (3)

// Calibration state
typedef struct {
    float baseline_mean[CALIB_N_FEATURES];
    int windows_collected;
    int calibrated;
} CalibrationState;

static inline void calibrate_window(
    const float* raw_features,
    const CalibrationState* calib,
    float* calibrated_features
) {
    for (int i = 0; i < CALIB_N_FEATURES; i++) {
        calibrated_features[i] = raw_features[i] - calib->baseline_mean[i];
    }
}

#endif // CALIBRATION_CONFIG_H
