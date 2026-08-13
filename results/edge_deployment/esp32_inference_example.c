// ============================================================
// ESP32-S3 EEG Dual-Model Inference Pipeline
// ============================================================
// Auto-generated — DO NOT EDIT
//
// Models:
//   Stress:  LightGBM (INT16) — 74.03% LOSO accuracy
//   Fatigue: XGBoost  (INT8)  — 81.89% LOSO accuracy
//
// Pipeline:
//   1. Collect 4-second EEG window (512 samples @ 128 Hz)
//   2. Extract 84 features (band power, spectral, Hjorth, etc.)
//   3. Apply 30-second per-subject calibration (subtract baseline)
//   4. Scale features with StandardScaler
//   5. Run both models independently
//   6. Output: stress_class (0=Relaxed, 1=Stressed)
//              fatigue_class (0=Alert, 1=Fatigued)
// ============================================================

#include <stdio.h>
#include <math.h>

#include "calibration_config.h"
#include "stress_model_scaler.h"
#include "fatigue_model_scaler.h"

// Forward declarations for m2cgen-generated model functions
extern double stress_model_score(double* input);
extern double fatigue_model_score(double* input);

// ============================================================
// Inference Result
// ============================================================
typedef struct {
    int stress_class;      // 0 = Relaxed, 1 = Stressed
    int fatigue_class;     // 0 = Alert,   1 = Fatigued
    float stress_score;    // Raw model output
    float fatigue_score;   // Raw model output
} InferenceResult;

// ============================================================
// Main Inference Function
// ============================================================
InferenceResult run_inference(
    const float* raw_features,       // 84 raw EEG features
    const CalibrationState* calib    // Per-subject calibration state
) {
    InferenceResult result = {0};
    float calibrated[CALIB_N_FEATURES];
    float scaled[CALIB_N_FEATURES];
    double model_input[CALIB_N_FEATURES];

    // Step 1: Apply per-subject calibration (subtract baseline)
    if (calib->calibrated) {
        calibrate_window(raw_features, calib, calibrated);
    } else {
        for (int i = 0; i < CALIB_N_FEATURES; i++) {
            calibrated[i] = raw_features[i];
        }
    }

    // Step 2: Stress Model Inference (INT16 quantization)
    stress_scale_features(calibrated, scaled);
    for (int i = 0; i < CALIB_N_FEATURES; i++) {
        model_input[i] = (double)scaled[i];
    }
    result.stress_score = (float)stress_model_score(model_input);
    result.stress_class = (result.stress_score > 0.5f) ? 1 : 0;

    // Step 3: Fatigue Model Inference (INT8 quantization)
    fatigue_scale_features(calibrated, scaled);
    for (int i = 0; i < CALIB_N_FEATURES; i++) {
        model_input[i] = (double)scaled[i];
    }
    result.fatigue_score = (float)fatigue_model_score(model_input);
    result.fatigue_class = (result.fatigue_score > 0.5f) ? 1 : 0;

    return result;
}

// ============================================================
// Example Usage
// ============================================================
/*
void app_main() {
    // Initialize calibration
    CalibrationState calib = {0};

    // ... Collect 14 windows (~30s) for calibration ...
    // ... Compute mean of calibration features ...
    // calib.calibrated = 1;

    // For each 4-second EEG window:
    float features[84];
    // ... Extract features from EEG signal ...

    InferenceResult result = run_inference(features, &calib);

    printf("Stress: %s (score=%.3f)\n",
           result.stress_class ? "STRESSED" : "Relaxed",
           result.stress_score);
    printf("Fatigue: %s (score=%.3f)\n",
           result.fatigue_class ? "FATIGUED" : "Alert",
           result.fatigue_score);
}
*/
