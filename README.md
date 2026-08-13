# Dual-Model Edge-Deployable Framework for Real-Time Cognitive Stress and Mental Fatigue Detection Using 2-Channel Frontal EEG

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Target Hardware](https://img.shields.io/badge/Hardware-ESP32--S3-green.svg)](https://www.espressif.com/en/products/socs/esp32-s3)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Validation](https://img.shields.io/badge/Validation-LOSO--CV-orange.svg)]()

> **Abstract:** An end-to-end Machine Learning pipeline and C-export architecture for real-time mental state monitoring from **2-channel frontal EEG (Fp1, Fp2)**. Features a **Dual-Model XGBoost** classification architecture trained on clinical datasets (SAM40 & SEED-VIG), achieving **73.98% (Stress)** and **81.40% (Fatigue)** Leave-One-Subject-Out (LOSO) accuracy. Deployed as pure C code on an **ESP32-S3** microcontroller in **~53.1 KB memory** with sub-15 ms inference latency.

---

## 📌 Key Innovations & Features

- **Minimal 2-Channel Frontal EEG Footprint:** Designed specifically for dry-electrode consumer headbands using only $Fp1$ and $Fp2$ channels.
- **Dual-Model Strategy:** Eliminates cross-dataset domain leakage ("dataset fingerprinting") by employing two independent, task-specialized XGBoost classifiers.
- **84 Neurophysiological Features:** Computes band powers (PSD), band ratios ($\theta/\alpha, \theta/\beta, \alpha/\beta$), Hjorth parameters, spectral descriptors, time-domain statistics, nonlinear entropy, frontal alpha asymmetry ($Fp2-Fp1$), and inter-channel coherence.
- **30-Second Baseline Calibration:** Personalizes feature distributions to individual subjects, boosting cross-subject LOSO performance by +2–5%.
- **Zero-Dependency C Export:** Models exported as standalone C headers via `m2cgen` — eliminating interpreter overhead (e.g. TFLite Micro runtime).
- **Mixed-Precision Quantization:** INT16 (Stress) + INT8 (Fatigue) quantization yielding **zero accuracy loss** compared to Float32 inference.
- **Ultra-Low Memory & Latency:** Total system binary footprint of **53.1 KB SRAM** (10.4% of ESP32-S3 budget) and **<15 ms latency** per 4-second window.

---

## 📊 Performance & Edge Deployment Summary

| Metric / Attribute | Stress Classifier | Fatigue Classifier | Combined System |
| :--- | :---: | :---: | :---: |
| **Dataset** | SAM40 (40 subjects) | SEED-VIG (21 subjects) | SAM40 + SEED-VIG |
| **Target Task** | Cognitive Stress (Stroop/Arithmetic) | Driving Fatigue (PERCLOS > 0.35) | Dual Binary Detection |
| **Algorithm** | Compact XGBoost (`depth=3`) | Compact XGBoost (`depth=3`) | Dual XGBoost |
| **10-Fold CV Accuracy** | 81.72% | 90.71% | — |
| **LOSO Accuracy (Cross-Subject)** | **73.98%** | **81.40%** | **73.98% / 81.40%** |
| **LOSO F1 Macro / Bal. Acc.** | 0.516 / 54.6% | 0.794 / 78.9% | — |
| **C Source File Size** | 120.7 KB | 171.3 KB | 299.3 KB |
| **Compiled Binary Size** | **21.4 KB** | **30.3 KB** | **53.1 KB** |
| **Quantization Precision** | INT16 Fixed-Point | INT8 Fixed-Point | Mixed INT16/INT8 |
| **Inference Latency (ESP32-S3)** | ~5 ms | ~9 ms | **<15 ms** |

---

## 🏗️ System Architecture & Data Flow

```
   Raw EEG Input (128 Hz, 2 Channels: Fp1, Fp2)
                      │
                      ▼
   ┌─────────────────────────────────────┐
   │ Signal Preprocessing                │
   │  • 4th-Order Butterworth (0.5–45Hz) │
   │  • 50 Hz IIR Notch Filter           │
   │  • 4-Second Window (512 samples)    │
   └──────────────────┬──────────────────┘
                      │
                      ▼
   ┌─────────────────────────────────────┐
   │ 84-Feature Extraction Engine        │
   │  • PSD Band Power & Ratios          │
   │  • Hjorth & Time-Domain Stats       │
   │  • Entropy (Sample/Approx/Perm)     │
   │  • Frontal Asymmetry & Coherence    │
   └──────────────────┬──────────────────┘
                      │
                      ▼
   ┌─────────────────────────────────────┐
   │ 30-Second Baseline Calibration      │
   │  • Subtracts user baseline (14 wnd) │
   └──────────────────┬──────────────────┘
                      │
                      ▼
   ┌─────────────────────────────────────┐
   │ StandardScaler Z-Score Normalization│
   └──────────┬──────────────────────┬───┘
              │                      │
              ▼                      ▼
   ┌──────────────────┐    ┌──────────────────┐
   │ Stress XGBoost   │    │ Fatigue XGBoost  │
   │ (INT16, 21.4 KB) │    │ (INT8, 30.3 KB)  │
   └──────────┬───────┘    └──────────┬───────┘
              │                      │
              ▼                      ▼
     "Relaxed"/"Stressed"   "Alert"/"Fatigued"
              │                      │
              └──────────┬───────────┘
                         │
                         ▼
        BLE 5.0 Transmission / 2D Map
```

---

## 📁 Repository Structure

```
├── configs/
│   └── config.yaml                 # System configurations & feature parameters
├── docs/
│   ├── Major Project 1 - PPT.pptx  # Review presentation slides
│   └── project_report.md           # Full university thesis report
├── results/
│   ├── edge_deployment/            # Deployed C code headers for ESP32-S3
│   │   ├── stress_model.h          # Stress XGBoost C function (m2cgen)
│   │   ├── fatigue_model.h         # Fatigue XGBoost C function (m2cgen)
│   │   ├── stress_model_scaler.h   # C float arrays for Stress StandardScaler
│   │   ├── fatigue_model_scaler.h  # C float arrays for Fatigue StandardScaler
│   │   ├── calibration_config.h    # 30-second calibration parameters
│   │   └── esp32_inference_example.c # ESP-IDF main inference template
│   ├── figures/                    # Publication-quality 300 DPI figures (fig1-fig8)
│   └── reports/                    # Execution logs & evaluation JSON reports
├── src/
│   ├── edge_deployment/            # Edge profiling, quantization & C export scripts
│   ├── evaluation/                 # LOSO-CV & normalization benchmark routines
│   ├── experiments/                # Multi-experiment evaluation suite (Exp A - M)
│   ├── features/                   # 84-feature extraction pipeline scripts
│   ├── models/                     # Model training & Optuna tuning scripts
│   ├── preprocessing/              # Data loaders & MNE filtering modules
│   └── visualization/              # IEEE publication figure generators
├── requirements.txt                # Python environment dependencies
└── README.md                       # Project documentation
```

---

## 🚀 Quick Start & Installation

### 1. Environment Setup
```bash
git clone https://github.com/RushitT713/stress-fatigue-detection-project.git
cd stress-fatigue-detection-project
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Dataset Setup
Download the required public datasets and place them under `data/raw/`:
- **SAM40:** Download raw `.mat` files into `data/raw/SAM40/raw_data/`
- **SEED-VIG:** Download raw `.mat` files into `data/raw/SEED-VIG_Official/Raw_Data/` and PERCLOS labels into `data/raw/SEED-VIG_Official/perclos_labels/`

### 3. Feature Extraction
Run the complete feature pipeline to compute 84 features per window:
```bash
python -m src.features.build_unified_dataset
```

### 4. Model Training & Optimization
Train the dual XGBoost classifiers with hyperparameter tuning:
```bash
python -m src.models.tune_hyperparameters
```

### 5. Cross-Validation (LOSO-CV)
Evaluate cross-subject generalization under Leave-One-Subject-Out cross-validation:
```bash
python -m src.evaluation.evaluate_models
```

### 6. C Code Export for ESP32-S3
Export the final compact models and scaler constants to C headers:
```bash
python -m src.edge_deployment.export_to_c
```

---

## ⚡ ESP32-S3 C Code Integration

To deploy the dual-model system on ESP32-S3 (using ESP-IDF or Arduino IDE), include the generated headers from `results/edge_deployment/`:

```c
#include "stress_model.h"
#include "fatigue_model.h"
#include "stress_model_scaler.h"
#include "fatigue_model_scaler.h"
#include "calibration_config.h"

void process_eeg_window(float features_84[84]) {
    float calibrated_features[84];
    float scaled_stress_features[84];
    float scaled_fatigue_features[84];

    // 1. Subtract user 30-sec baseline
    for (int i = 0; i < 84; i++) {
        calibrated_features[i] = features_84[i] - user_baseline_mean[i];
    }

    // 2. Scale features using pre-computed scaler parameters
    for (int i = 0; i < 84; i++) {
        scaled_stress_features[i] = (calibrated_features[i] - stress_scaler_mean[i]) / stress_scaler_scale[i];
        scaled_fatigue_features[i] = (calibrated_features[i] - fatigue_scaler_mean[i]) / fatigue_scaler_scale[i];
    }

    // 3. Run Inference (<15 ms latency)
    double stress_prob = stress_model_predict(scaled_stress_features);
    double fatigue_prob = fatigue_model_predict(scaled_fatigue_features);

    int is_stressed = (stress_prob > 0.5) ? 1 : 0;
    int is_fatigued = (fatigue_prob > 0.5) ? 1 : 0;

    printf("Stress Prob: %.3f (%s) | Fatigue Prob: %.3f (%s)\n", 
           stress_prob, is_stressed ? "STRESSED" : "RELAXED",
           fatigue_prob, is_fatigued ? "FATIGUED" : "ALERT");
}
```

---

## 📈 Visualizations & Key Figures

| Figure | Description | File |
| :---: | :--- | :--- |
| **Fig 1** | Side-by-Side LOSO Confusion Matrices | `results/figures/fig1_confusion_matrices.png` |
| **Fig 2** | ROC and Precision-Recall Curves | `results/figures/fig2_roc_pr_curves.png` |
| **Fig 3** | Top-15 Feature Importance Bar Plots | `results/figures/fig3_feature_importance.png` |
| **Fig 4** | 2D Cartesian Mental State Trajectory Map | `results/figures/fig4_dual_state_2d_map.png` |
| **Fig 5** | Quantization Pareto Frontier (Accuracy vs. Size) | `results/figures/fig5_quantization_pareto.png` |
| **Fig 6** | Per-Subject LOSO Distribution Boxplot | `results/figures/fig6_per_subject_loso.png` |
| **Fig 7** | Cross-Domain Generalization Heatmap | `results/figures/fig7_cross_domain_transfer.png` |
| **Fig 8** | Accuracy vs Top-K Features & Band Pie Breakdown | `results/figures/fig8_band_breakdown_curve.png` |

---

## 👥 Authors & Acknowledgments

- **Rushit Trambadia** (92410103114) — Department of Computer Engineering
- **Kishan Vachhani** (92410103097) — Department of Computer Engineering
- **Rudra Thakker** (92410103026) — Department of Computer Engineering
- **Internal Guide:** Dr. Urvashi Joshi

*Faculty of Engineering & Technology*

---

## 📄 License & Citation

This project is released under the [MIT License](LICENSE). 
If you use this work in your research, please cite:

```bibtex
@article{trambadia2026dual,
  title={A Dual-Model Edge-Deployable Framework for Real-Time Cognitive Stress and Mental Fatigue Detection Using Two-Channel Frontal EEG},
  author={Trambadia, Rushit and Vachhani, Kishan and Thakker, Rudra and Joshi, Urvashi},
  journal={IEEE Transactions on Neural Systems and Rehabilitation Engineering (Submitted)},
  year={2026}
}
```
