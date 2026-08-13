"""
Phase 6: Edge Deployment Profiling & Quantization Analysis
===========================================================
For each winner model:
  1. Train on full data (with proper calibration/sampling)
  2. Evaluate with float32 (baseline), int16, int8 quantized features
  3. Profile model size (tree count, nodes, estimated bytes)
  4. Benchmark inference latency
  5. Report ESP32-S3 deployment feasibility

Models:
  M1: Stress LightGBM + Class Weight (10-CV: 81.72%)
  M2: Stress LightGBM + Class Weight + 30s Cal (LOSO: 74.00%)
  M3: Stress LightGBM + Undersample + 30s Cal (LOSO: 69.72%)
  M4: Fatigue LightGBM Phase4 (10-CV: 90.71%)
  M5: Fatigue XGBoost + 30s Cal (LOSO: 81.44%)

Author: EEG Research Project
Date: 2026-08-05
"""

import os
import sys
import time
import json
import logging
import warnings
import numpy as np
import tempfile

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import (
    StratifiedKFold, LeaveOneGroupOut, StratifiedGroupKFold
)
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    balanced_accuracy_score
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import joblib

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('results/reports/phase6_edge_profiling.log',
                          mode='w', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


# =====================================================================
# UTILITIES
# =====================================================================

def calibrate_features(X, subjects, n_calib=14):
    """Per-subject calibration: subtract baseline means."""
    X_cal = np.copy(X)
    mask = np.ones(len(X), dtype=bool)
    for subj in np.unique(subjects):
        idx = np.where(subjects == subj)[0]
        nc = min(n_calib, max(1, len(idx) // 3))
        baseline = np.mean(X[idx[:nc]], axis=0)
        X_cal[idx] = X[idx] - baseline
        mask[idx[:nc]] = False
    return X_cal, mask


def undersample_by_subject(X, y, subjects, seed=42):
    """Per-subject undersampling to 1:1."""
    rng = np.random.RandomState(seed)
    keep = []
    for subj in np.unique(subjects):
        idx = np.where(subjects == subj)[0]
        sy = y[idx]
        min_idx = idx[sy == 0]
        maj_idx = idx[sy == 1]
        keep.extend(min_idx)
        n_keep = min(len(min_idx), len(maj_idx))
        if n_keep > 0:
            keep.extend(rng.choice(maj_idx, size=n_keep, replace=False))
        else:
            keep.extend(maj_idx)
    keep = sorted(keep)
    return X[keep], y[keep], subjects[keep]


def quantize_features(X, dtype='float32'):
    """
    Simulate quantization of feature values.
    - float32: no change (baseline)
    - int16: scale to [-32767, 32767] range per feature, round to int, scale back
    - int8: scale to [-127, 127] range per feature, round to int, scale back
    """
    if dtype == 'float32':
        return X.astype(np.float32)

    X_q = np.copy(X).astype(np.float64)

    for col in range(X_q.shape[1]):
        col_data = X_q[:, col]
        col_min, col_max = col_data.min(), col_data.max()
        col_range = col_max - col_min

        if col_range == 0:
            X_q[:, col] = 0
            continue

        if dtype == 'int16':
            scale = 32767.0 / col_range
            X_q[:, col] = np.round(col_data * scale) / scale
        elif dtype == 'int8':
            scale = 127.0 / col_range
            X_q[:, col] = np.round(col_data * scale) / scale

    return X_q.astype(np.float32)


def get_model_profile(model, model_type='lightgbm'):
    """Extract tree structure info for size estimation."""
    if model_type == 'lightgbm':
        booster = model.booster_
        model_str = booster.model_to_string()
        model_bytes = len(model_str.encode('utf-8'))
        n_trees = model.n_estimators_
        # Save to temp file to get size (close handle first for Windows)
        tmp_path = os.path.join('results', 'edge_deployment', '_tmp_lgbm_model.txt')
        booster.save_model(tmp_path)
        txt_size = os.path.getsize(tmp_path)
        os.unlink(tmp_path)

        # Count total nodes from dump
        dump = booster.dump_model()
        total_nodes = 0
        total_leaves = 0
        max_depth_actual = 0
        for tree_info in dump.get('tree_info', []):
            def count_nodes(node, depth=0):
                nonlocal total_nodes, total_leaves, max_depth_actual
                total_nodes += 1
                max_depth_actual = max(max_depth_actual, depth)
                if 'leaf_value' in node:
                    total_leaves += 1
                else:
                    if 'left_child' in node:
                        count_nodes(node['left_child'], depth + 1)
                    if 'right_child' in node:
                        count_nodes(node['right_child'], depth + 1)
            count_nodes(tree_info['tree_structure'])

        return {
            'n_trees': n_trees,
            'total_nodes': total_nodes,
            'total_leaves': total_leaves,
            'max_depth_actual': max_depth_actual,
            'model_string_bytes': model_bytes,
            'model_file_bytes': txt_size,
            # C deployment estimate: each node ~10 bytes
            # (feature_idx: uint8=1, threshold: float32=4, children: int16x2=4, flag: uint8=1)
            'estimated_c_size_bytes': total_nodes * 10,
            'estimated_c_size_kb': round(total_nodes * 10 / 1024, 2),
        }

    elif model_type == 'xgboost':
        booster = model.get_booster()
        json_path = os.path.join('results', 'edge_deployment', '_tmp_xgb_model.json')
        booster.save_model(json_path)
        json_size = os.path.getsize(json_path)
        os.unlink(json_path)
        bin_path = os.path.join('results', 'edge_deployment', '_tmp_xgb_model.ubj')
        booster.save_model(bin_path)
        bin_size = os.path.getsize(bin_path)
        os.unlink(bin_path)

        # Get tree dump
        trees_dump = booster.get_dump()
        n_trees = len(trees_dump)
        total_nodes = sum(t.count('yes=') + t.count('leaf=') for t in trees_dump)
        total_leaves = sum(t.count('leaf=') for t in trees_dump)

        return {
            'n_trees': n_trees,
            'total_nodes': total_nodes,
            'total_leaves': total_leaves,
            'model_json_bytes': json_size,
            'model_binary_bytes': bin_size,
            'estimated_c_size_bytes': total_nodes * 10,
            'estimated_c_size_kb': round(total_nodes * 10 / 1024, 2),
        }


def evaluate_cv(pipe, X, y, subjects, cv_method, class_names,
                calibrate_data=False, undersample_train=False, n_calib=14):
    """Evaluate with specified CV method."""
    if cv_method == '10fold':
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        splits = list(cv.split(X, y))
    elif cv_method == 'loso':
        cv = LeaveOneGroupOut()
        splits = list(cv.split(X, y, groups=subjects))
    else:
        raise ValueError(f"Unknown CV: {cv_method}")

    all_true, all_pred = [], []

    for train_idx, test_idx in splits:
        X_tr, y_tr, s_tr = X[train_idx], y[train_idx], subjects[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        s_te = subjects[test_idx]

        if calibrate_data:
            X_tr_c, tr_mask = calibrate_features(X_tr, s_tr, n_calib)
            X_tr, y_tr = X_tr_c[tr_mask], y_tr[tr_mask]
            s_tr = s_tr[tr_mask]
            X_te_c, te_mask = calibrate_features(X_te, s_te, n_calib)
            X_te, y_te = X_te_c[te_mask], y_te[te_mask]

        if len(y_te) == 0:
            continue

        if undersample_train:
            X_tr, y_tr, s_tr = undersample_by_subject(X_tr, y_tr, s_tr)

        p = clone(pipe)
        p.fit(X_tr, y_tr)
        yp = p.predict(X_te)

        all_true.extend(y_te)
        all_pred.extend(yp)

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    cm = confusion_matrix(all_true, all_pred)

    return {
        'accuracy': float(accuracy_score(all_true, all_pred)),
        'f1_macro': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(all_true, all_pred)),
        'confusion_matrix': cm.tolist(),
        'class_recalls': {
            cn: float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0
            for i, cn in enumerate(class_names)
        },
        'n_samples': len(all_true),
    }


def evaluate_quantized(pipe, X, y, subjects, cv_method, class_names,
                        calibrate_data=False, undersample_train=False,
                        n_calib=14, quant_dtype='float32'):
    """Same as evaluate_cv but quantizes features after scaling."""
    if cv_method == '10fold':
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        splits = list(cv.split(X, y))
    elif cv_method == 'loso':
        cv = LeaveOneGroupOut()
        splits = list(cv.split(X, y, groups=subjects))
    else:
        raise ValueError(f"Unknown CV: {cv_method}")

    all_true, all_pred = [], []

    for train_idx, test_idx in splits:
        X_tr, y_tr, s_tr = X[train_idx], y[train_idx], subjects[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        s_te = subjects[test_idx]

        if calibrate_data:
            X_tr_c, tr_mask = calibrate_features(X_tr, s_tr, n_calib)
            X_tr, y_tr = X_tr_c[tr_mask], y_tr[tr_mask]
            s_tr = s_tr[tr_mask]
            X_te_c, te_mask = calibrate_features(X_te, s_te, n_calib)
            X_te, y_te = X_te_c[te_mask], y_te[te_mask]

        if len(y_te) == 0:
            continue

        if undersample_train:
            X_tr, y_tr, s_tr = undersample_by_subject(X_tr, y_tr, s_tr)

        # Fit scaler on training data
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # QUANTIZE scaled features
        X_tr_q = quantize_features(X_tr_s, quant_dtype)
        X_te_q = quantize_features(X_te_s, quant_dtype)

        # Get model from pipeline and train on quantized data
        model = clone(pipe.named_steps['model'])
        model.fit(X_tr_q, y_tr)
        yp = model.predict(X_te_q)

        all_true.extend(y_te)
        all_pred.extend(yp)

    all_true, all_pred = np.array(all_true), np.array(all_pred)
    cm = confusion_matrix(all_true, all_pred)

    return {
        'accuracy': float(accuracy_score(all_true, all_pred)),
        'f1_macro': float(f1_score(all_true, all_pred, average='macro', zero_division=0)),
        'balanced_accuracy': float(balanced_accuracy_score(all_true, all_pred)),
        'confusion_matrix': cm.tolist(),
        'class_recalls': {
            cn: float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0
            for i, cn in enumerate(class_names)
        },
    }


def benchmark_latency(pipe, X_sample, n_iter=1000):
    """Benchmark single-sample inference latency."""
    # Warmup
    for _ in range(10):
        pipe.predict(X_sample[:1])

    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        pipe.predict(X_sample[:1])
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms

    return {
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'median_ms': float(np.median(times)),
        'p99_ms': float(np.percentile(times, 99)),
        'n_iter': n_iter,
        # ESP32-S3 estimate: ~10x slower than modern PC
        'estimated_esp32_ms': float(np.mean(times) * 10),
    }


def main():
    features_dir = "data/features"
    os.makedirs('results/reports', exist_ok=True)
    os.makedirs('results/edge_deployment', exist_ok=True)
    total_start = time.time()
    all_results = {}

    logger.info("=" * 70)
    logger.info("PHASE 6: EDGE DEPLOYMENT PROFILING & QUANTIZATION ANALYSIS")
    logger.info("=" * 70)

    # Load tuned hyperparameters
    with open('results/reports/exp_i_stress.json') as f:
        stress_exp_i = json.load(f)['tuned_params']
    with open('results/reports/exp_i_fatigue.json') as f:
        fatigue_exp_i = json.load(f)['tuned_params']

    # Load datasets
    X_sam = np.nan_to_num(np.load(os.path.join(features_dir, 'sam40_X.npy')))
    y_sam = np.load(os.path.join(features_dir, 'sam40_y.npy'))
    s_sam = np.load(os.path.join(features_dir, 'sam40_subjects.npy'))

    X_vig = np.nan_to_num(np.load(os.path.join(features_dir, 'seed_vig_raw_X.npy')))
    y_vig_raw = np.load(os.path.join(features_dir, 'seed_vig_raw_y.npy'))
    s_vig = np.load(os.path.join(features_dir, 'seed_vig_raw_subjects.npy'))
    y_fat = np.where(y_vig_raw == 2, 1, 0).astype(np.int32)

    logger.info(f"\nSAM40:    {X_sam.shape[0]:,} samples, {len(np.unique(s_sam))} subjects")
    logger.info(f"SEED-VIG: {X_vig.shape[0]:,} samples, {len(np.unique(s_vig))} subjects")

    # =================================================================
    # DEFINE ALL 5 MODELS
    # =================================================================
    lgbm_cw_p = {k: v for k, v in stress_exp_i['lightgbm_class_weight'].items()}
    lgbm_us_p = {k: v for k, v in stress_exp_i['lightgbm_undersample'].items()}
    xgb_fat_p = {k: v for k, v in fatigue_exp_i['xgboost'].items()}

    # Fix types
    for p in [lgbm_cw_p, lgbm_us_p]:
        for k in ['n_estimators', 'max_depth', 'min_child_samples', 'num_leaves']:
            if k in p: p[k] = int(p[k])
        for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda']:
            if k in p: p[k] = float(p[k])
    for k in ['n_estimators', 'max_depth', 'min_child_weight']:
        if k in xgb_fat_p: xgb_fat_p[k] = int(xgb_fat_p[k])
    for k in ['learning_rate', 'subsample', 'colsample_bytree', 'reg_alpha', 'reg_lambda', 'gamma']:
        if k in xgb_fat_p: xgb_fat_p[k] = float(xgb_fat_p[k])

    models_config = [
        {
            'name': 'M1: Stress LGBM+CW (10CV: 81.72%)',
            'short': 'stress_lgbm_cw_nocal',
            'pipe': Pipeline([
                ('scaler', StandardScaler()),
                ('model', LGBMClassifier(**lgbm_cw_p, class_weight='balanced',
                                         random_state=42, n_jobs=-1, verbose=-1))
            ]),
            'X': X_sam, 'y': y_sam, 's': s_sam,
            'cv': '10fold', 'calibrate': False, 'undersample': False,
            'class_names': ['Relaxed', 'Stressed'],
            'model_type': 'lightgbm',
        },
        {
            'name': 'M2: Stress LGBM+CW+30sCal (LOSO: 74.00%)',
            'short': 'stress_lgbm_cw_30scal',
            'pipe': Pipeline([
                ('scaler', StandardScaler()),
                ('model', LGBMClassifier(**lgbm_cw_p, class_weight='balanced',
                                         random_state=42, n_jobs=-1, verbose=-1))
            ]),
            'X': X_sam, 'y': y_sam, 's': s_sam,
            'cv': 'loso', 'calibrate': True, 'undersample': False,
            'class_names': ['Relaxed', 'Stressed'],
            'model_type': 'lightgbm',
        },
        {
            'name': 'M3: Stress LGBM+US+30sCal (LOSO: 69.72%)',
            'short': 'stress_lgbm_us_30scal',
            'pipe': Pipeline([
                ('scaler', StandardScaler()),
                ('model', LGBMClassifier(**lgbm_us_p,
                                         random_state=42, n_jobs=-1, verbose=-1))
            ]),
            'X': X_sam, 'y': y_sam, 's': s_sam,
            'cv': 'loso', 'calibrate': True, 'undersample': True,
            'class_names': ['Relaxed', 'Stressed'],
            'model_type': 'lightgbm',
        },
        {
            'name': 'M4: Fatigue LGBM Phase4 (10CV: 90.71%)',
            'short': 'fatigue_lgbm_10cv',
            'pipe': None,  # Will load saved model
            'X': X_vig, 'y': y_fat, 's': s_vig,
            'cv': '10fold', 'calibrate': False, 'undersample': False,
            'class_names': ['Alert', 'Fatigued'],
            'model_type': 'lightgbm',
        },
        {
            'name': 'M5: Fatigue XGB+30sCal (LOSO: 81.44%)',
            'short': 'fatigue_xgb_30scal',
            'pipe': Pipeline([
                ('scaler', StandardScaler()),
                ('model', XGBClassifier(**xgb_fat_p,
                                        use_label_encoder=False, eval_metric='mlogloss',
                                        random_state=42, n_jobs=-1, verbosity=0))
            ]),
            'X': X_vig, 'y': y_fat, 's': s_vig,
            'cv': 'loso', 'calibrate': True, 'undersample': False,
            'class_names': ['Alert', 'Fatigued'],
            'model_type': 'xgboost',
        },
    ]

    # Load Phase 4 fatigue model
    phase4_fat = joblib.load('results/models/fatigue_raw_lightgbm_tuned.joblib')
    models_config[3]['pipe'] = clone(phase4_fat)

    # =================================================================
    # EVALUATE EACH MODEL: float32 / int16 / int8
    # =================================================================
    for mc in models_config:
        logger.info(f"\n\n{'='*70}")
        logger.info(f"{mc['name']}")
        logger.info(f"{'='*70}")

        model_results = {}

        # --- Float32 Baseline (Standard pipeline) ---
        logger.info(f"\n  [float32] Evaluating baseline...")
        t0 = time.time()
        res_f32 = evaluate_cv(
            mc['pipe'], mc['X'], mc['y'], mc['s'],
            mc['cv'], mc['class_names'],
            calibrate_data=mc['calibrate'],
            undersample_train=mc['undersample']
        )
        dt = time.time() - t0
        logger.info(f"    Accuracy:  {res_f32['accuracy']:.4f}")
        logger.info(f"    F1 Macro:  {res_f32['f1_macro']:.4f}")
        logger.info(f"    Bal. Acc:  {res_f32['balanced_accuracy']:.4f}")
        logger.info(f"    CM: {res_f32['confusion_matrix']}")
        for cn, rec in res_f32['class_recalls'].items():
            logger.info(f"    {cn} Recall: {rec:.4f}")
        logger.info(f"    Time: {dt:.1f}s")
        model_results['float32'] = res_f32

        # --- Int16 Quantized ---
        logger.info(f"\n  [int16] Evaluating quantized features...")
        t0 = time.time()
        res_i16 = evaluate_quantized(
            mc['pipe'], mc['X'], mc['y'], mc['s'],
            mc['cv'], mc['class_names'],
            calibrate_data=mc['calibrate'],
            undersample_train=mc['undersample'],
            quant_dtype='int16'
        )
        dt = time.time() - t0
        acc_diff_16 = res_i16['accuracy'] - res_f32['accuracy']
        logger.info(f"    Accuracy:  {res_i16['accuracy']:.4f} ({acc_diff_16:+.4f})")
        logger.info(f"    F1 Macro:  {res_i16['f1_macro']:.4f}")
        logger.info(f"    Bal. Acc:  {res_i16['balanced_accuracy']:.4f}")
        logger.info(f"    CM: {res_i16['confusion_matrix']}")
        logger.info(f"    Time: {dt:.1f}s")
        model_results['int16'] = res_i16

        # --- Int8 Quantized ---
        logger.info(f"\n  [int8] Evaluating quantized features...")
        t0 = time.time()
        res_i8 = evaluate_quantized(
            mc['pipe'], mc['X'], mc['y'], mc['s'],
            mc['cv'], mc['class_names'],
            calibrate_data=mc['calibrate'],
            undersample_train=mc['undersample'],
            quant_dtype='int8'
        )
        dt = time.time() - t0
        acc_diff_8 = res_i8['accuracy'] - res_f32['accuracy']
        logger.info(f"    Accuracy:  {res_i8['accuracy']:.4f} ({acc_diff_8:+.4f})")
        logger.info(f"    F1 Macro:  {res_i8['f1_macro']:.4f}")
        logger.info(f"    Bal. Acc:  {res_i8['balanced_accuracy']:.4f}")
        logger.info(f"    CM: {res_i8['confusion_matrix']}")
        logger.info(f"    Time: {dt:.1f}s")
        model_results['int8'] = res_i8

        # --- Model Profile (train on full data for profiling) ---
        logger.info(f"\n  [Profile] Training on full data for size/latency...")
        X_full, y_full, s_full = mc['X'], mc['y'], mc['s']
        if mc['calibrate']:
            X_full, cal_mask = calibrate_features(X_full, s_full, n_calib=14)
            X_full = X_full[cal_mask]
            y_full = mc['y'][cal_mask]
            s_full = s_full[cal_mask]
        if mc['undersample']:
            X_full, y_full, s_full = undersample_by_subject(X_full, y_full, s_full)

        full_pipe = clone(mc['pipe'])
        full_pipe.fit(X_full, y_full)
        trained_model = full_pipe.named_steps['model']

        profile = get_model_profile(trained_model, mc['model_type'])
        logger.info(f"    Trees: {profile.get('n_trees', 'N/A')}")
        logger.info(f"    Total nodes: {profile.get('total_nodes', 'N/A')}")
        logger.info(f"    Total leaves: {profile.get('total_leaves', 'N/A')}")
        logger.info(f"    Estimated C size: {profile['estimated_c_size_kb']:.1f} KB")

        fits_esp32 = profile['estimated_c_size_bytes'] <= 200 * 1024
        logger.info(f"    Fits ESP32 (<=200KB): {'YES' if fits_esp32 else 'NO'}")
        model_results['profile'] = profile

        # --- Latency Benchmark ---
        logger.info(f"\n  [Latency] Benchmarking inference (1000 iterations)...")
        X_scaled = full_pipe.named_steps['scaler'].transform(X_full[:100])
        latency = benchmark_latency(full_pipe, X_full[:100], n_iter=1000)
        logger.info(f"    Mean:   {latency['mean_ms']:.3f} ms")
        logger.info(f"    Median: {latency['median_ms']:.3f} ms")
        logger.info(f"    P99:    {latency['p99_ms']:.3f} ms")
        logger.info(f"    Est. ESP32-S3: {latency['estimated_esp32_ms']:.1f} ms")

        # Check real-time feasibility (must classify within 4-second window)
        realtime = latency['estimated_esp32_ms'] < 4000
        logger.info(f"    Real-time feasible (<4s): {'YES' if realtime else 'NO'}")
        model_results['latency'] = latency

        # --- Scaler Profile ---
        scaler = full_pipe.named_steps['scaler']
        scaler_bytes = len(scaler.mean_) * 4 * 2  # means + stds, float32
        logger.info(f"\n  [Scaler] StandardScaler: {len(scaler.mean_)} features")
        logger.info(f"    Size: {scaler_bytes} bytes ({scaler_bytes/1024:.1f} KB)")
        model_results['scaler_bytes'] = scaler_bytes

        # Total deployment size
        total_bytes = profile['estimated_c_size_bytes'] + scaler_bytes
        logger.info(f"\n  [TOTAL] Deployment size: {total_bytes/1024:.1f} KB")
        model_results['total_deployment_kb'] = round(total_bytes / 1024, 2)

        # Save model for later C export
        model_path = f"results/edge_deployment/{mc['short']}_final.joblib"
        joblib.dump(full_pipe, model_path)
        logger.info(f"  Saved: {model_path}")

        all_results[mc['short']] = model_results

    # =================================================================
    # GRAND COMPARISON TABLE
    # =================================================================
    logger.info(f"\n\n{'='*100}")
    logger.info("GRAND COMPARISON: EDGE DEPLOYMENT PROFILING")
    logger.info(f"{'='*100}")

    header = (f"  {'Model':<42} {'float32':<10} {'int16':<10} {'int8':<10} "
              f"{'Trees':<8} {'Nodes':<8} {'C Size':<10} {'ESP32 ms':<10} {'Fit?'}")
    logger.info(f"\n{header}")
    logger.info(f"  {'-'*115}")

    for mc in models_config:
        r = all_results[mc['short']]
        p = r['profile']
        logger.info(
            f"  {mc['name']:<42} "
            f"{r['float32']['accuracy']:.4f}     "
            f"{r['int16']['accuracy']:.4f}     "
            f"{r['int8']['accuracy']:.4f}     "
            f"{p.get('n_trees','?'):<8} "
            f"{p.get('total_nodes','?'):<8} "
            f"{p['estimated_c_size_kb']:.1f} KB    "
            f"{r['latency']['estimated_esp32_ms']:.1f} ms    "
            f"{'YES' if p['estimated_c_size_bytes'] <= 200*1024 else 'NO'}"
        )

    logger.info(f"\n  Quantization Impact Summary:")
    logger.info(f"  {'Model':<42} {'f32->i16':<12} {'f32->i8':<12}")
    logger.info(f"  {'-'*66}")
    for mc in models_config:
        r = all_results[mc['short']]
        d16 = r['int16']['accuracy'] - r['float32']['accuracy']
        d8 = r['int8']['accuracy'] - r['float32']['accuracy']
        logger.info(f"  {mc['name']:<42} {d16:+.4f}       {d8:+.4f}")

    total_time = time.time() - total_start
    logger.info(f"\n  Total time: {total_time:.0f}s ({total_time/60:.1f} min)")

    results_path = 'results/reports/phase6_edge_profiling.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"  Results saved to {results_path}")


if __name__ == "__main__":
    main()
