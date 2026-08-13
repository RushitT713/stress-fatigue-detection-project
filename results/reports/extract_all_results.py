import json
import numpy as np

print("=== PHASE 4A: Unified 3-Class (Default HPs) ===")
d = json.load(open('results/reports/phase4_results.json'))
for m, v in sorted(d.items(), key=lambda x: x[1]['accuracy_mean'], reverse=True):
    print(f"  {m:<20} acc={v['accuracy_mean']:.4f} f1={v['f1_macro_mean']:.4f} cm={v['confusion_matrix']}")

print("\n=== PHASE 4B: Dual Models (Default HPs) ===")
d = json.load(open('results/reports/phase4b_dual_results.json'))
for cls, r in d.items():
    print(f"\n  [{cls}]")
    for m, v in sorted(r.items(), key=lambda x: x[1]['accuracy_mean'], reverse=True):
        print(f"    {m:<20} acc={v['accuracy_mean']:.4f} f1={v['f1_macro_mean']:.4f}")

print("\n=== PHASE 4C: Dual Tuned (Optuna) ===")
d = json.load(open('results/reports/phase4c_tuning_results.json'))
for cls, r in d.items():
    print(f"\n  [{cls}]")
    for m, v in r.items():
        print(f"    {m:<25} acc={v['accuracy_mean']:.4f} f1={v['f1_macro_mean']:.4f}")

print("\n=== PHASE 4D: Unified Tuned (Optuna) ===")
d = json.load(open('results/reports/phase4d_unified_tuning_results.json'))
for m, v in d.items():
    print(f"  {m:<25} acc={v['accuracy_mean']:.4f} f1={v['f1_macro_mean']:.4f} cm={v['confusion_matrix']}")

print("\n=== PHASE 5: LOSO-CV Evaluation ===")
d = json.load(open('results/reports/phase5_evaluation_results.json'))
for cls, r in d.items():
    loso = r['loso']
    kf = r['kfold_10']
    print(f"  {cls:<25} 10F={kf['accuracy_mean']:.4f}  LOSO={loso['overall_accuracy']:.4f}  "
          f"LOSO_F1={loso['overall_f1_macro']:.4f}  AUC={loso.get('auc','N/A')}  "
          f"cm={loso['confusion_matrix']}")

print("\n=== PHASE 5B: Normalization Experiment ===")
d = json.load(open('results/reports/phase5b_normalized_results.json'))
for cls, r in d.items():
    raw = r['raw_loso']['overall_accuracy']
    norm = r['normalized_loso']['overall_accuracy']
    print(f"  {cls:<25} raw_LOSO={raw:.4f}  norm_LOSO={norm:.4f}  diff={norm-raw:+.4f}")

print("\n=== DATASET STATS ===")
for name in ['deap', 'sam40', 'seed_vig_raw', 'seed_vig_features', 'unified']:
    X = np.load(f'data/features/{name}_X.npy')
    y = np.load(f'data/features/{name}_y.npy')
    s = np.load(f'data/features/{name}_subjects.npy')
    unique_y, counts_y = np.unique(y, return_counts=True)
    print(f"  {name:<25} samples={X.shape[0]:>6}  features={X.shape[1]:>3}  subjects={len(np.unique(s)):>3}  classes={dict(zip(unique_y.tolist(), counts_y.tolist()))}")

print("\n=== FEATURE NAMES (first 10) ===")
with open('data/features/deap_feature_names.txt') as f:
    names = [l.strip() for l in f.readlines()]
print(f"  Total features: {len(names)}")
print(f"  First 10: {names[:10]}")
print(f"  Last 10: {names[-10:]}")
