import json

with open('results/reports/phase4b_dual_results.json', 'r') as f:
    d = json.load(f)

for cls, results in d.items():
    print(f"\n{'='*60}")
    print(f"  {cls.upper()}")
    print(f"{'='*60}")
    
    sorted_models = sorted(results.items(), key=lambda x: x[1]['accuracy_mean'], reverse=True)
    
    print(f"  {'Model':<20} {'Accuracy':<22} {'F1 (macro)':<15} {'Type'}")
    print(f"  {'-'*70}")
    
    for name, res in sorted_models:
        acc = f"{res['accuracy_mean']:.4f} +/- {res['accuracy_std']:.4f}"
        f1 = f"{res['f1_macro_mean']:.4f}"
        mtype = res.get('type', 'N/A')
        print(f"  {name:<20} {acc:<22} {f1:<15} {mtype}")
    
    # Print confusion matrix for top model
    best_name, best = sorted_models[0]
    if 'confusion_matrix' in best:
        print(f"\n  Confusion Matrix ({best_name}):")
        cm = best['confusion_matrix']
        for row in cm:
            print(f"    {row}")

# Comparison with unified
print(f"\n{'='*60}")
print("  COMPARISON: UNIFIED vs DUAL")
print(f"{'='*60}")

with open('results/reports/phase4_results.json', 'r') as f:
    unified = json.load(f)

best_unified = max(unified.items(), key=lambda x: x[1]['accuracy_mean'])
print(f"  Unified 3-class best: {best_unified[0]} = {best_unified[1]['accuracy_mean']:.4f}")

for cls, results in d.items():
    best = max(results.items(), key=lambda x: x[1]['accuracy_mean'])
    print(f"  Dual {cls} best: {best[0]} = {best[1]['accuracy_mean']:.4f}")
