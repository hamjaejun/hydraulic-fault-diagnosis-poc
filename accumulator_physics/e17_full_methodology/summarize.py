"""Print compact tables from tabular_results.json and nn_results.json (if present)."""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
C = ["pump", "accumulator", "valve", "cooler"]
R = json.load(open("tabular_results.json"))
print("CLASSICAL LADDER  (sim: R2 on held-out circuits | ZeMA accuracy, pooled reference | ZeMA accuracy, per-condition reference)")
print(f"{'features':8s} {'adapt':7s} {'model':5s} | {'pump':>6s} {'acc':>6s} {'valve':>6s} {'cool':>6s} | {'pump':>5s} {'acc':>5s} {'valve':>5s} {'cool':>5s} | {'pump':>5s} {'acc':>5s} {'valve':>5s}")
for feat in ["stats", "physics", "both"]:
    for ad in ["none", "aligned"]:
        for fam in ["Ridge", "RF", "GB"]:
            k = f"{feat}|{ad}|{fam}"
            sim = " ".join(f"{R['sim'][f'{k}|{c}']['R2']:6.2f}" for c in C)
            var = "pooled" if ad == "aligned" else "none"
            zp = " ".join(f"{R['zema'][f'{k}|{c}|{var}']['all']['acc']:5.2f}" for c in C)
            zc = " ".join(f"{R['zema'][f'{k}|{c}|per-condition']['all']['acc']:5.2f}" if ad == "aligned" else "  -  " for c in C[:3])
            print(f"{feat:8s} {ad:7s} {fam:5s} | {sim} | {zp} | {zc}")
if R.get("ablation_nref"):
    print("\nZeMA healthy reference count (physics, aligned, pooled):")
    for c, v in R["ablation_nref"].items(): print(f"  {c:11s} {v['family']:5s} " + "  ".join(f"k={k}: {a[0]:.3f}±{a[1]:.3f}" for k, a in v["acc"].items()))
if os.path.exists("nn_results.json"):
    N = json.load(open("nn_results.json"))
    print("\nDEEP LADDER  sim R2 (held-out circuits)")
    for k, v in N["sim"].items(): print(f"  {k:24s} " + " ".join(f"{c} {x:.3f}" for c, x in v.items()))
    print("ZeMA accuracy")
    for k, v in N["zema"].items(): print(f"  {k:48s} acc {v['all']['acc']:.3f}  F1 {v['all']['macroF1']:.3f}  rho {v['all']['spearman']:+.2f}  AUC {v['all']['detect_AUC']:.3f}  stable acc {v['stable']['acc']:.3f}")
    if N.get("gnn_lotopo"):
        print("leave-one-topology-out R2")
        for k, v in N["gnn_lotopo"].items(): print(f"  {k:24s} " + " ".join(f"{c} {x:.3f}" for c, x in v.items()))
