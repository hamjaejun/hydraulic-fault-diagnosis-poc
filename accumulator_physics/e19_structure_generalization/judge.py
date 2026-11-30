"""Judge pre-registered predictions P1-P4 (명세.md) from the per-job outputs (jobs/) and results_*.json.
Rule (명세.md): a difference counts when it is larger than the (seed x fold) standard deviation. Applied as: per (seed, fold) unit
compute the R2 difference of the two models on that held-out fold (paired); "difference" if |mean| > std of the paired
differences. ZeMA (P4) has no folds: units = 3 seeds, main metric Macro-F1 (also Spearman, detection AUC)."""
import os, sys, json, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import run_v3 as R, run_par as P
from sklearn.metrics import r2_score
D = R.load(os.path.join(HERE, "feats_v3.npz")); scored = ~D["ref"]
MODELS, SEEDS, COMP = ["GB", "GNN", "NodeMLP"], [0, 1, 2], list(R.COMP)


def fold_r2(split):
    """r2[model][comp] -> array over (seed, fold) units, same order for every model"""
    out = {m: {c: [] for c in COMP} for m in MODELS}; units = []
    for s in SEEDS:
        for k, tr, te, _ in P.folds_of(D, split, s):
            units.append((s, k))
            for m in MODELS:
                o = pickle.load(open(P.job_path("main", split, m, s, k), "rb"))
                for c, ty in R.COMP.items():
                    sel = (D["types"][o["te"]] == ty) & scored[o["te"]][:, None] & ~np.isnan(D["Y"][o["te"]])
                    out[m][c].append(r2_score(D["Y"][o["te"]][sel], o["pred"][sel]))
    return {m: {c: np.array(v) for c, v in d.items()} for m, d in out.items()}, units


def paired(a, b):
    d = a - b; mu, sd = d.mean(), d.std(ddof=1)
    return mu, sd, ("A>B" if mu > sd else "A<B" if -mu > sd else "~")


rep = {}
for split in ["circuit", "family"]:
    r2, units = fold_r2(split); rep[split] = {}
    print(f"\n=== {split}: pooled R2 (mean over 3 seeds, all held-out graphs)")
    pooled = json.load(open(os.path.join(HERE, "results_main.json")))[split]
    for m in MODELS:
        v = {c: np.mean([pooled[f"{m}|seed{s}"]["res"][c]["R2"] for s in SEEDS]) for c in COMP}
        print(f"  {m:8s} " + "  ".join(f"{c} {v[c]:.3f}" for c in COMP)); rep[split][m] = v
    print(f"  per-fold R2 mean +- std over {len(units)} (seed, fold) units")
    for m in MODELS: print(f"  {m:8s} " + "  ".join(f"{c} {r2[m][c].mean():.3f}+-{r2[m][c].std(ddof=1):.3f}" for c in COMP))
    for a, b in [("GNN", "GB"), ("GNN", "NodeMLP")]:
        print(f"  paired {a} - {b}: " + "  ".join(f"{c} {paired(r2[a][c], r2[b][c])[0]:+.3f} (sd {paired(r2[a][c], r2[b][c])[1]:.3f}) {paired(r2[a][c], r2[b][c])[2]}" for c in COMP))
    rep[split]["paired"] = {f"{a}-{b}": {c: paired(r2[a][c], r2[b][c]) for c in COMP} for a, b in [("GNN", "GB"), ("GNN", "NodeMLP")]}
    if split == "family":
        print("  per held-out family group (mean over seeds), R2 GB / GNN / NodeMLP")
        for g in sorted(pooled["GB|seed0"]["res"]["per_group"]):
            row = []
            for c in COMP:
                vals = [np.mean([pooled[f"{m}|seed{s}"]["res"]["per_group"][g].get(c, {"R2": np.nan})["R2"] for s in SEEDS]) for m in MODELS]
                row.append(f"{c[:4]} " + "/".join(f"{x:.2f}" for x in vals))
            print(f"   group {g}: " + "  ".join(row))

print("\n=== ZeMA (mean over 3 seeds; Macro-F1 / Spearman / AUC, all cycles)")
Zm = json.load(open(os.path.join(HERE, "results_main.json")))["zema"]; Zn = json.load(open(os.path.join(HERE, "results_nofid.json")))["zema"]
for var in ["pooled", "per-condition"]:
    print(f" alignment {var}")
    for m in MODELS:
        row = []
        for c in COMP:
            k = [f"{m}|seed{s}|{var}|{c}" for s in SEEDS]
            if k[0] not in Zm: continue
            f = lambda Z, key: np.array([Z[x]["all"][key] for x in k])
            fm, fn = f(Zm, "macroF1"), f(Zn, "macroF1"); mu, sd, v = paired(fm, fn)
            row.append(f"{c[:4]} F1 {fm.mean():.2f} (nofid {fn.mean():.2f}, diff {mu:+.2f} sd {sd:.2f} {v}) rho {f(Zm, 'spearman').mean():.2f}/{f(Zn, 'spearman').mean():.2f} AUC {f(Zm, 'detect_AUC').mean():.2f}/{f(Zn, 'detect_AUC').mean():.2f}")
        print(f"  {m:8s}\n    " + "\n    ".join(row))
