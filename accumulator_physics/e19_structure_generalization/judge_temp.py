"""Judge E19b prediction P5 (명세_온도기준.md) and report temp-aligned sim R2 against E19 main.
Rule: paired difference over units ((seed, fold) for sim, 3 seeds for ZeMA); "difference" if |mean| > std of the differences.
ZeMA: temp vs pooled45 (control, same 45 reference cycles) and vs pooled (E19 alignment), common scoring set."""
import os, sys, json, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import run_v3 as R, run_par as P
from sklearn.metrics import r2_score
D = R.load(os.path.join(HERE, "feats_v3.npz")); scored = ~D["ref"]
MODELS, SEEDS, COMP = ["GB", "GNN", "NodeMLP"], [0, 1, 2], list(R.COMP)


def fold_r2(tag, split):
    out = {m: {c: [] for c in COMP} for m in MODELS}
    for s in SEEDS:
        for k, *_ in P.folds_of(D, split, s):
            for m in MODELS:
                o = pickle.load(open(P.job_path(tag, split, m, s, k), "rb"))
                for c, ty in R.COMP.items():
                    sel = (D["types"][o["te"]] == ty) & scored[o["te"]][:, None] & ~np.isnan(D["Y"][o["te"]])
                    out[m][c].append(r2_score(D["Y"][o["te"]][sel], o["pred"][sel]))
    return {m: {c: np.array(v) for c, v in d.items()} for m, d in out.items()}


def paired(a, b):
    d = a - b; mu, sd = d.mean(), d.std(ddof=1)
    return mu, sd, ("A>B" if mu > sd else "A<B" if -mu > sd else "~")


for split in ["circuit", "family"]:
    t, m0 = fold_r2("temp", split), fold_r2("main", split)
    print(f"\n=== sim {split}: per-fold R2 temp vs main (paired over {len(t['GB']['pump'])} units)")
    for m in MODELS:
        print(f"  {m:8s} " + "  ".join(f"{c[:4]} {t[m][c].mean():.3f}/{m0[m][c].mean():.3f} ({paired(t[m][c], m0[m][c])[0]:+.3f} sd {paired(t[m][c], m0[m][c])[1]:.3f} {paired(t[m][c], m0[m][c])[2]})" for c in COMP))

Zz = json.load(open(os.path.join(HERE, "results_mainz.json")))["zema"]; Zt = json.load(open(os.path.join(HERE, "results_temp.json")))["zema"]
Z = {**Zz, **Zt}
for sub in ["all", "stable"]:
    print(f"\n=== ZeMA ({sub} scored cycles), mean over 3 seeds: pooled / pooled45 / temp; paired temp - pooled45 and temp - pooled")
    for metric in ["macroF1", "spearman", "detect_AUC"]:
        print(f" {metric}")
        for m in MODELS:
            row = []
            for c in COMP:
                v = {var: np.array([Z[f"{m}|seed{s}|{var}|{c}"][sub][metric] for s in SEEDS]) for var in ["pooled", "pooled45", "temp"]}
                a, b = paired(v["temp"], v["pooled45"]), paired(v["temp"], v["pooled"])
                row.append(f"{c[:4]} {v['pooled'].mean():.2f}/{v['pooled45'].mean():.2f}/{v['temp'].mean():.2f} "
                           f"[t-p45 {a[0]:+.2f} sd {a[1]:.2f} {a[2]}; t-p {b[0]:+.2f} sd {b[1]:.2f} {b[2]}]")
            print(f"  {m:8s}\n    " + "\n    ".join(row))
