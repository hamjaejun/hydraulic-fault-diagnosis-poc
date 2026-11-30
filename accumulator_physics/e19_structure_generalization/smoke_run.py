"""Quick code check of run_v3.py on a small subset (CPU): one GB fit per component, one short GNN / NodeMLP fit, ZeMA scoring.
Not a result -- only verifies that every code path runs."""
import sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_v3 as R
D = R.load(os.path.join(HERE, "feats_v3.npz"))
rng = np.random.default_rng(0); keep = np.sort(rng.choice(len(D["Y"]), 3000, replace=False))
S = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(D["Y"]) else v) for k, v in D.items()}
R.GB_GRID = R.GB_GRID[:1]; R.NN_GRID = R.NN_GRID[:1]
orig = R.train_gnn
R.train_gnn = lambda *a, **k: orig(*a, **{**k, "epochs": 2})
out = R.run_split(S, "family", ["GB", "GNN"], [0])
print({k: {c: round(v["R2"], 3) for c, v in r["res"].items() if c in R.COMP} for k, r in out.items()})
Z = np.load(os.path.join(HERE, "feats_zema.npz"))
zo = R.run_zema(S, Z, ["GB", "NodeMLP"], [0])
print(len(zo), "ZeMA entries; example", list(zo)[0], {k: round(v, 3) for k, v in zo[list(zo)[0]]["all"].items() if k != "per_class"})
