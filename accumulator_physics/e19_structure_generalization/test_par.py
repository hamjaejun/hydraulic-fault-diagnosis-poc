"""Code check of run_par.py on a 2,000-graph subset (1 grid point, 1 epoch, separate job folder). Not a result."""
import os, sys, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_par as P, run_v3 as R
P.JOBDIR = os.path.join(HERE, "jobs_test")
if "--sets" in sys.argv:
    P.SETS.clear(); P.SETS.update({k: P.ALL_SETS[k] for k in sys.argv[sys.argv.index("--sets") + 1].split(",")})
R.GB_GRID = R.GB_GRID[:1]; R.NN_GRID = R.NN_GRID[:1]
orig = R.train_gnn; R.train_gnn = lambda *a, **k: orig(*a, **{**k, "epochs": 1})
for tag, s in P.SETS.items():
    D = R.load(os.path.join(HERE, s["feats"])); keep = np.sort(np.random.default_rng(0).choice(len(D["Y"]), 2000, replace=False))
    P._CACHE[s["feats"]] = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(D["Y"]) else v) for k, v in D.items()}
P.MODELS = ["GB", "GNN"]; P.SEEDS = [0]
J = [] if "--merge" in sys.argv else P.all_jobs(); print(len(J), "jobs")
for j in J:
    t = time.time(); P.run_job(*j); print(j, f"{time.time() - t:.0f}s", flush=True)
P.merge()
