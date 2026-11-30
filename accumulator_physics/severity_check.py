"""[4] diagnosis: why the physics regression collapsed. Per-fold errors, feature ranges per condition, and the
physically motivated input sets (p0 only / p0 + T). Same split and alpha selection as course_pipeline.py. Run from 00_공통데이터."""
import numpy as np, warnings
from feat import impute_from_train
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
warnings.filterwarnings("ignore")
f = np.load("feats.npz"); h = np.load("p0.npz"); d = np.load("hyd.npz"); y = f["y"]
cool, acc = y[:, 0], y[:, 3]
T = d["TS1"][:, :2].mean(1)
P0 = h["p0_n1.4_Qnom_20C"]
LEAK = 1 - d["FS1"][:, 300:380].mean(1) / 7.5
DELAY = 9.0 + np.argmax(d["PS2"][:, 900:] > 50, 1) / 100 - 9.32
print("feature median [5th-95th pct] per cooler condition")
for c in [3, 20, 100]:
    m = cool == c
    print(f"  cooler {c:3d}: " + "  ".join(f"{n} {np.median(v[m]):.3f} [{np.percentile(v[m], 5):.3f}, {np.percentile(v[m], 95):.3f}]"
                                         for n, v in [("p0", P0), ("leak", LEAK), ("delay", DELAY), ("T", T)]))
sets = {"p0 only": np.c_[P0], "p0 + T": np.c_[P0, T], "p0 + T + delay": np.c_[P0, T, DELAY], "all physics (with leak)": np.c_[P0, LEAK, DELAY, T]}
models = [("Linear", lambda a: LinearRegression(), [None]), ("Ridge", lambda a: Ridge(alpha=a), [0.01, 0.1, 1, 10, 100]),
          ("Lasso", lambda a: Lasso(alpha=a, max_iter=20000), [0.01, 0.1, 0.3, 1, 3]),
          ("ElasticNet", lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000), [0.01, 0.1, 0.3, 1, 3])]
print(f"\n{'inputs':26s} {'model':10s} {'R2':>6s} {'MAE':>6s} {'RMSE':>6s}   per held-out cooler MAE (3/20/100)   acc (nearest class)")
classes = np.array([90, 100, 115, 130])
for sn, X in sets.items():
    for mn, mk, grid in models:
        rows = []
        for c in [3, 20, 100]:
            src = np.flatnonzero(cool != c); te = np.flatnonzero(cool == c)
            tr, va = train_test_split(src, test_size=0.25, random_state=0, stratify=acc[src])
            Xfold = impute_from_train(X, tr)
            sc = StandardScaler().fit(Xfold[tr]); best = None
            for a in grid:
                m = mk(a).fit(sc.transform(Xfold[tr]), acc[tr]); s = mean_absolute_error(acc[va], m.predict(sc.transform(Xfold[va])))
                if best is None or s < best[0]: best = (s, m)
            p = best[1].predict(sc.transform(Xfold[te]))
            rows.append((r2_score(acc[te], p), mean_absolute_error(acc[te], p), np.sqrt(mean_squared_error(acc[te], p)),
                         np.mean(classes[np.argmin(np.abs(p[:, None] - classes[None]), 1)] == acc[te])))
        r = np.array(rows)
        print(f"{sn:26s} {mn:10s} {r[:, 0].mean():6.2f} {r[:, 1].mean():6.2f} {r[:, 2].mean():6.2f}   " +
              " / ".join(f"{v:5.1f}" for v in r[:, 1]) + f"      {r[:, 3].mean():.3f}")
