"""Step 4: cross-circuit transfer (simulation). Train on source circuit A (ZeMA twin, all labels).
Target circuits B/C/D (same structure, different accumulator volume / pump flow / make): NO target fault labels.
Methods
  ML raw        RF on the 150-sample ramp (+ oil temperature), trained on A
  physics/spec  p0 estimator using the TARGET's nominal specs (V0, Q) + gas-temperature correction, bar->class map from A
  physics+normal same, plus k=10 healthy (130 bar) target cycles to rescale the estimate (1 parameter)
  in-circuit    upper bound: 5-fold CV inside the target circuit with its own labels"""
import os
import numpy as np, sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import estimate_p0
D = os.environ.get("HYD_SIM_DIR", ".")
z = np.load(D + r"\sim_cycles.npz"); P, c, a, T, V0, Q = z["P"], z["c"], z["a"], z["T"], z["V0"], z["Q"]
classes = np.array([90, 100, 115, 130])
p0T = np.array([estimate_p0(P[i], Q_lpm=Q[i], V0_L=V0[i]) for i in range(len(P))])
p020 = (p0T + 1) * 293.15 / (T + 273.15) - 1
src = c == "A_ZeMA"
med = np.array([np.median(p020[src & (a == k)]) for k in classes])
near = lambda v, m: classes[np.argmin(np.abs(v[:, None] - m[None]), 1)]
X = np.c_[P, T]
rf = RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(X[src], a[src])
print("median p0_hat(20C) per class [bar] (90/100/115/130):")
for cn in np.unique(c):
    m = c == cn; print(f"  {cn:13s} " + " / ".join(f"{np.median(p020[m & (a == k)]):6.1f}" for k in classes))
print(f"\n{'target':13s} {'ML raw':>7s} {'physics/spec':>13s} {'phys+normal(k=10)':>18s} {'in-circuit CV':>14s}")
for cn in np.unique(c):
    if cn == "A_ZeMA": continue
    t = c == cn; acc = lambda p: np.mean(p == a[t])
    a_ml = acc(rf.predict(X[t]))
    a_ph = acc(near(p020[t], med))
    rs = []
    for r in range(20):
        rng = np.random.default_rng(r); h = rng.choice(np.flatnonzero(t & (a == 130)), 10, replace=False)
        te = np.setdiff1d(np.flatnonzero(t), h); s = med[3] / np.median(p020[h])
        rs.append(np.mean(near(p020[te] * s, med) == a[te]))
    a_in = np.mean(cross_val_predict(RandomForestClassifier(300, n_jobs=-1, random_state=0), X[t], a[t],
                                     cv=StratifiedKFold(5, shuffle=True, random_state=0)) == a[t])
    print(f"{cn:13s} {a_ml:7.3f} {a_ph:13.3f} {np.mean(rs):18.3f} {a_in:14.3f}")
print(f"\n(source A, physics map on itself: {np.mean(near(p020[src], med) == a[src]):.3f})")
