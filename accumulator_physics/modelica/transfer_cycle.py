"""Cross-circuit transfer with compound faults, full 60 s cycles (simulation).
Train on circuit A only (all labels). Targets B/C/D: no fault labels.
  ML stats        RF on segment statistics of PS1/PS2/FS1 + oil temperature
  physics/spec    spec-normalised physical quantities, class map = nearest class median learned on A:
                    accumulator: precharge p0 [bar] from the charging ramp (target nominal V0, measured Q_eff=FS1 at load), gas temp -> 20 C
                    pump: internal leakage fraction 1 - Q_eff/Q_nom, viscosity-corrected with the oil's nu(T) (oil spec)
                    valve: V10 opening delay = t(PS2 > 50 bar) - commanded time 9.32 s
  physics+normal  + k=5 healthy target cycles (only 6 per circuit exist): p0 scale, leakage offset, delay offset (1 parameter each)
  in-circuit CV   RF with the target's own labels (5-fold), reference"""
import os
import numpy as np, sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import estimate_p0
D = os.environ.get("HYD_SIM_DIR", ".")
z = np.load(D + "\\" + (sys.argv[1] if len(sys.argv) > 1 else "sim_cycle_data.npz"))
PS1, PS2, FS1 = z["PS1"].astype(float), z["PS2"].astype(float), z["FS1"].astype(float)
c, a, v, pl, T, V0, Q = (z[k] for k in ["c", "a", "v", "pl", "T", "V0", "Q"])
NU = {36.0: 38.0, 45.0: 26.0, 56.0: 18.0}
# ---- ML features: segment statistics
seg = [(0, 9.3), (9.3, 11), (11, 19), (19, 29), (29, 39), (39, 49), (49, 60)]
def stats(x, fs):
    f = [x.mean(1), x.std(1), x.min(1), x.max(1)]
    for s, e in seg: w = x[:, int(s * fs):int(e * fs)]; f += [w.mean(1), w.std(1)]
    return np.c_[tuple(f)]
X = np.c_[stats(PS1, 100), stats(PS2, 100), stats(FS1, 10), T]
# ---- physics features
Qeff = FS1[:, 300:380].mean(1)
p0T = np.array([estimate_p0(PS1[i, :250], Q_lpm=Qeff[i], V0_L=V0[i]) for i in range(len(PS1))])
P0 = (p0T + 1) * 293.15 / (T + 273.15) - 1
LEAK = (1 - Qeff / Q) * np.array([NU[t] / NU[36.0] for t in T])
after = PS2[:, 900:] > 50; DELAY = 9.0 + np.argmax(after, 1) / 100 - 9.32
healthy = (a == 130) & (v == 100) & (pl == 0)
comps = {"accumulator": (a, P0, "scale"), "pump": (pl, LEAK, "offset"), "valve": (v, DELAY, "offset")}
src = c == "A_ZeMA"
print("physical quantities, median per class (source A | B | C | D):")
for nm, (lab, q, _) in comps.items():
    for cn in np.unique(c):
        m = c == cn; print(f"  {nm:11s} {cn:13s}", " ".join(f"{k}:{np.median(q[m & (lab == k)]):8.3f}" for k in np.unique(lab)))
rows = []
for nm, (lab, q, mode) in comps.items():
    cls = np.unique(lab); med = np.array([np.median(q[src & (lab == k)]) for k in cls])
    near = lambda x: cls[np.argmin(np.abs(x[:, None] - med[None]), 1)]
    href = np.median(q[src & healthy])
    rf = RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(X[src], lab[src])
    for cn in np.unique(c):
        if cn == "A_ZeMA": continue
        t = c == cn
        r_ml = np.mean(rf.predict(X[t]) == lab[t])
        r_ph = np.mean(near(q[t]) == lab[t])
        rs = []
        for r in range(20):
            h = np.random.default_rng(r).choice(np.flatnonzero(t & healthy), 5, replace=False)
            te = np.setdiff1d(np.flatnonzero(t), h); hq = np.median(q[h])
            qq = q[te] * href / hq if mode == "scale" else q[te] - hq + href
            rs.append(np.mean(near(qq) == lab[te]))
        r_in = np.mean(cross_val_predict(RandomForestClassifier(300, n_jobs=-1, random_state=0), X[t], lab[t],
                                         cv=StratifiedKFold(5, shuffle=True, random_state=0)) == lab[t])
        rows.append((nm, cn, r_ml, r_ph, np.mean(rs), r_in))
    print(f"  (source A, physics map on itself, {nm}: {np.mean(near(q[src]) == lab[src]):.3f}; chance {1 / len(cls):.3f})")
print(f"\n{'component':11s} {'target':13s} {'ML stats':>8s} {'physics/spec':>12s} {'phys+normal':>11s} {'in-circuit':>10s}")
for r in rows: print(f"{r[0]:11s} {r[1]:13s} {r[2]:8.3f} {r[3]:12.3f} {r[4]:11.3f} {r[5]:10.3f}")
