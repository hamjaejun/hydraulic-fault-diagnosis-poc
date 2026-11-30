"""Sanity checks for sim_v1.npz
 1. integrity (NaN, ranges), label balance
 2. does each fault leave its physical signature? spec-aware physics features vs true severity, all circuits
    - accumulator: gas-law precharge inversion with the circuit's own V0 and Q (window 0.82-0.97 of relief)
    - pump: leak fraction 1 - FS1(30-38 s) / Q
    - valve: PS2 rise delay after the V10 command
 3. circuit 0 (ZeMA catalogue spec) vs real ZeMA: same features, healthy and per class
 4. learnability across circuits: leave-circuits-out (5 folds of circuits) regression of severity from the 3 features
Real ZeMA data (hyd.npz) is read from HYD_DATA_DIR."""
import os, sys, json, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
sys.stdout.reconfigure(encoding="utf-8")
FN = sys.argv[1] if len(sys.argv) > 1 else "sim_v1.npz"; S = np.load(FN); N = len(S["PS1"]); spec = json.loads(str(S["circuit_spec_json"])); cid = S["circuit_id"]
print(f"cycles {N}, circuits {len(spec)}, NaN: PS1 {np.isnan(S['PS1']).sum()} PS2 {np.isnan(S['PS2']).sum()} FS1 {np.isnan(S['FS1']).sum()}")
for k in ["acc_fault", "pump_fault", "valve_fault", "warmup"]:
    print(f"  {k}: {S['lab_' + k].mean():.2f}", end="")
nf = S["lab_acc_fault"].astype(int) + S["lab_pump_fault"] + S["lab_valve_fault"]
print("\n  faults per cycle 0/1/2/3:", np.bincount(nf.astype(int), minlength=4))
print(f"  PS1 range {S['PS1'].min():.1f}..{S['PS1'].max():.1f}  FS1 30-38 s range {S['FS1'][:, 300:380].mean(1).min():.2f}..{S['FS1'][:, 300:380].mean(1).max():.2f}")


def feats(PS1, PS2, FS1, Q, V0, relief, T):
    n = 1.4; t = np.arange(150) / 100; out = np.full((len(PS1), 3), np.nan)
    for i in range(len(PS1)):
        P = PS1[i, :150] + 1.0; lo, hi = 0.82 * relief[i] + 1, 0.97 * relief[i] + 1
        k = np.flatnonzero((P >= lo) & (P <= hi))
        if len(k) >= 8:
            k = k[k <= k[0] + (np.argmax(P[k[0]:] >= hi) if np.any(P[k[0]:] >= hi) else 150)]
            X = P[k[0]] ** (-1 / n) - P[k] ** (-1 / n); s = np.polyfit(t[k] - t[k[0]], X, 1)[0]
            out[i, 0] = (((Q[i] / 60) / (V0[i] * s)) ** n) * 293.15 / (T[i] + 273.15) - 1
    out[:, 1] = 1 - FS1[:, 300:380].mean(1) / Q
    out[:, 2] = np.argmax(PS2[:, 900:] > 0.25 * PS2[:, 1100:1800].mean(1, keepdims=True), 1) / 100 + 9.0 - 9.32
    return out


Q = S["spec_Q_nom_lpm"] if "spec_Q_nom_lpm" in S else S["par_Q_lpm"]; V0 = S["spec_V0_nom_L"] if "spec_V0_nom_L" in S else S["par_V0_L"]   # engineer-known catalogue values
relief = S["par_p_relief_bar"]; T = S["lab_oil_T"]
F = feats(S["PS1"], S["PS2"], S["FS1"], Q, V0, relief, T)
p0nom = np.array([spec[c]["p0_nom"] for c in cid])
F_acc = F[:, 0] / p0nom                       # estimated precharge ratio (spec-normalised)
targets = {"accumulator ratio": (F_acc, S["lab_acc_ratio"]), "pump leak d [mm]": (F[:, 1], S["lab_pump_leak_d_mm"]),
           "valve c [%]": (F[:, 2], S["lab_valve_c"])}
print("\n2. physical signature (Spearman rank correlation of feature vs true severity; per-circuit median and min)")
from scipy.stats import spearmanr
for name, (x, y) in targets.items():
    rs = [spearmanr(x[cid == c], y[cid == c], nan_policy="omit")[0] for c in range(len(spec))]
    print(f"  {name:18s} all {spearmanr(x, y, nan_policy='omit')[0]:+.2f}   per circuit median {np.nanmedian(rs):+.2f} min {np.nanmin(rs):+.2f}   NaN features {np.isnan(x).mean():.3f}")

print("\n3. circuit 0 (ZeMA catalogue spec) vs real ZeMA (same feature code; healthy = no fault)")
D = os.environ.get("HYD_DATA_DIR", "data")
d = np.load(os.path.join(D, "hyd.npz")); y = d["profile"]
Tr = d["TS1"][:, :2].mean(1)
Fr = feats(d["PS1"].astype(float), d["PS2"].astype(float), d["FS1"].astype(float), np.full(len(y), 7.5), np.full(len(y), 0.6), np.full(len(y), 191.5), Tr)
hr = (y[:, 3] == 130) & (y[:, 1] == 100) & (y[:, 2] == 0) & (np.arange(len(y)) > 332)     # thermally stable healthy
m0 = (cid == 0); h0 = m0 & ~S["lab_acc_fault"] & ~S["lab_pump_fault"] & ~S["lab_valve_fault"]
for j, nm in enumerate(["p0 est [bar]", "leak fraction", "V10 delay [s]"]):
    print(f"  {nm:14s} healthy: real median {np.nanmedian(Fr[hr, j]):7.3f} [IQR {np.nanpercentile(Fr[hr, j], 25):.3f}, {np.nanpercentile(Fr[hr, j], 75):.3f}]"
          f"   sim c0 median {np.nanmedian(F[h0, j]):7.3f} [IQR {np.nanpercentile(F[h0, j], 25):.3f}, {np.nanpercentile(F[h0, j], 75):.3f}]  (n sim {h0.sum()})")
print("  real p0 est per class (stable runs, cycles > 332):", {a: round(float(np.nanmedian(Fr[(y[:, 3] == a) & (np.arange(len(y)) > 332), 0])), 1) for a in [90, 100, 115, 130]})
r0 = S["lab_acc_ratio"][m0]
print("  sim c0 p0 est per true ratio bin:", {f"{lo:.2f}-{hi:.2f}": round(float(np.nanmedian(F[m0, 0][(r0 >= lo) & (r0 < hi)])), 1)
                                              for lo, hi in [(0.6, 0.72), (0.72, 0.84), (0.84, 0.96), (0.96, 1.1)]})
print("  real leak fraction per pump class:", {p: round(float(np.median(Fr[y[:, 2] == p, 1])), 3) for p in [0, 1, 2]},
      " sim c0 by d:", {f"{lo}-{hi}": round(float(np.median(F[m0, 1][(S['lab_pump_leak_d_mm'][m0] >= lo) & (S['lab_pump_leak_d_mm'][m0] < hi)])), 3)
                        for lo, hi in [(0, 0.01), (0.1, 0.2), (0.2, 0.31)]})
print("  real V10 delay per valve class:", {v: round(float(np.median(Fr[y[:, 1] == v, 2])), 3) for v in [100, 90, 80, 73]},
      " sim c0 by c:", {f"{lo}-{hi}": round(float(np.median(F[m0, 2][(S['lab_valve_c'][m0] >= lo) & (S['lab_valve_c'][m0] < hi)])), 3)
                        for lo, hi in [(99, 101), (88, 99), (78, 88), (70, 78)]})

print("\n4. leave-circuits-out regression of severity from the 3 physics features (+ spec: Q, V0, relief, p0_nom, T)")
X = np.c_[np.nan_to_num(F, nan=-1), F_acc, Q, V0, relief, p0nom, T]
# (b) + normal-data calibration (method step 2, simplest form): per circuit, 20 healthy cycles define the reference;
#     features become ratio / difference to that reference. Those 20 cycles are removed from scoring.
healthy = ~S["lab_acc_fault"] & ~S["lab_pump_fault"] & ~S["lab_valve_fault"]
rng = np.random.default_rng(0); ref = np.zeros(N, bool); Fc = np.full_like(F, np.nan)
for c in range(len(spec)):
    k = np.flatnonzero((cid == c) & healthy); r = rng.choice(k, min(20, len(k)), replace=False); ref[r] = True
    m = cid == c
    Fc[m, 0] = F[m, 0] / np.nanmedian(F[r, 0]); Fc[m, 1] = F[m, 1] - np.nanmedian(F[r, 1]); Fc[m, 2] = F[m, 2] - np.nanmedian(F[r, 2])
print(f"  (healthy reference cycles per circuit: median {np.median([(ref & (cid == c)).sum() for c in range(len(spec))]):.0f})")
Xc = np.c_[np.nan_to_num(Fc, nan=-1), Q, V0, relief, p0nom, T]
folds = np.arange(len(spec)) % 5
tg = [("acc ratio", S["lab_acc_ratio"]), ("pump leak d", S["lab_pump_leak_d_mm"]), ("valve c", S["lab_valve_c"])]
if "lab_valve_s" in S: tg.append(("valve s", S["lab_valve_s"]))
for name, yv in tg:
    row = []
    for XX in (X, Xc):
        pr = np.zeros(N)
        for f in range(5):
            te = np.isin(cid, np.flatnonzero(folds == f)); m = RandomForestRegressor(200, n_jobs=-1, random_state=0).fit(XX[~te & ~ref], yv[~te & ~ref]); pr[te] = m.predict(XX[te])
        row.append((r2_score(yv[~ref], pr[~ref]), mean_absolute_error(yv[~ref], pr[~ref])))
    print(f"  {name:12s} spec only: R2 {row[0][0]:6.3f} MAE {row[0][1]:.3f}   + normal-data calibration: R2 {row[1][0]:6.3f} MAE {row[1][1]:.3f}")
