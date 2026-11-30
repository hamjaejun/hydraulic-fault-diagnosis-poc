"""Step 2: calibrate the twin on the SOURCE rig (ZeMA, labels allowed): fit Q_eff, polytropic n, line volume
so that the 4 simulated ramps (p0 = 130/115/100/90) match the 4 real mean ramps simultaneously."""
import os
import numpy as np, sys, time, json
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import simulate, estimate_p0
from scipy.optimize import minimize
R = np.loadtxt(os.environ.get("HYD_SIM_DIR", ".") + r"\real_ramp.csv", delimiter=",", skiprows=1)
cols = {130: 1, 115: 2, 100: 3, 90: 4}; win = slice(0, 100)
t0 = time.time(); simulate("timing", p0_bar=130); print(f"one run {time.time() - t0:.2f} s")
hist = []


def loss(x):
    Q, n, Vl = 7.5 * x[0], x[1], 0.5e-3 * x[2]
    if not (0.5 < x[0] < 1.5 and 1.0 <= n <= 1.8 and 0.01 < x[2] < 40): return 1e6
    e = []
    for a, c in cols.items():
        try: _, ps = simulate("fit", p0_bar=a, Q_lpm=Q, n=n, **{"node.V_line": Vl})
        except RuntimeError: return 1e6
        e.append(ps[win] - R[win, c])
    L = float(np.sqrt(np.mean(np.concatenate(e) ** 2))); hist.append((L, Q, n, Vl)); return L


r = minimize(loss, x0=[0.9, 1.4, 2.0], method="Nelder-Mead", options=dict(maxfev=90, xatol=1e-3, fatol=1e-3))
Q, n, Vl = 7.5 * r.x[0], r.x[1], 0.5e-3 * r.x[2]
print(f"fit: RMSE {r.fun:.2f} bar  Q_eff {Q:.2f} L/min  n {n:.3f}  V_line {Vl * 1e3:.2f} L  ({len(hist)} evals)")
print(f"{'p0':>4s} {'RMSE':>6s} {'t_relief sim/real':>18s} {'p0_hat sim':>10s} {'p0_hat real':>11s}")
for a, c in cols.items():
    t, ps = simulate(f"cal_{a}", p0_bar=a, Q_lpm=Q, n=n, **{"node.V_line": Vl}); pr = R[:, c]
    tr = lambda p: t[np.argmax(p >= 190.5)]
    print(f"{a:4d} {np.sqrt(np.mean((ps[win] - pr[win]) ** 2)):6.2f} {tr(ps):9.2f} / {tr(pr):.2f}   {estimate_p0(ps):10.1f} {estimate_p0(pr):11.1f}")
json.dump(dict(Q_eff=Q, n=n, V_line=Vl, rmse=r.fun), open(os.environ.get("HYD_SIM_DIR", ".") + r"\twin_calibration.json", "w"), indent=1)
