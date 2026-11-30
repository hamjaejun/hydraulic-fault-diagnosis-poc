"""Step 2b: physically bounded calibration. Q in [6.5, 7.6] L/min (pump nominal 7.5), V_line in [0.05, 1] L,
n in [1.0, 1.6], effective gas volume V0_eff in [0.3, 1.2] L (diaphragm / real-gas effects). Bounded L-BFGS-B via tanh mapping."""
import os
import numpy as np, sys, json
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import simulate, estimate_p0
from scipy.optimize import minimize
R = np.loadtxt(os.environ.get("HYD_SIM_DIR", ".") + r"\real_ramp.csv", delimiter=",", skiprows=1)
cols = {130: 1, 115: 2, 100: 3, 90: 4}; win = slice(0, 100)
B = np.array([[6.5, 7.6], [1.0, 1.6], [0.05e-3, 1e-3], [0.3, 1.2]])
par = lambda z: B[:, 0] + (B[:, 1] - B[:, 0]) * (np.tanh(z) + 1) / 2


def run(a, x, tag="fit"):
    Q, n, Vl, V0 = x
    return simulate(tag, p0_bar=a, Q_lpm=Q, n=n, V0_L=V0, **{"node.V_line": Vl})


def loss(z):
    x = par(z); e = []
    for a, c in cols.items():
        try: e.append(run(a, x)[1][win] - R[win, c])
        except RuntimeError: return 1e6
    return float(np.sqrt(np.mean(np.concatenate(e) ** 2)))


best = None
for z0 in ([0.5, 0, -0.5, 0], [0.8, -0.8, 0, 0.8], [0.8, 0.8, -1, -0.5]):
    r = minimize(loss, x0=z0, method="Nelder-Mead", options=dict(maxfev=60))
    if best is None or r.fun < best.fun: best = r
x = par(best.x); Q, n, Vl, V0 = x
print(f"bounded fit: RMSE {best.fun:.2f} bar  Q {Q:.2f} L/min  n {n:.3f}  V_line {Vl * 1e3:.2f} L  V0_eff {V0:.2f} L")
print(f"{'p0':>4s} {'RMSE':>6s} {'t_relief sim/real':>18s} {'p0_hat sim':>10s} {'p0_hat real':>11s}")
for a, c in cols.items():
    t, ps = run(a, x, f"cal2_{a}"); pr = R[:, c]; tr = lambda p: t[np.argmax(p >= 190.5)]
    print(f"{a:4d} {np.sqrt(np.mean((ps[win] - pr[win]) ** 2)):6.2f} {tr(ps):9.2f} / {tr(pr):.2f}   {estimate_p0(ps):10.1f} {estimate_p0(pr):11.1f}")
json.dump(dict(Q_eff=Q, n=n, V_line=Vl, V0_eff=V0, rmse=best.fun), open(os.environ.get("HYD_SIM_DIR", ".") + r"\twin_calibration_bounded.json", "w"), indent=1)
