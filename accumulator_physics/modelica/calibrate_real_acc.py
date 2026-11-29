"""Calibrate the REALISTIC accumulator truth model (real gas, heat transfer, diaphragm) on the 4 real ZeMA ramps
(cooler 100 %, 36 C), then check whether the simple estimator (ideal gas, n = 1.4, V0 = 0.6 L, Q = 7.5) applied to the
simulated ramps reproduces the compression seen on real data (real p0_hat = 138.5 / 131.5 / 119.2 / 105.6)."""
import os
import numpy as np, sys, json
from scipy.optimize import minimize
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from cycle_tools import simulate_cycle
from sim_tools import estimate_p0
D = os.environ.get("HYD_SIM_DIR", ".")
R = np.loadtxt(D + r"\real_ramp.csv", delimiter=",", skiprows=1); cols = {130: 1, 115: 2, 100: 3, 90: 4}; win = slice(0, 100)
B = np.array([[6.5, 7.6], [0.4, 1.0], [0.3, 30.0], [0.0, 40.0]])  # Q, V0_eff, tau_th, k_d
par = lambda z: B[:, 0] + (B[:, 1] - B[:, 0]) * (np.tanh(z) + 1) / 2
T_C = 36.0
def run(a, x, tag="rc"):
    Q, V0, tau, kd = x
    p0T = (a + 1) * (T_C + 273.15) / 293.15 - 1   # labels are fill pressures at 20 C (as in 15/16)
    p1, _, _ = simulate_cycle(tag, stop=1.6, model="CycleReal", Q_lpm=Q, V0_L=V0, tau_th=tau, k_d_bar=kd, p0_bar=p0T, T_oil_C=T_C, V_line_L=0.14)
    return p1
def loss(z):
    x = par(z)
    try: return float(np.sqrt(np.mean(np.concatenate([run(a, x)[win] - R[win, c] for a, c in cols.items()]) ** 2)))
    except RuntimeError: return 1e6
best = None
for z0 in ([0.8, 0, 0, -0.5], [0.8, -0.5, -1, 0.5], [0.8, 0.5, 1, 0], [0.8, 0, -2, 1]):
    r = minimize(loss, x0=z0, method="Nelder-Mead", options=dict(maxfev=70))
    print("  start", z0, "->", round(r.fun, 3), np.round(par(r.x), 3), flush=True)
    if best is None or r.fun < best.fun: best = r
x = par(best.x)
print(f"\nrealistic model fit: RMSE {best.fun:.2f} bar | Q {x[0]:.2f} L/min  V0_eff {x[1]:.2f} L  tau_th {x[2]:.2f} s  k_d {x[3]:.1f} bar")
print(f"{'p0':>4s} {'RMSE':>6s} {'p0_hat sim (simple est.)':>25s} {'p0_hat real':>11s}")
for a, c in cols.items():
    p = run(a, x, f"rc{a}")
    print(f"{a:4d} {np.sqrt(np.mean((p[win] - R[win, c]) ** 2)):6.2f} {estimate_p0(p[:150]):25.1f} {estimate_p0(R[:, c]):11.1f}")
json.dump(dict(Q=x[0], V0_eff=x[1], tau_th=x[2], k_d=x[3], rmse=best.fun), open(D + r"\real_acc_calibration.json", "w"), indent=1)
