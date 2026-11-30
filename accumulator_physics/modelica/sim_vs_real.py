"""Step 1 (sim-to-real check): ZeMA specs (0.6 L, 7.5 L/min, relief 191.5 bar, start 151.5 bar).
Compare simulated PS1 charging ramp with the real mean ramp per precharge class, and apply the E04 estimator to both."""
import os
import numpy as np, sys
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import simulate, estimate_p0
R = np.loadtxt(os.environ.get("HYD_SIM_DIR", ".") + r"\real_ramp.csv", delimiter=",", skiprows=1)
cols = {130: 1, 115: 2, 100: 3, 90: 4}
print(f"{'p0':>4s} {'RMSE[bar]':>9s}  {'t_relief sim/real [s]':>22s}  {'p0_hat sim':>10s} {'p0_hat real':>11s}")
for a, c in cols.items():
    t, ps = simulate(f"zema_{a}", p0_bar=a)
    pr = R[:, c]
    rmse = np.sqrt(np.mean((ps - pr) ** 2))
    tr = lambda p: t[np.argmax(p >= 190.5)]
    print(f"{a:4d} {rmse:9.2f}  {tr(ps):10.2f} / {tr(pr):.2f}        {estimate_p0(ps):10.1f} {estimate_p0(pr):11.1f}")
    print("      sim  p(0.2,0.5,0.8) =", np.round(ps[[20, 50, 80]], 1), "  real =", np.round(pr[[20, 50, 80]], 1))
