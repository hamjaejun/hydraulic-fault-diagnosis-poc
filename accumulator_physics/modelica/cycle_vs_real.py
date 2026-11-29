"""Healthy and faulty full cycles: simulation vs real ZeMA means (cooler 100 %)."""
import os
import numpy as np, sys, time
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from cycle_tools import simulate_cycle
d = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\hyd.npz"); y = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\feats.npz")["y"]
sel = lambda v=100, pl=0, a=130: (y[:, 0] == 100) & (y[:, 1] == v) & (y[:, 2] == pl) & (y[:, 3] == a)
ts = [0.5, 1, 9.0, 9.5, 9.7, 10, 15, 25, 35, 45, 55]
t0 = time.time(); p1, p2, fs = simulate_cycle("h"); print(f"one 60 s run: {time.time() - t0:.1f} s")
m = sel()
print(" t    PS1 sim/real     PS2 sim/real    FS1 sim/real")
for t in ts:
    i, j = int(t * 100), min(int(t * 10), 599)
    print(f"{t:5.1f} {p1[i]:6.1f}/{d['PS1'][m, i].mean():6.1f}  {p2[i]:6.1f}/{d['PS2'][m, i].mean():6.1f}  {fs[j]:5.2f}/{d['FS1'][m, j].mean():5.2f}")
print("\nvalve lag: PS2 at 9.4/9.5/9.6/9.7/9.8 s")
for v, lag in [(100, 0.0), (90, 0.05), (80, 0.15), (73, 0.25)]:
    _, q2, _ = simulate_cycle(f"v{v}", stop=12, valve_lag=lag)
    print(f"  valve {v} (lag {lag:.2f}): sim", np.round(q2[[940, 950, 960, 970, 980]], 0), " real", np.round(d["PS2"][sel(v=v)][:, [940, 950, 960, 970, 980]].mean(0), 0))
print("\npump leak: FS1 at 35 s, t to relief")
for pl, L in [(0, 0.0), (1, 0.14), (2, 0.19)]:
    q1, _, f = simulate_cycle(f"p{pl}", leak_lpm_per_100bar=L)
    r = d["PS1"][sel(pl=pl)]
    print(f"  leak {pl} ({L} L/min/100bar): FS1 sim {f[350]:.2f} real {d['FS1'][sel(pl=pl), 350].mean():.2f} | t_relief sim {np.argmax(q1 >= 190.5) / 100:.2f} real {np.mean([np.argmax(x >= 190.5) / 100 for x in r[:, :200]]):.2f}")
