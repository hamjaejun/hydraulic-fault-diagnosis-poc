"""Look at the real ZeMA cycle structure (healthy cycles, cooler 100): PS1, PS2, FS1, EPS1 means over time,
and how valve lag and pump leakage change them."""
import os
import numpy as np
d = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\hyd.npz"); y = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\feats.npz")["y"]
h = (y[:, 0] == 100) & (y[:, 1] == 100) & (y[:, 2] == 0) & (y[:, 3] == 130)
print("healthy n =", h.sum())
print(" t[s]   PS1    PS2    FS1   ")
for ts in [0, 0.5, 1, 2, 5, 9, 9.5, 10, 10.5, 11, 15, 20, 25, 30, 32, 35, 40, 45, 50, 55, 59.5]:
    i, j = int(ts * 100), int(ts * 10)
    print(f"{ts:5.1f} {d['PS1'][h, i].mean():6.1f} {d['PS2'][h, i].mean():6.1f} {d['FS1'][h, min(j, 599)].mean():6.2f}")
# load steps: find big changes in mean PS1
m = d["PS1"][h].mean(0); dm = np.abs(np.diff(m[::10]))
print("PS1 step changes (t, delta):", [(k / 10, round(float(dm[k]), 1)) for k in np.flatnonzero(dm > 3)][:30])
for v in [100, 90, 80, 73]:
    mv = (y[:, 0] == 100) & (y[:, 1] == v) & (y[:, 2] == 0) & (y[:, 3] == 130)
    p2 = d["PS2"][mv].mean(0); print(f"valve {v}: PS2 at 9.3/9.5/9.7/10.0 s =", np.round(p2[[930, 950, 970, 1000]], 1), " n", mv.sum())
for pl in [0, 1, 2]:
    mp = (y[:, 0] == 100) & (y[:, 1] == 100) & (y[:, 2] == pl) & (y[:, 3] == 130)
    print(f"pump leak {pl}: FS1 at 5 s {d['FS1'][mp, 50].mean():.2f}, at 35 s {d['FS1'][mp, 350].mean():.2f}; PS1 t_relief "
          f"{np.mean([np.argmax(r >= 190.5) / 100 for r in d['PS1'][mp, :200]]):.2f} n {mp.sum()}")
