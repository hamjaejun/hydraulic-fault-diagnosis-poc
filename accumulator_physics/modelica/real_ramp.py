"""Real ZeMA PS1 charging ramp (first 1.5 s), healthy pump/valve, cooler 100 %, per accumulator class -> real_ramp.csv"""
import os
import numpy as np
d = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\hyd.npz"); f = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\feats.npz")
y = f["y"]; PS1 = d["PS1"]; FS1 = d["FS1"]; t = np.arange(150) / 100
rows = [t]
for a in [130, 115, 100, 90]:
    m = (y[:, 0] == 100) & (y[:, 1] == 100) & (y[:, 2] == 0) & (y[:, 3] == a)
    r = PS1[m, :150].mean(0); rows.append(r)
    print(f"acc {a}: n={m.sum()}  p(0)={r[0]:.1f}  p(0.2)={r[20]:.1f}  p(0.5)={r[50]:.1f}  p(1.0)={r[100]:.1f}  p(1.49)={r[149]:.1f}  FS1(0-1s)={FS1[m, :10].mean():.2f}")
np.savetxt(os.environ.get("HYD_SIM_DIR", ".") + r"\real_ramp.csv", np.array(rows).T, delimiter=",", header="t,acc130,acc115,acc100,acc90", comments="")
