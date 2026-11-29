"""Verify every runtime override actually changes the result."""
import os
import sys, numpy as np
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import simulate
base = dict(p0_bar=130)
for name, kw in [("base", {}), ("Q_lpm=15", dict(Q_lpm=15)), ("V0_L=1.2", dict(V0_L=1.2)), ("n=1.0", dict(n=1.0)),
                 ("node.V_line=5e-3", {"node.V_line": 5e-3}), ("p0_bar=90", dict(p0_bar=90)), ("p_start_bar=145", dict(p_start_bar=145))]:
    t, p = simulate("chk", **{**base, **kw})
    print(f"{name:18s} p(0)={p[0]:.1f}  p(0.3)={p[30]:.1f}  t_relief={t[np.argmax(p >= 190.5)]:.2f}")
