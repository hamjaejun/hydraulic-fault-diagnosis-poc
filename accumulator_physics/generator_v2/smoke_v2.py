"""Smoke test of the v2 topologies: does each produce sane, fault-sensitive waveforms?"""
import time, numpy as np
from simv2 import simulate
base = dict(p0_bar="142", T_wall_C="45", p_start_bar="148.5", t_close="0.06", p2_start_bar="123")
cases = [("CycleGen", {}),
         ("GenDual", dict(p0B_bar="142", V0B_L="0.6", G_line="3e-10", V3_L="0.2")),
         ("GenDual", dict(p0B_bar="100", V0B_L="0.6", G_line="3e-10", V3_L="0.2")),
         ("GenBranch", dict(t_cmdB="9.8", dLB="-10", load_gainB="1.5")),
         ("GenBranch", dict(t_cmdB="9.8", dLB="-10", load_gainB="1.5", valve_lagB="0.2")),
         ("GenSeries", dict(K_ser="1.2e-6", dp_c_ser_bar="3"))]
for m, ov in cases:
    t = time.time(); r = simulate(m, "t", **base, **ov); dt = time.time() - t
    P1, P2, F = r["PS1"], r["PS2"], r["FS1"]
    s = (f"{m:9s} {str(ov)[:48]:48s} {dt:4.2f}s PS1 0.5s {P1[50]:6.1f} max {P1.max():6.1f} L3 {P1[3000:3800].mean():6.1f}"
         f" | PS2 L3 {P2[3000:3800].mean():6.1f} | FS1 L3 {F[300:380].mean():5.2f}")
    if "PS3" in r:
        P3 = r["PS3"]; s += f" | PS3 0.5s {P3[50]:6.1f} L3 {P3[3000:3800].mean():6.1f} rise>40 at {np.argmax(P3[900:] > 40) / 100 + 9:5.2f}s"
    print(s)
