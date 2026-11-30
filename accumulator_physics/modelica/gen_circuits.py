"""Step 3: generate charging-ramp cycles for the calibrated source twin (A = ZeMA) and spec-changed circuits (same structure).
Per circuit: precharge classes 130/115/100/90 bar (at 20 C) x 3 oil temperatures (36/45/56 C, gas follows oil) x N cycles,
with cycle-to-cycle variation (pump flow +-2 %, start pressure +-1 bar, n +-0.03, sensor noise 0.3 bar) -> sim_cycles.npz"""
import os
import numpy as np, sys, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import simulate
D = os.environ.get("HYD_SIM_DIR", ".")
cal = json.load(open(D + r"\twin_calibration_bounded.json"))
fill_bias = cal["V0_eff"] / 0.6          # effective / nominal gas volume found on ZeMA (diaphragm, real gas)
# name: nominal V0 [L], nominal Q [L/min], fill bias (eff/nominal), description
CIRCUITS = {
    "A_ZeMA":      (0.60, 7.5, fill_bias, "source = calibrated ZeMA twin"),
    "B_large":     (1.60, 12.0, fill_bias, "larger accumulator and pump"),
    "C_small":     (0.32, 5.0, fill_bias, "smaller accumulator and pump"),
    "D_otherbrand": (1.00, 7.5, fill_bias * 0.88, "different accumulator make (other fill bias)"),
}
N = 12; classes = [130, 115, 100, 90]; temps = [36.0, 45.0, 56.0]
jobs = []
rng = np.random.default_rng(0)
for cn, (V0, Q, fb, _) in CIRCUITS.items():
    Qeff = Q * cal["Q_eff"] / 7.5
    for a in classes:
        for T in temps:
            for k in range(N):
                p0T = (a + 1) * (T + 273.15) / 293.15 - 1
                jobs.append(dict(c=cn, a=a, T=T, k=k, V0=V0, Q=Q,
                                 par=dict(p0_bar=p0T, Q_lpm=Qeff * (1 + 0.02 * rng.standard_normal()), V0_L=V0 * fb,
                                          n=cal["n"] + 0.03 * rng.standard_normal(), p_start_bar=151.5 + rng.standard_normal(),
                                          **{"node.V_line": cal["V_line"]})))


def work(j):
    _, p = simulate(f"g{id(j)}", **j["par"]); return p


with ThreadPoolExecutor(6) as ex:
    P = np.array(list(ex.map(work, jobs)))
P = P + 0.3 * np.random.default_rng(1).standard_normal(P.shape)
meta = {k: np.array([j[k] for j in jobs]) for k in ["c", "a", "T", "V0", "Q"]}
np.savez_compressed(D + r"\sim_cycles.npz", P=P, **meta)
print("generated", P.shape, {c: int((meta['c'] == c).sum()) for c in CIRCUITS})
for cn in CIRCUITS:
    m = (meta["c"] == cn) & (meta["T"] == 45.0)
    tr = [np.mean([np.argmax(p >= 190.5) / 100 for p in P[m & (meta["a"] == a)]]) for a in classes]
    print(f"  {cn:13s} time to relief at 45 C (130/115/100/90): " + " / ".join(f"{v:.2f}" for v in tr) + " s")
