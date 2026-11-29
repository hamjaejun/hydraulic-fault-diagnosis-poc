"""Generate full 60 s cycles with COMPOUND faults for 4 circuits (same structure, different specs).
Full factorial per circuit: accumulator 130/115/100/90 x valve lag 0/0.1/0.2/0.3 s (ZeMA 100/90/80/73) x pump leak 0/1/2
x oil temperature 36/45/56 C, 2 repetitions. Gas follows oil temperature; leakage scales with 1/viscosity (HLP32).
-> sim_cycle_data.npz"""
import os
import numpy as np, sys, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from cycle_tools import simulate_cycle
D = os.environ.get("HYD_SIM_DIR", ".")
cal = json.load(open(D + r"\twin_calibration_bounded.json")); fb = cal["V0_eff"] / 0.6
CIRCUITS = {"A_ZeMA": (0.60, 7.5, fb), "B_large": (1.60, 12.0, fb), "C_small": (0.32, 5.0, fb), "D_otherbrand": (1.00, 7.5, fb * 0.88)}
ACC = [130, 115, 100, 90]; VALVE = {100: 0.0, 90: 0.1, 80: 0.2, 73: 0.3}; PUMP = {0: 0.0, 1: 0.14, 2: 0.19}
TEMPS = [36.0, 45.0, 56.0]; NU = {36.0: 38.0, 45.0: 26.0, 56.0: 18.0}  # HLP32 kinematic viscosity [cSt] (approx.)
REPS = 2; rng = np.random.default_rng(0); jobs = []
for cn, (V0, Q, f) in CIRCUITS.items():
    for a in ACC:
        for v, lag in VALVE.items():
            for pl, L in PUMP.items():
                for T in TEMPS:
                    for r in range(REPS):
                        p0T = (a + 1) * (T + 273.15) / 293.15 - 1
                        jobs.append(dict(c=cn, a=a, v=v, pl=pl, T=T, V0=V0, Q=Q, par=dict(
                            Q_lpm=Q * cal["Q_eff"] / 7.5 * (1 + 0.01 * rng.standard_normal()), V0_L=V0 * f,
                            n=cal["n"] + 0.03 * rng.standard_normal(), V_line_L=cal["V_line"] * 1e3, p0_bar=p0T,
                            valve_lag=lag, leak_lpm_per_100bar=L * (Q / 7.5) * NU[36.0] / NU[T],
                            p_start_bar=151.5 + rng.standard_normal(), t_cmd=9.32 + 0.005 * rng.standard_normal(),
                            L1=117.4, L2=127.4, L3=137.3, L4=127.4, L5=122.3)))


def work(ij):
    i, j = ij; return simulate_cycle(f"j{i}", **j["par"])


with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(work, enumerate(jobs)))
g = np.random.default_rng(1)
PS1 = np.array([r[0] for r in res], np.float32) + 0.3 * g.standard_normal((len(res), 6000)).astype(np.float32)
PS2 = np.array([r[1] for r in res], np.float32) + 0.3 * g.standard_normal((len(res), 6000)).astype(np.float32)
FS1 = np.array([r[2] for r in res], np.float32) + 0.05 * g.standard_normal((len(res), 600)).astype(np.float32)
meta = {k: np.array([j[k] for j in jobs]) for k in ["c", "a", "v", "pl", "T", "V0", "Q"]}
np.savez_compressed(D + r"\sim_cycle_data.npz", PS1=PS1, PS2=PS2, FS1=FS1, **meta)
print("cycles", PS1.shape, {c: int((meta["c"] == c).sum()) for c in CIRCUITS})
