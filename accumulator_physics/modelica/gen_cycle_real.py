"""Like gen_cycle.py, but the TRUTH accumulator is the realistic model (real gas, gas heat transfer, diaphragm), calibrated
on ZeMA (real_acc_calibration.json). The diagnosis keeps the simple ideal-gas n = 1.4 estimator -> model mismatch test.
Target circuits: thermal time constant scales with size (tau ~ V^(1/3)); D also has a 1.5x stiffer diaphragm and a
different fill bias. Output: sim_cycle_real.npz"""
import os
import numpy as np, sys, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from cycle_tools import simulate_cycle
D = os.environ.get("HYD_SIM_DIR", ".")
cal = json.load(open(D + r"\real_acc_calibration.json")); fb = cal["V0_eff"] / 0.6
# name: nominal V0 [L], nominal Q [L/min], fill bias, diaphragm factor
CIRCUITS = {"A_ZeMA": (0.60, 7.5, fb, 1.0), "B_large": (1.60, 12.0, fb, 1.0), "C_small": (0.32, 5.0, fb, 1.0), "D_otherbrand": (1.00, 7.5, fb * 0.88, 1.5)}
ACC = [130, 115, 100, 90]; VALVE = {100: 0.0, 90: 0.1, 80: 0.2, 73: 0.3}; PUMP = {0: 0.0, 1: 0.14, 2: 0.19}
TEMPS = [36.0, 45.0, 56.0]; NU = {36.0: 38.0, 45.0: 26.0, 56.0: 18.0}
REPS = 2; rng = np.random.default_rng(0); jobs = []
for cn, (V0, Q, f, kdf) in CIRCUITS.items():
    for a in ACC:
        for v, lag in VALVE.items():
            for pl, L in PUMP.items():
                for T in TEMPS:
                    for r in range(REPS):
                        jobs.append(dict(c=cn, a=a, v=v, pl=pl, T=T, V0=V0, Q=Q, par=dict(
                            Q_lpm=Q * cal["Q"] / 7.5 * (1 + 0.01 * rng.standard_normal()), V0_L=V0 * f, V_line_L=0.14,
                            p0_bar=(a + 1) * (T + 273.15) / 293.15 - 1, T_oil_C=T,
                            tau_th=cal["tau_th"] * (V0 / 0.6) ** (1 / 3) * (1 + 0.1 * rng.standard_normal()),
                            k_d_bar=cal["k_d"] * kdf, valve_lag=lag, leak_lpm_per_100bar=L * (Q / 7.5) * NU[36.0] / NU[T],
                            p_start_bar=151.5 + rng.standard_normal(), t_cmd=9.32 + 0.005 * rng.standard_normal())))


def work(ij):
    i, j = ij; return simulate_cycle(f"r{i}", model="CycleReal", **j["par"])


with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(work, enumerate(jobs)))
g = np.random.default_rng(1)
PS1 = np.array([r[0] for r in res], np.float32) + 0.3 * g.standard_normal((len(res), 6000)).astype(np.float32)
PS2 = np.array([r[1] for r in res], np.float32) + 0.3 * g.standard_normal((len(res), 6000)).astype(np.float32)
FS1 = np.array([r[2] for r in res], np.float32) + 0.05 * g.standard_normal((len(res), 600)).astype(np.float32)
meta = {k: np.array([j[k] for j in jobs]) for k in ["c", "a", "v", "pl", "T", "V0", "Q"]}
np.savez_compressed(D + r"\sim_cycle_real.npz", PS1=PS1, PS2=PS2, FS1=FS1, **meta)
print("cycles", PS1.shape)
