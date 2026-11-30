"""Synthetic fault data with fault levels taken from SPECS / physics assumptions only (no real faulty cycle used).
  accumulator: nominal precharge 130/115/100/90 bar (fill at 20 C; gas follows oil temperature)
  pump leak:   turbulent orifice d = 0 / 0.20 / 0.25 mm (ZeMA V9 orifice spec), scaled by sqrt(Q/7.5) on other circuits (same relative loss)
  valve:       nominal switching 35 ms (Hydac WSM06020W); condition c% -> opening time 35 ms*(100/c)^2 and extra delay 35 ms*((100/c)^2-1)
               (assumption: solenoid force ~ current^2)
X = ZeMA twin calibrated on healthy cycles (healthy_twin.json); Y = other circuits with nominal-spec physics (no ZeMA calibration).
Output: spec_X.npz, spec_Y.npz"""
import os
from pathlib import Path
import numpy as np, sys, json
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from cycle_tools import simulate_cycle
D = os.environ.get("HYD_SIM_DIR", ".")
tw = json.loads(Path(os.environ.get("HYD_CALIBRATION_MANIFEST", str(Path(D) / "healthy_twin.json"))).read_text(encoding="utf-8")); P = tw["params"]; L0 = tw["L0"]
ACC = [130, 115, 100, 90]; VALVE = [100, 90, 80, 73]; PUMP = {0: 0.0, 1: 0.20, 2: 0.25}; TEMPS = [36.0, 45.0, 56.0]; REPS = 2
# circuits: nominal V0 [L], nominal Q [L/min], parameter set
CIRC_X = {"X_ZeMA_twin": (0.6, 7.5, dict(Q_lpm=P["Q_lpm"], V0_L=P["V0_L"], V_line_L=P["V_line_L"], dpV10_nom_bar=P["dpV10_nom_bar"],
                                          dpV10_c_bar=P["dpV10_c_bar"], t_cmd=P["t_cmd"], **{f"L{i + 1}": L0[i] + P["load_off"] for i in range(5)}))}
gen = lambda V0, Q: dict(Q_lpm=Q, V0_L=V0, V_line_L=0.14, dpV10_nom_bar=26.0, dpV10_c_bar=23.8, t_cmd=9.32)
CIRC_Y = {"Y_large": (1.6, 12.0, gen(1.6, 12.0)), "Y_small": (0.32, 5.0, gen(0.32, 5.0)), "Y_mid": (1.0, 9.0, gen(1.0, 9.0))}


def jobs_for(circs, seed):
    rng = np.random.default_rng(seed); J = []
    for cn, (V0n, Qn, base) in circs.items():
        for a in ACC:
            for v in VALVE:
                for pl, dmm in PUMP.items():
                    for T in TEMPS:
                        for r in range(REPS):
                            par = dict(base); par["Q_lpm"] = base["Q_lpm"] * (1 + 0.01 * rng.standard_normal())
                            par.update(n=1.4 + 0.03 * rng.standard_normal(), p0_bar=(a + 1) * (T + 273.15) / 293.15 - 1,
                                       leak_d_mm=dmm * np.sqrt(Qn / 7.5), valve_tau=0.035 * (100 / v) ** 2,
                                       valve_lag=0.035 * ((100 / v) ** 2 - 1), p_start_bar=151.5 + rng.standard_normal())
                            par["t_cmd"] = par["t_cmd"] + 0.005 * rng.standard_normal()
                            J.append(dict(c=cn, a=a, v=v, pl=pl, T=T, V0=V0n, Q=Qn, par=par))
    return J


def run(J, fname):
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda ij: simulate_cycle(f"s{fname[5]}{ij[0]}", **ij[1]["par"]), enumerate(J)))
    g = np.random.default_rng(1)
    PS1 = np.array([r[0] for r in res], np.float32) + 0.3 * g.standard_normal((len(res), 6000)).astype(np.float32)
    PS2 = np.array([r[1] for r in res], np.float32) + 0.3 * g.standard_normal((len(res), 6000)).astype(np.float32)
    FS1 = np.array([r[2] for r in res], np.float32) + 0.05 * g.standard_normal((len(res), 600)).astype(np.float32)
    np.savez_compressed(D + "\\" + fname, PS1=PS1, PS2=PS2, FS1=FS1, **{k: np.array([j[k] for j in J]) for k in ["c", "a", "v", "pl", "T", "V0", "Q"]})
    print(fname, PS1.shape, flush=True)


run(jobs_for(CIRC_X, 0), "spec_X.npz")
run(jobs_for(CIRC_Y, 1), "spec_Y.npz")
