"""Circuit generator v1 (RESEARCH_PLAN step 1): ZeMA-type topology, randomized specs / faults / uncertain physics.

Two levels of randomness
  circuit  (spec, fixed per circuit): pump flow, accumulator volume, relief pressure, load schedule, nominal precharge,
           line volumes, V10 pressure drop, nominal valve opening time
  cycle    (per sample): fault severities, oil temperature, accumulator wall temperature (warm-up lag), healthy base leak,
           uncertain physics (gas thermal time constant, real-gas coefficient, diaphragm stiffness/neutral position,
           oil bulk modulus), sensor offset / gain / noise
Fault definitions come from specs and physics only (no real faulty ZeMA cycle is used):
  accumulator : precharge ratio r = p0 / p0_nominal (healthy 1.0, fault U(0.60, 0.98)); fill at 20 C, gas follows wall temperature
  pump        : turbulent leak orifice d [mm] (healthy 0, fault U(0.10, 0.30) * sqrt(Q/7.5)); ZeMA V9 orifices are 0.20 / 0.25 mm
  valve       : equivalent condition c [%] (healthy 100, fault U(70, 98)); opening time tau0 (100/c)^2, extra dead time
                tau0 ((100/c)^2 - 1)  (assumption: solenoid force ~ current^2, as in E12 gen_specbased.py)
Each component is faulty independently with probability 0.6 -> single and multiple faults.
Outputs (ZeMA sampling): PS1, PS2 [bar] 100 Hz x 60 s, FS1 [L/min] 10 Hz, plus labels and every parameter.
Usage: python gen_v1.py --circuits 40 --per 250 --seed 0 --out sim_v1.npz      (needs HydCycle.CycleGen.exe built in OM_WORK)
"""
import argparse, os, sys, time, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", os.path.join(HERE, "..", "modelica")))
from cycle_tools import simulate_cycle

ZEMA_L0 = np.array([118.0, 128.0, 138.1, 128.0, 123.1])   # PS2 load steps of the real rig (healthy median)
ZEMA_RELIEF = 191.5


def nu_cst(T):
    """HLP32-like kinematic viscosity [cSt] (approximation, 32 cSt at 40 C)"""
    return 32.0 * np.exp(-0.035 * (T - 40.0))


def sample_circuit(rng, cid):
    if cid == 0:   # the ZeMA nominal spec (catalogue values only, no fitting to faulty data)
        return dict(cid=0, Q_lpm=7.5, V0_L=0.6, p_relief_bar=191.5, p0_nom=130.0, V_line_L=0.14, V2_L=0.2,
                    dpV10_nom_bar=26.0, dpV10_c_bar=23.8, tau0=0.035, load_gain=3.0, L=ZEMA_L0.tolist())
    relief = rng.uniform(160, 210); s = relief / ZEMA_RELIEF
    dpn = rng.uniform(15, 35)
    return dict(cid=cid, Q_lpm=rng.uniform(5, 12), V0_L=float(np.exp(rng.uniform(np.log(0.3), np.log(2.0)))),
                p_relief_bar=relief, p0_nom=rng.uniform(0.55, 0.72) * relief, V_line_L=rng.uniform(0.05, 0.3),
                V2_L=rng.uniform(0.1, 0.4), dpV10_nom_bar=dpn, dpV10_c_bar=dpn * rng.uniform(0.6, 0.95),
                tau0=rng.uniform(0.02, 0.06), load_gain=rng.uniform(2.0, 4.0),
                L=(ZEMA_L0 * s + rng.normal(0, 2, 5)).tolist())


def sample_cycle(rng, C):
    T = rng.uniform(30, 60)
    warm = rng.random() < 0.3
    Tw = T - (rng.uniform(0, 15) if warm else rng.uniform(0, 2))
    fa, fp, fv = rng.random(3) < 0.6
    r = rng.uniform(0.60, 0.98) if fa else 1.0 + rng.normal(0, 0.01)
    d = rng.uniform(0.10, 0.30) * np.sqrt(C["Q_lpm"] / 7.5) if fp else 0.0
    c = rng.uniform(70, 98) if fv else 100.0
    p0_20 = C["p0_nom"] * r
    q_base = rng.uniform(0, 0.15) * nu_cst(40) / nu_cst(T)          # healthy wear leak [L/min] at 150 bar
    par = dict(Q_lpm=C["Q_lpm"], V0_L=C["V0_L"], V_line_L=C["V_line_L"], V2_L=C["V2_L"], B_oil=rng.uniform(1.2e9, 1.8e9),
               dpV10_nom_bar=C["dpV10_nom_bar"], dpV10_c_bar=C["dpV10_c_bar"], load_gain=C["load_gain"],
               p_relief_bar=C["p_relief_bar"], p0_bar=(p0_20 + 1) * (Tw + 273.15) / 293.15 - 1, T_wall_C=Tw,
               b_gas=rng.uniform(2e-9, 5e-9), tau_th=rng.uniform(1, 10), k_d_bar=rng.uniform(0, 15), vn=rng.uniform(0, 0.3),
               leak_d_mm=d, G_base=q_base / 60000 / 150e5, valve_tau=C["tau0"] * (100 / c) ** 2,
               valve_lag=C["tau0"] * ((100 / c) ** 2 - 1), t_cmd=9.32 + rng.normal(0, 0.005),
               p_start_bar=C["L"][4] + C["dpV10_nom_bar"] + rng.normal(0, 1.0),
               **{f"L{i + 1}": C["L"][i] for i in range(5)})
    lab = dict(acc_ratio=r, p0_20C=p0_20, pump_leak_d_mm=d, valve_c=c, acc_fault=fa, pump_fault=fp, valve_fault=fv,
               oil_T=T, wall_T=Tw, warmup=warm,
               sens=dict(ps_off=rng.normal(0, 1.5, 2), ps_sig=rng.uniform(0.1, 0.4), fs_gain=rng.uniform(0.97, 1.06)))
    return par, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", type=int, default=40); ap.add_argument("--per", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="sim_v1.npz")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    circ = [sample_circuit(rng, k) for k in range(a.circuits)]
    jobs = []
    for C in circ:
        for _ in range(a.per):
            par, lab = sample_cycle(rng, C); jobs.append((C, par, lab))
    t0 = time.time(); done = [0]

    def run(ij):
        i, (C, par, lab) = ij
        try:
            out = simulate_cycle(f"g{a.seed}_{i}", model="CycleGen", **{k: f"{float(v):.6g}" for k, v in par.items()})
        except RuntimeError:
            out = None
        done[0] += 1
        if done[0] % 1000 == 0: print(f"  {done[0]}/{len(jobs)} cycles, {time.time() - t0:.0f}s", flush=True)
        return out

    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(run, enumerate(jobs)))
    ok = np.array([r is not None for r in res]); print(f"simulated {ok.sum()}/{len(jobs)} ok in {time.time() - t0:.0f}s")
    g = np.random.default_rng(a.seed + 1)
    PS1 = np.zeros((ok.sum(), 6000), np.float32); PS2 = np.zeros_like(PS1); FS1 = np.zeros((ok.sum(), 600), np.float32)
    keep = [j for j, o in zip(jobs, ok) if o]
    for k, (r, (C, par, lab)) in enumerate(zip([r for r in res if r is not None], keep)):
        s = lab["sens"]
        PS1[k] = r[0] + s["ps_off"][0] + s["ps_sig"] * g.standard_normal(6000)
        PS2[k] = np.where(r[1] > 1, r[1] + s["ps_off"][1], r[1]) + s["ps_sig"] * g.standard_normal(6000)
        FS1[k] = r[2] * s["fs_gain"] + 0.05 * g.standard_normal(600)
    L = lambda key: np.array([lab[key] for _, _, lab in keep])
    P = lambda key: np.array([par[key] for _, par, _ in keep], np.float64)
    meta = {f"lab_{k}": L(k) for k in ["acc_ratio", "p0_20C", "pump_leak_d_mm", "valve_c", "acc_fault", "pump_fault",
                                        "valve_fault", "oil_T", "wall_T", "warmup"]}
    meta.update({f"par_{k}": P(k) for k in keep[0][1]})
    meta["circuit_id"] = np.array([C["cid"] for C, _, _ in keep])
    meta["circuit_spec_json"] = np.array(json.dumps(circ))
    np.savez_compressed(a.out, PS1=PS1, PS2=PS2, FS1=FS1, **meta)
    print(f"saved {a.out}: {PS1.shape[0]} cycles, {a.circuits} circuits")


if __name__ == "__main__":
    main()
