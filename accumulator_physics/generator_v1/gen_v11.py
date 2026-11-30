"""Circuit generator v1.1 = v1 + four changes (all justified by physics / spec uncertainty, NOT fitted to real faulty data)
 1. valve fault definition: solenoid physics instead of 'force ~ current^2' scaling.
    Valve condition c [%] = relative coil current i = c/100. The armature starts moving when the current reaches the pull-in
    threshold i_p (RL circuit, electrical time constant tau_L):  dead time = tau_L * ln(i / (i - i_p))
    Armature travel under force margin F ~ i^2 - i_p^2 (constant-acceleration estimate): opening time = tau0 * sqrt((1 - i_p^2) / (i^2 - i_p^2))
    -> response diverges as the current approaches the threshold ('close to total failure' in the rig description).
    i_p and tau_L are NOT in the valve data sheet -> randomized per circuit: i_p ~ U(0.40, 0.70), tau_L ~ U(5, 30) ms.
    Spool friction and flow forces reduce the margin further: F ~ i^2 - i_p^2 - f (1 - i_p^2), f ~ U(0, 0.3) per circuit
    (not in data sheets). NOTE: f was added after seeing that v1 valve delays were far below the real ZeMA delays,
    i.e. its direction (not its range) was informed by real data -> valve results on ZeMA carry this caveat.
    Fault severity: s ~ U(0.05, 0.95) = fraction of the way to the switching limit; current c = 100 (1 - s (1 - i_min)).
    (A fixed current range such as 70-98 % made most circuits' valves barely degrade, because their limit lies far below 70 %.)
 2. cycle boundary: the previous cycle's last load step is still on at t = 0; V10 closes over t_close ~ U(0.04, 0.10) s
 3. spec uncertainty: effective gas volume / catalogue volume ~ U(0.8, 1.4) per circuit; true pump flow = nominal x (1 + N(0, 0.02))
    (labels and the 'known spec' fields keep the catalogue values an engineer would have)
 4. 10 Hz copies of PS1 / PS2 (block means) for 10 Hz targets (e.g. HEU subsea system)
Usage: python gen_v11.py --circuits 40 --per 250 --seed 0 --out sim_v11.npz"""
import argparse, os, sys, time, json, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import gen_v1 as g1
from cycle_tools import simulate_cycle


def sample_circuit(rng, cid):
    C = g1.sample_circuit(rng, cid)
    C["V0_nom_L"], C["Q_nom_lpm"] = C["V0_L"], C["Q_lpm"]                 # catalogue values (known to the engineer)
    C["V0_L"] = C["V0_nom_L"] * rng.uniform(0.8, 1.4)                     # effective gas volume (unknown)
    C["Q_lpm"] = C["Q_nom_lpm"] * (1 + rng.normal(0, 0.02))               # true pump flow (unknown)
    C["i_p"], C["tau_L"] = rng.uniform(0.40, 0.70), rng.uniform(0.005, 0.030)
    C["f_fric"] = rng.uniform(0.0, 0.3)   # spool friction + flow force as a fraction of the healthy force margin (not in data sheets)
    return C


def valve_margin(C, i):
    ip, f = C["i_p"], C["f_fric"]
    return i ** 2 - ip ** 2 - f * (1 - ip ** 2)


def valve_times(C, c):
    i, ip = c / 100.0, C["i_p"]
    dead = C["tau_L"] * np.log(i / (i - ip))
    tau = C["tau0"] * np.sqrt(valve_margin(C, 1.0) / valve_margin(C, i))
    return dead, tau


def c_min(C):
    """lowest current [%] that still switches (force margin > 0), plus 2 % headroom"""
    return 100 * np.sqrt(C["i_p"] ** 2 + C["f_fric"] * (1 - C["i_p"] ** 2)) + 2


def sample_cycle(rng, C):
    """valve severity s = fraction of the way from healthy current (i = 1) to the switching limit i_min (s = 1: does not switch).
    s is spec-independent and matches the rig wording ('73 % = close to total failure' ~ s near 1)."""
    par, lab = g1.sample_cycle(rng, C)
    i_min = (c_min(C) - 2) / 100
    s = rng.uniform(0.05, 0.95) if lab["valve_fault"] else 0.0
    c = 100 * (1 - s * (1 - i_min)); lab["valve_c"] = c; lab["valve_s"] = s
    dead, tau = valve_times(C, c)
    par.update(valve_lag=dead, valve_tau=tau, t_close=rng.uniform(0.04, 0.10), p2_start_bar=C["L"][4] + rng.normal(0, 1.0))
    lab["valve_dead_s"], lab["valve_open_s"] = dead, tau
    return par, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", type=int, default=40); ap.add_argument("--per", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="sim_v11.npz"); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    circ = [sample_circuit(rng, k) for k in range(a.circuits)]
    jobs = [(C,) + sample_cycle(rng, C) for C in circ for _ in range(a.per)]
    t0 = time.time(); done = [0]

    def run(ij):
        i, (C, par, lab) = ij
        try:
            out = simulate_cycle(f"h{a.seed}_{i}", model="CycleGen", **{k: f"{float(v):.6g}" for k, v in par.items()})
        except RuntimeError:
            out = None
        done[0] += 1
        if done[0] % 2000 == 0: print(f"  {done[0]}/{len(jobs)} cycles, {time.time() - t0:.0f}s", flush=True)
        return out

    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(run, enumerate(jobs)))
    ok = np.array([r is not None for r in res]); print(f"simulated {ok.sum()}/{len(jobs)} ok in {time.time() - t0:.0f}s")
    g = np.random.default_rng(a.seed + 1); keep = [j for j, o in zip(jobs, ok) if o]; res = [r for r in res if r is not None]
    n = len(keep); PS1 = np.zeros((n, 6000), np.float32); PS2 = np.zeros_like(PS1); FS1 = np.zeros((n, 600), np.float32)
    for k, (r, (C, par, lab)) in enumerate(zip(res, keep)):
        s = lab["sens"]
        PS1[k] = r[0] + s["ps_off"][0] + s["ps_sig"] * g.standard_normal(6000)
        PS2[k] = np.where(r[1] > 1, r[1] + s["ps_off"][1], r[1]) + s["ps_sig"] * g.standard_normal(6000)
        FS1[k] = r[2] * s["fs_gain"] + 0.05 * g.standard_normal(600)
    L = lambda key: np.array([lab[key] for _, _, lab in keep])
    P = lambda key: np.array([par[key] for _, par, _ in keep], np.float64)
    Cf = lambda key: np.array([C[key] for C, _, _ in keep], np.float64)
    meta = {f"lab_{k}": L(k) for k in ["acc_ratio", "p0_20C", "pump_leak_d_mm", "valve_c", "valve_s", "valve_dead_s", "valve_open_s",
                                        "acc_fault", "pump_fault", "valve_fault", "oil_T", "wall_T", "warmup"]}
    meta.update({f"par_{k}": P(k) for k in keep[0][1]})
    meta.update({f"spec_{k}": Cf(k) for k in ["Q_nom_lpm", "V0_nom_L", "p_relief_bar", "p0_nom", "i_p", "tau_L", "tau0", "f_fric"]})
    meta["circuit_id"] = np.array([C["cid"] for C, _, _ in keep]); meta["circuit_spec_json"] = np.array(json.dumps(circ))
    np.savez_compressed(a.out, PS1=PS1, PS2=PS2, FS1=FS1, PS1_10Hz=PS1.reshape(n, 600, 10).mean(2), PS2_10Hz=PS2.reshape(n, 600, 10).mean(2), **meta)
    print(f"saved {a.out}: {n} cycles, {a.circuits} circuits")


if __name__ == "__main__":
    main()
