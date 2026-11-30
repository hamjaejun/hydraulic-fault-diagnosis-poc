"""Circuit generator v2: the data the methodology (report ch. 3) assumes, produced by simulation.
Requirements (report Table 1 / methodology R1-R8) -> implementation
  R1 different specs        : per-circuit specs as in v1.1 (pump flow, accumulator volume, relief, loads, valve, line volumes,
                              catalogue vs. true values, solenoid valve parameters)
  R2 different topologies   : T0 ZeMA-type (CycleGen), T1 two accumulators + long line (GenDual), T2 parallel consumer branch
                              with its own valve (GenBranch), T3 series restriction before the main valve (GenSeries)
  R3 four components        : pump leak, accumulator precharge, main-valve degradation, COOLER efficiency (new);
                              + topology-specific: accumulator B (T1), valve B (T2)
  thermal (cooler)          : quasi-steady heat balance per cycle: all input power ends as heat,
                              T_oil = T_amb + P_heat / (UA_tank + eta_c * UA_cool); UA sized by a design rule
                              (healthy oil temperature 38-50 C at 25 C ambient), NOT fitted to ZeMA temperatures.
                              T_oil drives viscosity (base leak) and the accumulator gas temperature (with warm-up lag).
  R4 physical severities    : precharge ratio, leak orifice [mm], valve severity s (fraction to failure), cooler efficiency eta_c
  R5 operating variety      : per cycle ambient temperature and load-level shift
  R6 catalogue vs true      : stored separately (spec_* = known, par_* = true)
  R7 graph + sensor roles   : per topology node/edge list and sensor -> node mapping (graph_json)
  R8 normal / faulty split  : faults sampled independently (p = 0.5 each) -> healthy cycles available per circuit
Sensors (common roles): PS1 pump/accumulator node, PS2 main load node, FS1 main valve flow, TS oil temperature,
  CP cooling power [kW], EPS motor input power [W]; PS3 = topology-specific third pressure (zeros if absent, mask stored).
Usage: python gen_v2.py --per-topology 20 --per 200 --seed 0 --out sim_v2.npz"""
import argparse, os, sys, time, json, numpy as np
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "generator_v1")); sys.path.insert(0, HERE)
import gen_v1 as g1, gen_v11 as g11
from simv2 import simulate

TOPO = {0: "CycleGen", 1: "GenDual", 2: "GenBranch", 3: "GenSeries"}
GRAPH = {   # nodes (component / junction) and edges (hydraulic connections); sensors attach to nodes
    0: dict(nodes=["pump", "accA", "valve", "load", "cooler", "tank"],
            edges=[("pump", "accA"), ("accA", "valve"), ("valve", "load"), ("load", "tank"), ("tank", "cooler"), ("cooler", "pump")],
            sensors={"PS1": "accA", "PS2": "load", "FS1": "valve", "TS": "tank", "CP": "cooler", "EPS": "pump"}),
    1: dict(nodes=["pump", "accA", "line", "accB", "valve", "load", "cooler", "tank"],
            edges=[("pump", "accA"), ("accA", "line"), ("line", "accB"), ("accB", "valve"), ("valve", "load"), ("load", "tank"),
                   ("tank", "cooler"), ("cooler", "pump")],
            sensors={"PS1": "accA", "PS3": "accB", "PS2": "load", "FS1": "valve", "TS": "tank", "CP": "cooler", "EPS": "pump"}),
    2: dict(nodes=["pump", "accA", "valve", "load", "valveB", "loadB", "cooler", "tank"],
            edges=[("pump", "accA"), ("accA", "valve"), ("valve", "load"), ("accA", "valveB"), ("valveB", "loadB"), ("load", "tank"),
                   ("loadB", "tank"), ("tank", "cooler"), ("cooler", "pump")],
            sensors={"PS1": "accA", "PS2": "load", "PS3": "loadB", "FS1": "valve", "TS": "tank", "CP": "cooler", "EPS": "pump"}),
    3: dict(nodes=["pump", "accA", "restriction", "valve", "load", "cooler", "tank"],
            edges=[("pump", "accA"), ("accA", "restriction"), ("restriction", "valve"), ("valve", "load"), ("load", "tank"),
                   ("tank", "cooler"), ("cooler", "pump")],
            sensors={"PS1": "accA", "PS3": "restriction", "PS2": "load", "FS1": "valve", "TS": "tank", "CP": "cooler", "EPS": "pump"})}


def sample_circuit(rng, cid, topo):
    C = g11.sample_circuit(rng, cid if topo == 0 else cid + 1000)      # cid 0 of T0 = ZeMA catalogue spec
    C["cid"], C["topo"] = cid, topo
    relief, Lm = C["p_relief_bar"], np.mean(C["L"])
    p_mean = (9.3 * relief + 50.7 * (Lm + C["dpV10_nom_bar"])) / 60
    C["eta_pump"] = rng.uniform(0.7, 0.9)
    C["P_heat_nom_W"] = C["Q_nom_lpm"] / 60000 * p_mean * 1e5 / C["eta_pump"]
    T_design = rng.uniform(38, 50); UA_tot = C["P_heat_nom_W"] / (T_design - 25.0); ft = rng.uniform(0.15, 0.4)
    C["UA_tank"], C["UA_cool"] = ft * UA_tot, (1 - ft) * UA_tot
    if topo == 1:
        C["V0B_L"] = float(np.exp(rng.uniform(np.log(0.3), np.log(2.0)))); C["p0B_nom"] = rng.uniform(0.55, 0.72) * relief
        C["G_line"] = C["Q_nom_lpm"] / 60000 / (rng.uniform(1, 6) * 1e5); C["V3_L"] = rng.uniform(0.05, 0.3)
    if topo == 2:
        C["load_gainB"] = rng.uniform(0.15, 0.35); C["t_cmdB"] = rng.uniform(9.6, 12.0); C["V4_L"] = rng.uniform(0.05, 0.3)
        C["i_pB"], C["tau_LB"], C["f_fricB"], C["tau0B"] = rng.uniform(0.4, 0.7), rng.uniform(0.005, 0.03), rng.uniform(0, 0.3), rng.uniform(0.02, 0.06)
    if topo == 3:
        dps = rng.uniform(2, 8); C["dp_c_ser_bar"] = rng.uniform(0.5, 3)
        C["K_ser"] = C["Q_nom_lpm"] / 60000 / np.sqrt(dps * 1e5); C["V5_L"] = rng.uniform(0.03, 0.2)
    C["graph"] = GRAPH[topo]
    return C


def valve_B(C, s):
    D = dict(i_p=C["i_pB"], f_fric=C["f_fricB"], tau_L=C["tau_LB"], tau0=C["tau0B"])
    i_min = (g11.c_min(D) - 2) / 100; c = 100 * (1 - s * (1 - i_min))
    return g11.valve_times(D, c)


def sample_cycle(rng, C):
    par, lab = g11.sample_cycle(rng, C)          # pump, accumulator A, main valve (solenoid), sensors, warm-up flag
    # thermal: cooler efficiency -> oil temperature (replaces the random oil temperature of v1.x)
    T_amb = rng.uniform(15, 35); fc = rng.random() < 0.5
    eta = rng.uniform(0.03, 0.9) if fc else 1.0
    shift = rng.uniform(-5, 5)
    P_heat = C["P_heat_nom_W"] * (1 + shift / 150)
    T_oil = min(85.0, T_amb + P_heat / (C["UA_tank"] + eta * C["UA_cool"]))
    warm = lab["warmup"]; Tw = T_oil - (rng.uniform(0, 15) if warm else rng.uniform(0, 2))
    p0_20 = lab["p0_20C"]
    q_base = par["G_base"] * 60000 * 150e5 * g1.nu_cst(40) / g1.nu_cst(T_oil) / max(g1.nu_cst(40) / g1.nu_cst(lab["oil_T"]), 1e-9)
    par.update(T_wall_C=Tw, p0_bar=(p0_20 + 1) * (Tw + 273.15) / 293.15 - 1, G_base=q_base / 60000 / 150e5,
               **{f"L{i + 1}": C["L"][i] + shift for i in range(5)})
    par["p_start_bar"] = C["L"][4] + shift + C["dpV10_nom_bar"] + rng.normal(0, 1.0); par["p2_start_bar"] = C["L"][4] + shift
    lab.update(oil_T=T_oil, wall_T=Tw, amb_T=T_amb, cooler_eta=eta, cooler_fault=fc, P_heat_W=P_heat,
               CP_kW=eta * C["UA_cool"] * (T_oil - T_amb) / 1000)
    lab["accB_ratio"], lab["valveB_s"], lab["accB_fault"], lab["valveB_fault"] = np.nan, np.nan, False, False
    if C["topo"] == 1:
        fb = rng.random() < 0.5; rB = rng.uniform(0.6, 0.98) if fb else 1.0
        par.update(V0B_L=C["V0B_L"] * rng.uniform(0.95, 1.05), p0B_bar=(C["p0B_nom"] * rB + 1) * (Tw + 273.15) / 293.15 - 1,
                   G_line=C["G_line"], V3_L=C["V3_L"])
        lab.update(accB_ratio=rB, accB_fault=fb)
    if C["topo"] == 2:
        fb = rng.random() < 0.5; sB = rng.uniform(0.05, 0.95) if fb else 0.0; dead, tau = valve_B(C, sB)
        par.update(valve_lagB=dead, valve_tauB=tau, t_cmdB=C["t_cmdB"], dLB=-1000, load_gainB=C["load_gainB"], V4_L=C["V4_L"])
        lab.update(valveB_s=sB, valveB_fault=fb)
    if C["topo"] == 3:
        par.update(K_ser=C["K_ser"], dp_c_ser_bar=C["dp_c_ser_bar"], V5_L=C["V5_L"])
        par["p_start_bar"] += C["dp_c_ser_bar"] + 2
    return par, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-topology", type=int, default=20); ap.add_argument("--per", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="sim_v2.npz"); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--healthy-only", action="store_true", help="commissioning data: same circuits (same seed), only all-healthy cycles")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    circ = [sample_circuit(rng, k, topo) for topo in TOPO for k in range(a.per_topology)]
    for i, C in enumerate(circ): C["uid"] = i
    if a.healthy_only:
        hr = np.random.default_rng(a.seed + 500); jobs = []
        for C in circ:
            got = 0
            while got < a.per:
                par, lab = sample_cycle(hr, C)
                if not (lab["acc_fault"] or lab["pump_fault"] or lab["valve_fault"] or lab["cooler_fault"] or lab["accB_fault"] or lab["valveB_fault"]):
                    jobs.append((C, par, lab)); got += 1
    else:
        jobs = [(C,) + sample_cycle(rng, C) for C in circ for _ in range(a.per)]
    t0 = time.time(); done = [0]
    run_tag = uuid4().hex[:10]

    def run(ij):
        i, (C, par, lab) = ij
        try:
            out = simulate(TOPO[C["topo"]], f"g{run_tag}_{i}", **{k: f"{float(v):.6g}" for k, v in par.items()})
            for name, values in out.items():
                if not np.isfinite(values).all():
                    raise RuntimeError(f"non-finite {name} samples")
            error = None
        except RuntimeError as exc:
            out, error = None, str(exc).strip().splitlines()[-1][:200] if str(exc).strip() else "simulation failed"
        done[0] += 1
        if done[0] % 2000 == 0: print(f"  {done[0]}/{len(jobs)} cycles, {time.time() - t0:.0f}s", flush=True)
        return out, error

    with ThreadPoolExecutor(a.threads) as ex:
        entries = list(ex.map(run, enumerate(jobs)))
    res = [out for out, _ in entries]
    ok = np.array([r is not None for r in res]); print(f"simulated {ok.sum()}/{len(jobs)} ok in {time.time() - t0:.0f}s; failures per topology:",
                                                        {t: int(sum((not o) and C['topo'] == t for o, (C, _, _) in zip(ok, jobs))) for t in TOPO})
    manifest = {"seed": a.seed, "commissioning": a.healthy_only, "attempted": len(jobs), "succeeded": int(ok.sum()),
                "catalog_sha256": sha256(json.dumps(circ, default=float).encode()).hexdigest(),
                "failures": [{"job": i, "circuit_uid": int(jobs[i][0]["uid"]),
                              "topology": int(jobs[i][0]["topo"]), "reason": error}
                             for i, (_, error) in enumerate(entries) if error is not None]}
    destination = Path(a.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not ok.any():
        raise RuntimeError("All simulator jobs failed; inspect the generation manifest")
    keep = [j for j, o in zip(jobs, ok) if o]; res = [r for r in res if r is not None]; n = len(keep)
    g = np.random.default_rng(a.seed + 1)
    PS1 = np.zeros((n, 6000), np.float32); PS2 = np.zeros_like(PS1); PS3 = np.zeros_like(PS1); FS1 = np.zeros((n, 600), np.float32)
    TS = np.zeros((n, 60), np.float32); CP = np.zeros((n, 60), np.float32); EPS = np.zeros((n, 6000), np.float32); has3 = np.zeros(n, bool)
    for k, (r, (C, par, lab)) in enumerate(zip(res, keep)):
        s = lab["sens"]
        PS1[k] = r["PS1"] + s["ps_off"][0] + s["ps_sig"] * g.standard_normal(6000)
        PS2[k] = np.where(r["PS2"] > 1, r["PS2"] + s["ps_off"][1], r["PS2"]) + s["ps_sig"] * g.standard_normal(6000)
        FS1[k] = r["FS1"] * s["fs_gain"] + 0.05 * g.standard_normal(600)
        if "PS3" in r: PS3[k] = r["PS3"] + s["ps_sig"] * g.standard_normal(6000); has3[k] = True
        TS[k] = lab["oil_T"] + 0.2 * g.standard_normal(60)
        CP[k] = lab["CP_kW"] * (1 + 0.03 * g.standard_normal(60))
        EPS[k] = (par["Q_lpm"] / 60000 * (r["PS1"] + 1) * 1e5 / C["eta_pump"]) * (1 + 0.01 * g.standard_normal(6000))
    L = lambda key: np.array([lab[key] for _, _, lab in keep])
    meta = {f"lab_{k}": L(k) for k in ["acc_ratio", "p0_20C", "pump_leak_d_mm", "valve_c", "valve_s", "valve_dead_s", "valve_open_s",
                                        "cooler_eta", "accB_ratio", "valveB_s", "acc_fault", "pump_fault", "valve_fault", "cooler_fault",
                                        "accB_fault", "valveB_fault", "oil_T", "wall_T", "amb_T", "warmup", "P_heat_W", "CP_kW"]}
    Cf = lambda key: np.array([C.get(key, np.nan) for C, _, _ in keep], np.float64)
    meta.update({f"spec_{k}": Cf(k) for k in ["Q_nom_lpm", "V0_nom_L", "p_relief_bar", "p0_nom", "uid", "topo", "cid"]})
    meta["circuit_uid"] = Cf("uid").astype(int); meta["topology"] = Cf("topo").astype(int); meta["has_PS3"] = has3
    meta["circuit_spec_json"] = np.array(json.dumps(circ, default=float)); meta["graph_json"] = np.array(json.dumps(GRAPH))
    np.savez_compressed(a.out, PS1=PS1, PS2=PS2, PS3=PS3, FS1=FS1, TS=TS, CP=CP, EPS=EPS[:, ::10], **meta)
    print(f"saved {a.out}: {n} cycles, {len(circ)} circuits")


if __name__ == "__main__":
    main()
