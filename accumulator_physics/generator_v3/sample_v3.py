"""Generator v3, step 2: sample circuits / cycles for the composed topologies and simulate them.
Specs and fault definitions follow v1.1 / v2 (spec-based, not fitted to real faulty data); per component instance:
  pump leak orifice d [mm] (scaled by sqrt(Q/7.5)), precharge ratio per accumulator, valve severity s per valve (solenoid
  physics, s = fraction of the way to the switching limit), cooler efficiency eta (quasi-steady heat balance -> oil T).
Fault probability per instance p = 1 - 0.3^(1/m) (m = number of fault-able instances) -> about 30 % all-healthy cycles.
Fidelity randomization (D2), in simulation: bulk modulus, real-gas coefficient, gas thermal time constant, diaphragm,
  valve friction / coil time constant / pull-in current (per valve), viscosity curve factor (per circuit).
  --no-fidelity fixes these at nominal values (control data for hypothesis P4).
  Sensor effects (noise, offset, first-order lag) are applied later (features_v3.py); signals are stored clean.
Usage: python sample_v3.py --smoke
       python sample_v3.py --circuits 5 --per 100 --seed 0 --out data            (fault data)
       python sample_v3.py --circuits 5 --per 20 --seed 0 --healthy-only --out data_comm   (commissioning, same circuits)"""
import argparse, csv, json, os, subprocess, sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "generator_v1"))
import gen_v1 as g1, gen_v11 as g11
OM_BIN = os.environ.get("OM_BIN", r"C:\Program Files\OpenModelica1.27.1-64bit\bin")
WORK = os.environ.get("OM_WORK", os.path.join(__import__("tempfile").gettempdir(), "hydsim"))
TOPO = json.load(open(os.path.join(HERE, "topologies.json")))


def solenoid(rng, fid):
    if fid: return dict(i_p=rng.uniform(0.40, 0.70), tau_L=rng.uniform(0.005, 0.030), f_fric=rng.uniform(0.0, 0.3), tau0=rng.uniform(0.02, 0.06))
    return dict(i_p=0.55, tau_L=0.015, f_fric=0.15, tau0=0.035)


def sample_circuit(rng, t, cid, fid=True):
    base = g11.sample_circuit(rng, 0 if (t["tid"] == 0 and cid == 0) else 1 + cid + 100 * t["tid"])   # T0 circuit 0 = ZeMA catalogue spec
    C = dict(tid=t["tid"], cid=cid, Q_nom_lpm=base["Q_nom_lpm"], Q_lpm=base["Q_lpm"], p_relief_bar=base["p_relief_bar"], L=base["L"],
             dpV_nom_bar=base["dpV10_nom_bar"], dpV_c_bar=base["dpV10_c_bar"], load_gain=base["load_gain"], V2_L=base["V2_L"])
    relief = C["p_relief_bar"]
    C["V_L"] = [base["V_line_L"]] + [float(rng.uniform(0.05, 0.3)) for _ in range(t["n"] - 1)]
    C["acc"] = []
    for i in range(t["n"]):
        if t["acc"][i]:
            if i == 0: vn, p0n = base["V0_nom_L"], base["p0_nom"]
            else: vn, p0n = float(np.exp(rng.uniform(np.log(0.3), np.log(2.0)))), float(rng.uniform(0.55, 0.72) * relief)
            C["acc"].append(dict(node=i + 1, V0_nom_L=vn, V0_L=vn * (rng.uniform(0.8, 1.4) if fid else 1.0), p0_nom=p0n))
    C["links"] = []
    for kind in t["links"]:
        if kind == "restriction":
            dps = rng.uniform(2, 8); C["links"].append(dict(kind=kind, K=C["Q_nom_lpm"] / 60000 / np.sqrt(dps * 1e5), dpc=float(rng.uniform(0.5, 3))))
        else:
            C["links"].append(dict(kind=kind, G=C["Q_nom_lpm"] / 60000 / (rng.uniform(1, 6) * 1e5)))
    C["valves"] = []
    for k in range(t["nb"]):
        D = solenoid(rng, fid)
        if k == 0: D.update(Kl=C["load_gain"] * C["Q_nom_lpm"] / 60000 / 120e5, tcmd=9.32, dL=0.0, VB_L=C["V2_L"])
        else: D.update(Kl=rng.uniform(0.15, 0.35) * C["Q_nom_lpm"] / 60000 / 120e5, tcmd=float(rng.uniform(9.6, 12.0)),
                       dL=-1000.0 if rng.random() < 0.5 else float(rng.uniform(-10, 5)), VB_L=float(rng.uniform(0.05, 0.3)))
        C["valves"].append(D)
    # thermal design rule (as v2, not fitted to ZeMA temperatures)
    p_mean = (9.3 * relief + 50.7 * (np.mean(C["L"]) + C["dpV_nom_bar"])) / 60
    C["eta_pump"] = float(rng.uniform(0.7, 0.9)); C["P_heat_nom_W"] = C["Q_nom_lpm"] / 60000 * p_mean * 1e5 / C["eta_pump"]
    UA = C["P_heat_nom_W"] / (rng.uniform(38, 50) - 25.0); ft = rng.uniform(0.15, 0.4)
    C["UA_tank"], C["UA_cool"] = ft * UA, (1 - ft) * UA
    C["visc_k"] = float(rng.uniform(0.85, 1.15)) if fid else 1.0
    C["fid"] = bool(fid)
    return C


def sample_cycle(rng, t, C, healthy=False):
    fid = C["fid"]; m = 2 + len(C["acc"]) + len(C["valves"]); pf = 0.0 if healthy else 1 - 0.3 ** (1 / m)
    lab = dict(tid=t["tid"], cid=C["cid"])
    # cooler -> oil temperature
    T_amb = rng.uniform(15, 35); fc = rng.random() < pf; eta = rng.uniform(0.03, 0.9) if fc else 1.0
    shift = rng.uniform(-5, 5); P_heat = C["P_heat_nom_W"] * (1 + shift / 150)
    T_oil = min(85.0, T_amb + P_heat / (C["UA_tank"] + eta * C["UA_cool"]))
    warm = rng.random() < 0.3; Tw = T_oil - (rng.uniform(0, 15) if warm else rng.uniform(0, 2))
    nu = lambda T: g1.nu_cst(T) * C["visc_k"]
    q_base = rng.uniform(0, 0.15) * nu(40) / nu(T_oil)                    # healthy wear leak [L/min] at 150 bar
    fp = rng.random() < pf; d = rng.uniform(0.10, 0.30) * np.sqrt(C["Q_lpm"] / 7.5) if fp else 0.0
    par = dict(Q_lpm=C["Q_lpm"], B_oil=rng.uniform(1.2e9, 1.8e9) if fid else 1.5e9, p_relief_bar=C["p_relief_bar"], leak_d_mm=d,
               G_base=q_base / 60000 / 150e5, T_wall_C=Tw, b_gas=rng.uniform(2e-9, 5e-9) if fid else 3.5e-9,
               tau_th=rng.uniform(1, 10) if fid else 3.0, k_d_bar=rng.uniform(0, 15) if fid else 5.0, vn=rng.uniform(0, 0.3) if fid else 0.1,
               t_close=rng.uniform(0.04, 0.10), t_cmd=9.32 + rng.normal(0, 0.005),
               **{f"L{i + 1}": C["L"][i] + shift for i in range(5)})
    par["p_start_bar"] = C["L"][4] + shift + C["dpV_nom_bar"] + rng.normal(0, 1.0)
    for i, V in enumerate(C["V_L"], start=1): par[f"V{i}_L"] = V
    accr = np.full(t["n"], np.nan); accf = np.zeros(t["n"], bool)
    for A in C["acc"]:
        f = rng.random() < pf; r = rng.uniform(0.60, 0.98) if f else 1.0 + rng.normal(0, 0.01)
        p0_20 = A["p0_nom"] * r; i = A["node"]
        par[f"V0_{i}_L"] = A["V0_L"]; par[f"p0_{i}_bar"] = (p0_20 + 1) * (Tw + 273.15) / 293.15 - 1
        accr[i - 1], accf[i - 1] = r, f
    for i, Lk in enumerate(C["links"], start=1):
        if Lk["kind"] == "restriction": par[f"Ks{i}"], par[f"dpcs{i}_bar"] = Lk["K"], Lk["dpc"]
        else: par[f"Gs{i}"] = Lk["G"]
    vs = np.zeros(len(C["valves"])); vf = np.zeros(len(C["valves"]), bool); dead_all = []
    for k, D in enumerate(C["valves"], start=1):
        f = rng.random() < pf; s = rng.uniform(0.05, 0.95) if f else 0.0
        i_min = (g11.c_min(D) - 2) / 100; c = 100 * (1 - s * (1 - i_min)); dead, tau = g11.valve_times(D, c)
        par.update({f"Kv{k}": C["Q_nom_lpm"] / 60000 / np.sqrt((C["dpV_nom_bar"] - C["dpV_c_bar"]) * 1e5), f"dpcv{k}_bar": C["dpV_c_bar"],
                    f"lag{k}": dead, f"tau{k}": tau, f"tcmd{k}": D["tcmd"], f"Kl{k}": D["Kl"], f"dL{k}": D["dL"], f"VB{k}_L": D["VB_L"],
                    f"pB{k}_start_bar": (C["L"][4] + shift + rng.normal(0, 1.0)) if k == 1 else 0.0})
        vs[k - 1], vf[k - 1] = s, f; dead_all.append(dead)
    lab.update(pump_d=d, pump_fault=fp, acc_ratio=accr, acc_fault=accf, valve_s=vs, valve_fault=vf, cooler_eta=eta, cooler_fault=fc,
               oil_T=T_oil, wall_T=Tw, amb_T=T_amb, warmup=warm, CP_kW=eta * C["UA_cool"] * (T_oil - T_amb) / 1000,
               events=[par["t_cmd"], par["t_cmd"] + dead_all[0], 19, 29, 39, 49] + [C["valves"][k]["tcmd"] for k in range(1, len(C["valves"]))])
    return par, lab


def simulate(tid, tag, params, stop=60.0):
    exe = os.path.join(WORK, f"HydV3.T{tid}.exe"); out = os.path.join(WORK, f"v3_{tag}.csv")
    ov = ",".join(f"{k}={float(v):.6g}" for k, v in params.items())
    env = dict(os.environ); env["PATH"] = OM_BIN + os.pathsep + env["PATH"]
    r = subprocess.run([exe, f"-r={out}", f"-override=stopTime={stop},stepSize=0.01,{ov}"], cwd=WORK, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError(r.stdout[-600:] + r.stderr[-600:])
    with open(out) as fh:
        rd = csv.reader(fh); head = next(rd); A = np.array([[float(x) for x in row] for row in rd])
    os.remove(out)
    tt = np.arange(int(stop * 100)) / 100; time_ = A[:, head.index("time")]
    sig = {h: np.interp(tt, time_, A[:, j]).astype(np.float32) for j, h in enumerate(head) if h != "time"}
    sig["fs1_lpm"] = sig["fs1_lpm"].reshape(-1, 10).mean(1)
    return sig


def run_jobs(jobs, threads, tag):
    t0 = time.time(); done = [0]

    def one(ij):
        i, (t, C, par, lab) = ij
        out = None
        for attempt in range(3):              # Windows occasionally refuses to start an executable (PermissionError): retry
            try: out = simulate(t["tid"], f"{tag}_{i}_{attempt}", par); break
            except RuntimeError: break        # solver failure: genuine, do not retry
            except OSError: time.sleep(0.5 * (attempt + 1))
        done[0] += 1
        if done[0] % 1000 == 0: print(f"  {done[0]}/{len(jobs)} cycles, {time.time() - t0:.0f}s", flush=True)
        return out
    with ThreadPoolExecutor(threads) as ex: res = list(ex.map(one, enumerate(jobs)))
    return res, time.time() - t0


def save_topology(path, t, items):
    """one npz per topology; signals clean (sensor model applied in features_v3.py)"""
    n, nb, N = t["n"], t["nb"], len(items)
    names = [f"p{i}_bar" for i in range(1, n + 1)] + [f"pb{k}_bar" for k in range(1, nb + 1)]
    P = np.stack([np.stack([r[nm] for nm in names]) for r, _, _, _ in items]).astype(np.float32)
    FS1 = np.stack([r["fs1_lpm"] for r, _, _, _ in items]).astype(np.float32)
    lab = lambda k: np.array([L[k] for _, _, _, L in items])
    out = dict(P=P, FS1=FS1, sensor_names=np.array(names), cid=lab("cid"), pump_d=lab("pump_d"), pump_fault=lab("pump_fault"),
               acc_ratio=np.stack(lab("acc_ratio")), acc_fault=np.stack(lab("acc_fault")), valve_s=np.stack(lab("valve_s")),
               valve_fault=np.stack(lab("valve_fault")), cooler_eta=lab("cooler_eta"), cooler_fault=lab("cooler_fault"),
               oil_T=lab("oil_T"), wall_T=lab("wall_T"), amb_T=lab("amb_T"), warmup=lab("warmup"), CP_kW=lab("CP_kW"),
               events=np.array([L["events"] + [np.nan] * (8 - len(L["events"])) for _, _, _, L in items]),
               Q_lpm=np.array([p["Q_lpm"] for _, _, p, _ in items]),
               eta_pump=np.array([C["eta_pump"] for _, C, _, _ in items]),
               circuits_json=np.array(json.dumps({C["cid"]: C for _, C, _, _ in items}, default=float)), topology_json=np.array(json.dumps(t)))
    np.savez_compressed(path, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuits", type=int, default=5); ap.add_argument("--per", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="data"); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--healthy-only", action="store_true"); ap.add_argument("--no-fidelity", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--topos", default="")
    a = ap.parse_args()
    topos = [t for t in TOPO if not a.topos or str(t["tid"]) in a.topos.split(",")]
    rng = np.random.default_rng(a.seed); circ = {}
    for t in TOPO:                                             # circuits are drawn in a fixed order -> same circuits for every run
        for c in range(a.circuits): circ[(t["tid"], c)] = sample_circuit(rng, t, c, fid=not a.no_fidelity)
    crng = np.random.default_rng(a.seed + (500 if a.healthy_only else 1) + (7 if a.no_fidelity else 0))
    if a.smoke:
        jobs = [(t, circ[(t["tid"], c)]) + sample_cycle(crng, t, circ[(t["tid"], c)], healthy=(j == 0)) for t in topos for c in range(min(2, a.circuits)) for j in range(2)]
        res, dt = run_jobs(jobs, a.threads, "smoke")
        bad = []
        for (t, C, par, lab), r in zip(jobs, res):
            if r is None: bad.append((t["tid"], "fail")); continue
            pmax = max(float(np.max(r[k])) for k in r if k.endswith("_bar")); pmin = min(float(np.min(r[k])) for k in r if k.endswith("_bar"))
            p1 = float(np.mean(r["p1_bar"][1000:5900])); fsm = float(np.mean(r["fs1_lpm"][300:380]))
            ok = (pmax < C["p_relief_bar"] + 15) and (pmin > -1.5) and (p1 > 20) and np.isfinite(pmax)
            if not ok: bad.append((t["tid"], f"pmax {pmax:.0f} pmin {pmin:.1f} p1 {p1:.0f}"))
            print(f"T{t['tid']:2d} {t['family']:14s} c{C['cid']} healthy={lab['pump_d'] == 0 and not lab['acc_fault'].any() and not lab['valve_fault'].any()} "
                  f"p1 {p1:6.1f} pmax {pmax:6.1f} pmin {pmin:5.1f} FS1 {fsm:5.2f} (Q {C['Q_lpm']:.2f}) {'OK' if ok else 'BAD'}", flush=True)
        print(f"smoke: {len(jobs)} runs in {dt:.0f}s; problems: {bad}")
        return
    jobs = []
    for t in topos:
        for c in range(a.circuits):
            C = circ[(t["tid"], c)]
            for _ in range(a.per): jobs.append((t, C) + sample_cycle(crng, t, C, healthy=a.healthy_only))
    # simulate and save topology by topology (resumable: an existing file is skipped; jobs were drawn above in a fixed order)
    os.makedirs(os.path.join(HERE, a.out), exist_ok=True); fails = {}; T0 = time.time(); total = 0
    for t in topos:
        path = os.path.join(HERE, a.out, f"T{t['tid']}.npz")
        if os.path.exists(path): print(f"T{t['tid']} exists, skipped", flush=True); continue
        tj = [j for j in jobs if j[0]["tid"] == t["tid"]]
        res, dt = run_jobs(tj, a.threads, f"{a.out}_T{t['tid']}")
        items = [(r, C, par, lab) for (_, C, par, lab), r in zip(tj, res) if r is not None]
        fails[t["tid"]] = len(tj) - len(items); total += len(items)
        if items: save_topology(path, t, items)
        print(f"T{t['tid']:2d} {t['family']:14s} {len(items)}/{len(tj)} ok in {dt:.0f}s (total {time.time() - T0:.0f}s)", flush=True)
    print(f"simulated {total} cycles; failures per topology:", {k: v for k, v in fails.items() if v})


if __name__ == "__main__":
    main()
