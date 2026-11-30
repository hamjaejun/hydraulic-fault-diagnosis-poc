"""Generator v3, step 1: topology grammar -> OpenModelica models (HydV3.mo) -> build.
Grammar (see 명세.md):
  main chain of 1-3 pressure nodes  P(=node 1, pump node) -[link]- N2 -[link]- N3 ; link = series restriction or long line
  accumulator: 0/1 per chain node, total >= 1
  branches 1-3: chain node -> solenoid valve -> branch node -> load valve -> tank ; branch 1 = main branch (FS1, 5-step load
  schedule) leaves the last chain node, the others leave a random chain node
  pump node: pump, relief, leak orifice (fault), laminar base leak
Components are reused from HydCycle.mo (E12): DiaAccNode, Node, PumpSource, Orifice2, LaminarLeak, LoadValve.
Outputs: HydV3.mo, topologies.json (grammar + graph + sensor roles), build_v3.mos; builds the executables in OM_WORK.
Usage: python compose.py [--n 40] [--seed 0] [--build]"""
import argparse, itertools, json, os, shutil, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
OM_BIN = os.environ.get("OM_BIN", r"C:\Program Files\OpenModelica1.27.1-64bit\bin")
WORK = os.environ.get("OM_WORK", os.path.join(__import__("tempfile").gettempdir(), "hydsim"))
HYDCYCLE = os.environ.get("HYD_CYCLE_MO", os.path.join(HERE, "..", "modelica", "HydCycle.mo"))


def enumerate_topologies(n_target, seed):
    rng = np.random.default_rng(seed); out = []
    for n in (1, 2, 3):
        for links in itertools.product(["restriction", "line"], repeat=n - 1):
            for acc in itertools.product([0, 1], repeat=n):
                if sum(acc) == 0 or (n == 1 and acc != (1,)): continue
                for nb in (1, 2, 3):
                    out.append(dict(n=n, links=list(links), acc=list(acc), nb=nb))
    zema = [t for t in out if t["n"] == 1 and t["nb"] == 1][0]
    small = [t for t in out if t["n"] <= 2 and t is not zema]
    big = [t for t in out if t["n"] == 3]
    # stratified pick of n = 3 topologies over families (n_acc, nb)
    fam = {}
    for t in big: fam.setdefault((sum(t["acc"]), t["nb"]), []).append(t)
    pick, keys = [], sorted(fam); k = 0
    while len(pick) < n_target - 1 - len(small):
        lst = fam[keys[k % len(keys)]]
        if lst: pick.append(lst.pop(int(rng.integers(len(lst)))))
        k += 1
    topo = [zema] + small + pick
    for i, t in enumerate(topo):
        t["tid"] = i
        t["attach"] = [t["n"]] + [int(rng.integers(1, t["n"] + 1)) for _ in range(t["nb"] - 1)]   # chain node of each branch
        t["family"] = f"acc{sum(t['acc'])}_br{t['nb']}_ch{t['n']}"
        t["graph"] = graph_of(t)
    return topo


def graph_of(t):
    """component graph for the GNN: nodes = physical components / junctions, edges = hydraulic connections"""
    nodes, edges, sensors = ["pump", "tank", "cooler"], [("tank", "cooler"), ("cooler", "pump")], {}
    chain = []
    for i in range(1, t["n"] + 1):
        nm = f"acc{i}" if t["acc"][i - 1] else f"junction{i}"; nodes.append(nm); chain.append(nm)
        sensors[f"p{i}"] = nm
    edges.append(("pump", chain[0]))
    for i, kind in enumerate(t["links"], start=1):
        nm = f"{kind}{i}"; nodes.append(nm); edges += [(chain[i - 1], nm), (nm, chain[i])]
    for k in range(1, t["nb"] + 1):
        v, l = f"valve{k}", f"load{k}"; nodes += [v, l]
        edges += [(chain[t["attach"][k - 1] - 1], v), (v, l), (l, "tank")]
        sensors[f"pb{k}"] = l
    sensors.update(fs1="valve1", TS="tank", CP="cooler", EPS="pump")
    return dict(nodes=nodes, edges=edges, sensors=sensors)


def model_code(t):
    n, nb, tid = t["n"], t["nb"], t["tid"]
    L = []
    P = lambda name, val, doc="": L.append(f'    parameter Real {name} = {val}{(" " + chr(34) + doc + chr(34)) if doc else ""} annotation(Evaluate = false);')
    for nm, v in [("Q_lpm", 7.5), ("B_oil", 1.5e9), ("p_relief_bar", 191.5), ("leak_d_mm", 0), ("G_base", 0), ("T_wall_C", 36),
                  ("b_gas", 3.5e-9), ("tau_th", 3), ("k_d_bar", 0), ("vn", 0), ("p_start_bar", 148), ("t_close", 0), ("t_cmd", 9.32),
                  ("L1", 117.4), ("L2", 127.4), ("L3", 137.3), ("L4", 127.4), ("L5", 122.3)]:
        P(nm, v)
    for i in range(1, n + 1):
        P(f"V{i}_L", 0.14)
        if t["acc"][i - 1]: P(f"V0_{i}_L", 0.6); P(f"p0_{i}_bar", 130)
    for i, kind in enumerate(t["links"], start=1):
        if kind == "restriction": P(f"Ks{i}", 1e-6); P(f"dpcs{i}_bar", 2)
        else: P(f"Gs{i}", 1e-10)
    for k in range(1, nb + 1):
        for nm, v in [(f"Kv{k}", 2.65e-7), (f"dpcv{k}_bar", 23.8), (f"lag{k}", 0), (f"tau{k}", 0.035), (f"tcmd{k}", 9.32),
                      (f"Kl{k}", 3.1e-11), (f"dL{k}", 0), (f"VB{k}_L", 0.2), (f"pB{k}_start_bar", 0), (f"load_tau{k}", 0.08)]:
            P(nm, v)
    # port counts
    ports = {i: 0 for i in range(1, n + 1)}
    ports[1] += 4                                                    # pump, relief, leakO, leakB
    for i in range(1, n): ports[i] += 1; ports[i + 1] += 1          # links
    for k in range(1, nb + 1): ports[t["attach"][k - 1]] += 1        # branch valves
    nxt = {i: 1 for i in range(1, n + 1)}

    def port(i):
        j = nxt[i]; nxt[i] += 1; return f"node{i}.port[{j}]"
    C = []
    C.append("    HydCycle.PumpSource pump(Q_lpm = Q_lpm);")
    C.append("    OpenHydraulics.Components.Valves.ReliefValve relief(dp_relief = (p_relief_bar - 0.6) * 1e5, dp_open = (p_relief_bar + 0.6) * 1e5, q_nom = 1.5 * Q_lpm / 60000);")
    C.append("    HydCycle.Orifice2 leakO(K = 0.6 * 3.14159265 / 4 * (leak_d_mm * 1e-3) ^ 2 * sqrt(2 / 870), dp_c = 0);")
    C.append("    HydCycle.LaminarLeak leakB(G = G_base);")
    drop = "0"
    for i in range(1, n + 1):
        ps = f"(p_start_bar - {drop} + 1) * 1e5"
        if t["acc"][i - 1]:
            C.append(f"    HydCycle.DiaAccNode node{i}(n_ports = {ports[i]}, V_line = V{i}_L * 1e-3, B_oil = B_oil, V0 = V0_{i}_L * 1e-3, "
                     f"p0 = (p0_{i}_bar + 1) * 1e5, Tw = T_wall_C + 273.15, b = b_gas, tau_th = tau_th, k_d = k_d_bar * 1e5, vn = vn, p_start = {ps});")
        else:
            C.append(f"    HydCycle.Node node{i}(n_ports = {ports[i]}, hasAcc = false, V_line = V{i}_L * 1e-3, B_oil = B_oil, p_start = {ps});")
        if i < n:
            kind = t["links"][i - 1]
            if kind == "restriction":
                C.append(f"    HydCycle.Orifice2 link{i}(K = Ks{i}, dp_c = dpcs{i}_bar * 1e5);"); drop = f"{drop} + dpcs{i}_bar + 1"
            else:
                C.append(f"    HydCycle.LaminarLeak link{i}(G = Gs{i});")
    for k in range(1, nb + 1):
        C.append(f"    HydCycle.Orifice2 v{k}(K = Kv{k}, dp_c = dpcv{k}_bar * 1e5);")
        C.append(f"    HydCycle.LoadValve ld{k}(Kl = Kl{k}, tau = load_tau{k});")
        C.append(f"    HydCycle.Node nb{k}(n_ports = 2, hasAcc = false, V_line = VB{k}_L * 1e-3, B_oil = B_oil, p_start = (pB{k}_start_bar + 1) * 1e5);")
    ntank = 4 + nb
    for j in range(1, ntank + 1): C.append(f"    OpenHydraulics.Basic.OpenTank tank{j}(p_const = 1e5);")
    for i in range(1, n + 1): C.append(f'    Real p{i}_bar = node{i}.P / 1e5 - 1 "chain node {i}";')
    for k in range(1, nb + 1): C.append(f'    Real pb{k}_bar = nb{k}.P / 1e5 - 1 "branch node {k}";')
    C.append('    Real fs1_lpm = v1.q * 60000 "FS1 (main valve flow)";')
    C.append("    Real sched;")
    E = ["  equation", "    leakO.x = 1;"]
    E.append("    sched = if time < t_close then L5 else if time < t_cmd then 0 else if time < 19 then L1 else if time < 29 then L2 "
             "else if time < 39 then L3 else if time < 49 then L4 else L5;")
    for i, kind in enumerate(t["links"], start=1):
        if kind == "restriction": E.append(f"    link{i}.x = 1;")
    E.append("    v1.x = if time < t_close then 1 - time / max(t_close, 1e-6) else if time < t_cmd + lag1 then 0 else min(1, (time - t_cmd - lag1) / tau1);")
    E.append("    ld1.p_set = 1e5 * sched;")
    for k in range(2, nb + 1):
        E.append(f"    v{k}.x = if time < tcmd{k} + lag{k} then 0 else min(1, (time - tcmd{k} - lag{k}) / tau{k});")
        E.append(f"    ld{k}.p_set = 1e5 * (if time < tcmd{k} then 0 else max(0, sched + dL{k}));")
    E += [f"    connect(pump.port, {port(1)});", f"    connect(relief.port_a, {port(1)});", "    connect(relief.port_b, tank1.port);",
          f"    connect(leakO.port_a, {port(1)});", "    connect(leakO.port_b, tank2.port);",
          f"    connect(leakB.port_a, {port(1)});", "    connect(leakB.port_b, tank3.port);"]
    for i in range(1, n):
        E += [f"    connect(link{i}.port_a, {port(i)});", f"    connect(link{i}.port_b, {port(i + 1)});"]
    for k in range(1, nb + 1):
        E += [f"    connect(v{k}.port_a, {port(t['attach'][k - 1])});", f"    connect(v{k}.port_b, nb{k}.port[1]);",
              f"    connect(ld{k}.port_a, nb{k}.port[2]);", f"    connect(ld{k}.port_b, tank{4 + k}.port);"]
    assert all(nxt[i] - 1 == ports[i] for i in ports), (tid, nxt, ports)
    head = [f'  model T{tid} "{t["family"]}: chain {n} ({",".join(t["links"]) or "-"}), acc {t["acc"]}, branches at {t["attach"]}"',
            "    extends OpenHydraulics.Interfaces.PartialFluidCircuit(redeclare OpenHydraulics.Fluids.GenericOilSimple oil);"]
    return "\n".join(head + L + C + E + [f"  end T{tid};"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build", action="store_true"); a = ap.parse_args()
    topo = enumerate_topologies(a.n, a.seed)
    src = ['package HydV3 "generator v3: automatically composed topologies (compose.py); components from HydCycle"'] + \
          [model_code(t) for t in topo] + ["end HydV3;"]
    open(os.path.join(HERE, "HydV3.mo"), "w", encoding="ascii").write("\n".join(src) + "\n")
    json.dump(topo, open(os.path.join(HERE, "topologies.json"), "w"), indent=1)
    flt = "time|p[0-9]+_bar|pb[0-9]+_bar|fs1_lpm"
    mos = ["loadModel(Modelica); loadModel(OpenHydraulics); getErrorString();", 'loadFile("HydCycle.mo"); getErrorString();',
           'loadFile("HydV3.mo"); getErrorString();']
    mos += [f'buildModel(HydV3.T{t["tid"]}, stopTime=60, numberOfIntervals=6000, outputFormat="csv", variableFilter="{flt}"); getErrorString();'
            for t in topo]
    open(os.path.join(HERE, "build_v3.mos"), "w", encoding="ascii").write("\n".join(mos) + "\n")
    fams = {}
    for t in topo: fams[t["family"]] = fams.get(t["family"], 0) + 1
    print(f"{len(topo)} topologies, {len(fams)} families:", fams)
    if a.build:
        os.makedirs(WORK, exist_ok=True)
        for f in [HYDCYCLE, os.path.join(HERE, "HydV3.mo"), os.path.join(HERE, "build_v3.mos")]: shutil.copy(f, WORK)
        env = dict(os.environ); env["PATH"] = OM_BIN + os.pathsep + env["PATH"]
        r = subprocess.run([os.path.join(OM_BIN, "omc.exe"), "build_v3.mos"], cwd=WORK, env=env, capture_output=True, text=True)
        open(os.path.join(HERE, "build_v3_log.txt"), "w", encoding="utf-8").write(r.stdout[-20000:] + r.stderr[-5000:])
        built = [t["tid"] for t in topo if os.path.exists(os.path.join(WORK, f"HydV3.T{t['tid']}.exe"))]
        print(f"built {len(built)}/{len(topo)}; missing: {[t['tid'] for t in topo if t['tid'] not in built]}")


if __name__ == "__main__":
    main()
