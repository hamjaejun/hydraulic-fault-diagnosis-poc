"""E19 features: identical code for simulated topologies (E18 v3 data) and the real ZeMA rig.
Per graph node (component): physics features + event-based segment statistics of its pressure sensor + spec + type.
 - segments are defined by EVENTS (main-valve command, load steps), not by fixed times -> applicable to other duty cycles.
   The true valve opening time (events[1]) contains the fault and is NEVER used.
 - sensor model (noise, offset per circuit/sensor, first-order lag, flow gain) is applied here to the clean simulated
   signals (--no-sensor to switch it off for the P4 control).
 - healthy-reference alignment per circuit with the commissioning cycles: ratio for precharge estimate and cooling ratio,
   difference for everything else (same rule as E17).
Output: feats_v3.npz (graphs for the GNN; the GB common representation is built from it in run_v3.py)
Usage: python features_v3.py --data data --comm data_comm --out feats_v3.npz
       python features_v3.py --data data_nofid --comm data_nofid_comm --no-sensor --out feats_v3_nofid.npz
       python features_v3.py --zema --out feats_zema.npz"""
import argparse, glob, json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
E18 = os.path.join(HERE, "..", "generator_v3")
TYPES = ["pump", "tank", "cooler", "acc", "junction", "restriction", "line", "valve", "load"]
NPHYS, NSTAT, NSPEC = 4, 14, 2
FD = NPHYS + NSTAT + NSPEC + 1 + len(TYPES)
MAXN = 14
RATIO_SLOTS = {"acc": [0], "cooler": [0]}           # physics slots aligned as ratios; all other features as differences


def ntype(name):
    for t in TYPES:
        if name.startswith(t): return t
    raise ValueError(name)


def lag_filter(x, tau, dt=0.01):
    """first-order sensor lag y' = (x - y) / tau, discretised; x (rows, time)"""
    from scipy.signal import lfilter
    if tau <= 0: return x
    a = dt / (tau + dt)
    return lfilter([a], [1, -(1 - a)], x, axis=-1, zi=((1 - a) * x[:, :1]))[0]


def seg_bounds(tcmd):
    return [(0.1, tcmd - 0.1), (tcmd, tcmd + 0.6), (tcmd + 0.6, 19), (19, 29), (29, 39), (39, 49), (49, 59.9)]


def seg_stats(p, tcmd, relief):
    """p (N, 6000) pressure [bar]; 7 event-based segments x (mean, std), normalised by the relief setting (spec)"""
    out = []
    for a, b in seg_bounds(tcmd):
        s = p[:, int(a * 100):int(b * 100)]; out += [s.mean(1) / relief, s.std(1) / relief]
    return np.stack(out, 1)


def p0_estimate(p, relief, Q_nom, V0_nom, T, n=1.4):
    """precharge from the charge curve (polytropic, as E17): slope of P^(-1/n) between 82 % and 97 % of the relief setting"""
    t = np.arange(150) / 100; out = np.full(len(p), np.nan)
    for i in range(len(p)):
        P = p[i, :150] + 1.0; lo, hi = 0.82 * relief[i] + 1, 0.97 * relief[i] + 1
        k = np.flatnonzero((P >= lo) & (P <= hi))
        if len(k) >= 8:
            s = np.polyfit(t[k] - t[k[0]], P[k[0]] ** (-1 / n) - P[k] ** (-1 / n), 1)[0]
            if s > 0: out[i] = (((Q_nom[i] / 60) / (V0_nom[i] * s)) ** n) * 293.15 / (T[i] + 273.15) - 1
    return out


def valve_delays(pb, tc):
    """time from the command to 25 % / 90 % of the branch plateau"""
    i0 = int(round(tc * 100)); plat = pb[:, i0 + 200:i0 + 800].mean(1, keepdims=True)
    good = plat[:, 0] > 1.0
    d25 = np.argmax(pb[:, i0:] > 0.25 * plat, 1) / 100; d90 = np.argmax(pb[:, i0:] > 0.90 * plat, 1) / 100
    return np.where(good, d25, np.nan), np.where(good, d90, np.nan)


def build_graph_features(topo, sig, meta, C_of):
    """sig: dict sensor -> (N, 6000) pressures [bar], 'fs1' (N, 600) [L/min], 'TS' (N,), 'CP' (N,), 'EPS' (N,)
    meta: tcmd (N,), tcmd_k {k: (N,)}, relief (N,), Q_nom (N,), per-accumulator V0_nom / p0_nom (N,)
    returns X (N, MAXN, FD), types (MAXN,), adjacency (MAXN, MAXN), mask (MAXN,), node names"""
    g = topo["graph"]; names = g["nodes"]; N = len(sig["TS"]); X = np.zeros((N, MAXN, FD), np.float32)
    sens_of = {v: k for k, v in g["sensors"].items()}
    relief, Q = meta["relief"], meta["Q_nom"]; tcmd = meta["tcmd"]
    chain = [nm for nm in names if nm.startswith(("acc", "junction"))]
    for j, nm in enumerate(names):
        ty = ntype(nm); phys = np.zeros((N, NPHYS)); spec = np.zeros((N, NSPEC)); stats = np.zeros((N, NSTAT)); has = 0.0
        sname = sens_of.get(nm)
        if sname and sname.startswith("p"):
            stats = np.stack([seg_stats(sig[sname][i:i + 1], tcmd[i], relief[i])[0] for i in range(N)])
            has = 1.0
        if ty == "pump":
            phys[:, 0] = 1 - sig["fs1"][:, 300:380].mean(1) / Q
            phys[:, 1] = (sig["p1"][:, 10:90].mean(1) - sig["p1"][:, 0:5].mean(1)) / relief
            phys[:, 2] = sig["EPS"] / (Q / 60000 * relief * 1e5)
            spec[:, 0], spec[:, 1] = Q / 10, relief / 200
        elif ty == "acc":
            i = int(nm[3:]); A = meta["acc"][i]
            phys[:, 0] = p0_estimate(sig[f"p{i}"], relief, Q, A["V0_nom"], sig["TS"]) / A["p0_nom"]
            phys[:, 1] = (sig[f"p{i}"][:, 10:90].mean(1) - sig[f"p{i}"][:, 0:5].mean(1)) / relief
            spec[:, 0], spec[:, 1] = A["V0_nom"], A["p0_nom"] / relief
        elif ty in ("restriction", "line"):
            i = int(nm[len(ty):]); dp = sig[f"p{i}"][:, 3000:3800] - sig[f"p{i + 1}"][:, 3000:3800]
            phys[:, 0], phys[:, 1] = dp.mean(1) / relief, dp.std(1) / relief
        elif ty == "valve":
            k = int(nm[5:]); tc = tcmd if k == 1 else meta["tcmd_k"][k]
            pb = sig[f"pb{k}"]; d25 = np.full(N, np.nan); d90 = np.full(N, np.nan)
            for i in range(N): d25[i], d90[i] = (v[0] for v in valve_delays(pb[i:i + 1], tc[i]))
            up = chain[topo["attach"][k - 1] - 1]; ui = int(up[3:] if up.startswith("acc") else up[8:])
            phys[:, 0], phys[:, 1] = d25, d90
            phys[:, 2] = (sig[f"p{ui}"][:, 2100:2800] - pb[:, 2100:2800]).mean(1) / relief
        elif ty == "cooler":
            phys[:, 0] = sig["CP"] * 1000 / np.maximum(sig["EPS"], 1.0); phys[:, 1] = sig["CP"]
        elif ty == "tank":
            phys[:, 0] = sig["TS"] / 50
        X[:, j, :NPHYS] = phys; X[:, j, NPHYS:NPHYS + NSTAT] = stats; X[:, j, NPHYS + NSTAT:NPHYS + NSTAT + NSPEC] = spec
        X[:, j, NPHYS + NSTAT + NSPEC] = has; X[:, j, NPHYS + NSTAT + NSPEC + 1 + TYPES.index(ty)] = 1
    A = np.zeros((MAXN, MAXN), np.float32)
    for a, b in g["edges"]: A[names.index(a), names.index(b)] = A[names.index(b), names.index(a)] = 1
    types = np.full(MAXN, -1); types[:len(names)] = [TYPES.index(ntype(nm)) for nm in names]
    mask = np.zeros(MAXN, np.float32); mask[:len(names)] = 1
    return X, types, A, mask, names


def align(X, groups, ref, types):
    """healthy-reference alignment per group (circuit / condition) on the physics + stats + (not spec / type) columns"""
    Y = X.copy(); cols = range(NPHYS + NSTAT)
    for gk in np.unique(groups):
        m = groups == gk; r = m & ref
        if r.sum() == 0: raise ValueError(f"no reference cycles for group {gk}")
        med = np.nanmedian(X[r], 0)                                    # (MAXN, FD)
        for j in range(MAXN):
            if types[j] < 0: continue
            ratio = RATIO_SLOTS.get(TYPES[types[j]], [])
            for c in cols:
                if c in ratio: Y[m, j, c] = X[m, j, c] / med[j, c] if abs(med[j, c]) > 1e-9 else np.nan
                else: Y[m, j, c] = X[m, j, c] - med[j, c]
    return Y


def sensor_model(P, FS1, cid, tid, seed, on=True):
    """per circuit/sensor offset + lag, per cycle noise; deterministic"""
    if not on: return P, FS1
    P = P.copy(); FS1 = FS1.copy(); rng = np.random.default_rng(seed + 1000 * tid)
    for c in np.unique(cid):
        m = cid == c; S = P.shape[1]
        off = rng.normal(0, 1.5, S); tau = rng.uniform(0.005, 0.05, S); gain = rng.uniform(0.97, 1.06)
        for s in range(S):
            x = lag_filter(P[m, s].astype(np.float64), tau[s]) + off[s]
            P[m, s] = np.where(P[m, s] > 1, x, P[m, s]) + rng.uniform(0.1, 0.4) * rng.standard_normal(x.shape)
        FS1[m] = FS1[m] * gain + 0.05 * rng.standard_normal(FS1[m].shape)
    return P, FS1


def load_sim(folder, sensor_on, seed=0):
    out = {}
    for f in sorted(glob.glob(os.path.join(E18, folder, "T*.npz")), key=lambda s: int(os.path.basename(s)[1:-4])):
        d = np.load(f, allow_pickle=False); topo = json.loads(str(d["topology_json"])); circ = json.loads(str(d["circuits_json"]))
        cid = d["cid"]; N = len(cid)
        P, FS1 = sensor_model(d["P"], d["FS1"], cid, topo["tid"], seed, sensor_on)
        names = list(d["sensor_names"]); sig = {nm.replace("_bar", ""): P[:, i].astype(np.float64) for i, nm in enumerate(names)}
        sig["fs1"] = FS1.astype(np.float64)
        g = np.random.default_rng(seed + 7 + topo["tid"])
        sig["TS"] = d["oil_T"] + (0.2 * g.standard_normal(N) if sensor_on else 0)
        sig["CP"] = d["CP_kW"] * (1 + (0.03 * g.standard_normal(N) if sensor_on else 0))
        sig["EPS"] = d["Q_lpm"] / 60000 * (sig["p1"].mean(1) + 1) * 1e5 / d["eta_pump"]
        Cs = [circ[str(int(c))] for c in cid]
        meta = dict(tcmd=d["events"][:, 0], tcmd_k={k: d["events"][:, 4 + k] for k in range(2, topo["nb"] + 1)},
                    relief=np.array([C["p_relief_bar"] for C in Cs]), Q_nom=np.array([C["Q_nom_lpm"] for C in Cs]), acc={})
        for i in range(1, topo["n"] + 1):
            if topo["acc"][i - 1]:
                meta["acc"][i] = dict(V0_nom=np.array([[A["V0_nom_L"] for A in C["acc"] if A["node"] == i][0] for C in Cs]),
                                      p0_nom=np.array([[A["p0_nom"] for A in C["acc"] if A["node"] == i][0] for C in Cs]))
        X, types, A, mask, gnames = build_graph_features(topo, sig, meta, Cs)
        # labels per node
        Yn = np.full((N, MAXN), np.nan, np.float32)
        for j, nm in enumerate(gnames):
            if nm == "pump": Yn[:, j] = d["pump_d"] / np.sqrt(meta["Q_nom"] / 7.5)
            elif nm.startswith("acc"): Yn[:, j] = d["acc_ratio"][:, int(nm[3:]) - 1]
            elif nm.startswith("valve"): Yn[:, j] = d["valve_s"][:, int(nm[5:]) - 1]
            elif nm == "cooler": Yn[:, j] = d["cooler_eta"]
        out[topo["tid"]] = dict(X=X, Y=Yn, types=types, A=A, mask=mask, names=gnames, cid=cid, topo=topo,
                                warmup=d["warmup"], oil_T=d["oil_T"])
    return out


def build_sim(a):
    main = load_sim(a.data, not a.no_sensor); comm = load_sim(a.comm, not a.no_sensor, seed=1)
    Xs, Ys, T, Ad, M, tid, uid, ref, fam = [], [], [], [], [], [], [], [], []
    for k in main:
        for D, isref in [(main[k], False), (comm[k], True)]:
            n = len(D["cid"]); Xs.append(D["X"]); Ys.append(D["Y"]); T.append(np.repeat(D["types"][None], n, 0))
            Ad.append(np.repeat(D["A"][None], n, 0)); M.append(np.repeat(D["mask"][None], n, 0))
            tid.append(np.full(n, k)); uid.append(k * 100 + D["cid"]); ref.append(np.full(n, isref)); fam.append(np.full(n, D["topo"]["family"]))
    X = np.concatenate(Xs); uid = np.concatenate(uid); ref = np.concatenate(ref); types = np.concatenate(T)
    Xa = np.empty_like(X)
    for u in np.unique(uid):
        m = uid == u; Xa[m] = align(X[m], np.zeros(m.sum()), ref[m], types[m][0])
    np.savez_compressed(os.path.join(HERE, a.out), X_raw=X, X=Xa, Y=np.concatenate(Ys), types=types, A=np.concatenate(Ad), mask=np.concatenate(M),
                        tid=np.concatenate(tid), uid=uid, ref=ref, family=np.concatenate(fam))
    nan = np.isnan(Xa[:, :, :NPHYS + NSTAT]).mean()
    print(f"saved {a.out}: {len(X)} graphs ({ref.sum()} reference), {len(np.unique(uid))} circuits, NaN fraction {nan:.4f}")


def build_zema(a):
    """real ZeMA rig as a graph of the ZeMA-type topology T0 (pump, tank, cooler, acc1, valve1, load1)"""
    d = np.load(os.path.join(os.environ.get("HYD_DATA_DIR", "data"), "hyd.npz")); y = d["profile"]; R = len(y)
    topo = json.load(open(os.path.join(E18, "topologies.json")))[0]
    sig = dict(p1=d["PS1"].astype(float), pb1=d["PS2"].astype(float), fs1=d["FS1"].astype(float), TS=d["TS1"].mean(1),
               CP=d["CP"].mean(1), EPS=d["EPS1"].mean(1))
    meta = dict(tcmd=np.full(R, 9.32), tcmd_k={}, relief=np.full(R, 191.5), Q_nom=np.full(R, 7.5),
                acc={1: dict(V0_nom=np.full(R, 0.6), p0_nom=np.full(R, 130.0))})
    X, types, A, mask, names = build_graph_features(topo, sig, meta, None)
    np.savez_compressed(os.path.join(HERE, a.out), X_raw=X, types=types, A=A, mask=mask, names=np.array(names), profile=y)
    print(f"saved {a.out}: {R} ZeMA cycles as graph {names}; NaN fraction {np.isnan(X[:, :, :NPHYS + NSTAT]).mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--comm", default="data_comm")
    ap.add_argument("--out", default="feats_v3.npz"); ap.add_argument("--no-sensor", action="store_true"); ap.add_argument("--zema", action="store_true")
    a = ap.parse_args()
    build_zema(a) if a.zema else build_sim(a)
