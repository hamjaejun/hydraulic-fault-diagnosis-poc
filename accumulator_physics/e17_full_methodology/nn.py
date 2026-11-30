"""Methodology ladder, deep part (PyTorch, CPU)
 1D-CNN multi-task (4 heads) on raw signals vs healthy-reference residual signals; 1D-CNN single-task (residual) for the
 multi-task vs single-task comparison; GNN on the component graph vs the same network without message passing (graph ablation).
 SIM  : held-out circuits (outer fold 0 of the 5 circuit folds); GNN also leave-one-topology-out (4 runs).
 ZeMA : train on all sim circuits (early stopping on 20 % held-out sim circuits), adapt with ZeMA healthy cycles only
        (residual signals / aligned node features use the ZeMA healthy reference), test once on the other ZeMA cycles.
Run: python nn.py"""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, warnings
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from common import *
from label_scaling import fit_label_scale, masked_mse
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(int(os.environ.get("HYD_TORCH_THREADS", "8"))); rng = np.random.default_rng(0); t0 = time.time()
SIM = load_sim(rng); REAL = load_real(rng); s, r = SIM["sig"], REAL["sig"]
Ys = np.stack([SIM["Y"][c] for c in COMPS], 1)                      # (N, 4) physical severities
circ_all = np.unique(SIM["sys"]); outer = {c: i % 5 for i, c in enumerate(np.random.default_rng(0).permutation(circ_all))}
ofold = np.array([outer[c] for c in SIM["sys"]])

# ------------------------------------------------------------------ inputs
Xsig = {"sim": signals(s["PS1"], s["PS2"], s["FS1"]), "real": signals(r["PS1"], r["PS2"], r["FS1"])}
FPh = {"sim": physics(s["PS1"], s["PS2"], s["FS1"], s["TS"], s["CP"], s["EPS"], *SIM["spec"]),
       "real": physics(r["PS1"], r["PS2"], r["FS1"], r["TS"], r["CP"], r["EPS"], *REAL["spec"])}
FSt = {"sim": stats(s["PS1"], s["PS2"], s["FS1"], s["TS"], s["CP"], s["EPS"]), "real": stats(r["PS1"], r["PS2"], r["FS1"], r["TS"], r["CP"], r["EPS"])}
P3 = {"sim": np.c_[[s["PS3"][:, a:b].mean(1) for a, b in [(10, 90), (940, 1000), (1100, 1800), (3100, 3800)]]].T,
      "real": np.zeros((REAL["R"], 4))}


def inputs(dom, mode, groups=None, ref=None):
    """mode 'raw' or 'residual' -> signals (N,3,600) + side scalars; plus aligned node features for the GNN"""
    if mode == "raw":
        X = Xsig[dom]; side = np.c_[FPh[dom][:, 4], FPh[dom][:, 5] / 50]
    else:
        X = align_signals(Xsig[dom], groups, ref).astype(np.float32)
        A = align(FPh[dom], PHYS_KIND, groups, ref); side = np.c_[A[:, 4] - 1, A[:, 5] / 10]
    return X, np.nan_to_num(side, nan=0.0).astype(np.float32)


NODE_TYPES = ["pump", "accA", "accB", "valve", "valveB", "load", "loadB", "line", "restriction", "cooler", "tank"]
TARGET_NODE = {"pump": "pump", "accumulator": "accA", "valve": "valve", "cooler": "cooler"}
MAXN, FD = 8, 6


def node_features(dom, groups, ref, topo_of):
    Ap = np.nan_to_num(align(FPh[dom], PHYS_KIND, groups, ref), nan=0.0)
    As = np.nan_to_num(align(FSt[dom], ["diff"] * FSt[dom].shape[1], groups, ref), nan=0.0)
    A3 = np.nan_to_num(align(P3[dom], ["diff"] * 4, groups, ref), nan=0.0)
    st = lambda sig, seg, m=0: As[:, sig * 16 + seg * 2 + m]
    n = len(Ap); z = np.zeros(n)
    feat = {"pump": [Ap[:, 1] * 10, As[:, 50] / 100, st(2, 5)], "accA": [(Ap[:, 0] - 1) * 5, st(0, 0) / 5, st(0, 2) / 5, st(0, 5) / 5],
            "valve": [Ap[:, 2] * 10, Ap[:, 3] * 10, st(2, 2), st(2, 5)], "load": [st(1, 3) / 5, st(1, 5) / 5, st(1, 2, 1) / 5],
            "cooler": [(Ap[:, 4] - 1) * 5, As[:, 49]], "tank": [Ap[:, 5] / 10],
            "accB": [A3[:, k] / 5 for k in range(4)], "loadB": [A3[:, k] / 5 for k in range(4)], "restriction": [A3[:, k] / 5 for k in range(4)],
            "line": [], "valveB": []}
    G = SIM["graph"]; H = np.zeros((n, MAXN, FD + len(NODE_TYPES)), np.float32); Adj = np.zeros((n, MAXN, MAXN), np.float32)
    mask = np.zeros((n, MAXN), np.float32); tidx = np.full((n, len(COMPS)), -1)
    for tp in np.unique(topo_of):
        g = G[str(tp)]; rows = topo_of == tp; names = g["nodes"]
        for i, nm in enumerate(names):
            f = feat[nm]
            for k, v in enumerate(f): H[rows, i, k] = v[rows]
            H[rows, i, FD + NODE_TYPES.index(nm)] = 1; mask[rows, i] = 1
        for a, b in g["edges"]:
            ia, ib = names.index(a), names.index(b); Adj[rows, ia, ib] = Adj[rows, ib, ia] = 1
        for c, comp in enumerate(COMPS): tidx[rows, c] = names.index(TARGET_NODE[comp])
    return H, Adj, mask, tidx


# ------------------------------------------------------------------ models
class CNN(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(3, 16, 7, 2, 3), nn.BatchNorm1d(16), nn.ReLU(), nn.Conv1d(16, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.ReLU(),
                               nn.Conv1d(32, 64, 5, 2, 2), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.h = nn.Sequential(nn.Linear(64 + 2, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, n_out))

    def forward(self, x, side): return self.h(torch.cat([self.f(x).squeeze(-1), side], 1))


class GNN(nn.Module):
    def __init__(self, use_graph, d=32, layers=3):
        super().__init__(); self.g = use_graph
        self.enc = nn.Sequential(nn.Linear(FD + len(NODE_TYPES), d), nn.ReLU())
        self.self_ = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)]); self.nei = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.head = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1)) for _ in COMPS])

    def forward(self, H, A, M, T):
        h = self.enc(H) * M[..., None]; deg = A.sum(-1, keepdim=True).clamp(min=1)
        for ls, ln in zip(self.self_, self.nei):
            agg = (A @ h) / deg if self.g else torch.zeros_like(h)
            h = torch.relu(ls(h) + ln(agg)) * M[..., None]
        out = [self.head[c](h[torch.arange(len(h)), T[:, c]]).squeeze(-1) for c in range(len(COMPS))]
        return torch.stack(out, 1)


def train(make, batches_fn, tr_idx, va_idx, targets, run_id, epochs=40, patience=6, lr=2e-3, seed=0):
    torch.manual_seed(seed); m = make(); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    labels = Ys[:, targets]
    mean, scale = fit_label_scale(labels[tr_idx])
    Yn = torch.tensor((labels - mean) / scale, dtype=torch.float32)
    if not Yn[va_idx].isfinite().any():
        raise ValueError("Early stopping requires observed validation labels")
    best, state, wait = np.inf, None, 0; g = np.random.default_rng(seed)
    for ep in range(epochs):
        m.train()
        for b in np.array_split(g.permutation(tr_idx), max(1, len(tr_idx) // 128)):
            if not Yn[b].isfinite().any():
                continue
            opt.zero_grad()
            loss = masked_mse(m(*batches_fn(b)), Yn[b])
            loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): lv = float(masked_mse(m(*batches_fn(va_idx)), Yn[va_idx]))
        if lv < best - 1e-4: best, state, wait = lv, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait > patience: break
    m.load_state_dict(state)
    m.eval()
    normalization.append({"fit": run_id, "targets": [COMPS[i] for i in targets], "mean": mean.tolist(),
                          "scale": scale.tolist(), "train_circuits": np.unique(SIM["sys"][tr_idx]).tolist(),
                          "validation_circuits": np.unique(SIM["sys"][va_idx]).tolist(),
                          "observed_train_labels": np.isfinite(labels[tr_idx]).sum(0).tolist()})
    return m, mean, scale


def predict(fitted, batches_fn, idx):
    m, mean, scale = fitted
    with torch.no_grad(): out = torch.cat([m(*batches_fn(b)) for b in np.array_split(idx, max(1, len(idx) // 512))]).numpy()
    return out * scale + mean


def split_val(idx, seed):
    circ = np.unique(SIM["sys"][idx]); va_c = np.random.default_rng(seed).choice(circ, max(1, len(circ) // 5), replace=False)
    va = np.isin(SIM["sys"][idx], va_c); return idx[~va], idx[va]


normalization = []
res = {"sim": {}, "sim_regression_errors": {}, "zema": {}, "gnn_lotopo": {},
       "topology_regression_errors": {}, "label_normalization": normalization,
       "target_split": REAL["target_split"]}
heldout = np.flatnonzero(ofold == 0); pool = np.flatnonzero(ofold != 0); everything = np.arange(SIM["N"])
ZVARS = ["pooled", "per-condition"]


def sim_report(name, pred, targets, idx):
    out = {}
    for j, c in enumerate(targets):
        comp = COMPS[c]; ok = idx[np.isfinite(SIM["Y"][comp][idx]) & ~SIM["ref"][idx]]
        pj = pred[np.searchsorted(idx, ok), j]
        y = SIM["Y"][comp][ok]
        out[comp] = float(r2_score(y, pj))
        res["sim_regression_errors"].setdefault(name, {})[comp] = {
            "mae": float(mean_absolute_error(y, pj)), "rmse": float(root_mean_squared_error(y, pj)),
            "n_evaluation": len(y), "unlabeled_rows": int((~np.isfinite(SIM["Y"][comp][idx]) & ~SIM["ref"][idx]).sum()),
        }
    res["sim"][name] = out; print(f"  sim held-out circuits {name:22s} R2 " + " ".join(f"{k} {v:.3f}" for k, v in out.items()), flush=True)


def zema_report(name, pred_fn, targets):
    for var in ZVARS:
        grp = REAL["cool"] if var == "per-condition" else np.zeros(REAL["R"]); ref = REAL["refs"][var]
        P = pred_fn(grp, ref); test = REAL["test"]
        for j, c in enumerate(targets):
            comp = COMPS[c]
            if var == "per-condition" and comp == "cooler": continue
            sc = zema_score(P[:, j], comp, REAL["y"], test); st = zema_score(P[:, j], comp, REAL["y"], test & REAL["stable"])
            res["zema"][f"{name}|{var}|{comp}"] = dict(all=sc, stable=st)
            print(f"  ZeMA {name:22s} {var:13s} {comp:11s} acc {sc['acc']:.3f} F1 {sc['macroF1']:.3f} rho {sc['spearman']:+.2f} "
                  f"AUC {sc['detect_AUC']:.3f} | stable acc {st['acc']:.3f}", flush=True)


# ------------------------------------------------------------------ 1D-CNN
for mode in ["raw", "residual"]:
    Xs, Ss = inputs("sim", mode, SIM["sys"], SIM["ref"]); Xt, St = torch.tensor(Xs), torch.tensor(Ss)
    bf = lambda b: (Xt[b], St[b])
    configs = [(f"CNN-MT-{mode}", [0, 1, 2, 3])] + ([(f"CNN-ST-{mode}-{COMPS[c]}", [c]) for c in range(4)] if mode == "residual" else [])
    for name, targets in configs:
        tr, va = split_val(pool, 1); m = train(lambda: CNN(len(targets)), bf, tr, va, targets, f"{name}|circuit-fold-0")
        sim_report(name, predict(m, bf, heldout), targets, heldout)
        tr, va = split_val(everything, 2); m = train(lambda: CNN(len(targets)), bf, tr, va, targets, f"{name}|real-transfer")

        def pf(grp, ref, m=m, targets=targets, mode=mode):
            Xr, Sr = inputs("real", mode, grp, ref); Xr_t, Sr_t = torch.tensor(Xr), torch.tensor(Sr)
            return predict(m, lambda b: (Xr_t[b], Sr_t[b]), np.arange(REAL["R"]))
        zema_report(name, pf, targets); print(f"  [{time.time() - t0:.0f}s]", flush=True)
        save_result(res, "nn_results.json")

# ------------------------------------------------------------------ GNN vs no-graph
H, A, M, T = node_features("sim", SIM["sys"], SIM["ref"], SIM["topo"])
Ht, At, Mt, Tt = map(torch.tensor, (H, A, M, T)); bfg = lambda b: (Ht[b], At[b], Mt[b], Tt[b])
for use_graph in [True, False]:
    name = "GNN" if use_graph else "NodeMLP(no graph)"
    tr, va = split_val(pool, 1); m = train(lambda: GNN(use_graph), bfg, tr, va, [0, 1, 2, 3], f"{name}|circuit-fold-0")
    sim_report(name, predict(m, bfg, heldout), [0, 1, 2, 3], heldout)
    for tp in range(4):                                  # leave-one-topology-out
        te = np.flatnonzero(SIM["topo"] == tp); trp = np.flatnonzero(SIM["topo"] != tp); tr, va = split_val(trp, 3)
        mm = train(lambda: GNN(use_graph), bfg, tr, va, [0, 1, 2, 3], f"{name}|topology-{tp}"); P = predict(mm, bfg, te)
        out = {}
        for j, comp in enumerate(COMPS):
            labels = SIM["Y"][comp][te]
            ok = np.isfinite(labels) & ~SIM["ref"][te]
            y, p = labels[ok], P[ok, j]
            out[comp] = float(r2_score(y, p))
            res["topology_regression_errors"].setdefault(f"{name}|T{tp}", {})[comp] = {
                "mae": float(mean_absolute_error(y, p)), "rmse": float(root_mean_squared_error(y, p)),
                "n_evaluation": len(y), "unlabeled_rows": int((~np.isfinite(labels) & ~SIM["ref"][te]).sum()),
            }
        res["gnn_lotopo"][f"{name}|T{tp}"] = out
        print(f"  leave-topology-out {name:18s} T{tp}: " + " ".join(f"{k} {v:.3f}" for k, v in out.items()), flush=True)
    tr, va = split_val(everything, 2); m = train(lambda: GNN(use_graph), bfg, tr, va, [0, 1, 2, 3], f"{name}|real-transfer")

    def pfg(grp, ref, m=m):
        Hr, Ar, Mr, Tr = map(torch.tensor, node_features("real", grp, ref, np.zeros(REAL["R"], int)))
        return predict(m, lambda b: (Hr[b], Ar[b], Mr[b], Tr[b]), np.arange(REAL["R"]))
    zema_report(name, pfg, [0, 1, 2, 3]); print(f"  [{time.time() - t0:.0f}s]", flush=True)
    save_result(res, "nn_results.json")
print(f"done {time.time() - t0:.0f}s")
