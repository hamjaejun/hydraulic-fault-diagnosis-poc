"""E19 experiments (명세.md section 3): common-representation GB vs physics-feature GNN vs NodeMLP (no CNN).
Splits (all group-wise; reference/commissioning cycles never scored):
  circuit : 5 folds by circuit                         -> P1 (same topologies, new specs)
  family  : leave-one-group-out, group = (n_acc, n_branch) -> P2 / P3 (unseen topology family)
  zema    : train on all simulated circuits, align with 20 ZeMA healthy cycles, score ZeMA once (labels only for scoring)
Model selection: GB = inner group CV (3 folds by circuit or by group) over a small grid; GNN / NodeMLP = small grid
  (layers 2/3 x width 32/64) chosen on an inner validation split of whole groups (circuits or families), early stopping
  on the same split. Seeds 0, 1, 2. Device: CUDA if available.
Usage: python run_v3.py --feats feats_v3.npz --tag main [--splits circuit,family,zema] [--models GB,GNN,NodeMLP] [--seeds 0,1,2]"""
import argparse, json, os, sys, time, numpy as np, torch, torch.nn as nn, warnings
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from features_v3 import TYPES, align, FD, MAXN
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COMP = {"pump": TYPES.index("pump"), "accumulator": TYPES.index("acc"), "valve": TYPES.index("valve"), "cooler": TYPES.index("cooler")}
T0 = time.time()


def log(*s):
    print(f"[{time.time() - T0:6.0f}s]", *s, flush=True)


# ---------------------------------------------------------------- data
def load(path):
    d = np.load(path, allow_pickle=True)
    D = {k: d[k] for k in d.files}
    D["X"] = np.nan_to_num(D["X"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_acc = (D["types"] == TYPES.index("acc")).sum(1); n_br = (D["types"] == TYPES.index("valve")).sum(1)
    D["group"] = n_acc * 10 + n_br
    return D


def common_rep(X, A, types, mask, comp):
    """GB rows = (graph, node of type comp): own node features, mean of neighbour features, global (tank = oil T, cooler),
    structure counts (known spec). Returns rows (R, F), graph index (R,), node index (R,)"""
    ty = COMP[comp]; gi, nj = np.nonzero(types == ty)
    own = X[gi, nj]
    nb = A[gi, nj]                                                    # (R, MAXN)
    nbm = (nb[:, :, None] * X[gi]).sum(1) / np.maximum(nb.sum(1, keepdims=True), 1)
    tank = X[gi, np.argmax(types[gi] == TYPES.index("tank"), 1)]; cool = X[gi, np.argmax(types[gi] == TYPES.index("cooler"), 1)]
    counts = np.stack([(types[gi] == TYPES.index(t)).sum(1) for t in ["acc", "valve", "junction", "restriction", "line"]], 1)
    return np.concatenate([own, nbm, tank[:, :6], cool[:, :6], counts], 1).astype(np.float32), gi, nj


GB_GRID = [dict(learning_rate=0.05, max_leaf_nodes=31), dict(learning_rate=0.1, max_leaf_nodes=15)]


def fit_gb(R, y, groups, seed):
    """inner group CV (3 folds over the given groups) to pick the GB setting, then refit on all rows"""
    ug = np.unique(groups); rng = np.random.default_rng(seed); f_of = {g: i % 3 for i, g in enumerate(rng.permutation(ug))}
    fold = np.array([f_of[g] for g in groups]); best = None
    for j, kw in enumerate(GB_GRID):
        e = []
        for f in range(3):
            tr, va = fold != f, fold == f
            if va.sum() == 0 or tr.sum() == 0: continue
            m = HistGradientBoostingRegressor(max_iter=300, random_state=seed, **kw).fit(R[tr], y[tr])
            e.append(mean_absolute_error(y[va], m.predict(R[va])))
        if best is None or np.mean(e) < best[0]: best = (np.mean(e), j)
    return HistGradientBoostingRegressor(max_iter=300, random_state=seed, **GB_GRID[best[1]]).fit(R, y), best[1]


class GNN(nn.Module):
    def __init__(self, use_graph, d, layers):
        super().__init__(); self.g = use_graph
        self.enc = nn.Sequential(nn.Linear(FD, d), nn.ReLU())
        self.self_ = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)]); self.nei = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.head = nn.ModuleDict({c: nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1)) for c in COMP})

    def forward(self, X, A, M, T):
        h = self.enc(X) * M[..., None]; deg = A.sum(-1, keepdim=True).clamp(min=1)
        for ls, ln in zip(self.self_, self.nei):
            agg = (A @ h) / deg if self.g else torch.zeros_like(h)
            h = torch.relu(ls(h) + ln(agg)) * M[..., None]
        out = torch.zeros(X.shape[0], X.shape[1], device=X.device)
        for c, ty in COMP.items():
            out = torch.where(T == ty, self.head[c](h).squeeze(-1), out)
        return out


NN_GRID = [(2, 32), (2, 64), (3, 32), (3, 64)]


def train_gnn(D, tr, va, use_graph, d, layers, seed, Yn, epochs=60, patience=8):
    torch.manual_seed(seed); m = GNN(use_graph, d, layers).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-4)
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=DEV)
    X, A, M, T, Y = t(D["X"]), t(D["A"]), t(D["mask"]), t(D["types"], torch.long), t(Yn)
    L = ~torch.isnan(Y)
    def loss(idx):
        o = m(X[idx], A[idx], M[idx], T[idx]); l = L[idx]
        return ((o - torch.nan_to_num(Y[idx])) ** 2 * l).sum() / l.sum().clamp(min=1)
    best, state, wait = np.inf, None, 0; g = np.random.default_rng(seed); trt = torch.as_tensor(tr, device=DEV)
    for ep in range(epochs):
        m.train()
        for b in np.array_split(g.permutation(len(tr)), max(1, len(tr) // 256)):
            opt.zero_grad(); l = loss(trt[b]); l.backward(); opt.step()
        m.eval()
        with torch.no_grad(): lv = float(np.mean([loss(torch.as_tensor(b, device=DEV)).item() for b in np.array_split(va, max(1, len(va) // 2048))]))
        if lv < best - 1e-5: best, state, wait = lv, {k: v.detach().clone() for k, v in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait > patience: break
    m.load_state_dict(state); m.eval(); return m, best


def predict_gnn(m, D, idx):
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=DEV); out = []
    with torch.no_grad():
        for b in np.array_split(idx, max(1, len(idx) // 2048)):
            out.append(m(t(D["X"][b]), t(D["A"][b]), t(D["mask"][b]), t(D["types"][b], torch.long)).cpu().numpy())
    return np.concatenate(out)


def norm_targets(D, train_idx):
    """per-component target standardisation; mean / std from training graphs only (no test labels)"""
    Yn = np.full_like(D["Y"], np.nan); stats = {}
    for c, ty in COMP.items():
        v = D["Y"][train_idx][D["types"][train_idx] == ty]; mu, sd = np.nanmean(v), np.nanstd(v); stats[c] = (mu, sd)
        sel = D["types"] == ty; Yn[sel] = (D["Y"][sel] - mu) / sd
    return Yn, stats


def fit_nn(D, train_idx, inner_group, use_graph, seed):
    """pick (layers, width) on an inner validation split of whole groups; early stopping on the same split"""
    Yn, st = norm_targets(D, train_idx)
    ug = np.unique(inner_group[train_idx]); rng = np.random.default_rng(seed)
    va_g = rng.choice(ug, max(1, len(ug) // 5), replace=False); isva = np.isin(inner_group[train_idx], va_g)
    tr, va = train_idx[~isva], train_idx[isva]; best = None
    for layers, d in NN_GRID:
        m, lv = train_gnn(D, tr, va, use_graph, d, layers, seed, Yn)
        if best is None or lv < best[0]: best = (lv, m, (layers, d))
    return best[1], st, best[2]


# ---------------------------------------------------------------- evaluation helpers
def eval_rows(pred_nodes, D, idx, scored):
    """R2 / MAE per component on scored graphs; pred_nodes (len(idx), MAXN)"""
    res = {}
    for c, ty in COMP.items():
        sel = (D["types"][idx] == ty) & scored[idx][:, None] & ~np.isnan(D["Y"][idx])
        if sel.sum() == 0: continue
        yt, yp = D["Y"][idx][sel], pred_nodes[sel]
        res[c] = dict(R2=float(r2_score(yt, yp)), MAE=float(mean_absolute_error(yt, yp)), n=int(sel.sum()))
    return res


def run_split(D, split, models, seeds):
    scored = ~D["ref"]; out = {}
    if split == "circuit":
        uu = np.unique(D["uid"]); folds = [(f, None) for f in range(5)]
    else:
        folds = [(None, g) for g in np.unique(D["group"])]
    for model in models:
        for seed in seeds:
            pred = np.full(D["Y"].shape, np.nan, np.float32); chosen = []
            if split == "circuit":
                rng = np.random.default_rng(seed); f_of = {u: i % 5 for i, u in enumerate(rng.permutation(np.unique(D["uid"])))}
                fold_of = np.array([f_of[u] for u in D["uid"]])
            for f, g in folds:
                te = np.flatnonzero(fold_of == f) if split == "circuit" else np.flatnonzero(D["group"] == g)
                tr = np.flatnonzero(fold_of != f) if split == "circuit" else np.flatnonzero(D["group"] != g)
                inner = D["uid"] if split == "circuit" else D["group"]
                if model == "GB":
                    for c in COMP:
                        R, gi, nj = common_rep(D["X"], D["A"], D["types"], D["mask"], c)
                        trr = np.isin(gi, tr) & ~np.isnan(D["Y"][gi, nj]); ter = np.isin(gi, te)
                        m, j = fit_gb(R[trr], D["Y"][gi, nj][trr], inner[gi][trr], seed); chosen.append((c, j))
                        pred[gi[ter], nj[ter]] = m.predict(R[ter])
                else:
                    m, st, hp = fit_nn(D, tr, inner, model == "GNN", seed); chosen.append(hp)
                    P = predict_gnn(m, D, te)
                    for c, ty in COMP.items():
                        mu, sd = st[c]; sel = D["types"][te] == ty; P[sel] = P[sel] * sd + mu
                    pred[te] = np.where(D["types"][te] >= 0, P, np.nan)
                log(f"{split:7s} {model:8s} seed {seed} fold {f if g is None else g} done")
            allidx = np.arange(len(D["Y"]))
            res = eval_rows(pred[allidx], D, allidx, scored)
            if split == "family":                                     # per held-out group as well
                res["per_group"] = {int(g): eval_rows(pred[D["group"] == g], D, np.flatnonzero(D["group"] == g), scored) for g in np.unique(D["group"])}
            out[f"{model}|seed{seed}"] = dict(res=res, chosen=[str(c) for c in chosen])
            log(f"{split:7s} {model:8s} seed {seed}: " + " ".join(f"{c} R2 {v['R2']:.3f}" for c, v in res.items() if c in COMP))
    return out


def run_zema(D, Z, models, seeds):
    """train on all simulated circuits, align ZeMA with 20 healthy cycles (pooled / per-condition), score once"""
    sys.path.insert(0, os.path.join(HERE, "..", "e17_full_methodology"))
    from common import load_real, zema_score
    REAL = load_real(np.random.default_rng(0)); out = {}
    zt = np.repeat(Z["types"][None], len(Z["X_raw"]), 0); zA = np.repeat(Z["A"][None], len(zt), 0); zM = np.repeat(Z["mask"][None], len(zt), 0)
    node_of = {c: int(np.flatnonzero(Z["types"] == ty)[0]) for c, ty in COMP.items()}
    for var in ["pooled", "per-condition"]:
        grp = REAL["cool"] if var == "per-condition" else np.zeros(REAL["R"]); ref = REAL["refs"][var]
        ZX = np.nan_to_num(align(Z["X_raw"], grp, ref, Z["types"]), nan=0.0).astype(np.float32)
        ZD = dict(X=ZX, A=zA, types=zt, mask=zM)
        for model in models:
            for seed in seeds:
                allidx = np.arange(len(D["Y"])); P = {}
                if model == "GB":
                    for c in COMP:
                        R, gi, nj = common_rep(D["X"], D["A"], D["types"], D["mask"], c); ok = ~np.isnan(D["Y"][gi, nj])
                        m, _ = fit_gb(R[ok], D["Y"][gi, nj][ok], D["uid"][gi][ok], seed)
                        Rz, gz, nz = common_rep(ZX, zA, zt, zM, c); P[c] = m.predict(Rz)
                else:
                    m, st, hp = fit_nn(D, allidx, D["uid"], model == "GNN", seed)
                    Pz = predict_gnn(m, ZD, np.arange(len(ZX)))
                    for c in COMP: mu, sd = st[c]; P[c] = Pz[:, node_of[c]] * sd + mu
                for c in COMP:
                    if var == "per-condition" and c == "cooler": continue
                    out[f"{model}|seed{seed}|{var}|{c}"] = dict(all=zema_score(P[c], c, REAL["y"], ~ref), stable=zema_score(P[c], c, REAL["y"], ~ref & REAL["stable"]))
                log(f"zema {var:13s} {model:8s} seed {seed}: " + " ".join(
                    f"{c} F1 {out[f'{model}|seed{seed}|{var}|{c}']['all']['macroF1']:.2f} AUC {out[f'{model}|seed{seed}|{var}|{c}']['all']['detect_AUC']:.2f}"
                    for c in COMP if f"{model}|seed{seed}|{var}|{c}" in out))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--feats", default="feats_v3.npz"); ap.add_argument("--zema-feats", default="feats_zema.npz")
    ap.add_argument("--tag", default="main"); ap.add_argument("--splits", default="circuit,family,zema")
    ap.add_argument("--models", default="GB,GNN,NodeMLP"); ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args(); D = load(os.path.join(HERE, a.feats)); models = a.models.split(","); seeds = [int(s) for s in a.seeds.split(",")]
    log(f"device {DEV}; {len(D['Y'])} graphs, {len(np.unique(D['uid']))} circuits, groups {sorted(set(D['group'].tolist()))}")
    res = {}; path = os.path.join(HERE, f"results_{a.tag}.json")
    for split in a.splits.split(","):
        res[split] = run_zema(D, np.load(os.path.join(HERE, a.zema_feats)), models, seeds) if split == "zema" else run_split(D, split, models, seeds)
        json.dump(res, open(path, "w"), indent=1, default=float)
    log("done")
