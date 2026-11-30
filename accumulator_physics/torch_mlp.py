"""[3] fault identification rerun with a PyTorch MLP (W13), same data, folds, features and adaptation as course_pipeline.py.
 A "W13 replica"   : hidden 64-32, ReLU, Dropout 0.3, SGD lr 0.01 momentum 0.5, batch 64, early stop on validation loss (same as numpy MLP)
 B "val-tuned"     : small grid chosen on the validation split only (hidden, dropout, optimizer SGD/Adam, weight decay)
Each result is the mean over 3 seeds (seed std shown). The held-out cooler condition is scored once per seed.
Run from 1122POC/00_공통데이터."""
import numpy as np, json, warnings, time, sys, itertools
import torch, torch.nn as nn
import os
from pathlib import Path
from feat import FoldFeatures, impute_from_train
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(1)   # tiny matrices: 1 thread is faster than 8
COMPS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["accumulator", "valve", "pump"]
rng0 = np.random.default_rng(0)

features = FoldFeatures()
h = np.load("p0.npz"); d = features.raw
y = features.y
cool, valve, pump, acc = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
T = d["TS1"][:, :2].mean(1).astype(float)
P0 = h["p0_n1.4_Qnom_20C"]
FS1, PS2 = d["FS1"].astype(float), d["PS2"].astype(float)
LEAK = 1 - FS1[:, 300:380].mean(1) / 7.5
DELAY = 9.0 + np.argmax(PS2[:, 900:] > 50, 1) / 100 - 9.32
PHYS_RAW = np.c_[P0, LEAK, DELAY, T]
healthy = (acc == 130) & (valve == 100) & (pump == 0)
LAB = {"accumulator": acc, "valve": valve, "pump": pump}


def folds():  # identical to course_pipeline.py (same rng0 draw order)
    for c in [3, 20, 100]:
        src = np.flatnonzero(cool != c); tst = np.flatnonzero(cool == c)
        combo = acc[src] * 1000 + valve[src] * 10 + pump[src]
        tr, va = train_test_split(src, test_size=0.25, random_state=0, stratify=combo)
        ad = rng0.choice(tst[healthy[tst]], min(20, healthy[tst].sum()), replace=False)
        yield c, tr, va, np.setdiff1d(tst, ad), ad


FOLDS = list(folds())


def adapt(Xs, idx_ref_src, X_tgt, idx_ad):
    return X_tgt - X_tgt[idx_ad].mean(0) + Xs[idx_ref_src].mean(0)


def featset(name, tr, d_pca=None):
    PHYS = impute_from_train(PHYS_RAW, tr)
    if name == "physics":
        sc = StandardScaler().fit(PHYS[tr]); return lambda X: sc.transform(X), PHYS
    I = features.intervals(tr).to_numpy()
    sc = StandardScaler().fit(I[tr]); pca = PCA(d_pca, random_state=0).fit(sc.transform(I[tr]))
    if name == "stats":
        return lambda X: pca.transform(sc.transform(X)), I
    sp = StandardScaler().fit(PHYS[tr]); sz = StandardScaler().fit(pca.transform(sc.transform(I[tr])))
    return (lambda X: np.c_[sz.transform(pca.transform(sc.transform(X[:, :I.shape[1]]))), sp.transform(X[:, I.shape[1]:])]), np.c_[I, PHYS]


def train(Xtr, ytr, Xva, yva, n_out, hidden=(64, 32), p=0.3, opt="sgd", lr=0.01, wd=0.0, seed=0, epochs=300, bs=64, patience=30):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    layers, a = [], Xtr.shape[1]
    for hdim in hidden:
        layers += [nn.Linear(a, hdim), nn.ReLU(), nn.Dropout(p)]; a = hdim
    net = nn.Sequential(*layers, nn.Linear(a, n_out))
    o = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.5, weight_decay=wd) if opt == "sgd" else \
        torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Xt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)
    Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva)
    lossf = nn.CrossEntropyLoss(); best, state, wait = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xt), generator=g).split(bs):
            o.zero_grad(); lossf(net(Xt[idx]), yt[idx]).backward(); o.step()
        net.eval()
        with torch.no_grad(): lv = lossf(net(Xv), yv).item()
        if lv < best - 1e-4: best, state, wait = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait > patience: break
    net.load_state_dict(state); net.eval()
    return lambda X: net(torch.tensor(X, dtype=torch.float32)).argmax(1).numpy()


CFG_A = [dict(hidden=(64, 32), p=0.3, opt="sgd", lr=0.01, wd=0.0)]
CFG_B = [dict(hidden=hd, p=p, opt=op, lr=lr, wd=wd) for hd, p, (op, lr), wd in
         itertools.product([(16,), (64, 32)], [0.0, 0.3], [("sgd", 0.01), ("adam", 0.003)], [0.0, 1e-3])]
SEEDS = [0, 1, 2]
out = {}; t0 = time.time()
print(f"torch {torch.__version__}; configs A={len(CFG_A)} B={len(CFG_B)}; seeds {SEEDS}", flush=True)
for comp, lab in LAB.items():
    if comp not in COMPS: continue
    cls = np.unique(lab); yi = np.searchsorted(cls, lab)
    for fsname in ["stats", "physics", "both"]:
        # B grid only on physics (cost; on stats B == A in the first run: accumulator 0.443 vs 0.436)
        for cname, grid in [("A_W13replica", CFG_A)] + ([("B_valtuned", CFG_B)] if fsname == "physics" else []):
            per_seed = {False: [], True: []}; chosen = []
            for seed in SEEDS:
                rows = {False: [], True: []}
                for c, tr, va, tst, ad in FOLDS:
                    best = None
                    for dd in ([None] if fsname == "physics" else [10, 20, 50]):
                        tf, Xall = featset(fsname, tr, dd); Xtr, Xva = tf(Xall[tr]), tf(Xall[va])
                        for cfg in grid:
                            pr = train(Xtr, yi[tr], Xva, yi[va], len(cls), seed=seed, **cfg)
                            s = f1_score(yi[va], pr(Xva), average="macro")
                            if best is None or s > best[0]: best = (s, pr, tf, Xall, dd, cfg)
                    _, pr, tf, Xall, dd, cfg = best; chosen.append((c, dd, cfg))
                    for adp in ([False, True] if fsname != "stats" else [False]):
                        te = tst
                        Xte = adapt(Xall, tr[healthy[tr]], Xall, ad)[te] if adp else Xall[te]
                        p = pr(tf(Xte)); rows[adp].append((f1_score(yi[te], p, average="macro"), accuracy_score(yi[te], p)))
                for adp in rows:
                    if rows[adp]: per_seed[adp].append(np.mean(rows[adp], 0).tolist() + [r[1] for r in rows[adp]])
            for adp, ps in per_seed.items():
                if not ps: continue
                ps = np.array(ps); key = f"{comp}|{fsname}|{cname}{'+adapt' if adp else ''}"
                out[key] = dict(macroF1=float(ps[:, 0].mean()), acc=float(ps[:, 1].mean()), acc_seed_std=float(ps[:, 1].std()),
                                fold_acc=ps[:, 2:].mean(0).tolist(), chosen=[(c, dd, {k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}) for c, dd, cfg in chosen])
                print(f"  {comp:11s} {fsname:8s} {cname + ('+adapt' if adp else ''):19s} macro-F1 {ps[:, 0].mean():.3f} acc {ps[:, 1].mean():.3f} "
                      f"(seed sd {ps[:, 1].std():.3f})  folds " + " / ".join(f"{v:.2f}" for v in ps[:, 2:].mean(0)) + f"   [{time.time() - t0:.0f}s]", flush=True)
destination = Path(os.environ.get("HYD_COURSE_MLP_OUTPUT", "course_mlp_audited.json"))
destination.parent.mkdir(parents=True, exist_ok=True)
with destination.open("x", encoding="utf-8") as stream:
    json.dump(out, stream, indent=1, default=str)
print("saved results_torch_mlp.json")
