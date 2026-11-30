"""Real-data base model built only with course methods (CABD 2026-2, weeks 9-13), evaluated on UCI/ZeMA.
Outer split: leave-one-cooler-condition-out (unseen oil temperature; the leakage-safe split found in E01/E08/E09).
Inside the two source conditions: stratified 75/25 train/validation. StandardScaler / PCA fitted on training rows only;
PCA dimension, thresholds, alphas, C, K are chosen on validation; the held-out condition is scored once.
 [2] detection   : PCA reconstruction error fitted on HEALTHY training cycles (W12 A03-A07), AP / ROC-AUC / F1
 [3] identification: logistic regression, numpy MLP (dropout, SGD+momentum, backprop; W13), RF reference; macro-F1
 [4] severity    : Linear / Ridge / Lasso / ElasticNet on accumulator precharge (bar) (W9); R2 / MAE / RMSE
 [5] clustering  : K-means (silhouette-chosen K), ARI; DBSCAN noise; unknown-fault test (valve 73 % removed from training)
 [6] adaptation  : healthy-reference standardisation with k=20 healthy cycles of the target condition (removed from test)
Run from 1122POC/00_공통데이터."""
import numpy as np, json, warnings, os
from pathlib import Path
from feat import FoldFeatures, impute_from_train
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, accuracy_score,
                             r2_score, mean_absolute_error, mean_squared_error, silhouette_score, adjusted_rand_score)
warnings.filterwarnings("ignore")
rng0 = np.random.default_rng(0)

# ------------------------------------------------------------------ data
features = FoldFeatures()
h = np.load("p0.npz"); d = features.raw
y = features.y
cool, valve, pump, acc = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
T = d["TS1"][:, :2].mean(1).astype(float)
P0 = h["p0_n1.4_Qnom_20C"]
FS1, PS2 = d["FS1"].astype(float), d["PS2"].astype(float)
LEAK = 1 - FS1[:, 300:380].mean(1) / 7.5
DELAY = 9.0 + np.argmax(PS2[:, 900:] > 50, 1) / 100 - 9.32
PHYS_RAW = np.c_[P0, LEAK, DELAY, T]; PHYS_names = ["p0_20C[bar]", "leak_fraction", "V10_delay[s]", "oil_T[C]"]
healthy = (acc == 130) & (valve == 100) & (pump == 0)
faulty = ~healthy
LAB = {"accumulator": acc, "valve": valve, "pump": pump}
print(f"cycles {len(y)}, healthy {healthy.sum()}, physics {PHYS_names}")
print("healthy cycles per cooler condition:", {int(c): int((healthy & (cool == c)).sum()) for c in [3, 20, 100]})


def make_folds():
    for c in [3, 20, 100]:
        src = np.flatnonzero(cool != c); tst = np.flatnonzero(cool == c)
        combo = acc[src] * 1000 + valve[src] * 10 + pump[src]
        tr, va = train_test_split(src, test_size=0.25, random_state=0, stratify=combo)
        ad = rng0.choice(tst[healthy[tst]], min(20, healthy[tst].sum()), replace=False)   # [6] target healthy cycles
        evaluation = np.setdiff1d(tst, ad)
        assert not np.intersect1d(ad, evaluation).size
        yield c, tr, va, evaluation, ad


FOLDS = list(make_folds())


def folds():
    return iter(FOLDS)


def adapt(Xs, idx_ref_src, X_tgt, idx_ad):
    """[6] healthy-reference standardisation: move target so its healthy mean matches the source healthy mean."""
    return X_tgt - X_tgt[idx_ad].mean(0) + Xs[idx_ref_src].mean(0)


def featset(name, tr, d_pca=None):
    """returns a function mapping row indices -> feature matrix (scaler/PCA fitted on tr only)"""
    PHYS = impute_from_train(PHYS_RAW, tr)
    if name == "physics":
        sc = StandardScaler().fit(PHYS[tr]); return lambda X: sc.transform(X), PHYS
    I = features.intervals(tr).to_numpy()
    sc = StandardScaler().fit(I[tr]); pca = PCA(d_pca, random_state=0).fit(sc.transform(I[tr]))
    if name == "stats":
        return lambda X: pca.transform(sc.transform(X)), I
    sp = StandardScaler().fit(PHYS[tr]); sz = StandardScaler().fit(pca.transform(sc.transform(I[tr])))
    return (lambda X: np.c_[sz.transform(pca.transform(sc.transform(X[:, :I.shape[1]]))), sp.transform(X[:, I.shape[1]:])]), np.c_[I, PHYS]


R = {"reference_policy": "known cooler condition; normal pump, valve, and accumulator",
     "splits": {int(c): {"training_cycle_id": (tr + 1).tolist(), "validation_cycle_id": (va + 1).tolist(),
                        "adaptation_cycle_id": (ad + 1).tolist(), "evaluation_cycle_id": (te + 1).tolist(),
                        "event_samples": features.events(tr), "train_p0_median": float(np.nanmedian(P0[tr])),
                        "missing_p0_train": int(np.isnan(P0[tr]).sum()), "missing_p0_test": int(np.isnan(P0[te]).sum())}
                for c, tr, va, te, ad in FOLDS}}
# ------------------------------------------------------------------ [2] detection
print("\n[2] fault detection by PCA reconstruction error (fitted on healthy training cycles only)")
res2 = {}
for fsname in ["stats", "physics", "both"]:
    for adp in [False, True]:
        rows = []
        for c, tr, va, tst, ad in folds():
            te = tst
            trh = tr[healthy[tr]]
            PHYS = impute_from_train(PHYS_RAW, trh)
            I = features.intervals(trh).to_numpy() if fsname != "physics" else None
            Xall = I if fsname == "stats" else (PHYS if fsname == "physics" else np.c_[I, PHYS])
            best = None
            for dd in [k for k in ([1, 2, 3] if fsname == "physics" else [2, 5, 10, 20, 40]) if k < len(trh) - 1]:
                sc = StandardScaler().fit(Xall[trh]); pca = PCA(dd, random_state=0).fit(sc.transform(Xall[trh]))
                score = lambda Z: ((sc.transform(Z) - pca.inverse_transform(pca.transform(sc.transform(Z)))) ** 2).sum(1)
                ap = average_precision_score(faulty[va], score(Xall[va]))
                if best is None or ap > best[0]: best = (ap, dd, sc, pca, score)
            ap, dd, sc, pca, score = best
            sv = score(Xall[va]); thr_best = None
            for q in [0.90, 0.95, 0.99, 0.995]:
                thr = np.quantile(sv[healthy[va]], q); f1 = f1_score(faulty[va], sv >= thr)
                if thr_best is None or f1 > thr_best[0]: thr_best = (f1, thr, q)
            Xte = adapt(Xall, trh, Xall, ad)[te] if adp else Xall[te]
            st = score(Xte); pred = st >= thr_best[1]
            rows.append(dict(c=c, d=dd, q=thr_best[2], AP=average_precision_score(faulty[te], st), AUC=roc_auc_score(faulty[te], st),
                             F1=f1_score(faulty[te], pred), P=precision_score(faulty[te], pred), Rc=recall_score(faulty[te], pred),
                             FAR=float(np.mean(pred[~faulty[te]])) if (~faulty[te]).any() else np.nan))
        m = {k: float(np.nanmean([r[k] for r in rows])) for k in ["AP", "AUC", "F1", "P", "Rc", "FAR"]}
        res2[f"{fsname}{'+adapt' if adp else ''}"] = dict(mean=m, folds=rows)
        print(f"  {fsname:8s} {'+adapt(k=20)' if adp else '            '} AP {m['AP']:.3f} AUC {m['AUC']:.3f} F1 {m['F1']:.3f} "
              f"precision {m['P']:.3f} recall {m['Rc']:.3f} false-alarm(healthy) {m['FAR']:.3f} | d " + "/".join(str(r['d']) for r in rows), flush=True)
R["detection"] = res2


# ------------------------------------------------------------------ numpy MLP (W13)
class MLP:
    def __init__(self, n_in, n_out, hidden=(64, 32), p_drop=0.3, lr=0.01, mom=0.5, seed=0):
        g = np.random.default_rng(seed); sizes = [n_in, *hidden, n_out]
        self.W = [g.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]; self.vW = [np.zeros_like(w) for w in self.W]; self.vb = [np.zeros_like(v) for v in self.b]
        self.p, self.lr, self.mom, self.g = p_drop, lr, mom, g

    def forward(self, X, train=False):
        A = [X]; masks = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A[-1] @ W + b
            if i < len(self.W) - 1:
                Z = np.maximum(Z, 0)
                m = (self.g.random(Z.shape) > self.p) / (1 - self.p) if train else np.ones_like(Z); Z = Z * m; masks.append(m)
            A.append(Z)
        e = np.exp(A[-1] - A[-1].max(1, keepdims=True)); return A, masks, e / e.sum(1, keepdims=True)

    def fit(self, X, yi, Xv, yv, epochs=300, bs=64, patience=30):
        best = (np.inf, None); wait = 0
        for ep in range(epochs):
            for idx in np.array_split(self.g.permutation(len(X)), max(1, len(X) // bs)):
                A, masks, P = self.forward(X[idx], True); G = P.copy(); G[np.arange(len(idx)), yi[idx]] -= 1; G /= len(idx)
                for i in range(len(self.W) - 1, -1, -1):          # backpropagation
                    gW, gb = A[i].T @ G, G.sum(0)
                    if i > 0: G = (G @ self.W[i].T) * (A[i] > 0) * masks[i - 1]
                    self.vW[i] = self.mom * self.vW[i] - self.lr * gW; self.vb[i] = self.mom * self.vb[i] - self.lr * gb
                    self.W[i] += self.vW[i]; self.b[i] += self.vb[i]
            Pv = self.forward(Xv)[2]; lv = -np.log(Pv[np.arange(len(yv)), yv] + 1e-12).mean()
            if lv < best[0] - 1e-4: best = (lv, ([w.copy() for w in self.W], [c.copy() for c in self.b])); wait = 0
            else:
                wait += 1
                if wait > patience: break
        self.W, self.b = best[1]; return self

    def predict(self, X): return self.forward(X)[2].argmax(1)


# ------------------------------------------------------------------ [3] identification
print("\n[3] fault identification per component (macro-F1 / accuracy on the unseen oil temperature)")
res3 = {}
for comp, lab in LAB.items():
    cls = np.unique(lab); yi = np.searchsorted(cls, lab)
    for fsname in ["stats", "physics", "both"]:
        for model in ["logistic", "MLP", "RF(ref)"]:
            for adp in ([False, True] if fsname != "stats" else [False]):
                rows = []
                for c, tr, va, tst, ad in folds():
                    te = tst
                    best = None
                    for dd in ([None] if fsname == "physics" else [10, 20, 50]):
                        tf, Xall = featset(fsname, tr, dd)
                        Xtr, Xva = tf(Xall[tr]), tf(Xall[va])
                        if model == "logistic":
                            for C in [0.1, 1, 10]:
                                m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, yi[tr]); s = f1_score(yi[va], m.predict(Xva), average="macro")
                                if best is None or s > best[0]: best = (s, m, tf, Xall)
                        elif model == "MLP":
                            m = MLP(Xtr.shape[1], len(cls), seed=0).fit(Xtr, yi[tr], Xva, yi[va]); s = f1_score(yi[va], m.predict(Xva), average="macro")
                            if best is None or s > best[0]: best = (s, m, tf, Xall)
                        else:
                            m = RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(Xtr, yi[tr]); s = f1_score(yi[va], m.predict(Xva), average="macro")
                            if best is None or s > best[0]: best = (s, m, tf, Xall)
                    _, m, tf, Xall = best
                    Xte = adapt(Xall, tr[healthy[tr]], Xall, ad)[te] if adp else Xall[te]
                    p = m.predict(tf(Xte)); rows.append((f1_score(yi[te], p, average="macro"), accuracy_score(yi[te], p)))
                key = f"{comp}|{fsname}|{model}{'+adapt' if adp else ''}"; mf, ma = np.mean(rows, 0)
                res3[key] = dict(macroF1=float(mf), acc=float(ma), folds=[list(map(float, r)) for r in rows])
                print(f"  {comp:11s} {fsname:8s} {model + ('+adapt' if adp else ''):16s} macro-F1 {mf:.3f} acc {ma:.3f}  folds " +
                      " / ".join(f"{r[1]:.2f}" for r in rows), flush=True)
R["identification"] = res3

# ------------------------------------------------------------------ [4] severity regression
print("\n[4] accumulator precharge regression (bar) on the unseen oil temperature")
res4 = {}
for fsname in ["physics", "stats", "both"]:
    for name, mk, grid in [("Linear", lambda a: LinearRegression(), [None]), ("Ridge", lambda a: Ridge(alpha=a), [0.01, 0.1, 1, 10, 100]),
                           ("Lasso", lambda a: Lasso(alpha=a, max_iter=20000), [0.01, 0.1, 0.3, 1, 3]),
                           ("ElasticNet", lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000), [0.01, 0.1, 0.3, 1, 3])]:
        rows = []; nz = []
        for c, tr, va, tst, ad in folds():
            best = None
            for dd in ([None] if fsname == "physics" else [10, 20, 50]):
                tf, Xall = featset(fsname, tr, dd)
                for a in grid:
                    m = mk(a).fit(tf(Xall[tr]), acc[tr]); s = mean_absolute_error(acc[va], m.predict(tf(Xall[va])))
                    if best is None or s < best[0]: best = (s, m, tf, Xall, dd)
            _, m, tf, Xall, dd = best; p = m.predict(tf(Xall[tst]))
            rows.append((r2_score(acc[tst], p), mean_absolute_error(acc[tst], p), np.sqrt(mean_squared_error(acc[tst], p))))
            if name == "Lasso" and fsname == "both": nz.append((int(np.sum(np.abs(m.coef_[:-4]) > 1e-8)), [PHYS_names[k] for k in range(4) if abs(m.coef_[-4 + k]) > 1e-8], dd))
        r2, mae, rmse = np.mean(rows, 0); res4[f"{fsname}|{name}"] = dict(R2=float(r2), MAE=float(mae), RMSE=float(rmse))
        print(f"  {fsname:8s} {name:10s} R2 {r2:6.3f}  MAE {mae:5.2f} bar  RMSE {rmse:5.2f} bar" + (f"  | Lasso kept: {nz}" if nz else ""), flush=True)
R["severity"] = res4

# ------------------------------------------------------------------ [5] clustering and unknown fault
print("\n[5] clustering of physics features (labels used only after fitting)")
res5 = {}
joint = acc * 1000 + valve * 10 + pump
for c, tr, va, tst, ad in folds():
    PHYS = impute_from_train(PHYS_RAW, tr)
    sc = StandardScaler().fit(PHYS[tr][:, :3]); Z = sc.transform(PHYS[:, :3])
    sil = {K: silhouette_score(Z[va], KMeans(K, n_init=10, random_state=0).fit(Z[tr]).predict(Z[va])) for K in range(2, 13)}
    K = max(sil, key=sil.get); km = KMeans(K, n_init=10, random_state=0).fit(Z[tr]); pt = km.predict(Z[tst])
    ari = {k: adjusted_rand_score(v[tst], pt) for k, v in [("joint", joint), *LAB.items()]}
    db = {}
    for eps in [0.2, 0.3, 0.5]:
        lab_db = DBSCAN(eps=eps, min_samples=10).fit_predict(Z[tst]); a = lab_db >= 0
        db[eps] = dict(clusters=int(lab_db.max() + 1), noise=float(np.mean(~a)), ARI_valve=float(adjusted_rand_score(valve[tst][a], lab_db[a])) if a.sum() > 1 else np.nan)
    # unknown fault: remove valve-73 cycles from training/validation; distance to nearest K-means centroid, threshold = 99th pct of validation
    trk, vak = tr[valve[tr] != 73], va[valve[va] != 73]
    PHYS2 = impute_from_train(PHYS_RAW, trk)
    sc2 = StandardScaler().fit(PHYS2[trk][:, :3]); Z2 = sc2.transform(PHYS2[:, :3])
    sil2 = {K2: silhouette_score(Z2[vak], KMeans(K2, n_init=10, random_state=0).fit(Z2[trk]).predict(Z2[vak])) for K2 in range(2, 13)}
    km2 = KMeans(max(sil2, key=sil2.get), n_init=10, random_state=0).fit(Z2[trk])
    dist = lambda X: km2.transform(X).min(1); thr = np.quantile(dist(Z2[vak]), 0.99); flag = dist(Z2[tst]) > thr
    unk = valve[tst] == 73
    res5[c] = dict(K=K, silhouette=float(sil[K]), ARI={k: float(v) for k, v in ari.items()}, DBSCAN=db,
                   unknown_flag_rate_valve73=float(flag[unk].mean()), unknown_flag_rate_others=float(flag[~unk].mean()))
    print(f"  held-out cooler {c:3d}: K={K} (silhouette {sil[K]:.2f}) ARI joint {ari['joint']:.2f} acc {ari['accumulator']:.2f} "
          f"valve {ari['valve']:.2f} pump {ari['pump']:.2f} | DBSCAN eps0.3: {db[0.3]['clusters']} clusters, noise {db[0.3]['noise']:.2f} | "
          f"unknown valve-73 flagged {flag[unk].mean():.2f} vs others {flag[~unk].mean():.2f}", flush=True)
R["clustering"] = res5
out = Path(os.environ.get("HYD_COURSE_OUTPUT", "course_audited.json"))
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("x", encoding="utf-8") as stream:
    json.dump(R, stream, indent=1, default=float)
print("\nsaved results.json")
