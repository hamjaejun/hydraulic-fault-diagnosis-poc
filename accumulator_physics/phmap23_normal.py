"""PHMAP 2023 (JAXA, simulated water propulsion system, 2 MPa, 7 pressure sensors @1 kHz, 1.2 s).
Leave-one-spacecraft-out over the 3 training spacecraft. Per spacecraft: 35 normal, 8 bubble (one per location),
16 valve faults (SV1-4 x opening 0/25/50/75 %). The target spacecraft contributes ONLY k normal cycles (no fault labels).
Tasks: 13-class (normal / bubble location x8 / faulty valve x4), detection, type, and opening-ratio MAE.
Usage: python phmap23_normal.py <path to unzipped 'dataset' folder>"""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

d = sys.argv[1]
L = pd.read_excel(f"{d}/train/labels.xlsx").iloc[1:].reset_index(drop=True)
sv = L.iloc[:, 3:7].astype(float).values; bub = (L.iloc[:, 7:15].values == "Yes")
sc = L["Spacecraft#"].astype(int).values
cls = np.zeros(len(L), int); ratio = np.full(len(L), 100.0)
for i in range(len(L)):
    if bub[i].any(): cls[i] = 1 + int(np.argmax(bub[i]))            # 1..8 bubble location
    elif (sv[i] < 100).any(): cls[i] = 9 + int(np.argmin(sv[i])); ratio[i] = sv[i].min()   # 9..12 valve
typ = np.where(cls == 0, 0, np.where(cls <= 8, 1, 2))
X = np.stack([pd.read_csv(f"{d}/train/data/Case{int(c):03d}.csv").iloc[:, 1:].values.T for c in L["Case#"]])  # (n,7,1201)
print("cases", X.shape, "per spacecraft", np.bincount(sc)[1:], "classes", np.bincount(cls))
MAXLAG = 10


def align(A, ref):  # shift each case so that its summed pressure best matches the reference (integer ms)
    out = np.empty_like(A)
    for i, a in enumerate(A):
        s = [np.dot(np.roll(a.sum(0), -k)[MAXLAG:-MAXLAG], ref.sum(0)[MAXLAG:-MAXLAG]) for k in range(-MAXLAG, MAXLAG + 1)]
        out[i] = np.roll(a, -(int(np.argmax(s)) - MAXLAG), 1)
    return out


def knn_predict(Ftr, ytr, Fte, k=1):
    D = ((Fte[:, None, :] - Ftr[None]) ** 2).sum(-1); nn = np.argsort(D, 1)[:, :k]
    return ytr[nn[:, 0]], nn


def run(variant, k_ref, model, rep):
    rng = np.random.default_rng(rep); out = []
    for t in [1, 2, 3]:
        tr_mask = sc != t
        ref_t = rng.choice(np.flatnonzero((sc == t) & (cls == 0)), k_ref, replace=False) if k_ref else np.array([], int)
        te = np.setdiff1d(np.flatnonzero(sc == t), ref_t)
        Z = X.copy()
        if variant != "raw":
            for s in [1, 2, 3]:
                refs = ref_t if s == t else np.flatnonzero((sc == s) & (cls == 0))
                m = Z[refs].mean(0)
                if variant == "align+sub":
                    Z[sc == s] = align(Z[sc == s], m); m = Z[refs].mean(0)
                Z[sc == s] = Z[sc == s] - m
        F = Z.reshape(len(Z), -1); tr = np.flatnonzero(tr_mask)
        if model == "1-NN":
            p, nn = knn_predict(F[tr], cls[tr], F[te], 2)
            r_hat = ratio[tr][nn].mean(1)
        else:
            p = RandomForestClassifier(500, n_jobs=-1, random_state=rep).fit(F[tr], cls[tr]).predict(F[te]); r_hat = None
        ok_valve = (cls[te] >= 9) & (p == cls[te])
        out.append(dict(acc=accuracy_score(cls[te], p), det=accuracy_score(cls[te] > 0, p > 0),
                        typ=accuracy_score(typ[te], np.where(p == 0, 0, np.where(p <= 8, 1, 2))),
                        abn=accuracy_score(cls[te][cls[te] > 0], p[cls[te] > 0]),
                        mae=np.abs(r_hat[ok_valve] - ratio[te][ok_valve]).mean() if r_hat is not None and ok_valve.any() else np.nan,
                        per=accuracy_score(cls[te], p)))
    return {k: np.nanmean([o[k] for o in out]) for k in out[0]}, [round(o["per"], 3) for o in out]


print("\nleave-one-spacecraft-out; target gives only k normal cycles (no fault labels)")
print(f"{'variant':12s} {'model':5s} {'k':>3s}  13-class  detect  type  abnormal-only  ratio-MAE(%)  per-target")
for model in ["1-NN", "RF"]:
    for variant, k in [("raw", 0), ("sub", 5), ("sub", 20), ("align+sub", 5), ("align+sub", 20)]:
        reps = 1 if variant == "raw" else 5
        rs = [run(variant, k, model, r) for r in range(reps)]
        m = {key: np.nanmean([r[0][key] for r in rs]) for key in rs[0][0]}
        print(f"{variant:12s} {model:5s} {k:3d}  {m['acc']:.3f}     {m['det']:.3f}   {m['typ']:.3f}  {m['abn']:.3f}          {m['mae']:.1f}        {rs[0][1]}", flush=True)
