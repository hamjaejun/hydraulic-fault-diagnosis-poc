"""PHM 2022 rock drill: improve NORMAL-ONLY adaptation to an unseen individual (no fault labels from the target).
Only the target individual's reference (healthy) cycles are used. Leave-one-individual-out over 5 individuals.
Variants:
  sub      x - mean_ref                       (previous best, 0.852)
  z        (x - mean_ref) / std_ref           per time sample
  align    each cycle (and ref) shifted to best cross-correlation lag vs the individual's mean ref, then sub
  align_z  align + z
  raw+sub  concatenation
Model: RandomForest 200 (same as phm22.py) and ExtraTrees 300 for the best variant."""
import zipfile, numpy as np, sys
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, recall_score

z = zipfile.ZipFile(sys.argv[1]); base = "Data_Challenge_PHM2022_training_data/"
L = 556; inds = ["1", "2", "4", "5", "6"]; S = ["pin", "pdmp", "po"]; MAXLAG = 20


def load(name):
    rows = z.read(f"{base}{name}.csv").decode().strip().split("\n")
    lab = np.array([int(float(r.split(",", 1)[0])) for r in rows])
    return lab, np.array([np.array(r.split(",")[1:L + 1], float) for r in rows])


def best_lag(A, ref):
    # lag maximising correlation of each row of A with ref, searched in [-MAXLAG, MAXLAG]
    sc = [np.einsum("ij,j->i", np.roll(A, -s, 1)[:, MAXLAG:-MAXLAG], ref[MAXLAG:-MAXLAG]) for s in range(-MAXLAG, MAXLAG + 1)]
    return np.argmax(np.array(sc), 0) - MAXLAG


def shift(A, lags):
    return np.array([np.roll(a, -s) for a, s in zip(A, lags)])


V = {k: [] for k in ["raw", "sub", "z", "align", "align_z"]}; y = []; g = []
for ind in inds:
    D = {s: load(f"data_{s}{ind}") for s in S}; Rf = {s: load(f"ref_{s}{ind}")[1] for s in S}
    lab = D["pin"][0]; y.append(lab); g.append(np.full(len(lab), int(ind)))
    lag = best_lag(D["pdmp"][1], Rf["pdmp"].mean(0)); rlag = best_lag(Rf["pdmp"], Rf["pdmp"].mean(0))  # align on damper pressure
    for key in V: V[key].append([])
    for s in S:
        A, R = D[s][1], Rf[s]; m, sd = R.mean(0), R.std(0) + 1e-6
        Aa, Ra = shift(A, lag), shift(R, rlag); ma, sda = Ra.mean(0), Ra.std(0) + 1e-6
        V["raw"][-1].append(A); V["sub"][-1].append(A - m); V["z"][-1].append((A - m) / sd)
        V["align"][-1].append(Aa - ma); V["align_z"][-1].append((Aa - ma) / sda)
    print(f"individual {ind}: {len(lab)} cycles, {len(R)} ref cycles, lag spread {np.percentile(lag, [5, 50, 95])}", flush=True)
X = {k: np.vstack([np.hstack(p) for p in v]) for k, v in V.items()}
X["raw+sub"] = np.hstack([X["raw"], X["sub"]])
y = np.concatenate(y); g = np.concatenate(g)


def evaluate(Xu, model):
    acc, r5, r11 = [], [], []
    for t in sorted(set(g)):
        tr, te = g != t, g == t
        p = model().fit(Xu[tr], y[tr]).predict(Xu[te])
        acc.append(accuracy_score(y[te], p)); r5.append(recall_score(y[te], p, labels=[5], average="macro"))
        r11.append(recall_score(y[te], p, labels=[11], average="macro"))
    return np.mean(acc), np.mean(r5), np.mean(r11), np.round(acc, 3)


RF = lambda: RandomForestClassifier(200, n_jobs=-1, random_state=0, max_features="sqrt")
ET = lambda: ExtraTreesClassifier(300, n_jobs=-1, random_state=0, max_features="sqrt")
print("\n11-class accuracy, leave-one-individual-out, NO target fault labels")
res = {}
for k in ["raw", "sub", "z", "align", "align_z", "raw+sub"]:
    res[k] = evaluate(X[k], RF)
    a, r5, r11, per = res[k]
    print(f"  RF {k:8s} acc {a:.3f}  recall[ret.acc dmg] {r5:.3f}  recall[HP acc low charge] {r11:.3f}  per-target {per}", flush=True)
best = max(["sub", "z", "align", "align_z", "raw+sub"], key=lambda k: res[k][0])
a, r5, r11, per = evaluate(X[best], ET)
print(f"  ET {best:8s} acc {a:.3f}  recall[ret.acc dmg] {r5:.3f}  recall[HP acc low charge] {r11:.3f}  per-target {per}")
