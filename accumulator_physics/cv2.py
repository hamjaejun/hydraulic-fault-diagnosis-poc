import numpy as np
from feat import FoldFeatures
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.inspection import permutation_importance

features = FoldFeatures()
W, y = features.whole, features.y
ya, cool, stable = y[:, 3], y[:, 0], y[:, 4]
labels = y[:, :4]
grp = np.cumsum(np.r_[True, np.any(labels[1:] != labels[:-1], 1)]) - 1
def whole(train):
    return W


def interval(train, seconds=60):
    return features.intervals(train, seconds).to_numpy()


def family(train, transient):
    table = features.intervals(train)
    keep = table.columns.str.contains(r"\|step")
    return table.loc[:, keep if transient else ~keep].to_numpy()


def folds(g, seed, k=4):
    rng = np.random.default_rng(seed)
    u = rng.permutation(np.unique(g)); size = np.zeros(k); asg = {}
    for gi in u:
        j = int(np.argmin(size)); asg[gi] = j; size[j] += (g == gi).sum()
    fid = np.array([asg[gi] for gi in g])
    return [(np.flatnonzero(fid != j), np.flatnonzero(fid == j)) for j in range(k)]


def rf(): return RandomForestClassifier(300, n_jobs=-1, random_state=0)


def cvpred(build, yt, g, seeds=(0, 1, 2)):
    P = []
    for s in seeds:
        p = np.empty_like(yt)
        for tr, te in folds(g, s):
            X = build(tr)
            p[te] = rf().fit(X[tr], yt[tr]).predict(X[te])
        P.append(p)
    return P


def acc(P, yt, mask=None):
    m = np.ones(len(yt), bool) if mask is None else mask
    return np.mean([accuracy_score(yt[m], p[m]) for p in P])


print("== A. ablation (accumulator, RF, block-CV) ==")
for name, build in [("whole", whole), ("interval stats only", lambda tr: family(tr, False)),
                    ("step-transient only", lambda tr: family(tr, True)), ("all interval", interval)]:
    print(f"{name:22s} {acc(cvpred(build, ya, grp), ya):.3f}")

print("== B. stricter grouping: runs of accumulator label only ==")
ga = np.cumsum(np.r_[True, ya[1:] != ya[:-1]]) - 1
print("accumulator-runs:", ga.max() + 1)
for name, build in [("whole", whole), ("interval", interval)]:
    print(f"{name:10s} {acc(cvpred(build, ya, ga), ya):.3f}")

print("== C. leave-one-cooler-grade-out (unseen oil temperature) ==")
for name, build in [("whole", whole), ("interval", interval)]:
    row = []
    for c in [3, 20, 100]:
        tr, te = cool != c, cool == c
        X = build(tr)
        row.append(accuracy_score(ya[te], rf().fit(X[tr], ya[tr]).predict(X[te])))
    print(f"{name:10s} cooler3 {row[0]:.3f}  cooler20 {row[1]:.3f}  cooler100 {row[2]:.3f}")

print("== D. block-CV accuracy split by cooler grade and stability ==")
for name, build in [("whole", whole), ("interval", interval)]:
    P = cvpred(build, ya, grp)
    s = " ".join(f"c{c}:{acc(P, ya, cool == c):.3f}" for c in [3, 20, 100])
    print(f"{name:10s} {s}  stable:{acc(P, ya, stable == 0):.3f} unstable:{acc(P, ya, stable == 1):.3f}")

print("== E. early decision: features available by time t (accumulator / valve) ==")
for t in [2, 12, 22, 32, 42, 52, 60]:
    build = lambda tr: interval(tr, t)
    print(f"t<={t:2d}s  acc {acc(cvpred(build, ya, grp, (0,)), ya):.3f}  valve {acc(cvpred(build, y[:, 1], grp, (0,)), y[:, 1]):.3f}")

print("== F. what carries accumulator info (perm. importance grouped) ==")
tr, te = folds(grp, 0)[0]
table = features.intervals(tr)
I, In = table.to_numpy(), table.columns
m = rf().fit(I[tr], ya[tr])
pi = permutation_importance(m, I[te], ya[te], n_repeats=5, random_state=0, n_jobs=-1).importances_mean
from collections import defaultdict
bys, byi = defaultdict(float), defaultdict(float)
for n, v in zip(In, pi):
    parts = n.split("|"); bys[parts[0]] += v; byi[parts[1]] += v
print("sensor:", sorted(((k, round(v, 3)) for k, v in bys.items()), key=lambda x: -x[1])[:6])
print("interval:", sorted(((k, round(v, 3)) for k, v in byi.items()), key=lambda x: -x[1])[:8])
top = np.argsort(-pi)[:10]
print("top feats:", [(In[i], round(pi[i], 3)) for i in top])
