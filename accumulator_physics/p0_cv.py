import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score

from feat import FoldFeatures, impute_from_train

features = FoldFeatures()
g = np.load("phys.npz"); h = np.load("p0.npz")
y = features.y
Kn = g["Kn"]; Kps1 = g["K"][:, [i for i, n in enumerate(Kn) if n.startswith("K|PS1")]]
T = h["T"]
p0T = h["p0_n1.4_Qnom_T"]
p020 = h["p0_n1.4_Qnom_20C"]
ya, cool = y[:, 3], y[:, 0]
classes = np.array([90, 100, 115, 130])



def nearest(v):
    return classes[np.argmin(np.abs(v[:, None] - classes[None]), 1)]


print("== A. physics estimate + linear calibration learned on the other two temperatures ==")
for nm, X in [("p0_hat(T)", p0T[:, None]), ("p0_hat(20C gas-temp corr.)", p020[:, None]),
              ("p0_hat(T) + oil temp", np.c_[p0T, T])]:
    accs = []
    for c in [3, 20, 100]:
        tr, te = cool != c, cool == c
        Xfold = impute_from_train(X, tr)
        m = LinearRegression().fit(Xfold[tr], ya[tr])
        accs.append(accuracy_score(ya[te], nearest(m.predict(Xfold[te]))))
    print(f"  {nm:28s} c3 {accs[0]:.3f} c20 {accs[1]:.3f} c100 {accs[2]:.3f} mean {np.mean(accs):.3f}")


def coolout(build, seeds=(0, 1, 2)):
    r = []
    for c in [3, 20, 100]:
        tr, te = cool != c, cool == c
        X = impute_from_train(build(tr), tr)
        r.append(np.mean([accuracy_score(ya[te], RandomForestClassifier(300, n_jobs=-1, random_state=s).fit(X[tr], ya[tr]).predict(X[te])) for s in seeds]))
    return np.array(r)


print("== B. RF, leave-one-cooler-out (3 seeds) ==")
sets = {"p0_hat only (1)": lambda tr: p0T[:, None],
        "p0_hat + T (2)": lambda tr: np.c_[p0T, T],
        "K gas-law (6)  [prev]": lambda tr: Kps1,
        "timing + K  [prev best]": lambda tr: np.c_[features.timing(tr), Kps1],
        "p0_hat + K + T": lambda tr: np.c_[p0T, p020, T, Kps1],
        "p0_hat + timing + K + T": lambda tr: np.c_[p0T, p020, T, features.timing(tr), Kps1]}
for nm, X in sets.items():
    r = coolout(X)
    print(f"  {nm:26s} c3 {r[0]:.3f} c20 {r[1]:.3f} c100 {r[2]:.3f} mean {r.mean():.3f}")

print("== C. continuous-error view: MAE of calibrated p0 (bar), linear calib on other temps ==")
for c in [3, 20, 100]:
    tr, te = cool != c, cool == c
    X = impute_from_train(np.c_[p0T, T], tr)
    m = LinearRegression().fit(X[tr], ya[tr]); e = np.abs(m.predict(X[te]) - ya[te])
    print(f"  cooler {c}: MAE {e.mean():.1f} bar, within 7.5 bar {np.mean(e < 7.5):.3f}")
