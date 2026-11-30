import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from feat import FoldFeatures

features = FoldFeatures()
g = np.load("phys.npz")
W, y = features.whole, features.y
K, Kn, V = g["K"], g["Kn"], g["V"]
cool = y[:, 0]
Kps1 = K[:, [i for i, n in enumerate(Kn) if n.startswith("K|PS1")]]


def coolout(build, yt, seeds=(0, 1, 2)):
    out = []
    for c in [3, 20, 100]:
        tr, te = cool != c, cool == c
        X = build(tr)
        out.append(np.mean([accuracy_score(yt[te], RandomForestClassifier(300, n_jobs=-1, random_state=s).fit(X[tr], yt[tr]).predict(X[te])) for s in seeds]))
    return np.array(out)


sets = {
    "whole (Enejor-type)": lambda tr: W,
    "timing-only": features.timing,
    "K gas-law only (PS1, 6)": lambda tr: Kps1,
    "K gas-law all (36)": lambda tr: K,
    "timing + K": lambda tr: np.c_[features.timing(tr), K],
    "timing + K + viscosity": lambda tr: np.c_[features.timing(tr), K, V],
    "all interval": lambda tr: features.intervals(tr).to_numpy(),
    "all interval + K + visc": lambda tr: np.c_[features.intervals(tr).to_numpy(), K, V],
}
for tn, ti in [("accumulator", 3), ("pump", 2)]:
    print(f"== {tn}: leave-one-cooler-out (c3 hot / c20 / c100 cold), RF x3 seeds ==")
    sel = sets if tn == "accumulator" else {k: sets[k] for k in ["whole (Enejor-type)", "all interval"]} | {"whole + viscosity": lambda tr: np.c_[W, V], "all interval + K + visc": sets["all interval + K + visc"]}
    for nm, build in sel.items():
        r = coolout(build, y[:, ti])
        print(f"  {nm:26s} {r[0]:.3f} {r[1]:.3f} {r[2]:.3f}  mean {r.mean():.3f}  ", flush=True)
