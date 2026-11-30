"""Zero-target-data check: the only adaptation to the unseen temperature is the physics (gas-temperature correction
to 20 C using measured oil temperature). Source-calibrated mapping p0_hat -> bar of different shapes."""
import numpy as np
from feat import impute_from_train
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
f = np.load("feats.npz"); h = np.load("p0.npz"); y = f["y"]
cool, ya = y[:, 0], y[:, 3]; classes = np.array([90, 100, 115, 130]); T = h["T"]
near = lambda v: classes[np.argmin(np.abs(v[:, None] - classes[None]), 1)]
for key in ["p0_n1.4_Qnom_20C", "p0_n1.4_Qnom_T"]:
    rows = {}
    for c in [3, 20, 100]:
        s, t = cool != c, cool == c
        p = impute_from_train(h[key], s)
        med = np.array([np.median(p[s & (ya == a)]) for a in classes])
        preds = {
            "linear": near(LinearRegression().fit(p[s, None], ya[s]).predict(p[t, None])),
            "quadratic": near(np.polyval(np.polyfit(p[s], ya[s], 2), p[t])),
            "cubic": near(np.polyval(np.polyfit(p[s], ya[s], 3), p[t])),
            "isotonic": near(IsotonicRegression(out_of_bounds="clip").fit(p[s], ya[s]).predict(p[t])),
            "nearest class median": classes[np.argmin(np.abs(p[t, None] - med[None]), 1)],
            "quadratic + T": near(LinearRegression().fit(np.c_[p, p ** 2, T][s], ya[s]).predict(np.c_[p, p ** 2, T][t])),
        }
        for m, pr in preds.items(): rows.setdefault(m, []).append(accuracy_score(ya[t], pr))
    print(key)
    for m, v in rows.items():
        print(f"   {m:22s} mean {np.mean(v):.3f}   c3/c20/c100 " + " / ".join(f"{u:.3f}" for u in v))
