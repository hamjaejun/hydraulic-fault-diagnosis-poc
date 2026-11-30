"""Fair version of zero_label_curve.py: the mapping shape is chosen WITHOUT the held-out temperature.
Outer: hold out one cooler grade (target, no data used). Inner: on the two source grades, train on one and test on the
other (both directions); pick the shape with the best inner accuracy; refit on both sources; score on the target."""
import numpy as np
from feat import impute_from_train
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
f = np.load("feats.npz"); h = np.load("p0.npz"); y = f["y"]
cool, ya = y[:, 0], y[:, 3]; classes = np.array([90, 100, 115, 130]); T = h["T"]
raw_pressure = h["p0_n1.4_Qnom_20C"]
near = lambda v: classes[np.argmin(np.abs(v[:, None] - classes[None]), 1)]


def predict(shape, s, t):
    p = impute_from_train(raw_pressure, s)
    if shape == "linear": return near(LinearRegression().fit(p[s, None], ya[s]).predict(p[t, None]))
    if shape == "quadratic": return near(np.polyval(np.polyfit(p[s], ya[s], 2), p[t]))
    if shape == "cubic": return near(np.polyval(np.polyfit(p[s], ya[s], 3), p[t]))
    if shape == "isotonic": return near(IsotonicRegression(out_of_bounds="clip").fit(p[s], ya[s]).predict(p[t]))
    if shape == "median":
        med = np.array([np.median(p[s & (ya == a)]) for a in classes]); return classes[np.argmin(np.abs(p[t, None] - med[None]), 1)]


shapes = ["linear", "quadratic", "cubic", "isotonic", "median"]
out = []
for c in [3, 20, 100]:
    src = [d for d in [3, 20, 100] if d != c]
    inner = {sh: np.mean([accuracy_score(ya[cool == b], predict(sh, cool == a, cool == b)) for a, b in [src, src[::-1]]]) for sh in shapes}
    pick = max(inner, key=inner.get)
    acc = accuracy_score(ya[cool == c], predict(pick, cool != c, cool == c)); out.append(acc)
    print(f"target cooler {c:3d}: inner " + ", ".join(f"{k} {v:.3f}" for k, v in inner.items()) + f"  -> pick {pick}, target acc {acc:.3f}")
print(f"nested zero-label accuracy mean {np.mean(out):.3f}")
