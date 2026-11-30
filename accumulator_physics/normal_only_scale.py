"""Normal-only (1-parameter) adapter on ZeMA: at the unseen temperature only k HEALTHY cycles
(accumulator 130, pump 0, valve 100) are used. Physics: p0 ~ Q^n, so an unknown effective pump flow at the new
temperature is a pure multiplicative factor on the p0 estimate -> fit that factor from healthy cycles only."""
import numpy as np
from sklearn.metrics import accuracy_score
from feat import impute_from_train
import json
f = np.load("feats.npz"); h = np.load("p0.npz"); y = f["y"]
cool, ya = y[:, 0], y[:, 3]; classes = np.array([90, 100, 115, 130])
healthy = (ya == 130) & (y[:, 2] == 0) & (y[:, 1] == 100)
for key in ["p0_n1.4_Qnom_20C", "p0_n1.4_Qnom_T"]:
    print(key)
    for mode in ["none", "scale", "offset"]:
        for k in ([0] if mode == "none" else [5, 20]):
            per = []
            for c in [3, 20, 100]:
                src = cool != c; tgt = np.flatnonzero(cool == c)
                candidates = tgt[healthy[tgt]]
                te = np.setdiff1d(tgt, candidates)
                p = impute_from_train(h[key], src)
                coef = np.polyfit(p[src], ya[src], 2); ref = np.median(p[src & healthy]); a_c = []
                if mode == "none":
                    print(json.dumps({"cooler": c, "reference_pool_cycle_id": (candidates + 1).tolist(),
                                      "test_cycle_id": (te + 1).tolist()}))
                for r in range(1 if k == 0 else 30):
                    rng = np.random.default_rng(r)
                    hh = rng.choice(candidates, k, replace=False) if k else np.array([], int)
                    assert not np.intersect1d(te, hh).size
                    q = p[te]
                    if mode == "scale": q = q * ref / np.median(p[hh])
                    if mode == "offset": q = q + ref - np.median(p[hh])
                    v = np.polyval(coef, q); pr = classes[np.argmin(np.abs(v[:, None] - classes[None]), 1)]
                    a_c.append(accuracy_score(ya[te], pr))
                per.append(np.mean(a_c))
            print(f"   {mode:6s} k={k:2d}  mean {np.mean(per):.3f}   c3/c20/c100 " + " / ".join(f"{u:.3f}" for u in per))
