"""Score X (ZeMA twin, healthy-calibrated, spec faults), Y (other circuits + real healthy adaptation) and X+Y on the REAL ZeMA
faulty data. Real cycles used for twin calibration (60) and for Y adaptation (20 other healthy) are excluded from the test set.
No real faulty cycle is used anywhere except for scoring."""
import os
from pathlib import Path
from sklearn.impute import SimpleImputer
import numpy as np, sys, json
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import estimate_p0
D = os.environ.get("HYD_SIM_DIR", ".")
seg = [(0, 9.3), (9.3, 11), (11, 19), (19, 29), (29, 39), (39, 49), (49, 60)]


def stats(x, fs):
    f = [x.mean(1), x.std(1), x.min(1), x.max(1)]
    for s, e in seg: w = x[:, int(s * fs):int(e * fs)]; f += [w.mean(1), w.std(1)]
    return np.c_[tuple(f)]


def feats(PS1, PS2, FS1, T, V0, Q):
    X = np.c_[stats(PS1, 100), stats(PS2, 100), stats(FS1, 10), T]
    Qeff = FS1[:, 300:380].mean(1)
    p0T = np.array([estimate_p0(PS1[i, :250], Q_lpm=Qeff[i], V0_L=V0[i]) for i in range(len(PS1))])
    P0 = (p0T + 1) * 293.15 / (T + 273.15) - 1
    F = np.c_[P0, 1 - Qeff / Q, 9.0 + np.argmax(PS2[:, 900:] > 50, 1) / 100 - 9.32, T]
    return X, F


def sim(fname):
    z = np.load(D + "\\" + fname)
    X, F = feats(*(z[k].astype(float) for k in ["PS1", "PS2", "FS1"]), z["T"], z["V0"], z["Q"])
    return X, F, {"accumulator": z["a"], "valve": z["v"], "pump": z["pl"]}


d = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\hyd.npz"); y = np.load(os.environ.get("HYD_DATA_DIR", ".") + r"\feats.npz")["y"]
tw = json.loads(Path(os.environ.get("HYD_CALIBRATION_MANIFEST", str(Path(D) / "healthy_twin.json"))).read_text(encoding="utf-8")); calib = np.array(tw["calib_cycles"])
Tr = d["TS1"][:, :2].mean(1).astype(float)
Xr, Fr = feats(d["PS1"].astype(float), d["PS2"].astype(float), d["FS1"].astype(float), Tr, np.full(len(Tr), 0.6), np.full(len(Tr), 7.5))
labr = {"accumulator": y[:, 3], "valve": y[:, 1], "pump": y[:, 2]}
healthy = (y[:, 3] == 130) & (y[:, 1] == 100) & (y[:, 2] == 0)
adapt = np.random.default_rng(5).choice(np.setdiff1d(np.flatnonzero(healthy), calib), 20, replace=False)
test = np.setdiff1d(np.arange(len(y)), np.r_[calib, adapt])
assert not np.intersect1d(calib, adapt).size
assert not np.intersect1d(np.r_[calib, adapt], test).size
print(json.dumps({"calibration_cycle_id": (calib + 1).tolist(), "adaptation_cycle_id": (adapt + 1).tolist(),
                  "test_cycle_id": (test + 1).tolist()}))
print(f"real test cycles {len(test)} (excluded: {len(calib)} calibration + {len(adapt)} adaptation healthy cycles)")
XX, FX, lX = sim("spec_X.npz"); XY, FY, lY = sim("spec_Y.npz")
col = {"accumulator": (0, "scale"), "pump": (1, "offset"), "valve": (2, "offset")}
print("\nphysical quantity medians per class   (X twin | Y sources | real test)")
for comp, (j, _) in col.items():
    print(f"  {comp:11s}", "  ".join(f"{k}: {np.median(FX[lX[comp] == k, j]):.3f}|{np.nanmedian(FY[lY[comp] == k, j]):.3f}|{np.median(Fr[test][labr[comp][test] == k, j]):.3f}"
                                     for k in np.unique(lX[comp])))
rf = lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0)
print(f"\n{'component':11s} {'chance':>6s} | {'X ML':>6s} {'X phys':>6s} | {'Y ML':>6s} {'Y phys+adapt':>12s} | {'X+Y phys':>8s} {'X+Y phys+adapt':>14s}")
for comp, (j, mode) in col.items():
    yr = labr[comp][test]; cls = np.unique(lX[comp])
    hX = (lX["accumulator"] == 130) & (lX["valve"] == 100) & (lX["pump"] == 0)
    hY = (lY["accumulator"] == 130) & (lY["valve"] == 100) & (lY["pump"] == 0)
    x_ml = np.mean(rf().fit(XX, lX[comp]).predict(Xr[test]) == yr)
    fit_x = SimpleImputer(strategy="median", keep_empty_features=True).fit(FX)
    x_ph = np.mean(rf().fit(fit_x.transform(FX), lX[comp]).predict(fit_x.transform(Fr[test])) == yr)
    y_ml = np.mean(rf().fit(XY, lY[comp]).predict(Xr[test]) == yr)
    # Y physics map + 1-parameter adaptation from 20 real healthy cycles
    def align(Fsrc, hsrc):
        imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(Fsrc)
        reference = imputer.transform(Fsrc[hsrc])[:, j]
        target = imputer.transform(Fr)[:, j]
        ref, tgt = np.median(reference), np.median(target[adapt])
        return target[test] * ref / tgt if mode == "scale" else target[test] - tgt + ref
    medY = np.array([np.median(FY[lY[comp] == k, j]) for k in cls])
    y_pa = np.mean(cls[np.argmin(np.abs(align(FY, hY)[:, None] - medY[None]), 1)] == yr)
    FXY = np.r_[FX, FY]; lXY = np.r_[lX[comp], lY[comp]]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(FXY)
    model = rf().fit(imputer.transform(FXY), lXY)
    Fa = imputer.transform(Fr[test])
    xy_ph = np.mean(model.predict(Fa) == yr)
    Fa[:, j] = align(FX, hX)
    xy_pa = np.mean(model.predict(Fa) == yr)
    print(f"{comp:11s} {1 / len(cls):6.3f} | {x_ml:6.3f} {x_ph:6.3f} | {y_ml:6.3f} {y_pa:12.3f} | {xy_ph:8.3f} {xy_pa:14.3f}")
