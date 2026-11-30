"""Stage 0 sim-to-real: train ONLY on simulated cycles (ZeMA-structure OpenModelica twin), test on the 2,205 REAL ZeMA cycles.
Components: accumulator (130/115/100/90), valve (100/90/80/73), pump leakage (0/1/2). Cooler is not simulated (thermal model absent);
oil temperature is an input (real: TS1 at cycle start; sim: 36/45/56 C).
Training sets: (S1) sim A only, simple accumulator; (S2) sim A only, realistic accumulator; (S3) all 4 simulated circuits (realistic).
Methods
  ML stats          RF on segment statistics of PS1/PS2/FS1 + T (same features as transfer_cycle.py)
  physics map       nearest class median of physical quantities learned on sim (p0 [bar, 20 C], leak fraction x nu(T), V10 delay)
  physics RF        RF on [p0_20, leak_corr, delay, T] trained on sim
  physics + real normal  physics map after a 1-parameter correction per quantity from k=20 REAL healthy cycles (no real fault labels)"""
import os
import numpy as np, sys, json
from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, os.environ.get("HYD_SIM_DIR", "."))
from sim_tools import estimate_p0
D = os.environ.get("HYD_SIM_DIR", ".")
d = np.load(Path(os.environ.get("HYD_DATA_DIR", ".")) / "hyd.npz")
yr = d["profile"]
TT = np.array([36.0, 45.0, 56.0]); NU = np.array([38.0, 26.0, 18.0])
nu_fac = lambda T: np.exp(np.interp(T, TT, np.log(NU))) / 38.0  # nu(T)/nu(36 C)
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
    LEAK = (1 - Qeff / Q) * nu_fac(T)
    DELAY = 9.0 + np.argmax(PS2[:, 900:] > 50, 1) / 100 - 9.32
    return X, np.c_[P0, LEAK, DELAY, T]


# real data
Tr = d["TS1"][:, :2].mean(1).astype(float)
Xr, Fr = feats(d["PS1"].astype(float), d["PS2"].astype(float), d["FS1"].astype(float), Tr, np.full(len(Tr), 0.6), np.full(len(Tr), 7.5))
lab_r = {"accumulator": yr[:, 3], "valve": yr[:, 1], "pump": yr[:, 2]}
healthy_r = (yr[:, 3] == 130) & (yr[:, 1] == 100) & (yr[:, 2] == 0)
reference_pool = np.flatnonzero(healthy_r)
calibration = np.array([], dtype=int)
if manifest := os.environ.get("HYD_CALIBRATION_MANIFEST"):
    calibration = np.asarray(json.loads(Path(manifest).read_text())["calib_cycles"], dtype=int)
test = np.setdiff1d(np.flatnonzero(~healthy_r), calibration)
assert not np.intersect1d(np.r_[reference_pool, calibration], test).size
print(json.dumps({"reference_pool_cycle_id": (reference_pool + 1).tolist(),
                  "calibration_cycle_id": (calibration + 1).tolist(), "test_cycle_id": (test + 1).tolist()}))
print(f"real cycles {len(Tr)}, oil temperature range {Tr.min():.1f}-{Tr.max():.1f} C, real healthy cycles {healthy_r.sum()}")


def load_sim(fname, only_A):
    z = np.load(Path(D) / fname); m = (z["c"] == "A_ZeMA") if only_A else np.ones(len(z["c"]), bool)
    X, F = feats(z["PS1"][m].astype(float), z["PS2"][m].astype(float), z["FS1"][m].astype(float), z["T"][m], z["V0"][m], z["Q"][m])
    return X, F, {"accumulator": z["a"][m], "valve": z["v"][m], "pump": z["pl"][m]}


col = {"accumulator": (0, "scale"), "pump": (1, "offset"), "valve": (2, "offset")}
print("\nphysical quantity medians per class  (sim S2 | real):")
Xs2, Fs2, ls2 = load_sim("sim_cycle_real.npz", True)
for comp, (j, _) in col.items():
    print(f"  {comp:11s}", " ".join(f"{k}: {np.nanmedian(Fs2[ls2[comp] == k, j]):.3f}|{np.nanmedian(Fr[test[lab_r[comp][test] == k], j]):.3f}" for k in np.unique(ls2[comp])))

for name, fname, onlyA in [("S1 sim A, simple acc", "sim_cycle_data.npz", True), ("S2 sim A, realistic acc", "sim_cycle_real.npz", True),
                           ("S3 sim 4 circuits, realistic", "sim_cycle_real.npz", False)]:
    Xs, Fs, ls = load_sim(fname, onlyA)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(Fs)
    print(f"source medians {imputer.statistics_.tolist()}; missing source {np.isnan(Fs).sum(0).tolist()}; missing test {np.isnan(Fr[test]).sum(0).tolist()}")
    Fs, Fr_source = imputer.transform(Fs), imputer.transform(Fr)
    print(f"\n=== train: {name} ({len(Xs)} sim cycles) -> test: {len(test)} real ZeMA cycles ===")
    print(f"  {'component':11s} {'chance':>6s} {'ML stats':>8s} {'phys map':>8s} {'phys RF':>8s} {'phys+real normal(k=20)':>22s}")
    for comp, (j, mode) in col.items():
        y_s, y_r = ls[comp], lab_r[comp]; cls = np.unique(y_s)
        a_ml = np.mean(RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(Xs, y_s).predict(Xr[test]) == y_r[test])
        med = np.array([np.median(Fs[y_s == k, j]) for k in cls]); near = lambda q: cls[np.argmin(np.abs(q[:, None] - med[None]), 1)]
        a_map = np.mean(near(Fr_source[test, j]) == y_r[test])
        a_rf = np.mean(RandomForestClassifier(300, n_jobs=-1, random_state=0).fit(Fs, y_s).predict(Fr_source[test]) == y_r[test])
        href = np.median(Fs[(ls["accumulator"] == 130) & (ls["valve"] == 100) & (ls["pump"] == 0), j]); rs = []
        for r in range(20):
            h = np.random.default_rng(r).choice(reference_pool, 20, replace=False)
            te = test
            q = Fr_source[te, j] * href / np.median(Fr_source[h, j]) if mode == "scale" else Fr_source[te, j] - np.median(Fr_source[h, j]) + href
            rs.append(np.mean(near(q) == y_r[te]))
        print(f"  {comp:11s} {1 / len(cls):6.3f} {a_ml:8.3f} {a_map:8.3f} {a_rf:8.3f} {np.mean(rs):22.3f}")
