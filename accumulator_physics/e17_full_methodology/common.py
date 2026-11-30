"""Shared data / feature / alignment code for the full methodology run (sim v2 -> ZeMA). Identical feature code for sim and real.
Methodology steps: 1 preprocessing (role-based sensors), 2 representations (stats / physics / signals), 4a healthy-reference alignment."""
import os, json, numpy as np
from pathlib import Path
import hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
SIMD = os.environ.get("HYD_SIM_DATA", os.path.join(HERE, "..", "generator_v2")); DATAD = os.environ.get("HYD_DATA_DIR", "data")
SIMF = os.path.join(SIMD, "sim_v2.npz"); REALF = os.path.join(DATAD, "hyd.npz")
COMPS = ["pump", "accumulator", "valve", "cooler"]
OUTPUT_DIR = Path(os.environ.get("HYD_AUDIT_OUTPUT", "results/integration_audit/e17"))


def save_result(result, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / filename).write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
SEG = [(10, 90), (100, 900), (940, 1000), (1100, 1800), (2100, 2800), (3100, 3800), (4100, 4800), (5100, 5900)]
PHYS_NAMES = ["p0_est", "leak_frac", "valve_d25", "valve_d90", "cool_frac", "oil_T"]
PHYS_KIND = ["ratio", "diff", "diff", "diff", "ratio", "diff"]


def physics(PS1, PS2, FS1, TS, CP, EPS, Q, V0, relief):
    T = TS.mean(1); n = 1.4; t = np.arange(150) / 100; p0 = np.full(len(PS1), np.nan)
    for i in range(len(PS1)):
        P = PS1[i, :150] + 1.0; lo, hi = 0.82 * relief[i] + 1, 0.97 * relief[i] + 1
        k = np.flatnonzero((P >= lo) & (P <= hi))
        if len(k) >= 8:
            k = k[k <= k[0] + (np.argmax(P[k[0]:] >= hi) if np.any(P[k[0]:] >= hi) else 150)]
            s = np.polyfit(t[k] - t[k[0]], P[k[0]] ** (-1 / n) - P[k] ** (-1 / n), 1)[0]
            if s > 0: p0[i] = (((Q[i] / 60) / (V0[i] * s)) ** n) * 293.15 / (T[i] + 273.15) - 1
    leak = 1 - FS1[:, 300:380].mean(1) / Q
    plat = PS2[:, 1100:1800].mean(1, keepdims=True)
    d25 = np.argmax(PS2[:, 900:] > 0.25 * plat, 1) / 100 - 0.32
    d90 = np.argmax(PS2[:, 900:] > 0.90 * plat, 1) / 100 - 0.32
    cool = CP.mean(1) * 1000 / EPS.mean(1)
    return np.c_[p0, leak, d25, d90, cool, T]


def stats(PS1, PS2, FS1, TS, CP, EPS):
    out = []
    for X, fac in [(PS1, 1), (PS2, 1), (FS1, 10)]:
        for a, b in SEG:
            seg = X[:, a // fac:max(a // fac + 1, b // fac)]; out += [seg.mean(1), seg.std(1)]
    out += [TS.mean(1), CP.mean(1), EPS.mean(1)]
    return np.array(out).T


def signals(PS1, PS2, FS1):
    """(N, 3, 600): PS1, PS2 block-averaged to 10 Hz, FS1 at 10 Hz; fixed physical scaling"""
    return np.stack([PS1.reshape(len(PS1), 600, -1).mean(2) / 100, PS2.reshape(len(PS2), 600, -1).mean(2) / 100, FS1 / 10], 1).astype(np.float32)


def align(F, kinds, groups, ref_mask):
    A = np.full_like(F, np.nan, dtype=float)
    for g in np.unique(groups):
        m = groups == g; r = m & ref_mask; med = np.nanmedian(F[r], 0)
        for j, k in enumerate(kinds):
            A[m, j] = F[m, j] / med[j] if k == "ratio" else F[m, j] - med[j]
    return A


def align_signals(X, groups, ref_mask):
    R = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g; R[m] = X[m] - X[m & ref_mask].mean(0, keepdims=True)
    return R


COMMF = os.path.join(SIMD, "sim_v2_commissioning.npz")


def load_sim(rng):
    """main sim cycles + 20 commissioning (all-healthy) cycles per circuit; the commissioning cycles are the healthy reference
    of each circuit (the 'normal operating data of a new system' the methodology assumes)."""
    A, B = np.load(SIMF), np.load(COMMF)
    for key in ("circuit_spec_json", "graph_json"):
        if str(A[key]) != str(B[key]):
            raise ValueError(f"Commissioning {key} differs from the simulated evaluation catalog")
    if set(A["circuit_uid"]) != set(B["circuit_uid"]):
        raise ValueError("Every realized circuit needs separate commissioning cycles")
    cat = lambda k: np.concatenate([A[k], B[k]])
    N = len(A["topology"]) + len(B["topology"])
    sys_id = cat("circuit_uid"); topo = cat("topology")
    ref = np.r_[np.zeros(len(A["topology"]), bool), np.ones(len(B["topology"]), bool)]
    healthy = ~cat("lab_acc_fault") & ~cat("lab_pump_fault") & ~cat("lab_valve_fault") & ~cat("lab_cooler_fault")
    if not healthy[ref].all() or any(B[key].any() for key in ("lab_accB_fault", "lab_valveB_fault")):
        raise ValueError("Commissioning archive contains a fault")
    sig = {k: cat(k).astype(float) for k in ["PS1", "PS2", "FS1", "TS", "CP", "EPS", "PS3"]}
    spec = (cat("spec_Q_nom_lpm"), cat("spec_V0_nom_L"), cat("spec_p_relief_bar"))
    Y = {"pump": cat("lab_pump_leak_d_mm") / np.sqrt(spec[0] / 7.5), "accumulator": cat("lab_acc_ratio"),
         "valve": cat("lab_valve_s"), "cooler": cat("lab_cooler_eta")}
    return dict(sig=sig, spec=spec, Y=Y, sys=sys_id, topo=topo, ref=ref, healthy=healthy, has3=cat("has_PS3"),
                graph=json.loads(str(A["graph_json"])), N=N)


# ZeMA label -> physical severity mapping (specs / rig description, not data)
ZEMA_MAP = {"pump": (2, [0, 1, 2], [0.0, 0.20, 0.25]),
            "accumulator": (3, [90, 100, 115, 130], [90 / 130, 100 / 130, 115 / 130, 1.0]),
            "valve": (1, [100, 90, 80, 73], [0.0, 1 / 3, 2 / 3, 0.9]),          # assumes switching limit at 70 % current
            "cooler": (0, [3, 20, 100], [0.03, 0.20, 1.0])}
HEALTHY_CLASS = {"pump": 0, "accumulator": 130, "valve": 100, "cooler": 100}


def load_real(rng):
    d = np.load(REALF); y = d["profile"]; R = len(y); cool = y[:, 0]
    sig = dict(PS1=d["PS1"].astype(float), PS2=d["PS2"].astype(float), FS1=d["FS1"].astype(float), TS=d["TS1"].astype(float),
               CP=d["CP"].astype(float), EPS=d["EPS1"].astype(float)[:, ::10])
    spec = (np.full(R, 7.5), np.full(R, 0.6), np.full(R, 191.5))
    stable = np.arange(R) > 332
    h3 = (y[:, 3] == 130) & (y[:, 1] == 100) & (y[:, 2] == 0)          # pump / valve / accumulator healthy
    h4 = h3 & (cool == 100)                                             # + cooler healthy
    refs = {}
    refs["pooled"] = np.zeros(R, bool); k = np.flatnonzero(h4 & stable); refs["pooled"][rng.choice(k, 20, replace=False)] = True
    refs["per-condition"] = np.zeros(R, bool)
    for c in [3, 20, 100]:
        k = np.flatnonzero(h3 & stable & (cool == c))
        if len(k) >= 20:
            refs["per-condition"][rng.choice(k, 20, replace=False)] = True
        else:   # cooler 3 %: every healthy cycle lies in the warm-up run (cycles 0-332) -> use the 20 latest (most warmed-up) ones
            refs["per-condition"][np.flatnonzero(h3 & (cool == c))[-20:]] = True
    pooled_candidates = np.flatnonzero(h4 & stable)
    calibration = np.array([], dtype=int)
    calibration_path = os.environ.get("HYD_CALIBRATION_MANIFEST")
    if calibration_path:
        calibration = np.asarray(json.loads(Path(calibration_path).read_text(encoding="utf-8"))["calib_cycles"], dtype=int)
        if np.any((calibration < 0) | (calibration >= R)) or not h3[calibration].all():
            raise ValueError("Calibration manifest must contain valid zero-based normal reference rows")
    reserved = np.union1d(np.r_[pooled_candidates, calibration], np.flatnonzero(refs["per-condition"]))
    test = ~np.isin(np.arange(R), reserved)
    identities = {"cycle_id_base": 1, "calibration": (calibration + 1).tolist(),
                  "pooled_candidates": (pooled_candidates + 1).tolist(),
                  "references": {arm: (np.flatnonzero(mask) + 1).tolist() for arm, mask in refs.items()},
                  "test": (np.flatnonzero(test) + 1).tolist(),
                  "profile_sha256": hashlib.sha256(y.tobytes()).hexdigest()}
    assert not any(np.any(mask & test) for mask in refs.values())
    assert not test[calibration].any()
    return dict(sig=sig, spec=spec, y=y, cool=cool, stable=stable, refs=refs, h3=h3, h4=h4, R=R,
                test=test, target_split=identities, pooled_candidates=pooled_candidates)


def zema_score(pred, comp, y, test):
    from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score, roc_auc_score)
    from scipy.stats import spearmanr
    col, classes, sev = ZEMA_MAP[comp]; classes, sev = np.array(classes), np.array(sev)
    yt = y[test, col]; p = pred[test]
    finite = np.isfinite(p)
    pc = np.full(len(p), -1, dtype=int)
    pc[finite] = classes[np.argmin(np.abs(p[finite, None] - sev[None]), 1)]
    true_sev = sev[np.array([list(classes).index(v) for v in yt])]
    faulty = yt != HEALTHY_CLASS[comp]; hs = -p if comp in ("accumulator", "cooler") else p
    valid_ranking = finite.all() and faulty.any() and (~faulty).any()
    flagged = pc != HEALTHY_CLASS[comp]
    out = dict(acc=float(accuracy_score(yt, pc)), macroF1=float(f1_score(yt, pc, labels=classes, average="macro", zero_division=0)),
               balanced_accuracy=float(balanced_accuracy_score(yt, pc)),
               confusion_labels=[*map(int, classes), -1],
               confusion=confusion_matrix(yt, pc, labels=[*classes, -1]).tolist(),
               fault_recall=float((flagged[faulty] & finite[faulty]).mean()) if faulty.any() else np.nan,
               false_alarm=float(flagged[~faulty].mean()) if (~faulty).any() else np.nan,
               n_evaluation=len(p), n_nonfinite=int((~finite).sum()),
               spearman=float(spearmanr(p, true_sev)[0]) if finite.all() else np.nan,
               detect_AUC=float(roc_auc_score(faulty, hs)) if valid_ranking else np.nan,
               detect_AP=float(average_precision_score(faulty, hs)) if valid_ranking else np.nan,
               per_class={int(c): float(np.mean(pc[yt == c] == c)) for c in classes})
    if comp == "accumulator":
        out["MAE_bar"] = float(np.mean(np.abs(yt - p * 130))) if finite.all() else np.nan
    return out
