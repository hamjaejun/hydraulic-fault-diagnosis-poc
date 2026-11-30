"""E19b (명세_온도기준.md): temperature-conditioned healthy-reference alignment. Same code for simulation and ZeMA.
Builds feats_v3_temp.npz (sim, X replaced by temperature-aligned features) and zema_aligned.npz
(ZeMA X for variants pooled / pooled45 / temp + scoring masks).
Usage: python temp_align.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from features_v3 import TYPES, RATIO_SLOTS, NPHYS, NSTAT, MAXN
sys.stdout.reconfigure(encoding="utf-8")
COLS = list(range(NPHYS + NSTAT)); TANK, COOL = TYPES.index("tank"), TYPES.index("cooler")
NOT_TEMP = {TANK, COOL}                    # temperature is the cooler's own fault signal -> constant reference


def temperature(X, types):
    """oil temperature [degC] from the tank node physics slot 0 (= TS / 50)"""
    j = int(np.flatnonzero(types == TANK)[0]); return X[:, j, 0] * 50


def align_temp(X, T, ref, types, ref_const=None):
    """X (N, MAXN, FD) raw, T (N,), ref (N,) bool = temperature reference cycles, types (MAXN,).
    Non-tank/cooler nodes: f(T) = a + b*T fitted on ref, T clipped to the reference range; diff -> X - f, ratio -> X / f.
    Tank/cooler nodes: median of ref_const (cooler-healthy reference; default = ref)."""
    ref_const = ref if ref_const is None else ref_const
    Y = X.copy(); Tr = T[ref]; lo, hi = Tr.min(), Tr.max(); Tc = np.clip(T, lo, hi)
    for j in range(MAXN):
        if types[j] < 0: continue
        ratio = RATIO_SLOTS.get(TYPES[types[j]], [])
        for c in COLS:
            if types[j] in NOT_TEMP:
                f = np.full(len(X), np.nanmedian(X[ref_const, j, c]))
            else:
                x = X[ref, j, c]; ok = ~np.isnan(x)
                if ok.sum() < 5 or np.ptp(Tr[ok]) < 1.0: f = np.full(len(X), np.nanmedian(x))
                else: b, a = np.polyfit(Tr[ok], x[ok], 1); f = a + b * Tc
            if c in ratio: Y[:, j, c] = np.where(np.abs(f) > 1e-9, X[:, j, c] / np.where(np.abs(f) > 1e-9, f, 1), np.nan)
            else: Y[:, j, c] = X[:, j, c] - f
    return Y


def align_const(X, ref, types, ref_const):
    """constant (median) reference; tank/cooler nodes from ref_const"""
    Y = X.copy()
    for j in range(MAXN):
        if types[j] < 0: continue
        ratio = RATIO_SLOTS.get(TYPES[types[j]], []); r = ref_const if types[j] in NOT_TEMP else ref
        for c in COLS:
            med = np.nanmedian(X[r, j, c])
            Y[:, j, c] = (X[:, j, c] / med if abs(med) > 1e-9 else np.nan) if c in ratio else X[:, j, c] - med
    return Y


def build_sim():
    d = np.load(os.path.join(HERE, "feats_v3.npz"), allow_pickle=True); D = {k: d[k] for k in d.files}
    X, uid, ref, types = D["X_raw"], D["uid"], D["ref"], D["types"]; Xa = np.empty_like(X); spans = []
    for u in np.unique(uid):
        m = np.flatnonzero(uid == u); ty = types[m[0]]; T = temperature(X[m], ty)
        Xa[m] = align_temp(X[m], T, ref[m], ty); spans.append(np.ptp(T[ref[m]]))
    D["X"] = Xa; D["T_oil"] = np.concatenate([temperature(X[uid == u], types[np.flatnonzero(uid == u)[0]]) for u in np.unique(uid)])
    np.savez_compressed(os.path.join(HERE, "feats_v3_temp.npz"), **D)
    print(f"sim: {len(X)} graphs, {len(spans)} circuits, reference T span median {np.median(spans):.1f} degC, "
          f"NaN fraction {np.isnan(Xa[:, :, :NPHYS + NSTAT]).mean():.4f}")


def build_zema():
    sys.path.insert(0, os.path.join(HERE, "..", "e17_full_methodology"))
    from common import load_real
    REAL = load_real(np.random.default_rng(0)); y, R = REAL["y"], REAL["R"]
    Z = np.load(os.path.join(HERE, "feats_zema.npz")); X, ty = Z["X_raw"], Z["types"]; T = temperature(X, ty)
    rng = np.random.default_rng(0); ref45 = np.zeros(R, bool)
    for c in [100, 20, 3]:
        k = np.flatnonzero(REAL["h3"] & (REAL["cool"] == c)); ref45[rng.choice(k, 15, replace=False)] = True
    ref20 = REAL["refs"]["pooled"]
    out = dict(X_pooled=align_const(X, ref20, ty, ref20), X_pooled45=align_const(X, ref45, ty, ref20),
               X_temp=align_temp(X, T, ref45, ty, ref_const=ref20), score=~(ref45 | ref20), stable=REAL["stable"], ref45=ref45, ref20=ref20, T=T)
    out = {k: (np.nan_to_num(v, nan=0.0).astype(np.float32) if k.startswith("X_") else v) for k, v in out.items()}
    np.savez_compressed(os.path.join(HERE, "zema_aligned.npz"), **out)
    print(f"ZeMA: ref45 per cooler state {[int((ref45 & (REAL['cool'] == c)).sum()) for c in [100, 20, 3]]}, "
          f"ref45 T {T[ref45].min():.1f}-{T[ref45].max():.1f} degC, scored cycles {int(out['score'].sum())} (stable {int((out['score'] & REAL['stable']).sum())})")


if __name__ == "__main__":
    build_zema(); build_sim()
