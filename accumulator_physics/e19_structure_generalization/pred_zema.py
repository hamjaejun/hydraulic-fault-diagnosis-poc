"""Save per-cycle ZeMA predictions of the GB model (same training as run_par.run_job zema branch) for the
3-level grade scoring (명세_온도기준.md, 추가 section). One job per (feature set, seed, component).
Usage: python pred_zema.py --workers 16   -> zema_pred_GB.npz"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
JOBS = [(tag, s, c) for tag in ["mainz", "temp"] for s in [0, 1, 2] for c in ["pump", "accumulator", "valve", "cooler"]]


def job(tag, seed, c):
    import run_par as P, run_v3 as R
    D = P.data(P.ALL_SETS[tag]["feats"]); Z = np.load(os.path.join(HERE, "feats_zema.npz")); ZA = np.load(os.path.join(HERE, "zema_aligned.npz"))
    zt = np.repeat(Z["types"][None], len(Z["X_raw"]), 0); zA = np.repeat(Z["A"][None], len(zt), 0); zM = np.repeat(Z["mask"][None], len(zt), 0)
    Rr, gi, nj = R.common_rep(D["X"], D["A"], D["types"], D["mask"], c); ok = ~np.isnan(D["Y"][gi, nj])
    m, _ = R.fit_gb(Rr[ok], D["Y"][gi, nj][ok], D["uid"][gi][ok], seed)
    return {f"{tag}|{v}|s{seed}|{c}": m.predict(R.common_rep(ZA[f"X_{v}"], zA, zt, zM, c)[0]) for v in P.ALL_SETS[tag]["zvars"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    out = {}
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(job, *zip(*JOBS)): out.update(r); print(list(r), flush=True)
    np.savez(os.path.join(HERE, "zema_pred_GB.npz"), **out); print("saved", len(out))
