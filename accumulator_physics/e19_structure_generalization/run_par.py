"""Parallel driver for the E19 experiments. Same method, models, grids, seeds and folds as run_v3.run_split / run_zema;
only the scheduling differs: every (feature set, split, model, seed, fold) is an independent job run in a process pool
(each job writes its own file, so the run can be resumed). The ZeMA model for one (model, seed) is trained once and
scored under both alignment variants (pooled / per-condition): the training data are identical for the two.
Usage: python run_par.py --workers 16            (runs main + nofid control, then merges results_main.json / results_nofid.json)
       python run_par.py --merge-only"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, json, pickle, time, traceback, numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
JOBDIR = os.path.join(HERE, "jobs")
ALL_SETS = {"main": dict(feats="feats_v3.npz", splits=["circuit", "family", "zema"]),
            "nofid": dict(feats="feats_v3_nofid.npz", splits=["zema"]),
            # E19b (명세_온도기준.md): ZeMA variants from zema_aligned.npz, one common scoring set
            "mainz": dict(feats="feats_v3.npz", splits=["zema"], zvars=["pooled", "pooled45"]),
            "temp": dict(feats="feats_v3_temp.npz", splits=["circuit", "family", "zema"], zvars=["temp"])}
SETS = dict(ALL_SETS)
MODELS, SEEDS = ["GB", "GNN", "NodeMLP"], [0, 1, 2]
_CACHE = {}


def data(feats):
    import run_v3 as R
    if feats not in _CACHE: _CACHE[feats] = R.load(os.path.join(HERE, feats))
    return _CACHE[feats]


def folds_of(D, split, seed):
    """identical to run_v3.run_split: list of (fold key, train idx, test idx, inner groups)"""
    out = []
    if split == "circuit":
        rng = np.random.default_rng(seed); f_of = {u: i % 5 for i, u in enumerate(rng.permutation(np.unique(D["uid"])))}
        fold_of = np.array([f_of[u] for u in D["uid"]])
        for f in range(5): out.append((f, np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f), D["uid"]))
    else:
        for g in np.unique(D["group"]): out.append((int(g), np.flatnonzero(D["group"] != g), np.flatnonzero(D["group"] == g), D["group"]))
    return out


def job_path(tag, split, model, seed, key):
    return os.path.join(JOBDIR, tag, f"{split}_{model}_s{seed}_f{key}.pkl")


def run_job(tag, split, model, seed, key):
    import torch; torch.set_num_threads(1)
    import run_v3 as R
    t0 = time.time(); D = data(SETS[tag]["feats"])
    if split != "zema":
        fk = {k: (tr, te, inner) for k, tr, te, inner in folds_of(D, split, seed)}; tr, te, inner = fk[key]
        pred = np.full((len(te), D["Y"].shape[1]), np.nan, np.float32); chosen = []
        if model == "GB":
            pos = {g: i for i, g in enumerate(te)}
            for c in R.COMP:
                Rr, gi, nj = R.common_rep(D["X"], D["A"], D["types"], D["mask"], c)
                trr = np.isin(gi, tr) & ~np.isnan(D["Y"][gi, nj]); ter = np.isin(gi, te)
                m, j = R.fit_gb(Rr[trr], D["Y"][gi, nj][trr], inner[gi][trr], seed); chosen.append((c, j))
                pred[[pos[g] for g in gi[ter]], nj[ter]] = m.predict(Rr[ter])
        else:
            m, st, hp = R.fit_nn(D, tr, inner, model == "GNN", seed); chosen.append(hp)
            P = R.predict_gnn(m, D, te)
            for c, ty in R.COMP.items():
                mu, sd = st[c]; sel = D["types"][te] == ty; P[sel] = P[sel] * sd + mu
            pred = np.where(D["types"][te] >= 0, P, np.nan).astype(np.float32)
        out = dict(te=te, pred=pred, chosen=[str(c) for c in chosen])
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "e17_full_methodology"))
        from common import load_real, zema_score
        Z = np.load(os.path.join(HERE, "feats_zema.npz")); REAL = load_real(np.random.default_rng(0))
        zt = np.repeat(Z["types"][None], len(Z["X_raw"]), 0); zA = np.repeat(Z["A"][None], len(zt), 0); zM = np.repeat(Z["mask"][None], len(zt), 0)
        node_of = {c: int(np.flatnonzero(Z["types"] == ty)[0]) for c, ty in R.COMP.items()}
        ZX = {}; masks = {}
        if "zvars" in SETS[tag]:                                       # E19b: pre-aligned variants, common scoring set
            ZA = np.load(os.path.join(HERE, "zema_aligned.npz"))
            for var in SETS[tag]["zvars"]: ZX[var] = ZA[f"X_{var}"]; masks[var] = ZA["score"]
        else:
            for var in ["pooled", "per-condition"]:
                grp = REAL["cool"] if var == "per-condition" else np.zeros(REAL["R"])
                ZX[var] = np.nan_to_num(R.align(Z["X_raw"], grp, REAL["refs"][var], Z["types"]), nan=0.0).astype(np.float32)
                masks[var] = ~REAL["refs"][var]
        allidx = np.arange(len(D["Y"])); P = {v: {} for v in ZX}
        if model == "GB":
            for c in R.COMP:
                Rr, gi, nj = R.common_rep(D["X"], D["A"], D["types"], D["mask"], c); ok = ~np.isnan(D["Y"][gi, nj])
                m, _ = R.fit_gb(Rr[ok], D["Y"][gi, nj][ok], D["uid"][gi][ok], seed)
                for v in ZX: P[v][c] = m.predict(R.common_rep(ZX[v], zA, zt, zM, c)[0])
        else:
            m, st, hp = R.fit_nn(D, allidx, D["uid"], model == "GNN", seed)
            for v in ZX:
                Pz = R.predict_gnn(m, dict(X=ZX[v], A=zA, types=zt, mask=zM), np.arange(len(zt)))
                for c in R.COMP: mu, sd = st[c]; P[v][c] = Pz[:, node_of[c]] * sd + mu
        sc = {}
        for v in ZX:
            for c in R.COMP:
                if v == "per-condition" and c == "cooler": continue
                sc[f"{model}|seed{seed}|{v}|{c}"] = dict(all=zema_score(P[v][c], c, REAL["y"], masks[v]), stable=zema_score(P[v][c], c, REAL["y"], masks[v] & REAL["stable"]))
        out = dict(scores=sc)
    out["sec"] = time.time() - t0
    p = job_path(tag, split, model, seed, key); os.makedirs(os.path.dirname(p), exist_ok=True)
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return out["sec"]


def all_jobs():
    J = []
    for tag, s in SETS.items():
        D = data(s["feats"])
        for split in s["splits"]:
            for model in MODELS:
                for seed in SEEDS:
                    keys = ["all"] if split == "zema" else [k for k, *_ in folds_of(D, split, seed)]
                    J += [(tag, split, model, seed, k) for k in keys]
    cost = {"zema": 3, "family": 2, "circuit": 1}                      # longest first
    return sorted(J, key=lambda j: (-(cost[j[1]] + (1 if j[2] != "GB" else 0)), j))


def merge():
    import run_v3 as R
    for tag, s in SETS.items():
        D = data(s["feats"]); scored = ~D["ref"]; res = {}
        for split in s["splits"]:
            out = {}
            for model in MODELS:
                for seed in SEEDS:
                    if split == "zema":
                        p = job_path(tag, split, model, seed, "all")
                        if os.path.exists(p): out.update(pickle.load(open(p, "rb"))["scores"])
                        continue
                    keys = [k for k, *_ in folds_of(D, split, seed)]; ps = [job_path(tag, split, model, seed, k) for k in keys]
                    if not all(os.path.exists(p) for p in ps): continue
                    pred = np.full(D["Y"].shape, np.nan, np.float32); chosen = []
                    for p in ps:
                        o = pickle.load(open(p, "rb")); pred[o["te"]] = o["pred"]; chosen += o["chosen"]
                    allidx = np.arange(len(D["Y"])); r = R.eval_rows(pred, D, allidx, scored)
                    if split == "family":
                        r["per_group"] = {int(g): R.eval_rows(pred[D["group"] == g], D, np.flatnonzero(D["group"] == g), scored) for g in np.unique(D["group"])}
                    out[f"{model}|seed{seed}"] = dict(res=r, chosen=chosen)
            res[split] = out
        json.dump(res, open(os.path.join(HERE, f"results_{tag}.json"), "w"), indent=1, default=float)
        print(f"merged results_{tag}.json:", {k: len(v) for k, v in res.items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N pending jobs (testing)")
    ap.add_argument("--sets", default=",".join(ALL_SETS), help="feature sets to run, e.g. mainz,temp")
    a = ap.parse_args(); SETS.clear(); SETS.update({k: ALL_SETS[k] for k in a.sets.split(",")})
    if not a.merge_only:
        J = [j for j in all_jobs() if not os.path.exists(job_path(*j))]
        if a.limit: J = J[:a.limit]
        print(f"{len(J)} jobs pending, {a.workers} workers", flush=True); T0 = time.time(); done = 0
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            fut = {ex.submit(run_job, *j): j for j in J}
            for f in as_completed(fut):
                done += 1
                try: print(f"[{time.time() - T0:6.0f}s] {done}/{len(J)} {fut[f]} {f.result():.0f}s", flush=True)
                except Exception: print(f"FAILED {fut[f]}\n{traceback.format_exc()}", flush=True)
    merge()
