"""Methodology ladder, classical part: LR-type (Ridge) / RF / GB  x  features {stats, physics, both}  x  adaptation {none, aligned}
 SIM  : outer = 5 folds grouped by circuit (held-out circuits = new systems), inner = 3 folds grouped by circuit for model/
        hyper-parameter choice (nested, group-wise). Report R2 / MAE of the physical severity per component.
 ZeMA : train on ALL sim circuits (selection by the same inner group CV), adapt with ZeMA healthy cycles only, test once on
        the remaining ZeMA cycles (fault labels used only for scoring). Variants: reference 'pooled' / 'per-condition',
        all test cycles / thermally stable only. Ablation: number of healthy reference cycles (5/10/20/50, pooled).
Run: python tabular.py"""
import sys, json, time, numpy as np, warnings
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from common import *
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
rng = np.random.default_rng(0); t0 = time.time()
SIM = load_sim(rng); REAL = load_real(rng)
s, r = SIM["sig"], REAL["sig"]
FP = {"sim": physics(s["PS1"], s["PS2"], s["FS1"], s["TS"], s["CP"], s["EPS"], *SIM["spec"]),
      "real": physics(r["PS1"], r["PS2"], r["FS1"], r["TS"], r["CP"], r["EPS"], *REAL["spec"])}
FS = {"sim": stats(s["PS1"], s["PS2"], s["FS1"], s["TS"], s["CP"], s["EPS"]), "real": stats(r["PS1"], r["PS2"], r["FS1"], r["TS"], r["CP"], r["EPS"])}
SPEC = {"sim": np.c_[SIM["spec"]], "real": np.c_[REAL["spec"]]}
print(f"features ready {time.time() - t0:.0f}s; sim {SIM['N']} cycles / {len(np.unique(SIM['sys']))} circuits; "
      f"healthy reference per circuit median {np.median([SIM['ref'][SIM['sys'] == c].sum() for c in np.unique(SIM['sys'])]):.0f}", flush=True)


def build(dom, feat, adapt, groups=None, ref=None):
    parts = []; kinds = []
    if feat in ("physics", "both"): parts.append(FP[dom]); kinds += PHYS_KIND
    if feat in ("stats", "both"): parts.append(FS[dom]); kinds += ["diff"] * FS[dom].shape[1]
    F = np.concatenate(parts, 1)
    if adapt == "aligned": F = align(F, kinds, groups, ref)
    return np.c_[np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0), SPEC[dom]]


CANDS = [("Ridge", lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0))), ("Ridge", lambda: make_pipeline(StandardScaler(), Ridge(alpha=30.0))),
         ("RF", lambda: RandomForestRegressor(150, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=0)),
         ("RF", lambda: RandomForestRegressor(150, min_samples_leaf=20, max_features=0.5, n_jobs=-1, random_state=0)),
         ("GB", lambda: HistGradientBoostingRegressor(learning_rate=0.05, max_iter=250, random_state=0)),
         ("GB", lambda: HistGradientBoostingRegressor(learning_rate=0.1, max_iter=250, max_leaf_nodes=15, random_state=0))]


def select(X, y, idx, family):
    """inner group-CV (3 folds by circuit) among the candidates of one model family; returns fitted best model"""
    circ = np.unique(SIM["sys"][idx]); f_of = {c: i % 3 for i, c in enumerate(rng.permutation(circ))}
    fold = np.array([f_of[c] for c in SIM["sys"][idx]]); best = None
    for j, (fam, mk) in enumerate(CANDS):
        if fam != family: continue
        e = []
        for f in range(3):
            tr, va = idx[(fold != f)], idx[(fold == f) & ~SIM["ref"][idx]]
            e.append(mean_absolute_error(y[va], mk().fit(X[tr], y[tr]).predict(X[va])))
        if best is None or np.mean(e) < best[0]: best = (np.mean(e), j)
    return best[1], CANDS[best[1]][1]().fit(X[idx], y[idx])


res = {"sim": {}, "zema": {}, "ablation_nref": {}, "target_split": REAL["target_split"]}
circ_all = np.unique(SIM["sys"]); outer = {c: i % 5 for i, c in enumerate(rng.permutation(circ_all))}
ofold = np.array([outer[c] for c in SIM["sys"]])
valid = {comp: np.isfinite(SIM["Y"][comp]) for comp in COMPS}
ABL_ONLY = "--ablation-only" in sys.argv
if ABL_ONLY:
    res = json.loads((OUTPUT_DIR / "tabular_results.json").read_text(encoding="utf-8"))
    if res.get("target_split") != REAL["target_split"]:
        raise ValueError("Existing results lack matching target split provenance")
    res["ablation_nref"] = {}
for feat in ([] if ABL_ONLY else ["stats", "physics", "both"]):
    for adapt in ["none", "aligned"]:
        Xs = build("sim", feat, adapt, SIM["sys"], SIM["ref"])
        for fam in ["Ridge", "RF", "GB"]:
            for comp in COMPS:
                y = SIM["Y"][comp]; pred = np.full(SIM["N"], np.nan)
                for f in range(5):
                    tr = np.flatnonzero((ofold != f) & valid[comp]); te = (ofold == f)
                    _, m = select(Xs, y, tr, fam); pred[te] = m.predict(Xs[te])
                ev = valid[comp] & ~SIM["ref"]
                key = f"{feat}|{adapt}|{fam}|{comp}"
                res["sim"][key] = dict(R2=float(r2_score(y[ev], pred[ev])), MAE=float(mean_absolute_error(y[ev], pred[ev])))
                # ZeMA: train on all sim circuits, adapt with ZeMA healthy, test once
                j, m = select(Xs, y, np.flatnonzero(valid[comp]), fam)
                for var in (["pooled", "per-condition"] if adapt == "aligned" else ["none"]):
                    if var == "none":
                        Xr = build("real", feat, "none"); test = REAL["test"]
                    else:
                        grp = REAL["cool"] if var == "per-condition" else np.zeros(REAL["R"])
                        Xr = build("real", feat, "aligned", grp, REAL["refs"][var]); test = REAL["test"]
                    if var == "per-condition" and comp == "cooler": continue      # cooler information removed by per-condition reference
                    p = m.predict(Xr)
                    res["zema"][f"{key}|{var}"] = dict(cand=j, all=zema_score(p, comp, REAL["y"], test),
                                                      stable=zema_score(p, comp, REAL["y"], test & REAL["stable"]))
                z = res["zema"][f"{key}|{'pooled' if adapt == 'aligned' else 'none'}"]["all"]
                print(f"{feat:7s} {adapt:7s} {fam:5s} {comp:11s} sim R2 {res['sim'][key]['R2']:6.3f} MAE {res['sim'][key]['MAE']:.3f} | "
                      f"ZeMA acc {z['acc']:.3f} F1 {z['macroF1']:.3f} rho {z['spearman']:+.2f} AUC {z['detect_AUC']:.3f}  [{time.time() - t0:.0f}s]", flush=True)
save_result(res, "tabular_results.json")

# ablation: number of ZeMA healthy reference cycles (pooled), best sim-selected family per component on physics+aligned
print("\nablation: number of ZeMA healthy reference cycles (physics, aligned, pooled; best family by sim R2)")
Xs = build("sim", "physics", "aligned", SIM["sys"], SIM["ref"])
cand_pool = REAL["pooled_candidates"]
for comp in COMPS:
    fam = max(["Ridge", "RF", "GB"], key=lambda f: res["sim"][f"physics|aligned|{f}|{comp}"]["R2"])
    _, m = select(Xs, SIM["Y"][comp], np.flatnonzero(valid[comp]), fam); row = {}
    for k in [5, 10, 20]:                          # only 21 thermally stable fully-healthy ZeMA cycles exist
        accs = []
        for rep in range(5):
            ref = np.zeros(REAL["R"], bool); ref[np.random.default_rng(100 + rep).choice(cand_pool, k, replace=False)] = True
            Xr = build("real", "physics", "aligned", np.zeros(REAL["R"]), ref)
            accs.append(zema_score(m.predict(Xr), comp, REAL["y"], REAL["test"])["acc"])
        row[k] = (float(np.mean(accs)), float(np.std(accs)))
    res["ablation_nref"][comp] = dict(family=fam, acc=row)
    print(f"  {comp:11s} ({fam}): " + "  ".join(f"k={k}: {v[0]:.3f}±{v[1]:.3f}" for k, v in row.items()), flush=True)
save_result(res, "tabular_results.json")
print(f"done {time.time() - t0:.0f}s")
