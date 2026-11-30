"""Re-score the classical ladder on ZeMA with the corrected per-condition reference (cooler 3 % had no thermally stable
healthy cycle; see common.load_real). Uses the candidate already chosen by the inner sim group-CV (stored as 'cand'),
refits it on all sim circuits and re-scores only the 'per-condition' entries. Pooled / none entries are unchanged."""
import sys, json, numpy as np, warnings
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
sys.argv = [sys.argv[0], "--ablation-only"]          # reuse tabular.py definitions without re-running the main loop
src = open("tabular.py", encoding="utf-8").read().split("# ablation: number of ZeMA healthy reference cycles")[0]
exec(compile(src, "tabular.py", "exec"))
R = json.load(open("tabular_results.json"))
grp = REAL["cool"]; ref = REAL["refs"]["per-condition"]; test = ~ref
print("per-condition reference cycles:", {c: int((ref & (grp == c)).sum()) for c in [3, 20, 100]})
for feat in ["stats", "physics", "both"]:
    Xs = build("sim", feat, "aligned", SIM["sys"], SIM["ref"]); Xr = build("real", feat, "aligned", grp, ref)
    for fam in ["Ridge", "RF", "GB"]:
        for comp in ["pump", "accumulator", "valve"]:
            key = f"{feat}|aligned|{fam}|{comp}|per-condition"; j = R["zema"][key]["cand"]
            m = CANDS[j][1]().fit(Xs[valid[comp]], SIM["Y"][comp][valid[comp]]); p = m.predict(Xr)
            R["zema"][key].update(all=zema_score(p, comp, REAL["y"], test), stable=zema_score(p, comp, REAL["y"], test & REAL["stable"]), rescored=True)
            print(f"{feat:7s} {fam:5s} {comp:11s} per-condition acc {R['zema'][key]['all']['acc']:.3f} rho {R['zema'][key]['all']['spearman']:+.2f} AUC {R['zema'][key]['all']['detect_AUC']:.3f}", flush=True)
json.dump(R, open("tabular_results.json", "w"), indent=1, default=float)
