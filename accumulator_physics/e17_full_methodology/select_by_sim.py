"""Honest model selection for the sim -> ZeMA result (no new training; reads tabular_results.json / nn_results.json).
The model for each component is chosen BEFORE looking at ZeMA, by the simulation held-out-circuit R2:
  rule A (primary): classical ladder with healthy-reference alignment (5-fold nested group CV R2)
  rule B          : all adapted models incl. 1D-CNN / GNN (their sim R2 uses one outer fold only -> less reliable)
The earlier 'best per component' (chosen by ZeMA score) is printed only as an optimistic reference.
Primary metric: macro-F1 (report section 2.4); accuracy, Spearman rho and detection AUC are also given.
Run: python select_by_sim.py   -> prints markdown tables, writes select_by_sim.json"""
import json, sys
from common import OUTPUT_DIR, save_result
sys.stdout.reconfigure(encoding="utf-8")
T = json.loads((OUTPUT_DIR / "tabular_results.json").read_text(encoding="utf-8"))
N = json.loads((OUTPUT_DIR / "nn_results.json").read_text(encoding="utf-8"))
if T.get("target_split") is None or T["target_split"] != N.get("target_split"):
    raise ValueError("Selection requires audited runs with the same target split")
COMPS = ["pump", "accumulator", "valve", "cooler"]
VARS = ["pooled", "per-condition"]


def candidates(comp, with_nn):
    out = []
    for feat in ["stats", "physics", "both"]:
        for fam in ["Ridge", "RF", "GB"]:
            k = f"{feat}|aligned|{fam}"
            z = {v: T["zema"].get(f"{k}|{comp}|{v}", {}).get("all") for v in VARS}
            out.append((f"{fam} ({feat}, aligned)", T["sim"][f"{k}|{comp}"]["R2"], z, "5-fold"))
    if with_nn:
        for name, sim in N["sim"].items():
            if comp not in sim or "raw" in name: continue          # raw-signal CNN has no adaptation
            z = {v: N["zema"].get(f"{name}|{v}|{comp}", {}).get("all") for v in VARS}
            out.append((name, sim[comp], z, "1 fold"))
    return out


def fmt(z):
    if not z: return "–"
    return f"{z['macroF1']:.2f} / {z['acc']:.2f} / {z['spearman']:+.2f} / {z['detect_AUC']:.2f}"


res = {"selection_scope": "simulation circuit scores only",
       "target_provenance": "previously inspected ZeMA; independent confirmation pending"}
print("cell = macro-F1 / accuracy / Spearman rho / detection AUC   (ZeMA, all test cycles except the reference cycles)\n")

# PRIMARY: one unified model for every component, fixed before looking at ZeMA.
# GB on physics + statistics features: highest mean sim held-out-circuit R2 over the four components among the classical ladder.
fam_mean = {f"{feat}|{fam}": sum(T["sim"][f"{feat}|aligned|{fam}|{c}"]["R2"] for c in COMPS) / 4
            for feat in ["stats", "physics", "both"] for fam in ["Ridge", "RF", "GB"]}
best = max(fam_mean, key=fam_mean.get); feat, fam = best.split("|")
print(f"### Unified model (primary): {fam} on '{feat}' features (mean sim R2 {fam_mean[best]:.3f}; "
      + ", ".join(f"{k} {v:.3f}" for k, v in sorted(fam_mean.items(), key=lambda kv: -kv[1])[:4]) + ")")
print("| component | sim R2 no adapt -> aligned | ZeMA no adaptation | ZeMA aligned, pooled ref. | ZeMA aligned, per-condition ref. |")
print("|---|---|---|---|---|")
for comp in COMPS:
    kn, ka = f"{feat}|none|{fam}|{comp}", f"{feat}|aligned|{fam}|{comp}"
    zn = T["zema"][kn + "|none"]["all"]; zp = T["zema"][ka + "|pooled"]["all"]; zc = T["zema"].get(ka + "|per-condition", {}).get("all")
    res.setdefault("unified", {"model": f"{fam} ({feat})", "mean_sim_R2": fam_mean})[comp] = dict(
        sim_R2_none=T["sim"][kn]["R2"], sim_R2_aligned=T["sim"][ka]["R2"], zema_none=zn, zema_pooled=zp, zema_percond=zc)
    print(f"| {comp} | {T['sim'][kn]['R2']:.2f} -> {T['sim'][ka]['R2']:.2f} | {fmt(zn)} | {fmt(zp)} | {fmt(zc) if zc else '–'} |")
print()
for rule, with_nn in [("A: classical, chosen by sim R2", False), ("B: all adapted models, chosen by sim R2", True)]:
    print(f"### Rule {rule}")
    print("| component | chosen model (sim R2, eval) | pooled reference | per-condition reference |")
    print("|---|---|---|---|")
    for comp in COMPS:
        name, r2, z, ev = max(candidates(comp, with_nn), key=lambda c: c[1])
        res.setdefault(rule, {})[comp] = dict(model=name, sim_R2=r2, sim_eval=ev, zema=z)
        print(f"| {comp} | {name} ({r2:.2f}, {ev}) | {fmt(z['pooled'])} | {fmt(z['per-condition']) if comp != 'cooler' else '– (cooler removed by per-condition ref.)'} |")
    print()

print("### Reference only: best per component chosen by the ZeMA score itself (optimistic, post-hoc)")
print("| component | by macro-F1 | by accuracy |"); print("|---|---|---|")
for comp in COMPS:
    rows = [(n, v, z[v]) for n, _, z, _ in candidates(comp, True) for v in VARS if z.get(v)]
    bf = max(rows, key=lambda r: r[2]["macroF1"]); ba = max(rows, key=lambda r: r[2]["acc"])
    res.setdefault("posthoc", {})[comp] = dict(by_F1=[bf[0], bf[1], bf[2]], by_acc=[ba[0], ba[1], ba[2]])
    print(f"| {comp} | {bf[0]}, {bf[1]}: F1 {bf[2]['macroF1']:.2f} (acc {bf[2]['acc']:.2f}) | {ba[0]}, {ba[1]}: acc {ba[2]['acc']:.2f} (F1 {ba[2]['macroF1']:.2f}) |")
save_result(res, "select_by_sim.json")
