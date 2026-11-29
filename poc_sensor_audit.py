"""Matched ZeMA sensor ablations and collection-order controls."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from config import SENSORS
from generalization_audit import load_profile, make_outer_splits
from multi_component import COMPONENT_SPECS
from poc_benchmark import CLASSES, COMPONENTS, load_raw, prepare, scores, validate_split
from poc_physics import COMPONENT_SENSORS
from train import make_model

SEED = 42
BASELINE = "full_17"
GROUPS = {
    "pressure": tuple(f"PS{i}" for i in range(1, 7)),
    "flow": ("FS1", "FS2"),
    "temperature": ("TS1", "TS2", "TS3", "TS4"),
    "vibration": ("VS1",),
    "power": ("EPS1",),
    "derived": ("CE", "CP", "SE"),
}
LOCATIONS = {
    "PS1": "Main pressure line at accumulator manifold and upstream of V10",
    "PS2": "Main pressure line downstream of V10 and before V11 branch",
    "PS3": "Main return branch after FS1 and before F1",
    "PS4": "Secondary filtration branch upstream of F2",
    "PS5": "Secondary circuit before cooler C1",
    "PS6": "Secondary circuit after cooler C1",
    "FS1": "Main return through V11 and MCS",
    "FS2": "Secondary return branch downstream of C1, parallel to COPS",
    "TS1": "Main oil line downstream of V10 near PS2",
    "TS2": "Main return near PS3 upstream of F1",
    "TS3": "Secondary oil line upstream of C1 near PS5",
    "TS4": "Secondary oil line downstream of C1 near PS6",
    "VS1": "Primary motor-pump assembly MP1",
    "EPS1": "Electrical input power at MP1",
}
PHYSICS_INPUTS = {
    "pump": {"fs1_flow_shortfall_proxy_lmin": ("FS1",),
             "pressure_flow_product_w": ("PS1", "FS1"),
             "motor_minus_pressure_flow_proxy_w": ("EPS1", "PS1", "FS1")},
    "valve": {name: ("PS2",) for name in ("max_abs_derivative", "early_late_delta", "response_amplitude",
                                          "t10", "t90", "rise_time", "response_overshoot")},
    "cooler": {"ts3_minus_ts4_k": ("TS3", "TS4"), "flow_temperature_product": ("TS3", "TS4", "FS2")},
    "accumulator": {"nominal_p0_bar": ("PS1", "TS1"), "ts1_proxy_c": ("TS1",)},
}


def new_forest(trees):
    return make_model("random_forest", {"n_estimators": trees}).set_params(
        classifier__n_jobs=1, classifier__random_state=SEED)


def sensor_cases(statistics, physics, component, expanded):
    names = list(SENSORS)
    subset = COMPONENT_SENSORS[component]
    dependencies = {
        name: PHYSICS_INPUTS[component][name.split("__", 2)[-1]]
        for name in physics.columns
    }
    dependencies = sorted({channel for channels in dependencies.values() for channel in channels})
    if not set(dependencies) <= set(subset):
        raise ValueError(f"{component}: a physical feature depends on an omitted sensor")

    def select(channels):
        match = statistics.columns.str.split("__").str[0].isin(channels)
        return statistics.loc[:, match].to_numpy()

    physical = physics.to_numpy()
    local = select(subset)
    measured = [name for name in names if name not in GROUPS["derived"]]
    yield BASELINE, names, select(names)
    yield "measured_14", measured, select(measured)
    yield "component", subset, local
    yield "component_plus_physics", subset, np.column_stack([local, physical])
    yield "physics_only", dependencies, physical
    if expanded:
        for sensor in names:
            yield f"single_{sensor}", [sensor], select([sensor])
            kept = [other for other in names if other != sensor]
            yield f"drop_{sensor}", kept, select(kept)
        for group, channels in GROUPS.items():
            yield f"group_{group}", channels, select(channels)
            kept = [sensor for sensor in names if sensor not in channels]
            yield f"drop_group_{group}", kept, select(kept)


def split_inventory(profile, labels, schemes, out):
    rows = []
    for scheme, folds in schemes.items():
        for fold, (train, test) in enumerate(folds, 1):
            validate_split(profile, scheme, train, test, labels)
            test_profiles = profile.iloc[test]
            keys = ("inferred_block_id", "condition_id")
            shared = {key: len(set(profile.iloc[train][key]) & set(test_profiles[key])) for key in keys}
            rows.append({"scheme": scheme, "fold": fold, "train_cycles": len(train), "test_cycles": len(test),
                         "shared_cycle_id": 0, **{f"shared_{k}": count for k, count in shared.items()},
                         "test_inferred_blocks": test_profiles["inferred_block_id"].nunique(),
                         "test_conditions": test_profiles["condition_id"].nunique(),
                         "test_cooler_grades": ";".join(map(str, sorted(test_profiles["cooler_condition"].unique()))),
                         "train_class_counts": json.dumps({component: dict(zip(
                             map(int, CLASSES[i]), map(int, np.unique(labels[train, i], return_counts=True)[1])))
                             for i, component in enumerate(COMPONENTS)}),
                         "test_condition_ids": ";".join(map(str, sorted(test_profiles["condition_id"].unique())))})
    pd.DataFrame(rows).to_csv(out / "split_inventory.csv", index=False)
    cutoff = int(len(profile) * 0.8)
    chronology = []
    for i, component in enumerate(COMPONENTS):
        chronology.append({"component": component, "test_starts_cycle": int(profile.iloc[cutoff]["cycle_id"]),
                           "missing_train_classes": ";".join(map(str, np.setdiff1d(CLASSES[i], labels[:cutoff, i]))),
                           "missing_test_classes": ";".join(map(str, np.setdiff1d(CLASSES[i], labels[cutoff:, i])))})
    pd.DataFrame(chronology).to_csv(out / "chronological_feasibility.csv", index=False)
    labels_frame = pd.DataFrame(labels, columns=COMPONENTS)
    labels_frame["cycle_order_quintile"] = pd.qcut(profile["cycle_id"], 5, labels=False)
    rows = [{"left": a, "right": b, "normalized_mutual_information": normalized_mutual_info_score(
        labels_frame[a], labels_frame[b])} for a, b in combinations(labels_frame.columns, 2)]
    pd.DataFrame(rows).to_csv(out / "label_associations.csv", index=False)


def export_metadata(out):
    rows = []
    for sensor, (hz, quantity, unit) in SENSORS.items():
        group = next(name for name, channels in GROUPS.items() if sensor in channels)
        rows.append({"sensor": sensor, "sampling_hz": hz, "quantity": quantity, "unit": unit,
                     "group": group, "derived": group == "derived",
                     "location": LOCATIONS.get(sensor, "Virtual channel, no physical measurement point")})
    pd.DataFrame(rows).to_csv(out / "sensor_inventory.csv", index=False)
    rows = [{"component": component, "feature": feature, "required_channels": ";".join(channels)}
            for component, features in PHYSICS_INPUTS.items() for feature, channels in features.items()]
    pd.DataFrame(rows).to_csv(out / "physics_dependencies.csv", index=False)


def plot_heatmap(summary, prefix, title, metric, output, diverging=False):
    table = summary[summary.case.str.startswith(prefix)].copy()
    table["sensor"] = table.case.str.removeprefix(prefix)
    matrix = table.pivot(index="sensor", columns="component", values=metric).reindex(index=SENSORS, columns=COMPONENTS)
    fig, ax = plt.subplots(figsize=(8, 8.2), layout="constrained")
    if diverging:
        extent = max(np.abs(matrix.to_numpy()).max(), 0.01)
        image = ax.imshow(matrix, cmap="RdBu_r", norm=TwoSlopeNorm(0, -extent, extent), aspect="auto")
    else:
        image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i, sensor in enumerate(matrix.index):
        for j, component in enumerate(matrix.columns):
            score = matrix.iat[i, j]
            rgba = image.cmap(image.norm(score))
            lightness = np.dot(rgba[:3], [0.299, 0.587, 0.114])
            ax.text(j, i, f"{score:.3f}", ha="center", va="center", color="white" if lightness < 0.50 else "black")
    ax.set(xticks=range(len(COMPONENTS)), xticklabels=[c.title() for c in COMPONENTS],
           yticks=range(len(SENSORS)), yticklabels=[f"{s}*" if s in GROUPS["derived"] else s for s in SENSORS],
           title=title)
    ax.set_xlabel("* derived channel")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_component_models(summary, output):
    order = [BASELINE, "measured_14", "component", "component_plus_physics", "physics_only"]
    labels = ["Full 17", "Measured 14", "Component", "Component + physics", "Physics only"]
    table = summary[summary.case.isin(order)].pivot(index="component", columns="case", values="macro_f1_mean")
    table = table.reindex(index=COMPONENTS, columns=order)
    table.columns = labels
    ax = table.plot.bar(figsize=(11, 5), ylim=(0, 1.05), rot=0, color=["#263b58", "#7396c2", "#e29c4a", "#227b70", "#b65167"])
    ax.set(title="Component sensor ablation · 12 s Condition Holdout", ylabel="Mean Macro-F1", xlabel="")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False)
    ax.figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


def run(out, trees, workers):
    profile = load_profile()
    schemes = make_outer_splits(profile)
    labels = profile[[COMPONENT_SPECS[c]["column"] for c in COMPONENTS]].to_numpy()
    split_inventory(profile, labels, schemes, out)
    export_metadata(out)
    raw = load_raw(60, len(profile))
    assign = pd.read_csv("results/poc_extension/cnn/fold_assignments.csv")
    key = ["seconds", "scheme", "fold", "cycle_id"]
    cycle = profile["cycle_id"].to_numpy()
    expected = pd.DataFrame(
        [(seconds, scheme, fold, c) for seconds in (5, 12, 60) for scheme, folds in schemes.items()
         for fold, (_, test) in enumerate(folds, 1) for c in cycle[test]], columns=key)
    pd.testing.assert_frame_equal(expected.sort_values(key).reset_index(drop=True),
                                 assign[key].sort_values(key).reset_index(drop=True))
    expected.to_csv(out / "fold_assignments.csv", index=False)
    output, errors = [], []
    order_only = cycle[:, None]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for seconds in (12, 5, 60):
            statistics, _, physics, _, _ = prepare(raw, seconds)
            temp = raw["TS1"][:, :seconds].mean(axis=1)
            quarters = pd.qcut(temp, 4, labels=False)
            cases = {c: list(sensor_cases(statistics, physics[c], c, expanded=seconds == 12))
                     for c in COMPONENTS}
            if seconds == 12:
                for component in COMPONENTS:
                    cases[component].append(("cycle_order_negative_control", [], order_only))
            for scheme, folds in schemes.items():
                if seconds != 12 and scheme != "condition_holdout":
                    continue
                for fold, (train, test) in enumerate(folds, 1):
                    def fit(task):
                        i, component, (case, channels, x) = task
                        target = labels[:, i]
                        model = new_forest(trees).fit(x[train], target[train])
                        pred = model.predict(x[test])
                        record = {"seconds": seconds, "scheme": scheme, "fold": fold, "component": component,
                                  "case": case, "channels": ";".join(channels), "feature_count": x.shape[1],
                                  **scores(target[test], pred, CLASSES[i])}
                        detail = None
                        if seconds == 12 and case in (BASELINE, "component_plus_physics"):
                            detail = pd.DataFrame({"scheme": scheme, "fold": fold, "component": component,
                                "case": case, "cycle_id": cycle[test], "actual": target[test], "predicted": pred,
                                "cooler_condition": profile["cooler_condition"].to_numpy()[test],
                                "faulty_component_count": profile["faulty_component_count"].to_numpy()[test],
                                "temperature_quartile": np.asarray(quarters)[test] + 1, "temperature_c": temp[test]})
                        return record, detail

                    tasks = [(i, component, case) for i, component in enumerate(COMPONENTS) for case in cases[component]]
                    for record, detail in pool.map(fit, tasks):
                        output.append(record)
                        if detail is not None:
                            errors.append(detail)
                    pd.DataFrame(output).to_csv(out / "fold_metrics.csv", index=False)
                    print(f"Sensor study {seconds}s {scheme} fold {fold} complete", flush=True)
    rows = pd.DataFrame(output)
    keys = ["seconds", "scheme", "fold", "component"]
    baseline = rows[rows.case.eq(BASELINE)].set_index(keys)["macro_f1"]
    rows = rows.join(baseline.rename("full_macro_f1"), on=keys)
    rows["delta_f1_full_minus_case"] = rows["full_macro_f1"] - rows["macro_f1"]
    rows.to_csv(out / "fold_metrics.csv", index=False)
    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "delta_f1_full_minus_case"]
    summary = rows.groupby(["seconds", "scheme", "component", "case", "channels", "feature_count"])[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index(inplace=True)
    summary.to_csv(out / "summary.csv", index=False)
    error_frame = pd.concat(errors, ignore_index=True)
    error_frame["correct"] = error_frame.actual.eq(error_frame.predicted)
    error_frame.to_csv(out / "error_rows.csv.gz", index=False)
    for axis in ("cooler_condition", "faulty_component_count", "temperature_quartile", "actual"):
        detail = error_frame.groupby(["scheme", "component", "case", axis]).correct.agg(["size", "mean"]).reset_index()
        detail.rename(columns={"size": "cycles", "mean": "accuracy"}).to_csv(out / f"errors_by_{axis}.csv", index=False)
    focus = summary.query("seconds == 12 and scheme == 'condition_holdout'")
    plot_heatmap(focus, "single_", "Single-channel RF · 12 s Condition Holdout", "macro_f1_mean", out / "single_sensor_heatmap.png")
    plot_heatmap(focus[~focus.case.str.startswith("drop_group")], "drop_", "Leave one channel out · 12 s Condition Holdout",
                 "delta_f1_full_minus_case_mean", out / "leave_one_out_heatmap.png", diverging=True)
    plot_component_models(focus, out / "component_ablation.png")
    (out / "settings.json").write_text(json.dumps({"seed": SEED, "trees": trees, "sklearn": sklearn.__version__,
        "exhaustive_endpoint_seconds": 12, "additional_component_endpoints": [5, 60], "original_fold_match": True},
        indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if min(args.trees, args.workers) < 1:
        parser.error("Tree and worker counts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        run(args.output, args.trees, args.workers)


if __name__ == "__main__":
    main()
