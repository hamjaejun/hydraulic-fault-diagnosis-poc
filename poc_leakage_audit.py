"""Paired ZeMA reruns for historical split-dependent feature construction."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid
from threadpoolctl import threadpool_limits

from config import SENSORS
from generalization_audit import load_profile, make_outer_splits
from multi_component import COMPONENT_SPECS
from poc_benchmark import CLASSES, COMPONENTS, load_raw, scores
from poc_sensor_audit import new_forest
from train import make_model
from valve_transient import load_feature_table
from valve_transient_benchmark import feature_columns, inner_cv, parameter_grid, split_groups

SEARCH_BOUNDS = ((800, 1100), (1800, 2050), (2800, 3050), (3800, 4050), (4800, 5050))


def detect_events(pressure):
    """Original feat.py search windows, using the rows supplied by the caller."""
    if pressure.shape[1] != 6000 or not len(pressure):
        raise ValueError("The legacy event recipe is defined for complete 60 s cycles")
    mean = pressure.mean(axis=0)
    derivative = np.abs(np.gradient(np.convolve(mean, np.ones(5) / 5, mode="same")))
    return tuple(lo + int(np.argmax(derivative[lo:hi])) for lo, hi in SEARCH_BOUNDS)


def legacy_intervals(raw, events):
    """Reproduce the teammate's interval and transient features for 60 s."""
    edges = [0, 1.5]
    for sample in events:
        edges.extend([sample / 100 - 0.2, sample / 100 + 1.8])
    edges.append(60)
    columns, blocks = [], []
    for name, (rate, _, _) in SENSORS.items():
        x = raw[name].astype(float)
        for j, (start, end) in enumerate(zip(edges, edges[1:]), 1):
            segment = x[:, int(start * rate):int(end * rate)]
            size = segment.shape[1]
            if size >= 8:
                t = np.arange(size) - (size - 1) / 2
                slope = (segment * t).sum(1) / (t ** 2).sum()
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Precision loss occurred", category=RuntimeWarning)
                    asymmetry = np.nan_to_num(skew(segment, axis=1))
                    tails = np.nan_to_num(kurtosis(segment, axis=1))
                blocks.append(np.column_stack([np.median(segment, 1), segment.var(1), slope,
                                               asymmetry, tails, segment.argmax(1) / size]))
                columns.extend(f"{name}|i{j}|{suffix}" for suffix in ("med", "var", "slope", "skew", "kurt", "pmax"))
            elif size:
                blocks.append(segment.mean(1)[:, None])
                columns.append(f"{name}|i{j}|mean")
    for name in ("PS1", "PS2", "PS3", "EPS1", "FS1"):
        x = raw[name].astype(float)
        rate = SENSORS[name][0]
        for step, event in enumerate((0, *events)):
            start = int(event / 100 * rate)
            width = int(2.0 * rate)
            segment = x[:, start:start + width]
            before = x[:, max(start - int(0.3 * rate), 0):start + 1].mean(1) if start else segment[:, 0]
            after = x[:, start + width:start + width + rate].mean(1)
            delta = after - before
            deviation = segment - after[:, None]
            denominator = np.where(np.abs(delta) < 1e-6, 1e-6, delta)[:, None]
            fraction = (segment - before[:, None]) / denominator
            t10 = (fraction >= 0.1).argmax(1) / rate
            t90 = (fraction >= 0.9).argmax(1) / rate
            over = (deviation * np.sign(delta)[:, None]).max(1)
            derivative = np.diff(segment, axis=1) * rate
            blocks.append(np.column_stack([delta, t10, t90, t90 - t10, over,
                np.abs(deviation).sum(1) / rate, derivative.max(1), derivative.min(1)]))
            columns.extend(f"{name}|step{step}|{stat}" for stat in ("delta", "t10", "t90", "rise", "over", "iae", "dmax", "dmin"))
    return pd.DataFrame(np.column_stack(blocks), columns=columns)


def event_experiment(profile, splits, out, trees, workers, legacy_artifact):
    raw = load_raw(60, len(profile))
    global_events = detect_events(raw["PS1"])
    global_features = legacy_intervals(raw, global_events)
    parity = "UNVERIFIED"
    if legacy_artifact is not None and legacy_artifact.is_file():
        with np.load(legacy_artifact) as legacy:
            np.testing.assert_array_equal(global_features.columns, legacy["In"])
            np.testing.assert_allclose(global_features.to_numpy(), legacy["I"], rtol=1e-10, atol=1e-10)
        parity = "PASS"
    (out / "legacy_parity.json").write_text(json.dumps({"saved_feat_npz_parity": parity,
        "features": global_features.shape[1], "cycles": len(global_features)}, indent=2), encoding="utf-8")
    events, differences, metrics = [], [], []
    labels = [profile[COMPONENT_SPECS[c]["column"]].to_numpy() for c in COMPONENTS]
    cache = {global_events: global_features}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for scheme, folds in splits.items():
            for fold, (train, test) in enumerate(folds, 1):
                fold_events = detect_events(raw["PS1"][train])
                if fold_events not in cache:
                    cache[fold_events] = legacy_intervals(raw, fold_events)
                fold_features = cache[fold_events]
                for event, (all_sample, train_sample) in enumerate(zip(global_events, fold_events), 1):
                    events.append({"scheme": scheme, "fold": fold, "event": event, "all_seconds": all_sample / 100,
                                   "train_seconds": train_sample / 100, "delta_ms": (train_sample - all_sample) * 10})
                common = global_features.columns.intersection(fold_features.columns)
                a, b = global_features[common].iloc[test], fold_features[common].iloc[test]
                changed = ~np.isclose(a.to_numpy(), b.to_numpy(), rtol=1e-8, atol=1e-8)
                differences.append({"scheme": scheme, "fold": fold, "global_features": global_features.shape[1],
                                    "fold_features": fold_features.shape[1], "common_features": len(common),
                                    "changed_feature_columns": int(changed.any(0).sum()),
                                    "fraction_changed_eval_values": changed.mean()})

                def fit(task):
                    arm, features, i, model_name = task
                    x = features.to_numpy()
                    target = labels[i]
                    model = (new_forest(trees) if model_name == "RF" else
                             make_model("logistic_regression", {"C": 1.0}))
                    model.fit(x[train], target[train])
                    return {"scheme": scheme, "fold": fold, "component": COMPONENTS[i], "arm": arm, "model": model_name,
                            **scores(target[test], model.predict(x[test]), CLASSES[i])}

                tasks = [(arm, features, i, model) for arm, features in (
                    ("global_events", global_features), ("train_only_events", fold_features))
                    for i in range(len(COMPONENTS)) for model in ("RF", "LR")]
                metrics.extend(pool.map(fit, tasks))
                pd.DataFrame(metrics).to_csv(out / "event_fold_metrics.csv", index=False)
                print(f"Event audit {scheme} fold {fold} complete", flush=True)
    pd.DataFrame(events).to_csv(out / "event_times.csv", index=False)
    pd.DataFrame(differences).to_csv(out / "event_feature_differences.csv", index=False)
    paired = pd.DataFrame(metrics).pivot(index=["scheme", "fold", "component", "model"],
                                         columns="arm", values="macro_f1").reset_index()
    paired["delta_train_minus_global"] = paired.train_only_events - paired.global_events
    paired.to_csv(out / "event_paired_scores.csv", index=False)


def valve_inner_audit(profile, splits, out):
    """Re-run reduced-sensor tuning with the selector fitted per inner train."""
    scheme = "condition_holdout"
    seconds = 12
    table = load_feature_table(seconds)
    target = profile["valve_condition"].reset_index(drop=True)
    history = pd.read_csv("results/valve_transient_analysis/valve_generalization_results.csv")
    legacy = history.query("scheme == @scheme and observation_seconds == @seconds and feature_set == 'reduced_sensors'")
    results, selections = [], []
    for fold, (train, test) in enumerate(splits[scheme], 1):
        groups = split_groups(profile, scheme, train)
        nested = []
        for inner, (fit, validation) in enumerate(inner_cv(scheme).split(table.iloc[train], target.iloc[train], groups), 1):
            assert not np.intersect1d(groups[fit], groups[validation]).size
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Features .* are constant.")
                warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
                columns, sensors = feature_columns(table, "reduced_sensors", train[fit], target)
            nested.append((train[fit], train[validation], columns))
            selections.append({"outer_fold": fold, "inner_fold": inner, "sensors": ";".join(sensors)})
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Features .* are constant.")
            warnings.filterwarnings("ignore", message="invalid value encountered in divide", category=RuntimeWarning)
            columns, sensors = feature_columns(table, "reduced_sensors", train, target)
        for model_name in ("logistic_regression", "random_forest"):
            estimator, grid = parameter_grid(model_name)
            if model_name == "random_forest":
                estimator.set_params(classifier__n_jobs=4)
            ranked = []
            for parameters in ParameterGrid(grid):
                inner_scores = []
                for fit, validation, features in nested:
                    model = clone(estimator).set_params(**parameters).fit(table.iloc[fit][features], target.iloc[fit])
                    inner_scores.append(scores(target.iloc[validation], model.predict(table.iloc[validation][features]),
                                               CLASSES[COMPONENTS.index("valve")])["macro_f1"])
                ranked.append((float(np.mean(inner_scores)), parameters))
            inner_f1, parameters = max(ranked, key=lambda item: item[0])
            model = clone(estimator).set_params(**parameters).fit(table.iloc[train][columns], target.iloc[train])
            outer_f1 = scores(target.iloc[test], model.predict(table.iloc[test][columns]),
                              CLASSES[COMPONENTS.index("valve")])["macro_f1"]
            old = legacy.query("fold == @fold and model == @model_name").iloc[0]
            results.append({"fold": fold, "model": model_name, "sensor_set_outer_train": ";".join(sensors),
                            "original_macro_f1": old.macro_f1, "corrected_macro_f1": outer_f1,
                            "corrected_inner_f1": inner_f1, "corrected_params": json.dumps(parameters, sort_keys=True),
                            "original_params": old.best_params})
        print(f"Valve inner selection audit fold {fold} complete", flush=True)
    pd.DataFrame(results).to_csv(out / "valve_inner_selection.csv", index=False)
    pd.DataFrame(selections).to_csv(out / "valve_inner_sensor_assignments.csv", index=False)


def median_experiment(profile, out, legacy_p0):
    """Isolate the historic full-table imputer in cooler-held-out p0 regression."""
    if legacy_p0 is None or not legacy_p0.is_file():
        print("Legacy p0 archive unavailable. Median replay skipped.", flush=True)
        return
    with np.load(legacy_p0) as original:
        raw = original["p0_n1.4_Qnom_20C"].reshape(-1, 1)
    if len(raw) != len(profile):
        raise ValueError("Legacy p0 archive must align with ZeMA profile")
    cooler = profile["cooler_condition"].to_numpy()
    target = profile["accumulator_pressure"].to_numpy()
    classes = CLASSES[COMPONENTS.index("accumulator")]
    full = SimpleImputer(strategy="median").fit(raw)
    rows = []
    for condition in np.unique(cooler):
        train = cooler != condition
        for arm, transform in (("global_median", full),
                               ("train_only_median", SimpleImputer(strategy="median").fit(raw[train]))):
            model = LinearRegression().fit(transform.transform(raw[train]), target[train])
            estimate = model.predict(transform.transform(raw[~train]))
            labels = classes[np.abs(estimate[:, None] - classes).argmin(axis=1)]
            rows.append({"cooler": condition, "arm": arm, "median_bar": transform.statistics_[0],
                         "missing_train": int(np.isnan(raw[train]).sum()), "missing_test": int(np.isnan(raw[~train]).sum()),
                         "mae_bar": np.abs(estimate - target[~train]).mean(),
                         **scores(target[~train], labels, classes)})
    pd.DataFrame(rows).to_csv(out / "legacy_p0_median_replay.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-features", type=Path)
    parser.add_argument("--legacy-p0", type=Path)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.trees, args.workers) < 1:
        parser.error("Tree and worker counts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    profile = load_profile()
    splits = make_outer_splits(profile)
    with threadpool_limits(limits=1):
        median_experiment(profile, args.output, args.legacy_p0)
        event_experiment(profile, splits, args.output, args.trees, args.workers, args.legacy_features)
        valve_inner_audit(profile, splits, args.output)


if __name__ == "__main__":
    main()
