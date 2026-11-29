"""Reproducible extension benchmark on the original ZeMA outer folds."""
from __future__ import annotations

import argparse
import json
import platform
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from config import RAW_DIR, SENSORS
from generalization_audit import load_profile, make_outer_splits
from multi_component import COMPONENT_SPECS
from poc_physics import COMPONENT_SENSORS, block_average, physics_inputs
from preprocess import extract_features, feature_names
from train import make_model
from valve_transient import TRANSIENT_SENSORS, transient_features

COMPONENTS = tuple(COMPONENT_SPECS)
CLASSES = [np.array(COMPONENT_SPECS[c]["classes"]) for c in COMPONENTS]


def scores(actual, predicted, classes):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, labels=classes, average="macro", zero_division=0),
    }


def load_raw(seconds, cycles):
    raw = {}
    for sensor, (rate, _, _) in SENSORS.items():
        values = np.loadtxt(RAW_DIR / f"{sensor}.txt", dtype=np.float32, usecols=range(seconds * rate))
        if values.shape != (cycles, rate * seconds) or not np.isfinite(values).all():
            raise ValueError(f"Invalid raw sensor matrix for {sensor}")
        raw[sensor] = values
    return raw


def prepare(raw, seconds):
    statistics = []
    dynamics = []
    fast, slow = [], []
    for sensor, (rate, _, _) in SENSORS.items():
        prefix = raw[sensor][:, :rate * seconds]
        statistics.append(pd.DataFrame(extract_features(prefix, rate, seconds), columns=feature_names(sensor)))
        if rate == 1:
            # UCI CE/CP/SE are derived and their online computation is undocumented.
            if sensor not in {"CE", "CP", "SE"}:
                slow.append(prefix)
            continue
        at_10hz = block_average(prefix, rate // 10)
        fast.append(at_10hz)
        if sensor in TRANSIENT_SENSORS:
            dynamics.append(transient_features(at_10hz, sensor, seconds))
    physical = {name: pd.DataFrame(values).add_prefix(f"physics__{name}__")
                for name, values in physics_inputs(raw, seconds).items()}
    return pd.concat(statistics, axis=1), pd.concat(dynamics, axis=1), physical, np.stack(fast, 1), np.stack(slow, 1)


def tabular_cases(statistics, dynamics, physical, component, seed):
    sensors = COMPONENT_SENSORS[component]
    subset = statistics.loc[:, [col.split("__")[0] in sensors for col in statistics]]
    measured = statistics.drop(columns=[col for col in statistics if col.split("__")[0] in {"CE", "CP", "SE"}])
    fused = pd.concat([statistics, dynamics, physical], axis=1)
    cases = {
        "statistical": statistics,
        "measured_statistical": measured,
        "transient": dynamics,
        "physics": physical,
        "combined": fused,
        "component_statistical": subset,
        "component_plus_physics": pd.concat([subset, physical], axis=1),
    }
    for name, features in cases.items():
        forest = make_model("random_forest", {"n_estimators": 100})
        forest.set_params(classifier__n_jobs=2, classifier__random_state=seed)
        yield f"rf_{name}", forest, features
    for name in ("statistical", "combined"):
        logistic = make_model("logistic_regression", {"C": 1.0})
        logistic.set_params(classifier__random_state=seed)
        yield f"lr_{name}", logistic, cases[name]
        yield f"gb_{name}", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            GradientBoostingClassifier(n_estimators=65, max_depth=2, max_features="sqrt", random_state=seed),
        ), cases[name]


def validate_split(profile, scheme, train, test, labels):
    if np.intersect1d(train, test).size or len(train) + len(test) != len(profile):
        raise ValueError("Invalid cycle partition")
    groups = {"block_aware": "inferred_block_id", "condition_holdout": "condition_id",
              "cooler_holdout": "cooler_condition"}
    if scheme in groups:
        group = profile[groups[scheme]].to_numpy()
        if np.intersect1d(group[train], group[test]).size:
            raise ValueError(f"{scheme}: group overlap")
    for i, classes in enumerate(CLASSES):
        if not (np.array_equal(np.unique(labels[train, i]), classes)
                and np.array_equal(np.unique(labels[test, i]), classes)):
            raise ValueError(f"{scheme}: class missing for {COMPONENTS[i]}")


def run(args, out):
    if args.mode in ("all", "cnn"):
        import torch
        from poc_temporal import fit_predict, standardize_signal

        torch.set_num_threads(args.threads)
    profile = load_profile()
    splits = make_outer_splits(profile)
    cooler = profile["cooler_condition"].to_numpy()
    splits["cooler_holdout"] = [(np.flatnonzero(cooler != c), np.flatnonzero(cooler == c))
                               for c in (3, 20, 100)]
    raw = load_raw(max(args.seconds), len(profile))
    labels = profile[[COMPONENT_SPECS[c]["column"] for c in COMPONENTS]].to_numpy()
    encoded = np.column_stack([np.searchsorted(classes, labels[:, i]) for i, classes in enumerate(CLASSES)])
    rows, matrices, prediction_frames, assignments = [], [], [], []

    def record(component, model, predicted, size, elapsed, unit):
        position = COMPONENTS.index(component)
        actual, classes = labels[test, position], CLASSES[position]
        key = {"seconds": seconds, "scheme": scheme, "fold": fold, "seed": seed,
               "component": component, "model": model}
        rows.append({**key, **scores(actual, predicted, classes), "fit_seconds": elapsed,
                     "size": size, "size_unit": unit, "evaluation_cycles": len(test)})
        matrix = confusion_matrix(actual, predicted, labels=classes)
        matrices.extend({**key, "actual": int(a), "predicted": int(b), "count": int(matrix[i, j])}
                        for i, a in enumerate(classes) for j, b in enumerate(classes))
        prediction_frames.append(pd.DataFrame({**key, "cycle_id": profile["cycle_id"].to_numpy()[test],
                                               "actual": actual, "predicted": predicted}))

    for seconds in args.seconds:
        statistics, dynamics, physical, fast, slow = prepare(raw, seconds)
        for scheme in args.schemes:
            evaluations = splits[scheme]
            for fold, (train, test) in enumerate(evaluations[:args.folds], 1):
                validate_split(profile, scheme, train, test, labels)
                assignments.extend({"seconds": seconds, "scheme": scheme, "fold": fold,
                                    "cycle_id": int(cycle)} for cycle in profile["cycle_id"].to_numpy()[test])
                if args.mode in ("cnn", "all"):
                    fast_scaled, slow_scaled = [standardize_signal(x, train) for x in (fast, slow)]
                    physics_scaled = []
                    for component in COMPONENTS:
                        scaler = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                               StandardScaler())
                        scaler.fit(physical[component].iloc[train])
                        physics_scaled.append(scaler.transform(physical[component]))
                    empty = np.empty((len(profile), 0), dtype=np.float32)
                for seed in args.seeds:
                    if args.mode in ("ml", "all"):
                        for component in COMPONENTS:
                            i = COMPONENTS.index(component)
                            for name, model, x in tabular_cases(statistics, dynamics, physical[component], component, seed):
                                target = labels[train, i]
                                options = {}
                                if name.startswith("gb_"):
                                    options["gradientboostingclassifier__sample_weight"] = compute_sample_weight("balanced", target)
                                started = perf_counter()
                                model.fit(x.iloc[train], target, **options)
                                elapsed = perf_counter() - started
                                record(component, name, model.predict(x.iloc[test]), x.shape[1], elapsed, "features")
                    if args.mode in ("cnn", "all"):
                        configurations = [("cnn_single", [i], [empty]) for i in range(len(COMPONENTS))]
                        configurations += [
                            ("cnn_multi", list(range(len(COMPONENTS))), [empty] * len(COMPONENTS)),
                            ("cnn_multi_physics", list(range(len(COMPONENTS))), physics_scaled),
                        ]
                        for name, indices, features in configurations:
                            started = perf_counter()
                            predicted, count = fit_predict(
                                fast_scaled, slow_scaled, features, encoded[:, indices],
                                [len(CLASSES[i]) for i in indices], train, test, seed, args.epochs,
                            )
                            elapsed = perf_counter() - started
                            for i, prediction in zip(indices, predicted):
                                record(COMPONENTS[i], name, CLASSES[i][prediction], count, elapsed, "parameters")
                print(f"{args.mode} {seconds}s {scheme} fold {fold} complete", flush=True)
            pd.DataFrame(rows).to_csv(out / "fold_metrics.csv", index=False)

    pd.DataFrame(assignments).to_csv(out / "fold_assignments.csv", index=False)
    pd.DataFrame(matrices).to_csv(out / "confusion_matrices.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    metrics = pd.DataFrame(rows)
    group = ["seconds", "scheme", "component", "model", "seed"]
    summary = metrics.groupby(group)[["accuracy", "balanced_accuracy", "macro_f1", "fit_seconds", "size"]].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.reset_index().to_csv(out / "summary.csv", index=False)
    (out / "run.json").write_text(json.dumps({**vars(args), "python": platform.python_version(),
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "torch": torch.__version__ if args.mode != "ml" else None}, default=str, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("ml", "cnn", "all"), default="all")
    parser.add_argument("--seconds", nargs="+", type=int, choices=(5, 12, 60), default=[5, 12, 60])
    parser.add_argument("--schemes", nargs="+", choices=("random_cycle", "block_aware", "condition_holdout", "cooler_holdout"),
                        default=["random_cycle", "block_aware", "condition_holdout"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--folds", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.threads):
        run(args, args.output)


if __name__ == "__main__":
    main()
