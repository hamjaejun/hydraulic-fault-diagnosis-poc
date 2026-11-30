"""Run matched ZeMA controls and verify the integrated evaluation boundaries."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from accumulator_physics.feat import FoldFeatures, impute_from_train
from accumulator_physics.e17_full_methodology.common import load_real, zema_score
from accumulator_physics.e17_full_methodology.label_scaling import fit_label_scale, masked_mse
from config import RAW_DIR
from generalization_audit import load_profile, make_outer_splits
from multi_component import COMPONENT_SPECS
from poc_benchmark import CLASSES, COMPONENTS, load_raw, prepare, scores
from poc_sensor_audit import new_forest, sensor_cases
from valve_transient import load_feature_table
from valve_transient_benchmark import feature_columns, fit_reduced_nested, inner_cv, split_groups


def sha256(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def checks(out, legacy_dir):
    features = FoldFeatures(legacy_dir / "hyd.npz")
    with np.load(legacy_dir / "feats.npz") as saved:
        epochs = features.events(np.arange(len(features.y)))
        actual = features.interval_for_events(epochs, 60)
        np.testing.assert_array_equal(actual.columns, saved["In"])
        np.testing.assert_allclose(actual.to_numpy(), saved["I"], rtol=1e-10, atol=1e-9)

    # Different rows from throughout the rig, with each operating prefix exercised.
    idx = np.linspace(0, len(features.y) - 1, 24, dtype=int)
    features.raw = {name: values[idx] for name, values in features.raw.items()}
    features.interval_for_events.cache_clear()
    train = np.arange(12)
    from accumulator_physics.feat import RATES
    rng = np.random.default_rng(42)
    for seconds in (5, 12, 60):
        before, events = features.intervals(train, seconds).copy(), features.events(train, seconds)
        backup = {name: values.copy() for name, values in features.raw.items()}
        for name, rate in RATES.items():
            features.raw[name][:, seconds * rate:] = rng.normal(size=features.raw[name][:, seconds * rate:].shape)
        features.interval_for_events.cache_clear()
        pd.testing.assert_frame_equal(before, features.intervals(train, seconds))
        for name in RATES:
            features.raw[name][12:] += 123
        features.interval_for_events.cache_clear()
        assert features.events(train, seconds) == events
        pd.testing.assert_frame_equal(before.iloc[train], features.intervals(train, seconds).iloc[train])
        features.raw = backup
        features.interval_for_events.cache_clear()

    X = np.array([[1.], [np.nan], [5.], [1e6], [np.nan]])
    np.testing.assert_array_equal(impute_from_train(X, [0, 1, 2]).ravel(), [1, 3, 5, 1e6, 3])
    labels = np.array([[1., 5.], [np.nan, 5.], [3., 5.], [1000., 7000.]])
    mean, scale = fit_label_scale(labels[:3])
    np.testing.assert_array_equal(mean, [2, 5])
    np.testing.assert_array_equal(scale, [1, 1])
    prediction = torch.tensor([[0., 1.], [13., 2.]], requires_grad=True)
    loss = masked_mse(prediction, torch.tensor([[float("nan"), 1.], [float("inf"), 0.]]))
    loss.backward()
    assert loss.item() == 2 and (prediction.grad[:, 0] == 0).all()

    real = load_real(np.random.default_rng(0))
    manifest = real["target_split"]
    reserved = set(manifest["pooled_candidates"]) | set(manifest["calibration"])
    for ids in manifest["references"].values():
        reserved.update(ids)
    assert reserved.isdisjoint(manifest["test"])
    y = np.array([[100, 100, 0, 130], [100, 100, 1, 130], [100, 100, 2, 130]])
    bad = zema_score(np.array([0, np.nan, .25]), "pump", y, np.ones(3, dtype=bool))
    assert bad["n_nonfinite"] == 1 and bad["n_evaluation"] == 3 and bad["acc"] == 2 / 3
    (out / "e17_target_identity.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("PASS ZeMA legacy feature parity, prefix/fold causality, source imputation, label masking, fixed E17 target identity")


def compare_valve(out, profile, splits):
    table = load_feature_table(12)
    y = table["valve_condition"].astype(int)
    arm = "condition_holdout"
    prior = pd.read_csv("results/valve_transient_analysis/valve_generalization_results.csv")
    prior = prior.query("scheme == @arm and observation_seconds == 12 and feature_set == 'reduced_sensors'")
    rows = []
    for fold, (train, test) in enumerate(splits[arm], 1):
        for name in ("logistic_regression", "random_forest"):
            model, params, inner, elapsed, columns, sensors = fit_reduced_nested(
                table, y, train, name, inner_cv(arm), split_groups(profile, arm, train))
            historical = prior.query("fold == @fold and model == @name").iloc[0]
            result = scores(y.iloc[test], model.predict(table.iloc[test][columns]), np.array([73, 80, 90, 100]))
            rows.append({"fold": fold, "model": name, "legacy_macro_f1": historical.macro_f1,
                         "legacy_inner_f1": historical.inner_best_macro_f1, "inner_f1": inner,
                         "seconds": elapsed, "params": json.dumps(params, sort_keys=True),
                         "legacy_params": historical.best_params, "sensors": ";".join(sensors), **result})
    pd.DataFrame(rows).to_csv(out / "valve_nested_comparison.csv", index=False)
    print("PASS actual Valve benchmark entry point on matched 12-second Condition folds", flush=True)


def run_controls(out, profile, splits, workers):
    started = perf_counter()
    raw = load_raw(12, len(profile))
    stats, _, physics, _, _ = prepare(raw, 12)
    cases_by_component = {}
    labels = profile[[COMPONENT_SPECS[c]["column"] for c in COMPONENTS]].to_numpy()
    for component in COMPONENTS:
        subset = dict((name, x) for name, _, x in sensor_cases(stats, physics[component], component, expanded=False))
        cases_by_component[component] = {
            "dummy": np.zeros((len(profile), 1)), "cycle_id_only": profile[["cycle_id"]].to_numpy(),
            "temperature_only": stats.loc[:, stats.columns.str.startswith(("TS1__", "TS2__", "TS3__", "TS4__"))].to_numpy(),
            "sensor_only": subset["component"], "physics_only": subset["physics_only"],
            "sensor_plus_physics": subset["component_plus_physics"],
        }
    cooler = profile.cooler_condition.to_numpy()
    ix = np.arange(len(profile))
    pressure = profile.accumulator_pressure.to_numpy()
    # An auditable upper-run proxy used in the teammate's experiment ladder.
    upper = 1 + np.cumsum(np.r_[False, pressure[1:] != pressure[:-1]])
    splits["upper_run_proxy"] = list(GroupKFold(5).split(ix, groups=upper))
    splits["cooler_holdout"] = [(ix[cooler != c], ix[cooler == c]) for c in (3, 20, 100)]
    splits["cycle_order_holdout"] = [(ix[:1757], ix[1757:])]
    inv, results, cases, conf = [], [], [], []
    identities = {}
    for scheme, folds in splits.items():
        identities[scheme] = []
        for fold, (tr, te) in enumerate(folds, 1):
            assert not np.intersect1d(tr, te).size
            identities[scheme].append({"fold": fold, "train": (tr + 1).tolist(), "test": (te + 1).tolist()})
            groups = {"block": profile.inferred_block_id.to_numpy(), "condition": profile.condition_id.to_numpy(), "upper_run": upper}
            overlap = {f"shared_{name}": len(set(group[tr]) & set(group[te])) for name, group in groups.items()}
            if scheme in ("block_aware", "condition_holdout", "upper_run_proxy"):
                assert overlap[{"block_aware": "shared_block", "condition_holdout": "shared_condition",
                                "upper_run_proxy": "shared_upper_run"}[scheme]] == 0
            for i, component in enumerate(COMPONENTS):
                y, classes = labels[:, i], CLASSES[i]
                tr_counts = {int(c): int((y[tr] == c).sum()) for c in classes}
                te_counts = {int(c): int((y[te] == c).sum()) for c in classes}
                usable = all(tr_counts.values()) and all(te_counts.values())
                identity = dict(scheme=scheme, fold=fold, component=component)
                inv.append(dict(**identity, **overlap, shared_cycle=0, train=len(tr), test=len(te),
                                train_classes=json.dumps(tr_counts), test_classes=json.dumps(te_counts),
                                status="SCORED" if usable else "SKIPPED_MISSING_CLASS"))
                if usable:
                    for name, X in cases_by_component[component].items():
                        cases.append((identity, name, X, y, classes, tr, te))

    def fit(task):
        identity, name, X, y, classes, tr, te = task
        model = DummyClassifier(strategy="prior") if name == "dummy" else new_forest(100)
        pred = model.fit(X[tr], y[tr]).predict(X[te])
        key = dict(**identity, case=name)
        result = dict(**key, **scores(y[te], pred, classes))
        matrix = confusion_matrix(y[te], pred, labels=classes)
        return result, [dict(**key, actual=classes[i], predicted=classes[j], count=matrix[i, j])
                        for i, j in product(range(len(classes)), repeat=2)]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result, matrix in pool.map(fit, cases):
            results.append(result)
            conf.extend(matrix)
    data = pd.DataFrame(results)
    data.to_csv(out / "control_fold_metrics.csv", index=False)
    pd.DataFrame(inv).to_csv(out / "split_inventory.csv", index=False)
    pd.DataFrame(conf).to_csv(out / "confusion_matrices.csv", index=False)
    summary = data.groupby(["scheme", "component", "case"])[["macro_f1", "accuracy", "balanced_accuracy"]].agg(["mean", "std", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(out / "control_summary.csv", index=False)
    pd.DataFrame({"cycle_id": ix + 1, "upper_run_proxy": upper, "cooler": cooler,
                  "warmup_proxy": ix <= 332}).to_csv(out / "run_proxy.csv", index=False)
    (out / "fold_cycle_ids.json").write_text(json.dumps(identities), encoding="utf-8")
    print(f"PASS {len(data)} fixed-model control evaluations in {perf_counter() - started:.1f}s", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("checks", "valve", "controls"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--legacy-dir", type=Path, default=Path("data/features/teammate_reproduction/accumulator_physics"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        profile = load_profile()
        splits = make_outer_splits(profile)
        if args.mode == "checks":
            checks(args.output, args.legacy_dir)
        elif args.mode == "valve":
            compare_valve(args.output, profile, splits)
        else:
            run_controls(args.output, profile, splits, args.workers)
    (args.output / "inputs.json").write_text(json.dumps({
        "result_type": args.mode, "seed": 42, "sklearn": sklearn.__version__,
        "profile_sha256": sha256(RAW_DIR / "profile.txt"), "seconds": [5, 12, 60] if args.mode == "checks" else 12,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
