"""Check prefix invariance, fitted-data isolation and completed artifact integrity."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import RAW_DIR, SENSORS
from generalization_audit import load_profile, make_outer_splits
from multi_component import COMPONENT_SPECS
from poc_adaptation import standardize_prefix
from poc_benchmark import COMPONENTS, CLASSES, prepare, validate_split


def verify_features():
    raw = {name: np.loadtxt(RAW_DIR / f"{name}.txt", dtype=np.float32, max_rows=8)
           for name in SENSORS}
    for seconds in (5, 12, 60):
        changed = {name: values.copy() for name, values in raw.items()}
        for name, (rate, _, _) in SENSORS.items():
            changed[name][:, rate * seconds:] = 1e6
        first = prepare(raw, seconds)
        second = prepare(changed, seconds)
        for i, (a, b) in enumerate(zip(first, second)):
            pairs = [(a[key], b[key]) for key in a] if i == 2 else [(a, b)]
            for left, right in pairs:
                np.testing.assert_allclose(left, right, equal_nan=True)
        assert first[3].shape == (8, 9, 10 * seconds)
        assert first[4].shape == (8, 5, seconds)
    profile = load_profile()
    labels = profile[[COMPONENT_SPECS[c]["column"] for c in COMPONENTS]].to_numpy()
    for scheme, folds in make_outer_splits(profile).items():
        for train, test in folds:
            validate_split(profile, scheme, train, test, labels)
    print("Prefix, channel layout, and three split schemes verified.")
    wave = np.random.default_rng(42).normal(size=(4, 3, 80))
    changed = wave.copy()
    changed[:, :, 55:] *= 100
    normalized = [standardize_prefix(standardize_prefix(x)[:, :, :55]) for x in (wave, changed)]
    np.testing.assert_allclose(*normalized, rtol=1e-10, atol=1e-10)
    print("PHM prefix standardization cancels downstream changes in cycle-wide affine scaling.")


def verify_scores(run, expected_folds):
    metrics = pd.read_csv(run / "fold_metrics.csv")
    predictions = pd.read_csv(run / "predictions.csv.gz")
    confusion = pd.read_csv(run / "confusion_matrices.csv")
    key = ["seconds", "scheme", "component", "model", "seed", "fold"]
    assert not metrics.duplicated(key).any()
    assert not predictions.duplicated([*key[:-1], "cycle_id"]).any()
    assert predictions.groupby(key[:-1])["fold"].nunique().eq(expected_folds).all()
    if expected_folds == 5:
        assert predictions.groupby(key[:-1])["cycle_id"].nunique().eq(2205).all()
    expected = metrics.set_index(key)
    pd.testing.assert_series_equal(confusion.groupby(key)["count"].sum(),
                                   expected["evaluation_cycles"].sort_index(), check_names=False)
    class_map = dict(zip(COMPONENTS, CLASSES))
    for keys, rows in predictions.groupby(key):
        macro_f1 = f1_score(rows["actual"], rows["predicted"], labels=class_map[keys[2]], average="macro")
        assert abs(expected.loc[keys, "macro_f1"] - macro_f1) < 1e-12
    print(f"{run.name}: {len(metrics)} fold scores and {len(predictions)} predictions verified.")


def verify_adaptation(root):
    zema = pd.read_csv(root / "zema" / "metrics.csv")
    assert len(zema) == 186 and zema.groupby("cooler")["cycles"].nunique().eq(1).all()
    assert zema.groupby("cooler")["coverage"].nunique().eq(1).all()
    for name in ("phm", "phm_seed43", "phm_prefix"):
        directory = root / name
        if name == "phm" or (directory / "predictions.csv.gz").exists():
            verify_phm(directory)
    print("ZeMA and PHM methods scored on paired evaluation rows.")


def verify_phm(directory):
    phm = pd.read_csv(directory / "predictions.csv.gz")
    assert set(phm["individual"]) == {1, 2, 4, 5, 6}
    phm_metrics = pd.read_csv(directory / "metrics.csv")
    phm_confusion = pd.read_csv(directory / "confusion_matrices.csv")
    key = ["individual", "seed", "method", "target_references"]
    pd.testing.assert_series_equal(phm_confusion.groupby(key)["count"].sum(),
                                   phm_metrics.set_index(key)["cycles"].sort_index(), check_names=False)
    for _, group in phm.groupby(["individual", "seed"]):
        zero = group[group.method.eq("zero_shot")]["individual_row"].to_numpy()
        same_full = group[group.method.isin(["normal_subtraction", "normal_mean_scale"])]
        for _, rows in same_full.groupby(["method", "target_references"]):
            np.testing.assert_array_equal(zero, rows["individual_row"])
        matched = group[group.method.eq("zero_shot_fewshot_matched")]["individual_row"].to_numpy()
        assert len(zero) - len(matched) == 22
        for method in ("fewshot_2_per_class", "normal_subtraction_fewshot_matched", "normal_mean_scale_fewshot_matched"):
            np.testing.assert_array_equal(matched, group[group.method.eq(method)]["individual_row"])
    print(f"{directory.name}: {len(phm_metrics)} individual scores checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    config = parser.parse_args()
    verify_features()
    if config.results:
        root = config.results
        ml_runs = [root / "ml"] if (root / "ml" / "run.json").exists() else sorted((root / "ml_compact").glob("*s"))
        assert ml_runs, "Missing ML run directories"
        cnn_run = root / "cnn"
        for run in [*ml_runs, cnn_run]:
            verify_scores(run, expected_folds=5)
        columns = ["seconds", "scheme", "fold", "cycle_id"]
        ml = pd.concat([pd.read_csv(run / "fold_assignments.csv") for run in ml_runs])
        cnn = pd.read_csv(cnn_run / "fold_assignments.csv")
        pd.testing.assert_frame_equal(ml.sort_values(columns, ignore_index=True),
                                     cnn.sort_values(columns, ignore_index=True))
        assert set(cnn.seconds) == {5, 12, 60}
        sensitivity = root / "seed43_12s_condition"
        if (sensitivity / "run.json").exists():
            verify_scores(sensitivity, expected_folds=5)
            expected = cnn.loc[cnn.seconds.eq(12) & cnn.scheme.eq("condition_holdout")]
            pd.testing.assert_frame_equal(pd.read_csv(sensitivity / "fold_assignments.csv"), expected.reset_index(drop=True))
        verify_adaptation(root)
