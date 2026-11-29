"""Check the matched audit artifacts and verify earlier PoC regressions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from config import RAW_DIR, SENSORS
from generalization_audit import load_profile, make_outer_splits
from multi_component import COMPONENT_SPECS
from poc_adaptation import standardize_prefix
from poc_benchmark import CLASSES, COMPONENTS, load_raw, prepare, scores
from poc_leakage_audit import detect_events
from poc_sensor_audit import BASELINE, PHYSICS_INPUTS, new_forest, sensor_cases


def verify_prefixes(out):
    channels = {name: np.loadtxt(RAW_DIR / f"{name}.txt", dtype=np.float32, max_rows=12)
                for name in SENSORS}
    rng = np.random.default_rng(42)
    # Append a dummy tail to exercise the 60 s end boundary explicitly.
    raw = {name: np.column_stack([x, np.zeros((len(x), SENSORS[name][0]), dtype=np.float32)])
           for name, x in channels.items()}
    results = []
    for seconds in (5, 12, 60):
        changed = {name: x.copy() for name, x in raw.items()}
        for name, (rate, _, _) in SENSORS.items():
            tail = changed[name][:, rate * seconds:]
            tail[:] = rng.uniform(-500, 500, tail.shape)
        before, after = prepare(raw, seconds), prepare(changed, seconds)
        for i, label in enumerate(("statistical", "transient", "physics", "cnn_fast", "cnn_slow")):
            pairs = [(before[i][c], after[i][c]) for c in COMPONENTS] if i == 2 else [(before[i], after[i])]
            for a, b in pairs:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            results.append({"seconds": seconds, "pipeline": label, "status": "PASS"})

        # Overwrite other rows, including their earlier samples. A row-wise
        # transform must produce the same features for the untouched rows.
        row_changed = {name: np.vstack([x[:6], x[6:] + 1]) for name, x in raw.items()}
        alternate = prepare(row_changed, seconds)
        for i in (0, 1, 3, 4):
            np.testing.assert_array_equal(np.asarray(before[i])[:6], np.asarray(alternate[i])[:6])
        for component in COMPONENTS:
            np.testing.assert_array_equal(before[2][component].to_numpy()[:6], alternate[2][component].to_numpy()[:6])
        results.append({"seconds": seconds, "pipeline": "cross_cycle_isolation", "status": "PASS"})

        # All channel dependencies are tested separately against deliberate
        # changes to each channel on the entire observed prefix.
        for sensor in SENSORS:
            one_changed = dict(raw)
            one_changed[sensor] = raw[sensor] + 1
            other_features = prepare(one_changed, seconds)[2]
            for component in COMPONENTS:
                for column in before[2][component]:
                    dependencies = PHYSICS_INPUTS[component][column.split("__", 2)[-1]]
                    if sensor not in dependencies:
                        np.testing.assert_array_equal(before[2][component][column], other_features[component][column])
    pd.DataFrame(results).to_csv(out / "causality.csv", index=False)

    # Test the row boundary of the legacy detector explicitly.
    pressure = np.zeros((6, 6000), dtype=np.float32)
    pressure[:, 920:] = 1
    train = np.arange(3)
    original_train_events = detect_events(pressure[train])
    original_all_events = detect_events(pressure)
    pressure[3:, 1050:] += 100
    assert detect_events(pressure[train]) == original_train_events
    assert detect_events(pressure) != original_all_events

    waveforms = rng.normal(size=(3, 3, 800))
    changed = waveforms.copy()
    changed[:, :, 556:] *= 20
    prefix = lambda x: standardize_prefix(standardize_prefix(x)[:, :, :556])
    np.testing.assert_allclose(prefix(waveforms), prefix(changed), atol=1e-12)
    print("PASS prefix causality, cross-cycle isolation, physical dependencies, event-fit boundary, PHM affine invariance")


def chronology(out, trees):
    profile = load_profile()
    cutoff = int(len(profile) * 0.8)
    changes = np.flatnonzero(np.diff(profile.inferred_block_id.to_numpy())) + 1
    boundary = changes[changes <= cutoff].max()
    stat, _, physics, _, _ = prepare(load_raw(12, len(profile)), 12)
    rows = []
    for policy, split_at in (("80_percent", cutoff), ("preceding_inferred_block_boundary", boundary)):
        tr, te = np.arange(split_at), np.arange(split_at, len(profile))
        shared_blocks = len(set(profile.iloc[tr].inferred_block_id) & set(profile.iloc[te].inferred_block_id))
        for i, component in enumerate(COMPONENTS):
            target = profile[COMPONENT_SPECS[component]["column"]].to_numpy()
            missing_train = np.setdiff1d(CLASSES[i], target[tr])
            missing_test = np.setdiff1d(CLASSES[i], target[te])
            for case, _, x in sensor_cases(stat, physics[component], component, expanded=False):
                if case not in (BASELINE, "component_plus_physics"):
                    continue
                row = {"policy": policy, "component": component, "case": case, "test_starts_cycle": int(split_at) + 1,
                       "shared_inferred_blocks": shared_blocks, "missing_train_classes": ";".join(map(str, missing_train)),
                       "missing_test_classes": ";".join(map(str, missing_test))}
                if len(missing_train) or len(missing_test):
                    row["status"] = "SKIPPED_MISSING_CLASS"
                else:
                    model = new_forest(trees).fit(x[tr], target[tr])
                    row.update(status="SCORED", **scores(target[te], model.predict(x[te]), CLASSES[i]))
                rows.append(row)
    pd.DataFrame(rows).to_csv(out / "cycle_order_holdout.csv", index=False)


def verify_artifacts(root):
    sensor = pd.read_csv(root / "sensors/fold_metrics.csv")
    assert len(sensor) == 3320 and not sensor.duplicated(["seconds", "scheme", "component", "fold", "case"]).any()
    assert sensor.query("seconds == 12 and case.str.startswith('single_')", engine="python").case.nunique() == 17
    assert sensor.query("seconds == 12 and case.str.startswith('drop_') and not case.str.startswith('drop_group_')",
                        engine="python").case.nunique() == 17
    np.testing.assert_allclose(sensor.full_macro_f1 - sensor.macro_f1, sensor.delta_f1_full_minus_case)
    profile = load_profile()
    assign = pd.read_csv(root / "sensors/fold_assignments.csv")
    for scheme, folds in make_outer_splits(profile).items():
        for fold, (_, test) in enumerate(folds, 1):
            table = assign.query("seconds == 12 and scheme == @scheme and fold == @fold")
            np.testing.assert_array_equal(table.cycle_id, profile.iloc[test].cycle_id)
    errors = pd.read_csv(root / "sensors/error_rows.csv.gz")
    assert len(errors) == 2205 * 3 * 4 * 2
    assert not errors.duplicated(["scheme", "component", "case", "cycle_id"]).any()
    event = pd.read_csv(root / "leakage/event_paired_scores.csv")
    assert len(event) == 120 and len(pd.read_csv(root / "leakage/event_times.csv")) == 75
    assert len(pd.read_csv(root / "leakage/valve_inner_selection.csv")) == 10
    phm = pd.read_csv(root / "phm/draw_metrics.csv")
    assert len(phm) == 1300 and phm.draw_seed.nunique() == 20 and phm.target.nunique() == 5
    assert len(pd.read_csv(root / "phm/isolation.csv")) == 5
    records = pd.read_csv(root / "phm/reference_assignments.csv")
    for row in records.itertuples(index=False):
        selected = json.loads(row.reference_rows)
        target_present = str(row.target) in selected
        assert target_present == (row.method == "correct_target")
        assert len(selected) == (4 if row.method == "source_mean" else 1)
        assert all(len(indices) == len(set(indices)) == row.k and min(indices) > 0 and max(indices) <= 20
                   for indices in selected.values())
    correct_full = phm.query("k == 20 and method == 'correct_target'")
    assert correct_full.groupby("target").macro_f1.nunique().eq(1).all()
    print("PASS matched ZeMA evaluation rows, 3,320 ablations, 120 event comparisons and 1,300 PHM scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--regressions", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    verify_prefixes(args.output)
    chronology(args.output, trees=100)
    if args.results:
        verify_artifacts(args.results)
    if args.regressions:
        scripts = (
            ("verify_pipeline.py",), ("verify_generalization_audit.py",), ("verify_multi_component.py",),
            ("verify_valve_transient.py",), ("verify_poc_extension.py", "--results", "results/poc_extension"),
        )
        for script, *arguments in scripts:
            run = subprocess.run([sys.executable, script, *arguments], capture_output=True, text=True, errors="replace")
            (args.output / f"{Path(script).stem}.log").write_text(run.stdout + run.stderr, encoding="utf-8")
            if run.returncode:
                raise RuntimeError(f"{script} exited with code {run.returncode}")
            print(f"PASS {script}")


if __name__ == "__main__":
    main()
