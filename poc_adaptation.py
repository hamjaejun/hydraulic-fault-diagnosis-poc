"""Normal-reference adaptation on PHM individuals and ZeMA cooler domains."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from config import RAW_DIR
from generalization_audit import load_profile
from poc_benchmark import scores
from poc_physics import GAS_VOLUME, NOMINAL_FLOW, charging_ramps, precharge, ramp_terms

PHM_INDIVIDUALS = (1, 2, 4, 5, 6)
PHM_SENSORS = ("pin", "pdmp", "po")
PHM_CLASSES = np.arange(1, 12)
PHM_SAMPLES = 556
ZE_MA_CLASSES = np.array([90, 100, 115, 130])


def load_phm(path):
    """Load aligned pressure channels and official disjoint reference recordings."""
    data, reference = {}, {}
    with ZipFile(path) as archive:
        for machine in PHM_INDIVIDUALS:
            for kind, destination in (("data", data), ("ref", reference)):
                channels, labels = [], None
                for sensor in PHM_SENSORS:
                    filename = f"Data_Challenge_PHM2022_training_data/{kind}_{sensor}{machine}.csv"
                    with archive.open(filename) as file:
                        frame = pd.read_csv(file, header=None, usecols=range(1 + PHM_SAMPLES), dtype=np.float32)
                    codes = frame.iloc[:, 0].to_numpy()
                    if labels is not None and not np.array_equal(labels, codes):
                        raise ValueError(f"PHM channel rows disagree for {kind}/{machine}")
                    labels = codes
                    channels.append(frame.iloc[:, 1:].to_numpy())
                expected = PHM_CLASSES if kind == "data" else [1]
                if not np.array_equal(np.unique(labels), expected):
                    raise ValueError(f"Unexpected labels in archive for {kind}/{machine}")
                waveforms = np.stack(channels, axis=1)
                if not np.isfinite(waveforms).all():
                    raise ValueError(f"Missing PHM samples in {kind}/{machine}")
                destination[machine] = (waveforms, labels.astype(int)) if kind == "data" else waveforms
    for machine in PHM_INDIVIDUALS:
        reference_bytes = {row.tobytes() for row in reference[machine]}
        if any(row.tobytes() in reference_bytes for row in data[machine][0]):
            raise ValueError(f"PHM evaluation and reference waveforms overlap for {machine}")
    return data, reference


def align(waveforms, healthy, normalize):
    centered = waveforms - healthy.mean(axis=0)
    if normalize:
        # Per-channel scalar leaves the within-cycle shape intact. The
        # reference's time-varying mean is removed before fitting the scale.
        residual = healthy - healthy.mean(axis=0)
        scale = np.sqrt(np.mean(np.square(residual), axis=(0, 2)))
        centered = centered / np.maximum(scale[:, None], 1e-3)
    return centered


def standardize_prefix(waveforms):
    """Cancel the publisher's per-cycle affine transform using prefix samples."""
    centered = waveforms - waveforms.mean(axis=-1, keepdims=True)
    deviation = centered.std(axis=-1, keepdims=True)
    return np.divide(centered, deviation, out=np.zeros_like(centered), where=deviation > 0)


def phm_features(waveforms):
    return waveforms.reshape(len(waveforms), -1)


def phm_benchmark(args, out):
    data, refs = load_phm(args.archive)
    if args.prefix_standardize:
        data = {machine: (standardize_prefix(x), y) for machine, (x, y) in data.items()}
        refs = {machine: standardize_prefix(x) for machine, x in refs.items()}
    with args.archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    (out / "dataset.json").write_text(json.dumps({
        "archive_sha256": digest, "samples_per_channel": PHM_SAMPLES,
        "data_cycles": {k: len(data[k][0]) for k in data}, "reference_cycles": {k: len(refs[k]) for k in refs},
        "trees": args.trees, "seeds": args.seeds, "protocol": "leave one labeled individual out",
        "prefix_standardization": args.prefix_standardize,
    }, indent=2), encoding="utf-8")
    results, matrices, predictions = [], [], []
    budgets = (2, 5, 10)
    if min(map(len, refs.values())) < max(budgets):
        raise ValueError("Missing official healthy reference cycles")
    for seed in args.seeds:
        for target, (target_x, target_y) in data.items():
            source = [machine for machine in data if machine != target]
            source_y = np.concatenate([data[machine][1] for machine in source])
            unordered = np.random.default_rng(seed + target).permutation(len(refs[target]))

            def fit(train_x, train_y):
                forest = RandomForestClassifier(n_estimators=args.trees, n_jobs=args.threads, random_state=seed)
                started = perf_counter()
                forest.fit(phm_features(train_x), train_y)
                return forest, perf_counter() - started

            def evaluate(model, x, subset, method, budget, learned_seconds):
                predicted = model.predict(phm_features(x[subset]))
                actual = target_y[subset]
                key = {"individual": target, "seed": seed, "method": method, "target_references": budget}
                matrix = confusion_matrix(actual, predicted, labels=PHM_CLASSES)
                results.append({**key, **scores(actual, predicted, PHM_CLASSES), "cycles": len(subset),
                                "recall_5": matrix[4, 4] / matrix[4].sum(), "recall_11": matrix[10, 10] / matrix[10].sum(),
                                "fit_seconds": learned_seconds})
                matrices.extend({**key, "actual": int(a), "predicted": int(b), "count": int(matrix[i, j])}
                                for i, a in enumerate(PHM_CLASSES) for j, b in enumerate(PHM_CLASSES))
                predictions.append(pd.DataFrame({**key, "individual_row": subset + 1, "actual": actual, "predicted": predicted}))

            full = np.arange(len(target_y))
            source_raw = np.concatenate([data[machine][0] for machine in source])
            zero, elapsed = fit(source_raw, source_y)
            evaluate(zero, target_x, full, "zero_shot", 0, elapsed)
            fewshot = np.random.default_rng(seed + 300 + target)
            anchor = np.concatenate([fewshot.choice(np.flatnonzero(target_y == c), 2, replace=False) for c in PHM_CLASSES])
            matched = np.setdiff1d(full, anchor)
            evaluate(zero, target_x, matched, "zero_shot_fewshot_matched", 0, elapsed)
            model, elapsed = fit(np.concatenate([source_raw, target_x[anchor]]), np.r_[source_y, target_y[anchor]])
            evaluate(model, target_x, matched, "fewshot_2_per_class", 0, elapsed)
            for normalize, method in ((False, "normal_subtraction"), (True, "normal_mean_scale")):
                source_x = np.concatenate([align(data[machine][0], refs[machine], normalize) for machine in source])
                model, elapsed = fit(source_x, source_y)
                for budget in (*budgets, len(refs[target])):
                    x = align(target_x, refs[target][unordered[:budget]], normalize)
                    evaluate(model, x, full, method, budget, elapsed)
                    if budget == len(refs[target]):
                        evaluate(model, x, matched, f"{method}_fewshot_matched", budget, elapsed)
            print(f"PHM individual {target}, seed {seed} complete", flush=True)
            pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(matrices).to_csv(out / "confusion_matrices.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)


def fit_nominal_flow(ramps, temperatures, indices):
    response, design = [], []
    for i in indices:
        if ramps[i] is None:
            continue
        time, difference, _ = ramp_terms(ramps[i], 1.4)
        anchor = 131 * (temperatures[i] + 273.15) / 293.15
        design.append(GAS_VOLUME * anchor ** (1 / 1.4) * difference)
        response.append(time)
    if not design:
        raise ValueError("No valid healthy charging ramps")
    t, x = np.concatenate(response), np.concatenate(design)
    # Set compliance to zero and fix n. Estimate effective charging
    # flow from independent healthy references at the known setting.
    return (t @ x) / (t @ t), len(design)


def zema_benchmark(args, out):
    profile = load_profile()
    ps1 = np.loadtxt(RAW_DIR / "PS1.txt", dtype=np.float32, usecols=range(150))
    temperature = np.loadtxt(RAW_DIR / "TS1.txt", dtype=np.float32, usecols=range(2)).mean(axis=1)
    ramps = charging_ramps(ps1)
    nominal = precharge(ramps, temperature)
    cooler = profile["cooler_condition"].to_numpy()
    labels = profile["accumulator_pressure"].to_numpy()
    healthy = (labels == 130) & (profile["pump_leakage"].to_numpy() == 0)
    healthy &= (profile["valve_condition"].to_numpy() == 100) & (profile["stable_flag"].to_numpy() == 0)
    results, matrices = [], []
    for cooler_code in (3, 20, 100):
        references = np.flatnonzero((cooler == cooler_code) & healthy & np.isfinite(nominal))
        evaluation = np.flatnonzero((cooler == cooler_code) & ~np.isin(np.arange(len(profile)), references))
        if len(references) < 10 or np.intersect1d(references, evaluation).size:
            raise ValueError("Need ten distinct valid healthy ZeMA references per domain")
        source_healthy = np.flatnonzero((cooler != cooler_code) & healthy)
        source_flow, _ = fit_nominal_flow(ramps, temperature, source_healthy)

        def evaluate(estimate, method, budget, seed, flow):
            e, actual = estimate[evaluation], labels[evaluation]
            valid = np.isfinite(e)
            predictions = np.full(len(e), -1)
            predictions[valid] = ZE_MA_CLASSES[np.abs(e[valid, None] - ZE_MA_CLASSES).argmin(axis=1)]
            error = e[valid] - actual[valid]
            recalls = [np.mean(predictions[actual == code] == code) for code in ZE_MA_CLASSES]
            key = {"cooler": cooler_code, "method": method, "reference_count": budget, "seed": seed}
            results.append({**key, "accuracy": np.mean(predictions == actual),
                            "balanced_accuracy": np.mean(recalls),
                            "macro_f1": f1_score(actual, predictions, labels=ZE_MA_CLASSES, average="macro"),
                            "mae_bar_on_valid": np.abs(error).mean(), "rmse_bar_on_valid": np.sqrt(np.square(error).mean()),
                            "coverage": valid.mean(), "cycles": len(e), "flow_lmin": flow * 60})
            for code in ZE_MA_CLASSES:
                for predicted in (*ZE_MA_CLASSES, -1):
                    matrices.append({**key, "actual": code, "predicted": predicted,
                                     "count": np.sum((actual == code) & (predictions == predicted))})

        evaluate(nominal, "zero_shot_nominal", 0, -1, NOMINAL_FLOW)
        evaluate(precharge(ramps, temperature, source_flow), "source_healthy_flow", 0, -1, source_flow)
        for seed in args.seeds:
            permutation = np.random.default_rng(seed).permutation(references)
            for budget in (3, 5, 10):
                chosen = permutation[:budget]
                target_flow, _ = fit_nominal_flow(ramps, temperature, chosen)
                evaluate(precharge(ramps, temperature, target_flow), "target_healthy_flow", budget, seed, target_flow)
                estimate = nominal + (130 - np.mean(nominal[chosen]))
                evaluate(estimate, "target_healthy_offset", budget, seed, NOMINAL_FLOW)
    pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(matrices).to_csv(out / "confusion_matrices.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("phm", "zema"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--prefix-standardize", action="store_true", help="undo PHM cycle-wide affine scaling within the measured prefix")
    args = parser.parse_args()
    if args.dataset == "phm" and (args.archive is None or not args.archive.is_file()):
        parser.error("PHM requires the official labeled training ZIP via --archive")
    if args.prefix_standardize and args.dataset != "phm":
        parser.error("--prefix-standardize applies only to PHM")
    if args.trees < 1 or args.threads < 1:
        parser.error("trees and threads must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=args.threads):
        (phm_benchmark if args.dataset == "phm" else zema_benchmark)(args, args.output)


if __name__ == "__main__":
    main()
