"""Paired PHM healthy-reference controls with fixed source-only classifiers."""
from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from poc_adaptation import PHM_CLASSES, align, load_phm, phm_features, standardize_prefix
from poc_benchmark import scores

BUDGETS = (2, 5, 10, 20)
MODEL_SEED = 42


def row_hashes(array):
    return {sha256(row.tobytes()).digest() for row in array}


def audit(archive, out, trees, threads, draws):
    published, raw_refs = load_phm(archive)
    eval_hashes = {machine: row_hashes(x) for machine, (x, _) in published.items()}
    ref_hashes = {machine: row_hashes(x) for machine, x in raw_refs.items()}
    isolation = []
    for target in published:
        source = [machine for machine in published if machine != target]
        overlap = len(eval_hashes[target] & set.union(*(eval_hashes[machine] for machine in source)))
        ref_overlap = len(ref_hashes[target] & set.union(*eval_hashes.values()))
        ref_cross = len(ref_hashes[target] & set.union(*(ref_hashes[machine] for machine in source)))
        isolation.append({"target": target, "source": ";".join(map(str, source)),
                          "scored_rows": len(published[target][1]), "healthy_references": len(raw_refs[target]),
                          "target_source_eval_exact_matches": overlap, "target_ref_any_eval_exact_matches": ref_overlap,
                          "target_ref_source_ref_exact_matches": ref_cross,
                          "acquisition_session_independence": "UNVERIFIED"})
        if overlap or ref_overlap:
            raise ValueError(f"Exact waveform overlap in target {target}")
    pd.DataFrame(isolation).to_csv(out / "isolation.csv", index=False)

    data = {machine: (standardize_prefix(x), labels) for machine, (x, labels) in published.items()}
    refs = {machine: standardize_prefix(x) for machine, x in raw_refs.items()}
    if min(map(len, refs.values())) < max(BUDGETS):
        raise ValueError(f"Insufficient reference rows without replacement: { {m: len(x) for m, x in refs.items()} }")
    with archive.open("rb") as stream:
        manifest = {"sha256": file_digest(stream, "sha256").hexdigest(), "trees": trees,
                    "model_seed": MODEL_SEED, "reference_seeds": list(range(draws)), "sklearn": sklearn.__version__,
                    "numpy": np.__version__, "prefix_samples": 556, "fixed_reporting_budget": 10,
                    "fixed_adapter": "waveform subtraction", "donor": "cycle through sorted non-target machines",
                    "training_reference_count": "all available healthy references per source machine"}
    (out / "settings.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows, selections = [], []
    for target, (evaluation, actual) in data.items():
        source = [machine for machine in data if machine != target]
        labels = np.concatenate([data[machine][1] for machine in source])

        def fit(features):
            model = RandomForestClassifier(n_estimators=trees, n_jobs=threads, random_state=MODEL_SEED)
            return model.fit(phm_features(np.concatenate(features)), labels)

        zero = fit([data[machine][0] for machine in source])
        zero_scores = scores(actual, zero.predict(phm_features(evaluation)), PHM_CLASSES)
        del zero
        adapted = fit([align(data[machine][0], refs[machine], False) for machine in source])
        cache = {}

        def measure(template):
            key = template.tobytes()
            if key not in cache:
                prediction = adapted.predict(phm_features(evaluation - template))
                cache[key] = scores(actual, prediction, PHM_CLASSES)
            return cache[key]

        for seed in range(draws):
            rows.append({"target": target, "draw_seed": seed, "k": 0, "method": "no_adaptation",
                         "donor": "", **zero_scores})
            permutations = {machine: np.random.default_rng(np.random.SeedSequence([seed, target, machine]))
                            .permutation(len(refs[machine])) for machine in refs}
            donor = source[seed % len(source)]
            for k in BUDGETS:
                selected = {machine: np.sort(order[:k]) for machine, order in permutations.items()}
                templates = {machine: refs[machine][ids].mean(axis=0) for machine, ids in selected.items()}
                for method, template, provenance in (
                    ("correct_target", templates[target], [target]),
                    ("other_machine", templates[donor], [donor]),
                    ("source_mean", np.stack([templates[machine] for machine in source]).mean(axis=0), source),
                ):
                    info = {"target": target, "draw_seed": seed, "k": k, "method": method,
                            "donor": ";".join(map(str, provenance))}
                    rows.append({**info, **measure(template)})
                    selections.append({**info, "reference_rows": json.dumps(
                        {machine: (selected[machine] + 1).tolist() for machine in provenance})})
        pd.DataFrame(rows).to_csv(out / "draw_metrics.csv", index=False)
        pd.DataFrame(selections).to_csv(out / "reference_assignments.csv", index=False)
        print(f"PHM target {target} complete ({len(rows)} scored rows in table)", flush=True)

    frame = pd.DataFrame(rows)
    metrics = ["accuracy", "balanced_accuracy", "macro_f1"]
    by_machine = frame.groupby(["method", "k", "target"])[metrics].agg(["mean", "std", "min"])
    by_draw = frame.groupby(["method", "k", "draw_seed"])[metrics].mean()
    overall = by_draw.groupby(["method", "k"])[metrics].agg(["mean", "std", "min"])
    overall[("macro_f1", "worst_machine_mean")] = by_machine[("macro_f1", "mean")].groupby(level=[0, 1]).min()
    for name, table in (("machine_summary", by_machine), ("draw_summary", by_draw), ("overall_summary", overall)):
        if isinstance(table.columns, pd.MultiIndex):
            table.columns = ["_".join(column) for column in table.columns]
        table.reset_index().to_csv(out / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--draws", type=int, default=20)
    args = parser.parse_args()
    if not args.archive.is_file() or min(args.trees, args.threads) < 1 or args.draws < 2:
        parser.error("An existing archive, positive tree/thread counts and at least two draws are required")
    args.output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        audit(args.archive, args.output, args.trees, args.threads, args.draws)


if __name__ == "__main__":
    main()
