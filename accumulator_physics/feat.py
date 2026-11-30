"""Fold-local ZeMA event features and optional historical archive export."""
import argparse
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

NAMES = "PS1 PS2 PS3 PS4 PS5 PS6 EPS1 FS1 FS2 TS1 TS2 TS3 TS4 VS1 CE CP SE".split()
RATES = {name: 100 if name.startswith(("PS", "EP")) else 10 if name.startswith("FS") else 1 for name in NAMES}
SEARCH_BOUNDS = ((800, 1100), (1800, 2050), (2800, 3050), (3800, 4050), (4800, 5050))


def detect_events(pressure, seconds=60):
    """Fit events using the supplied training rows and available search windows."""
    if not len(pressure) or not 0 < seconds <= 60 or pressure.shape[1] < seconds * 100:
        raise ValueError("Require nonempty training rows and the complete PS1 prefix")
    mean = pressure[:, :seconds * 100].mean(axis=0)
    derivative = np.abs(np.gradient(np.convolve(mean, np.ones(5) / 5, mode="same")))
    return tuple(lo + int(np.argmax(derivative[lo:hi])) for lo, hi in SEARCH_BOUNDS if hi <= seconds * 100)


def stats11(x):  # Enejor-style whole-cycle descriptors
    k = max(1, x.shape[1] // 10)
    f = [x.mean(1), x.std(1), x.min(1), x.max(1), np.median(x, 1), np.ptp(x, 1),
         np.nan_to_num(skew(x, 1)), np.nan_to_num(kurtosis(x, 1)),
         x[:, :k].mean(1), x[:, -k:].mean(1), x[:, -k:].mean(1) - x[:, :k].mean(1)]
    return np.stack(f, 1)



def legacy_intervals(raw, events, seconds=60):
    """Use a fitted event schedule on the observed samples."""
    edges = [0, 1.5]
    for sample in events:
        edges.extend([sample / 100 - 0.2, sample / 100 + 1.8])
    edges.append(60)
    if seconds < 60:
        edges = [edge for edge in edges if edge <= seconds]
        if edges[-1] < seconds:
            edges.append(seconds)
    columns, blocks = [], []
    for name, rate in RATES.items():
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
        rate = RATES[name]
        for step, event in enumerate((0, *events)):
            start = int(event / 100 * rate)
            width = 2 * rate
            if start + width + rate > seconds * rate:
                continue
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



class FoldFeatures:
    def __init__(self, path="hyd.npz"):
        with np.load(path) as data:
            self.raw = {name: data[name] for name in NAMES}
            self.y = data["profile"]
        self.interval_for_events = lru_cache(maxsize=3)(
            lambda events, seconds: legacy_intervals(self.raw, events, seconds)
        )

    def events(self, train, seconds=60):
        return detect_events(self.raw["PS1"][train], seconds)

    def intervals(self, train, seconds=60):
        return self.interval_for_events(self.events(train, seconds), seconds)

    def timing(self, train):
        table = self.intervals(train)
        return table.loc[:, table.columns.str.rsplit("|", n=1).str[-1].isin(("t10", "t90", "rise"))].to_numpy()

    @property
    def whole(self):
        return np.hstack([stats11(self.raw[name].astype(float)) for name in NAMES])


def impute_from_train(values, train):
    median = np.nanmedian(values[train], axis=0)
    if not np.isfinite(median).all():
        raise ValueError("A feature has no finite training median")
    return np.where(np.isnan(values), median, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("hyd.npz"))
    parser.add_argument("--output", type=Path, default=Path("feats.npz"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--train-ids", type=Path, help="one-based training cycle IDs, one per line")
    selection.add_argument("--legacy-global", action="store_true", help="historical comparison only")
    args = parser.parse_args()
    features = FoldFeatures(args.data)
    columns = [f"{name}|{suffix}" for name in NAMES for suffix in "mean std min max med rng skew kurt first10 last10 trend".split()]
    output = {"W": features.whole, "Wn": np.array(columns), "y": features.y}
    if args.train_ids or args.legacy_global:
        train = np.arange(len(features.y)) if args.legacy_global else np.loadtxt(args.train_ids, dtype=int, ndmin=1) - 1
        if not len(train) or train.min() < 0 or train.max() >= len(features.y) or len(np.unique(train)) != len(train):
            raise ValueError("Training cycle IDs must be unique and in bounds")
        events = features.events(train)
        table = features.interval_for_events(events, 60)
        output.update(I=table.to_numpy(), In=table.columns.to_numpy(dtype=str), train_cycle_ids=train + 1,
                      event_samples=events, legacy_global=args.legacy_global)
    with args.output.open("xb") as archive:
        np.savez_compressed(archive, **output)


if __name__ == "__main__":
    main()
