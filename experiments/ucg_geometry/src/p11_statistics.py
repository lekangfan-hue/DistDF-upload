"""Seed-cluster and crossed reference-bank/query Bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ["kind", "protocol", "method", "M", "R", "gap", "target"]


def _finite_mean(values, axis):
    valid = np.isfinite(values)
    total = np.where(valid, values, 0).sum(axis=axis)
    count = valid.sum(axis=axis)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


class CrossedBootstrap:
    """Redraw the banks and shared queries once per resampled seed occurrence."""

    def __init__(self, seeds: int, banks: int, queries: int, regimes: int, count: int, rng):
        self.seeds = rng.integers(seeds, size=(count, seeds))
        self.banks = rng.multinomial(banks, np.full(banks, 1 / banks), size=(count, seeds))
        self.queries = rng.multinomial(queries, np.full(queries, 1 / queries), size=(count, seeds, regimes))
        self.queries = self.queries.reshape(count, seeds, regimes * queries)

    def means(self, matrix):
        finite = np.isfinite(matrix)
        value = np.where(finite, matrix, 0)
        point = _finite_mean(_finite_mean(matrix, axis=(1, 2)), axis=0)
        replicates = []
        for start in range(0, len(self.seeds), 96):
            group = slice(start, start + 96)
            selected = self.seeds[group]
            weights = self.banks[group, :, :, None] * self.queries[group, :, None, :]
            numerator = (value[selected] * weights[..., None]).sum(axis=(2, 3))
            denominator = (finite[selected] * weights[..., None]).sum(axis=(2, 3))
            reduced = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
            replicates.append(_finite_mean(reduced, axis=1))
        return point, np.concatenate(replicates)


def interval(values):
    finite = values[np.isfinite(values)]
    return (*np.quantile(finite, [0.025, 0.975]), len(finite)) if len(finite) else (np.nan, np.nan, 0)


def summarize(frame, config, profile):
    seed_keys = sorted(frame.seed.unique())
    frame = frame.assign(seed_index=frame.seed.map({seed: i for i, seed in enumerate(seed_keys)}))
    n, banks, q = len(seed_keys), config["bank_count"], profile["queries"]
    regimes = len(frame.regime_index.unique())
    bootstrap = CrossedBootstrap(n, banks, q, regimes, profile["inference_draws"], np.random.default_rng(config["seed_bootstrap"]))
    summary, calibration, replicates = [], [], {}
    for key, rows in frame.groupby(GROUPS, sort=True):
        data = rows.select_dtypes(include="number").drop(
            columns=["seed", "bank", "query", "query_id", "regime_index", "seed_index", "M", "R", "comparisons"], errors="ignore",
        ).dropna(axis=1, how="all")
        matrix = np.full((n, banks, q * regimes, len(data.columns)), np.nan)
        slot = rows.regime_index.to_numpy() * q + rows["query"].to_numpy()
        index = list(zip(rows.seed_index, rows.bank, slot, strict=True))
        if len(set(index)) != len(index):
            raise ValueError("Found duplicate seed/bank/query cells in bootstrap input")
        matrix[rows.seed_index, rows.bank, slot] = data.to_numpy()
        point, boot = bootstrap.means(matrix)
        base = dict(zip(GROUPS, key, strict=True))
        results = {name: (float(point[i]), boot[:, i]) for i, name in enumerate(data.columns)}
        if key[0] == "ranking":
            masses = [results[f"bin_mass_{j}"] for j in range(config["reliability_bins"])]
            events = [results[f"bin_event_{j}"] for j in range(config["reliability_bins"])]
            predictions = [results[f"bin_probability_{j}"] for j in range(config["reliability_bins"])]
            results["ece"] = (
                sum(abs(a[0] - b[0]) for a, b in zip(events, predictions, strict=True)),
                sum(np.abs(a[1] - b[1]) for a, b in zip(events, predictions, strict=True)),
            )
            for j, (mass, event, pred) in enumerate(zip(masses, events, predictions, strict=True)):
                if mass[0] > 0:
                    observed = np.divide(event[1], mass[1], out=np.full_like(event[1], np.nan), where=mass[1] > 0)
                    low, high, n_valid = interval(observed)
                    calibration.append({**base, "bin": j, "mass": mass[0], "predicted": pred[0] / mass[0],
                                        "observed": event[0] / mass[0], "ci_low": low, "ci_high": high,
                                        "finite_bootstrap_draws": n_valid})
        for name, (mean, series) in results.items():
            if name.startswith("bin_"):
                continue
            low, high, valid = interval(series)
            summary.append({**base, "metric": name, "mean": mean, "ci_low": low, "ci_high": high,
                            "n_seed": rows.seed.nunique(), "query_cells": len(rows), "finite_bootstrap_draws": valid})
            replicates[(*key, name)] = (mean, series)
    return pd.DataFrame(summary), pd.DataFrame(calibration), replicates


def contrasts(replicates, profile):
    """Apply the same resampling draws to differences across methods and budgets."""
    rows = []

    def compare(label, keys, coefficients):
        if not all(key in replicates for key in keys):
            return
        values = [replicates[key] for key in keys]
        means = sum(coef * number for coef, (number, _) in zip(coefficients, values, strict=True))
        draws = sum(coef * series for coef, (_, series) in zip(coefficients, values, strict=True))
        low, high, count = interval(draws)
        rows.append({"contrast": label, "metric": keys[0][-1], "difference": means, "ci_low": low,
                     "ci_high": high, "finite_bootstrap_draws": count})

    mn, mx = min(profile["history_budget"]), max(profile["history_budget"])
    rn, rx = min(profile["future_budget"]), max(profile["future_budget"])
    for method in ("Bootstrap", "Subsampling", "Ensemble"):
        for metric in ("mean_squared_error", "future_variance", "adjusted_history_variance", "ranking_error"):
            def key(m, r):
                return (("ranking", "factorial", method, m, r, "All", "Oracle", metric) if metric == "ranking_error"
                        else ("distance", "factorial", method, m, r, "All", "distance", metric))
            compare(f"{method}: M {mx} minus {mn} at R={rx}", [key(mx, rx), key(mn, rx)], [1, -1])
            compare(f"{method}: R {rx} minus {rn} at M={mx}", [key(mx, rx), key(mx, rn)], [1, -1])
            compare(f"{method}: M-by-R interaction", [key(mx, rx), key(mn, rx), key(mx, rn), key(mn, rn)], [1, -1, -1, 1])
        for event in ("Oracle", "Independent repeat"):
            def single(target_method, gap, metric):
                return ("ranking", "single_observed", target_method, 0, 1, gap, event, metric)
            if method != "Bootstrap":
                compare(f"Single {event}: {method} minus Bootstrap",
                        [single(method, "All", "brier"), single("Bootstrap", "All", "brier")], [1, -1])
            for gap in ("Near-tie", "Medium-gap"):
                compare(f"Single {event}: {method}, {gap} minus Large-gap",
                        [single(method, gap, "ranking_error"), single(method, "Large-gap", "ranking_error")], [1, -1])
    return pd.DataFrame(rows)
