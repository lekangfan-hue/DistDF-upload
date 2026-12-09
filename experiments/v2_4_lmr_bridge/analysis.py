"""Distance error, frozen gap bins, and paired seed/history inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from .protocol import ROOT, allocations, bind_fdg, config, sha
from .run import OUTPUT, write_json

PRIMARY = ("distance_mse", "near_tie_error")


def half(gap):
    return (np.sign(gap) + 1) / 2


def auc(scores, events):
    labels = events.ravel()
    binary = (labels == 0) | (labels == 1)
    scores = rankdata(scores.ravel()[binary])
    labels = labels[binary]
    if not np.any(labels == 0) or not np.any(labels == 1):
        return np.nan
    n1 = np.sum(labels == 1)
    n0 = np.sum(labels == 0)
    return float((scores[labels == 1].sum() - n1*(n1+1)/2)/(n1*n0))


def cell_metrics(d, ref, left, right, bucket, robust, bins):
    from experiments.v2_3_finite_sample_geometry.metrics import _corr, _tau

    sample = d.astype(np.float64)
    expectation = sample.mean(axis=(0, 1))
    bias = expectation - ref
    within = sample.var(axis=1, ddof=1).mean(axis=0)
    between = sample.mean(axis=1).var(axis=0, ddof=1) - within/sample.shape[1]
    close = ref > 1e-6
    flat = sample.reshape(-1, len(ref))
    oracle_gap = ref[right] - ref[left]
    actual = half(oracle_gap)
    gaps = sample[..., right] - sample[..., left]
    single_error = np.abs(half(gaps) - actual)
    votes = half(gaps[:, :-1]).mean(axis=1)
    outcome = half(gaps[:, -1])
    probabilities = np.clip(votes, 1e-6, 1-1e-6)
    brier = (votes-outcome)**2
    log_loss = -(outcome*np.log(probabilities) + (1-outcome)*np.log1p(-probabilities))
    lower = sample[:, :-1, left]
    upper = sample[:, :-1, right]
    centered = (lower-lower.mean(axis=1, keepdims=True)) * (upper-upper.mean(axis=1, keepdims=True))
    covariance = centered.sum(axis=1)/(lower.shape[1]-1)
    variance_naive = lower.var(axis=1, ddof=1) + upper.var(axis=1, ddof=1)
    observed_gap = upper.mean(axis=1)-lower.mean(axis=1)
    heldout_error = np.abs(half(observed_gap)-outcome)
    gaps_oracle_stable = single_error[..., robust]
    metrics = dict(
        distance_bias=bias.mean(), distance_abs_bias=np.abs(bias).mean(),
        distance_mse=((sample-ref)**2).mean(), distance_variance=sample.var(axis=(0, 1)).mean(),
        within_history_variance=sample.var(axis=1).mean(),
        between_history_variance=sample.mean(axis=1).var(axis=0).mean(),
        future_cloud_variance=within.mean(), adjusted_between_history_variance=between.mean(),
        relative_abs_error=np.mean(np.abs(sample[..., close]-ref[close])/ref[close]) if close.any() else np.nan,
        pairwise_accuracy=1-single_error.mean(), spearman=_corr(flat, ref).mean(), kendall=_tau(flat, ref),
        stable_pairwise_accuracy=1-gaps_oracle_stable.mean() if robust.any() else np.nan,
        brier=brier.mean(), log_loss=log_loss.mean(),
        within_gap_variance=gaps.var(axis=1, ddof=1).mean(),
        within_gap_covariance=np.mean(
            ((sample[..., left]-sample[..., left].mean(1, keepdims=True))
             * (sample[..., right]-sample[..., right].mean(1, keepdims=True))).sum(1)/(sample.shape[1]-1)
        ),
        heldout_error_auc_gap=auc(-np.abs(observed_gap), heldout_error),
        heldout_error_auc_diagonal=auc(-np.abs(observed_gap)/np.sqrt(np.maximum(variance_naive, 1e-8)), heldout_error),
        heldout_error_auc_covariance=auc(-np.abs(observed_gap)/np.sqrt(np.maximum(variance_naive-2*covariance, 1e-8)), heldout_error),
    )
    histories = {"distance_mse": ((sample-ref)**2).mean(axis=(1, 2))}
    calibration = []
    for j, label in enumerate(("near_tie", "small_gap", "medium_gap", "large_gap")):
        mask = bucket == j
        cue = single_error[..., mask].mean(axis=(1, 2))
        metrics[label + "_error"] = cue.mean()
        metrics[label + "_gap_mean"] = np.abs(oracle_gap[mask]).mean()
        metrics[label + "_stable_share"] = robust[mask].mean()
        metrics[label + "_error_stable"] = single_error[..., mask & robust].mean() if (mask & robust).any() else np.nan
        histories[label + "_error"] = cue
    distance_mass = np.minimum((votes*bins).astype(int), bins-1)
    ece = 0.
    for index in np.unique(distance_mass):
        match = distance_mass == index
        p, y, count = votes[match].mean(), outcome[match].mean(), match.sum()
        calibration.append(dict(bin=int(index), p=p, frequency=y, n=int(count)))
        ece += count/votes.size * abs(p-y)
    metrics["ece"] = ece
    return metrics, histories, calibration


def contrasts(stage):
    axes = [
        ("L", [(64, 64, 128), (8, 64, 128)], [1, -1]),
        ("M", [(16, 128, 128), (16, 16, 128)], [1, -1]),
        ("R", [(16, 64, 128), (16, 64, 8)], [1, -1]),
    ]
    if stage == "p1":
        return axes
    axes.extend([
        ("LxM", [(64, 128, 128), (64, 16, 128), (8, 128, 128), (8, 16, 128)], [1,-1,-1,1]),
        ("LxR", [(64, 64, 128), (64, 64, 8), (8, 64, 128), (8, 64, 8)], [1,-1,-1,1]),
        ("MxR at L=8", [(8, 128, 128), (8, 128, 8), (8, 16, 128), (8, 16, 8)], [1,-1,-1,1]),
        ("MxR at L=64", [(64, 128, 128), (64, 128, 8), (64, 16, 128), (64, 16, 8)], [1,-1,-1,1]),
    ])
    axes.append(("LxMxR corners", axes[-1][1] + axes[-2][1], [1,-1,-1,1,-1,1,1,-1]))
    return axes


def effect(matrix, cfg):
    n, h = matrix.shape
    scores = matrix.mean(axis=1)
    mean = scores.mean()
    rng = np.random.default_rng(cfg["seed"])
    size = cfg["bootstrap_replicates"]
    seeds = rng.integers(n, size=(size, n, 1))
    histories = rng.integers(h, size=(size, n, h))
    low, high = np.quantile(matrix[seeds, histories].mean(axis=(1, 2)), [.025, .975])
    if n <= 10:
        flips = np.asarray(list(itertools.product((-1, 1), repeat=n)))
        p = np.mean(np.abs(flips @ scores / n) >= abs(mean) - 1e-12)
        permutation = "exact"
    else:
        flips = rng.choice([-1, 1], size=(cfg["randomization_replicates"], n))
        p = (1 + np.sum(np.abs(flips @ scores / n) >= abs(mean) - 1e-12))/(len(flips)+1)
        permutation = "Monte Carlo"
    sd = scores.std(ddof=1)
    return dict(mean_effect=mean, median_effect=np.median(scores), ci_low=low, ci_high=high,
                cohens_dz=mean/sd if sd else np.nan, permutation_p=p, permutation=permutation,
                wilcoxon_p=float(wilcoxon(scores, method="auto").pvalue) if np.any(scores) else 1.0,
                seeds=n, paired_history_repeats=h)


def holm(values):
    order = np.argsort(values, kind="stable")
    result = np.empty(len(order))
    result[order] = np.minimum(1, np.maximum.accumulate(np.asarray(values)[order]*np.arange(len(order), 0, -1)))
    return result


def analyze(stage, cfg, destination):
    from experiments.v2_3_finite_sample_geometry.metrics import classify_reference

    destination.mkdir(parents=True, exist_ok=True)
    seeds = cfg["formal_seeds" if stage == "formal" else "pilot_seeds"]
    cells = allocations(cfg, stage)
    panels, references, drift, estimates, calibration = [], [], [], [], []
    all_histories = defaultdict(list)
    for family in cfg["mechanisms"]:
        for seed in seeds:
            path = OUTPUT / stage / family / f"s{seed}.npz"
            meta = json.loads(path.with_suffix(".json").read_text())
            if meta["archive_sha256"] != sha(path) or meta["budgets"] != [list(c) for c in cells]:
                raise ValueError(f"Manifest mismatch for {path}")
            common = dict(mechanism=family, seed=seed)
            panels.append({**common, **{key: meta[key] for key in ("all_references_passed", "seconds", "oracle_seconds",
                                                                 "peak_gpu_bytes", "bytes", "signature", "commit")}})
            for key, attempts in meta["references"].items():
                for run in attempts:
                    references.append({**common, "reference": key, **run})
            with np.load(path, allow_pickle=False) as data:
                if not meta["all_references_passed"]:
                    continue
                left, right = data["triplet_left"], data["triplet_right"]
                membership = {}
                controlled = data["reference_A"]
                _, _, anchor_bucket = classify_reference(controlled, data["streams_A"], left, right, 2)
                for name in ("A", *[f"B{length}" for length in cfg["L"]]):
                    distances = data[f"reference_{name}"]
                    gap, robust, bucket = classify_reference(distances, data[f"streams_{name}"], left, right,
                                                             cfg["reference"]["stable_gap_multiple"])
                    membership[name] = distances, robust, bucket
                    if name != "A":
                        original = controlled[right] - controlled[left]
                        drift.append({**common, "L": int(name[1:]), "distance_mae": np.abs(distances-controlled).mean(),
                                      "direction_change": np.abs(half(gap)-half(original)).mean(),
                                      "gap_bucket_migration": (bucket != anchor_bucket).mean(),
                                      "stable_share": robust.mean()})
                for protocol in cfg["protocols"]:
                    for l, m, r in cells:
                        reference_name = "A" if protocol == "A" else f"B{l}"
                        distances, stable, buckets = membership[reference_name]
                        d = data[f"d_{protocol}_{l}_{m}_{r}"]
                        metrics, by_history, bins = cell_metrics(d, distances, left, right, buckets, stable, cfg["probability_bins"])
                        keys = {**common, "protocol": protocol, "L": l, "M": m, "R": r}
                        residual = data[f"em_{protocol}_{l}_{m}"]
                        estimates.append({**keys, **metrics, "em_nonconvergent_fraction":
                                          (residual > cfg["EM"]["tolerance"]).mean()})
                        calibration.extend({**keys, **entry} for entry in bins)
                        for metric in PRIMARY:
                            all_histories[(family, protocol, l, m, r, metric)].append(by_history[metric])
    dataframes = {}
    dataframes["panels"] = pd.DataFrame(panels)
    dataframes["reference_attempts"] = pd.DataFrame(references)
    dataframes["oracle_drift"] = pd.DataFrame(drift)
    dataframes["by_seed"] = pd.DataFrame(estimates)
    dataframes["calibration_bins"] = pd.DataFrame(calibration)
    results = []
    for family, protocol, metric in itertools.product(cfg["mechanisms"], cfg["protocols"], PRIMARY):
        for label, budgets, coefficients in contrasts(stage):
            blocks = [all_histories[(family, protocol, *cell, metric)] for cell in budgets]
            if any(len(matrix) != len(seeds) for matrix in blocks):
                continue
            matrix = sum(weight*np.asarray(samples) for weight, samples in zip(coefficients, blocks, strict=True))
            results.append(dict(mechanism=family, protocol=protocol, metric=metric, contrast=label,
                                **effect(matrix, cfg["statistics"])))
    effects = pd.DataFrame(results)
    if len(effects):
        for _, rows in effects.groupby(["mechanism","protocol","metric"]):
            effects.loc[rows.index, "holm_permutation_p"] = holm(rows.permutation_p.to_numpy())
            effects.loc[rows.index, "holm_wilcoxon_p"] = holm(rows.wilcoxon_p.to_numpy())
    dataframes["contrasts"] = effects
    for name, frame in dataframes.items():
        frame.to_csv(destination / f"{name}.csv", index=False)
    if len(estimates):
        summary = dataframes["by_seed"].groupby(["mechanism","protocol","L","M","R"]).mean(numeric_only=True).drop(columns="seed")
        summary.reset_index().to_csv(destination / "means.csv", index=False)
        # Derived moments are estimated on complete seed panels. Resample the
        # seed-level differences with the same pairing for every component.
        decomposition = []
        indexed = dataframes["by_seed"]
        components = ["distance_bias", "distance_abs_bias", "distance_variance", "future_cloud_variance",
                      "adjusted_between_history_variance", "within_gap_variance", "within_gap_covariance"]
        for (mechanism, protocol), block in indexed.groupby(["mechanism", "protocol"]):
            for label, budgets, coefficients in contrasts(stage):
                cells_at_budget = []
                for l, m, r in budgets:
                    cell = block[(block.L == l) & (block.M == m) & (block.R == r)]
                    cells_at_budget.append(cell.set_index("seed").reindex(seeds)[components])
                derived = sum(weight * sample for weight, sample in zip(coefficients, cells_at_budget, strict=True))
                for name in components:
                    delta = derived[name].to_numpy()
                    if np.isfinite(delta).all():
                        decomposition.append(dict(mechanism=mechanism, protocol=protocol, contrast=label,
                                                  metric=name, **effect(delta[:, None], cfg["statistics"])))
        pd.DataFrame(decomposition).to_csv(destination / "paired_error_components.csv", index=False)
    status = {"stage": stage, "seeds": seeds, "panels": len(panels), "passing": sum(row["all_references_passed"] for row in panels),
              "effect_rows": len(effects), "budgets": len(cells), "statistics_sha256": sha(__file__)}
    write_json(destination / "analysis_manifest.json", status)
    print(status, flush=True)
    return dataframes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("p1", "p2", "formal"))
    parser.add_argument("--fdg-root", default=ROOT.parent / "FDG-Net")
    args = parser.parse_args()
    cfg = config()
    bind_fdg(args.fdg_root, cfg)
    analyze(args.stage, cfg, OUTPUT / args.stage / "analysis")


if __name__ == "__main__":
    main()
