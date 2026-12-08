"""Per-context rank agreement against analytic Oracle SW2 distances."""
import numpy as np
from scipy.stats import kendalltau, rankdata


def _untied(values):
    _, counts = np.unique(values, return_counts=True)
    n = len(values)
    return (n * (n - 1) - np.sum(counts * (counts - 1))) * 0.5


def ranking_metrics(distance, truth, ks):
    n = len(distance)
    learned_rank, oracle_rank = rankdata(distance, axis=1), rankdata(truth, axis=1)
    learned_rank -= learned_rank.mean(axis=1, keepdims=True)
    oracle_rank -= oracle_rank.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(learned_rank, axis=1) * np.linalg.norm(oracle_rank, axis=1)
    spearman = np.divide((learned_rank * oracle_rank).sum(1), denom, out=np.full(n, np.nan), where=denom > 0)
    kendall = np.empty(n)
    accuracy = np.empty(n)
    for i, (estimated, actual) in enumerate(zip(distance, truth, strict=True)):
        kendall[i] = kendalltau(estimated, actual).statistic
        untied_estimated, untied_actual = _untied(estimated), _untied(actual)
        accuracy[i] = (
            0.5 + 0.5 * np.nan_to_num(kendall[i]) * np.sqrt(untied_estimated / untied_actual)
            if untied_actual else np.nan
        )
    ordered = np.argsort(distance, axis=1, kind="stable")
    expected = np.argsort(truth, axis=1, kind="stable")
    recalls = {
        f"recall_{k}": np.fromiter(
            (len(set(a[:k]).intersection(b[:k])) / k for a, b in zip(ordered, expected, strict=True)),
            dtype=np.float64, count=n,
        ) for k in ks if k <= distance.shape[1]
    }
    return {"spearman": spearman, "kendall": kendall, "pairwise_accuracy": accuracy, **recalls}
