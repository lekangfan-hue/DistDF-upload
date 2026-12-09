"""Score both independent finite-sample replication and Oracle population order."""
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, rankdata


def votes(gap: np.ndarray) -> np.ndarray:
    return np.where(gap > 0, 1.0, np.where(gap < 0, 0.0, 0.5))


def probability(draws: np.ndarray) -> np.ndarray:
    """Symmetric beta(1, 1) smoothing on the repeat axis, with half-credit ties."""
    return (votes(draws).sum(axis=1) + 1) / (draws.shape[1] + 2)


def _correlation(a, b):
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else np.nan


def assess(table, oracle, coarse, candidates, cutoffs, bins, coverage):
    """Return per-query sufficient statistics, retaining shared bank/query IDs."""
    left, right = np.asarray(list(combinations(range(candidates), 2))).T
    oracle_gap = oracle[:, right] - oracle[:, left]
    coarse_gap = coarse[:, right] - coarse[:, left]
    stable = (votes(oracle_gap) == votes(coarse_gap)) & (np.abs(oracle_gap) > 2 * np.abs(oracle_gap - coarse_gap))
    strata = np.searchsorted(cutoffs, np.abs(oracle_gap), side="right")
    heldout = table["heldout"]
    heldout_events = votes(heldout[..., right] - heldout[..., left]).mean(axis=1)
    outline = []
    point = table["point"]
    empirical = heldout.mean(axis=(0, 1))
    future_var = history_var = None
    if heldout.shape[1] > 1:
        future_var = heldout.var(axis=1, ddof=1).mean(axis=0)
        history_var = heldout.mean(axis=1).var(axis=0, ddof=1) - future_var / heldout.shape[1]
    tail = (1 - coverage) / 2

    for method in ("Bootstrap", "Subsampling", "Ensemble"):
        draws = table[method]
        probs = probability(draws[..., right] - draws[..., left])
        predictions = votes(probs - 0.5)
        low, high = np.quantile(draws, [tail, 1 - tail], axis=1)
        predicted_var = draws.var(axis=1, ddof=1)
        squared_error = ((heldout - point[:, None]) ** 2).mean(axis=1)
        for q in range(len(oracle)):
            estimate = draws[:, :, q].mean(axis=(0, 1))
            stats = {
                "kind": "distance", "method": method, "query": q, "gap": "All", "target": "distance",
                "bias": float(np.mean(empirical[q] - oracle[q])),
                "mean_squared_error": float(np.mean((heldout[:, :, q] - oracle[q]) ** 2)),
                "predicted_variance": float(predicted_var[:, q].mean()),
                "replicate_squared_difference": float(squared_error[:, q].mean()),
                "uncertainty_error_spearman": _correlation(predicted_var[:, q].ravel(), squared_error[:, q].ravel()),
                "coverage_heldout": float(((heldout[:, :, q] >= low[:, None, q]) &
                                           (heldout[:, :, q] <= high[:, None, q])).mean()),
                "coverage_oracle": float(((oracle[q] >= low[:, q]) & (oracle[q] <= high[:, q])).mean()),
                "interval_width": float((high[:, q] - low[:, q]).mean()),
                "spearman": _correlation(estimate, oracle[q]),
                "kendall": kendalltau(estimate, oracle[q]).statistic,
            }
            if future_var is not None:
                stats["future_variance"] = float(future_var[q].mean())
                stats["adjusted_history_variance"] = float(history_var[q].mean())
            if method == "Bootstrap":
                for comparison in ("Subsampling", "Ensemble"):
                    alternative = table[comparison][:, :, q].var(axis=1, ddof=1)
                    stats[f"variance_agreement_{comparison.lower()}"] = _correlation(
                        predicted_var[:, q].ravel(), alternative.ravel(),
                    )
            outline.append(stats)
            p = probs[:, q]
            inferred = predictions[:, q]
            hard = votes(point[:, q, right] - point[:, q, left])
            for label, y in (("Oracle", np.broadcast_to(votes(oracle_gap[q]), p.shape)), ("Independent repeat", heldout_events[:, q])):
                for name, mask in (
                    ("All", np.ones_like(strata[q], dtype=bool)),
                    ("Near-tie", strata[q] == 0), ("Medium-gap", strata[q] == 1), ("Large-gap", strata[q] == 2),
                    ("Stable Oracle", stable[q]),
                ):
                    if not mask.any():
                        continue
                    pp, yy, order = p[:, mask].ravel(), y[:, mask].ravel(), inferred[:, mask].ravel()
                    accuracy = np.mean(order * yy + (1 - order) * (1 - yy))
                    point_order = hard[:, mask].ravel()
                    hard_accuracy = np.mean(point_order * yy + (1 - point_order) * (1 - yy))
                    brier = np.mean(pp ** 2 - 2 * pp * yy + yy)
                    log_loss = -np.mean(yy * np.log(pp) + (1 - yy) * np.log1p(-pp))
                    indices = np.minimum((pp * bins).astype(int), bins - 1)
                    count = np.bincount(indices, minlength=bins)
                    event_sum = np.bincount(indices, weights=yy, minlength=bins)
                    probability_sum = np.bincount(indices, weights=pp, minlength=bins)
                    outline.append({
                        "kind": "ranking", "method": method, "query": q, "gap": name, "target": label,
                        "brier": float(brier), "log_loss": float(log_loss), "accuracy": float(accuracy),
                        "ranking_error": float(1 - accuracy), "point_ranking_error": float(1 - hard_accuracy),
                        "brier_gain_vs_half": float(0.25 - brier), "log_loss_gain_vs_half": float(np.log(2) - log_loss),
                        **{f"bin_mass_{j}": float(count[j] / len(pp)) for j in range(bins)},
                        **{f"bin_event_{j}": float(event_sum[j] / len(pp)) for j in range(bins)},
                        **{f"bin_probability_{j}": float(probability_sum[j] / len(pp)) for j in range(bins)},
                        "comparisons": len(pp),
                    })
    return outline
