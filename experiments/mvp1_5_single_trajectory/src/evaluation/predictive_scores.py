"""Empirical marginal CRPS and interval coverage."""
import torch


def marginal_crps(sorted_reference, observations, masses, cdf):
    values = sorted_reference.values.unsqueeze(0)
    observation_term = (masses * (values - observations.unsqueeze(-1)).abs()).sum(-1)
    half_pair_term = (masses * values * (2 * cdf - masses - 1)).sum(-1)
    return (observation_term - half_pair_term).mean(-1)


def coverage(sorted_reference, observations, cdf, levels):
    lower = (1 - levels) * 0.5
    quantiles = sorted_reference.quantiles_from_cdf(cdf, torch.cat([lower, 1 - lower]))
    lo, hi = quantiles.split(len(levels), dim=-1)
    return ((observations.unsqueeze(-1) >= lo) & (observations.unsqueeze(-1) <= hi)).float().mean(1)
