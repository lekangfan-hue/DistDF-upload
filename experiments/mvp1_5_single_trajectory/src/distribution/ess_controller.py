"""Matched effective sample size for a Gaussian distance kernel."""
import torch


def effective_sample_size(weights: torch.Tensor) -> torch.Tensor:
    return weights.square().sum(dim=-1).reciprocal()


def matched_weights(distance_sq: torch.Tensor, target: float) -> torch.Tensor:
    """Solve h with detached distances, then rebuild differentiable Gaussian weights.

    Ties can make an ESS below the number of closest neighbors unattainable.
    The limiting distribution then assigns equal weight to those neighbors.
    """
    n_ref = distance_sq.shape[-1]
    if not 1 <= target <= n_ref:
        raise ValueError(f"ESS {target} is outside the reference size {n_ref}")
    with torch.no_grad():
        centered = distance_sq.detach() - distance_sq.detach().amin(dim=-1, keepdim=True)
        scale = centered.amax(dim=-1, keepdim=True).clamp_min(1e-20)
        normalized = centered / scale
        tied = normalized == 0
        n_tied = tied.sum(dim=-1, keepdim=True)
        lo = torch.full_like(scale, -28.0)
        hi = torch.full_like(scale, 34.0)
        for _ in range(27):
            midpoint = (lo + hi) * 0.5
            unnormalized = torch.exp(-midpoint.exp() * normalized)
            ess = unnormalized.sum(dim=-1, keepdim=True).square() / unnormalized.square().sum(dim=-1, keepdim=True)
            lo, hi = torch.where(ess > target, midpoint, lo), torch.where(ess > target, hi, midpoint)
        inverse_bandwidth = ((lo + hi) * 0.5).exp() / scale
        inverse_bandwidth = torch.where(n_tied >= target, 0.0, inverse_bandwidth)
    centered_distances = distance_sq - distance_sq.detach().amin(dim=-1, keepdim=True)
    weights = torch.softmax(-centered_distances * inverse_bandwidth, dim=-1)
    if target == n_ref:
        return torch.full_like(weights, 1.0 / n_ref)
    return torch.where(n_tied >= target, tied / n_tied, weights)
