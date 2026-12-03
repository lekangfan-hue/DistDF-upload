"""Context-ID disjoint pair construction, Oracle reference calculation, and replicate RNG management."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from experiments.mvp1_3_structure_scoring.src.scoring.quantile_score import (
    quantile_score_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    variogram_score_divergence_matrix,
)
from experiments.mvp1_4_finite_sample.src.sampling.nested_sampling import (
    NestedPairSampleBatch,
)
from experiments.mvp1_4_finite_sample.src.sampling.posterior_sampler import (
    PosteriorMixtureSampler,
)


@dataclass
class PairOracleDataset:
    """Fixed context pairs within one strictly disjoint split plus exact Oracle divergences."""

    split_name: str
    scenario: str
    seed: int
    pair_i: np.ndarray                # (P,) int64 indices within the split
    pair_j: np.ndarray                # (P,) int64 indices within the split
    context_ids_i: List[str]          # global split-prefixed unique context IDs
    context_ids_j: List[str]
    q_i: np.ndarray                   # (P, K) float64 posterior probs
    q_j: np.ndarray                   # (P, K) float64 posterior probs
    oracle_sw2: np.ndarray            # (P,) float64 Analytic Posterior Oracle SW2
    oracle_es: np.ndarray             # (P,) float64 QMC ES divergence
    oracle_vs: np.ndarray             # (P,) float64 Analytic VS divergence (primary temporal)
    oracle_vs_cross: np.ndarray       # (P,) float64 Analytic VS divergence (with cross-var)
    oracle_vs_per_lag: Dict[str, np.ndarray]
    oracle_qs: np.ndarray             # (P,) float64 Analytic QS divergence (primary 5 taus)
    oracle_qs_per_tau: Dict[float, np.ndarray]
    oracle_tw: np.ndarray             # (P,) float64 Analytic TWCRPS divergence (kappa=4)
    oracle_tw_lower: np.ndarray       # (P,) float64
    oracle_tw_body: np.ndarray        # (P,) float64
    oracle_tw_upper: np.ndarray       # (P,) float64
    oracle_numerical_errors: Dict[str, float]


def build_disjoint_random_pairs(
    n_contexts: int,
    n_pairs: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build vertex-disjoint random context pairs (i, j) so every pair has independent samples."""
    max_pairs = int(n_contexts) // 2
    if int(n_pairs) > max_pairs:
        raise ValueError(f"Cannot build {n_pairs} vertex-disjoint pairs from {n_contexts} contexts (max {max_pairs})")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n_contexts))
    p_i = perm[: 2 * int(n_pairs) : 2].astype(np.int64)
    p_j = perm[1 : 2 * int(n_pairs) : 2].astype(np.int64)
    return p_i, p_j


def build_oracle_stratified_pairs(
    oracle_dist_matrix: np.ndarray,
    n_pairs: int,
    n_quantiles: int = 5,
    seed: int = 20261400,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build auxiliary test evaluation pairs stratified by Oracle distance quantiles.

    STRICT RULE: Used ONLY for auxiliary test evaluation (Section 5.3), NEVER for fusion weight training!
    """
    d = np.asarray(oracle_dist_matrix, dtype=np.float64)
    n = d.shape[0]
    tri_i, tri_j = np.triu_indices(n, k=1)
    vals = d[tri_i, tri_j]
    rng = np.random.default_rng(int(seed))

    edges = np.quantile(vals, np.linspace(0.0, 1.0, int(n_quantiles) + 1))
    per_bin = int(n_pairs) // int(n_quantiles)
    rem = int(n_pairs) - per_bin * int(n_quantiles)

    chosen: List[np.ndarray] = []
    for b in range(int(n_quantiles)):
        lo = edges[b]
        hi = edges[b + 1]
        if b < int(n_quantiles) - 1:
            mask = (vals >= lo) & (vals < hi)
        else:
            mask = (vals >= lo) & (vals <= hi)
        idx_b = np.where(mask)[0]
        if len(idx_b) == 0:
            idx_b = np.arange(len(vals))
        k_take = per_bin + (1 if b < rem else 0)
        sel = rng.choice(idx_b, size=k_take, replace=(k_take > len(idx_b)))
        chosen.append(sel)

    all_sel = np.concatenate(chosen)
    rng.shuffle(all_sel)
    p_i = tri_i[all_sel].copy().astype(np.int64)
    p_j = tri_j[all_sel].copy().astype(np.int64)
    swap = rng.random(len(all_sel)) < 0.5
    p_i[swap], p_j[swap] = p_j[swap], p_i[swap]
    return p_i, p_j


def compute_pair_oracle_references(
    split_name: str,
    scenario: str,
    seed: int,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    q_all: np.ndarray,
    sw2_matrix: np.ndarray,
    engine,
    qs_primary_levels: Sequence[float],
    qs_extreme_levels: Sequence[float],
) -> PairOracleDataset:
    """Compute high-precision Oracle reference divergences for all pairs (pair_i[p], pair_j[p])."""
    q_i = np.asarray(q_all[pair_i], dtype=np.float64)
    q_j = np.asarray(q_all[pair_j], dtype=np.float64)
    n_p = len(pair_i)

    # 1. Base divergences via MVP-1.3 ScoreDivergenceEngine on unique context indices
    # Computing on q_all[unique] or pairwise diagonal directly:
    # Since n_p <= 300, computing (N_ctx, N_ctx) or direct pair diagonal is very fast!
    # ES: q_i^T G q_j - 0.5 q_i^T G q_i - 0.5 q_j^T G q_j (per pair p)
    g = np.asarray(engine.es_res.G_matrix, dtype=np.float64)
    es_cross = np.sum((q_i @ g) * q_j, axis=1)
    es_s1 = np.sum((q_i @ g) * q_i, axis=1)
    es_s2 = np.sum((q_j @ g) * q_j, axis=1)
    es_raw = es_cross - 0.5 * es_s1 - 0.5 * es_s2
    es_min_raw = float(np.min(es_raw))
    oracle_es = np.maximum(es_raw, 0.0)

    # 2. VS primary (temporal) + cross-var + per-lag breakdown
    def _pair_vs(comp_mom: np.ndarray, w: np.ndarray) -> np.ndarray:
        m1 = q_i @ comp_mom
        m2 = q_j @ comp_mom
        return np.sum(w[None, :] * ((m1 - m2) ** 2), axis=1)

    oracle_vs = _pair_vs(engine.vs_comp_moments, engine.vs_pairs.weights)
    oracle_vs_cross = _pair_vs(engine.vs_comp_moments_with_cross, engine.vs_pairs_with_cross.weights)
    oracle_vs_per_lag: Dict[str, np.ndarray] = {}
    for grp_name, mask in engine.vs_pairs.group_masks.items():
        w_grp = engine.vs_pairs.weights[mask]
        w_grp = w_grp / np.sum(w_grp)
        oracle_vs_per_lag[grp_name] = _pair_vs(engine.vs_comp_moments[:, mask], w_grp)

    # 3. QS (primary 5 levels + auxiliary extreme 2 levels)
    all_taus = sorted(set(float(t) for t in list(qs_primary_levels) + list(qs_extreme_levels)))
    # Compute pairwise on unique contexts present in pair_i U pair_j to avoid redundant quantile inversions
    uniq_idx, inv_all = np.unique(np.concatenate([pair_i, pair_j]), return_inverse=True)
    inv_i = inv_all[:n_p]
    inv_j = inv_all[n_p:]
    q_uniq = np.asarray(q_all[uniq_idx], dtype=np.float64)

    qs_primary_res = quantile_score_divergence_matrix(
        q_uniq, q_uniq, engine.generator, taus=list(qs_primary_levels),
        marg_params=engine.marg_params, neg_tol=engine.neg_tol, same_inputs=True,
    )
    oracle_qs = qs_primary_res.divergence[inv_i, inv_j].copy()

    qs_all_res = quantile_score_divergence_matrix(
        q_uniq, q_uniq, engine.generator, taus=all_taus,
        marg_params=engine.marg_params, neg_tol=engine.neg_tol, same_inputs=True,
    )
    oracle_qs_per_tau = {float(tv): mat[inv_i, inv_j].copy() for tv, mat in qs_all_res.per_tau_divergences.items()}

    # 4. TWCRPS (kappa=4 primary + lower/body/upper decomposition)
    tw_base = engine.compute_base_divergences(q_uniq, q_uniq, same_inputs=True, include_qs=False)
    oracle_tw = tw_base["tw"][inv_i, inv_j].copy()
    oracle_tw_lower = tw_base["tw_lower"][inv_i, inv_j].copy()
    oracle_tw_body = tw_base["tw_body"][inv_i, inv_j].copy()
    oracle_tw_upper = tw_base["tw_upper"][inv_i, inv_j].copy()

    oracle_sw2 = np.asarray(sw2_matrix[pair_i, pair_j], dtype=np.float64).copy()

    num_errs = {
        "es_max_qmc_se": float(np.max(engine.es_res.G_std_err)),
        "es_min_raw": es_min_raw,
        "vs_min_raw": 0.0,
        "qs_max_cdf_err": float(qs_all_res.max_cdf_error),
        "qs_min_raw": float(qs_primary_res.min_raw_value),
        "tw_max_cdf_err": float(tw_base["numerical_errors"]["tw_max_cdf_err"]),
        "tw_min_raw": float(tw_base["numerical_errors"]["tw_min_raw"]),
    }

    ctx_i = [f"{split_name}_{int(idx)}" for idx in pair_i]
    ctx_j = [f"{split_name}_{int(idx)}" for idx in pair_j]

    return PairOracleDataset(
        split_name=split_name,
        scenario=scenario,
        seed=seed,
        pair_i=pair_i,
        pair_j=pair_j,
        context_ids_i=ctx_i,
        context_ids_j=ctx_j,
        q_i=q_i,
        q_j=q_j,
        oracle_sw2=oracle_sw2,
        oracle_es=oracle_es,
        oracle_vs=oracle_vs,
        oracle_vs_cross=oracle_vs_cross,
        oracle_vs_per_lag=oracle_vs_per_lag,
        oracle_qs=oracle_qs,
        oracle_qs_per_tau=oracle_qs_per_tau,
        oracle_tw=oracle_tw,
        oracle_tw_lower=oracle_tw_lower,
        oracle_tw_body=oracle_tw_body,
        oracle_tw_upper=oracle_tw_upper,
        oracle_numerical_errors=num_errs,
    )


def draw_nested_replicate(
    sampler: PosteriorMixtureSampler,
    q_i: np.ndarray,
    q_j: np.ndarray,
    sample_sizes: Sequence[int],
    replicate_idx: int,
    base_seed: int,
) -> NestedPairSampleBatch:
    """Draw one independent nested replicate (Y_P^(n_max), Y_Q^(n_max)) for all P pairs."""
    sizes = tuple(sorted(int(s) for s in sample_sizes))
    n_max = sizes[-1]
    seed_p = int(base_seed) + 10007 * int(replicate_idx) + 1
    seed_q = int(base_seed) + 10007 * int(replicate_idx) + 5003
    y_p = sampler.sample_batch_torch(q_i, n_samples=n_max, seed=seed_p)
    y_q = sampler.sample_batch_torch(q_j, n_samples=n_max, seed=seed_q)
    return NestedPairSampleBatch(
        y_p=y_p,
        y_q=y_q,
        sample_sizes=sizes,
        replicate_idx=int(replicate_idx),
        seed_p=seed_p,
        seed_q=seed_q,
    )
