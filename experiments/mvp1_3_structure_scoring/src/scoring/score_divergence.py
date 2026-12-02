"""Unified proper-scoring divergence interface (ES, VS, QS, TWCRPS, and combinations)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import torch

from experiments.mvp1_3_structure_scoring.src.oracle.posterior import PosteriorDistribution
from experiments.mvp1_3_structure_scoring.src.oracle.posterior_cdf import (
    MarginalScenarioParams,
    build_marginal_scenario_params,
)
from experiments.mvp1_3_structure_scoring.src.scoring.energy_score import (
    ESComponentMatrixResult,
    energy_score_divergence_matrix,
    precompute_component_es_matrix_qmc,
)
from experiments.mvp1_3_structure_scoring.src.scoring.quantile_score import (
    quantile_score_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.scoring.score_normalization import (
    combine_normalized_divergences,
    fit_median_positive_scale,
    normalize_divergence,
)
from experiments.mvp1_3_structure_scoring.src.scoring.tail_weighted_crps import (
    TWCRPSQuadrature,
    build_twcrps_quadrature,
    twcrps_divergence_matrix,
)
from experiments.mvp1_3_structure_scoring.src.scoring.variogram_score import (
    VariogramPairSpec,
    build_variogram_pairs,
    precompute_component_variogram_moments,
    variogram_score_divergence_matrix,
)


class ScoreDivergenceEngine:
    """Caches scenario-level component tables (G_ES, m_VS, marginal params) for fast exact divergences."""

    def __init__(
        self,
        generator,
        score_cfg: Dict[str, Any],
        device: Optional[torch.device] = None,
        qmc_power_levels: Optional[list] = None,
        include_cross_variable_vs: bool = False,
    ):
        self.generator = generator
        self.score_cfg = score_cfg
        self.neg_tol = float(score_cfg.get("negative_tolerance", 1e-9))
        self.norm_eps = float(score_cfg.get("normalization_eps", 1e-12))
        self.device = device

        # 1. Precompute Energy Score QMC component matrix G
        es_cfg = score_cfg["energy_score"]
        p_levels = qmc_power_levels if qmc_power_levels is not None else list(es_cfg["qmc_power_levels"])
        self.es_res: ESComponentMatrixResult = precompute_component_es_matrix_qmc(
            generator=generator,
            power_levels=p_levels,
            n_scrambles=int(es_cfg["qmc_scrambles"]),
            beta=float(es_cfg["beta"]),
            batch_size=int(es_cfg["qmc_batch_size"]),
            seed=int(es_cfg["qmc_seed"]),
            device=device,
        )

        # 2. Precompute exact analytic Variogram component moments (primary temporal & auxiliary cross-var)
        vs_cfg = score_cfg["variogram_score"]
        self.vs_pairs: VariogramPairSpec = build_variogram_pairs(
            H=int(generator.H),
            C_Y=int(generator.C_Y),
            temporal_lags=vs_cfg["temporal_lags"],
            normalize_per_lag=bool(vs_cfg.get("normalize_per_lag", True)),
            include_cross_variable=include_cross_variable_vs,
            cross_variable_weight=float(vs_cfg.get("cross_variable_aux_weight", 0.25)),
        )
        self.vs_comp_moments = precompute_component_variogram_moments(
            generator, self.vs_pairs, p=float(vs_cfg["p"])
        )

        # Auxiliary cross-variable-included spec for diagnostic comparison
        self.vs_pairs_with_cross: VariogramPairSpec = build_variogram_pairs(
            H=int(generator.H),
            C_Y=int(generator.C_Y),
            temporal_lags=vs_cfg["temporal_lags"],
            normalize_per_lag=bool(vs_cfg.get("normalize_per_lag", True)),
            include_cross_variable=True,
            cross_variable_weight=float(vs_cfg.get("cross_variable_aux_weight", 0.25)),
        )
        self.vs_comp_moments_with_cross = precompute_component_variogram_moments(
            generator, self.vs_pairs_with_cross, p=float(vs_cfg["p"])
        )

        # 3. Marginal params, QS levels, TWCRPS quadrature
        self.marg_params: MarginalScenarioParams = build_marginal_scenario_params(generator)
        self.qs_levels = [float(x) for x in score_cfg["quantile_score"]["levels"]]
        tw_cfg = score_cfg["tail_crps"]
        self.tw_quad: TWCRPSQuadrature = build_twcrps_quadrature(
            tail_threshold=float(tw_cfg["tail_threshold"]),
            kappa=float(tw_cfg["kappa"]),
            nodes_per_interval=int(tw_cfg["quadrature_nodes_per_interval"]),
        )

    def compute_base_divergences(
        self,
        q1: np.ndarray,
        q2: np.ndarray,
        same_inputs: bool = False,
        include_qs: bool = True,
    ) -> Dict[str, Any]:
        """Compute all four raw symmetric divergence matrices D_ES, D_VS, (D_QS), D_TW."""
        # For QMC-estimated ES, allow negative numerical floor scaled by 5 * max_qmc_se (explicitly logged)
        es_neg_tol = max(self.neg_tol, 5.0 * float(np.max(self.es_res.G_std_err)))
        d_es, min_es = energy_score_divergence_matrix(q1, q2, self.es_res.G_matrix, neg_tol=es_neg_tol)
        d_vs, min_vs = variogram_score_divergence_matrix(
            q1, q2, self.vs_comp_moments, self.vs_pairs.weights, neg_tol=self.neg_tol
        )
        d_vs_cross, _ = variogram_score_divergence_matrix(
            q1, q2, self.vs_comp_moments_with_cross, self.vs_pairs_with_cross.weights, neg_tol=self.neg_tol
        )
        tw_res = twcrps_divergence_matrix(
            q1, q2, self.generator, quad=self.tw_quad, marg_params=self.marg_params,
            neg_tol=self.neg_tol, same_inputs=same_inputs
        )

        out: Dict[str, Any] = {
            "es": d_es,
            "vs": d_vs,
            "vs_with_cross": d_vs_cross,
            "tw": tw_res.divergence,
            "tw_lower": tw_res.lower_tail_div,
            "tw_body": tw_res.body_div,
            "tw_upper": tw_res.upper_tail_div,
            "numerical_errors": {
                "es_max_qmc_se": float(np.max(self.es_res.G_std_err)),
                "es_min_raw": min_es,
                "vs_min_raw": min_vs,
                "tw_max_cdf_err": tw_res.max_cdf_error,
                "tw_min_raw": tw_res.min_raw_value,
            },
        }
        if include_qs:
            qs_res = quantile_score_divergence_matrix(
                q1, q2, self.generator, taus=self.qs_levels, marg_params=self.marg_params,
                neg_tol=self.neg_tol, same_inputs=same_inputs
            )
            out["qs"] = qs_res.divergence
            out["qs_per_tau"] = qs_res.per_tau_divergences
            out["numerical_errors"]["qs_max_cdf_err"] = qs_res.max_cdf_error
            out["numerical_errors"]["qs_min_raw"] = qs_res.min_raw_value
        return out

    def fit_train_scales(self, train_base_divs: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Fit positive median scales strictly on training divergences."""
        scales = {}
        for k in ("es", "vs", "tw", "qs"):
            if k in train_base_divs:
                scales[k] = fit_median_positive_scale(train_base_divs[k], eps=self.norm_eps)
        return scales

    def build_all_normalized_and_combined(
        self,
        base_divs: Dict[str, Any],
        train_scales: Dict[str, float],
    ) -> Dict[str, np.ndarray]:
        """Build normalized base divergences + ES+VS, ES+TW, FCDM (ES+VS+TW) combinations."""
        norm = {
            k: normalize_divergence(base_divs[k], train_scales[k], eps=self.norm_eps)
            for k in ("es", "vs", "tw")
            if k in base_divs and k in train_scales
        }
        if "qs" in base_divs and "qs" in train_scales:
            norm["qs"] = normalize_divergence(base_divs["qs"], train_scales["qs"], eps=self.norm_eps)

        comb_cfg = self.score_cfg["combination_weights"]
        norm["es_vs"] = combine_normalized_divergences(norm, comb_cfg["es_vs"])
        norm["es_tw"] = combine_normalized_divergences(norm, comb_cfg["es_tw"])
        norm["fcdm"] = combine_normalized_divergences(norm, comb_cfg["fcdm"])
        return norm


def compute_score_divergence(
    posterior_i: PosteriorDistribution | np.ndarray,
    posterior_j: PosteriorDistribution | np.ndarray,
    score_type: str,
    config: Dict[str, Any],
    engine: Optional[ScoreDivergenceEngine] = None,
    train_scales: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Unified Section 6 API returning {'score_type', 'divergence', 'numerical_error', 'valid'}.

    Supports score_type in {'es', 'vs', 'qs', 'tw', 'es_vs', 'es_tw', 'fcdm'}.
    """
    q_i = posterior_i.weights if isinstance(posterior_i, PosteriorDistribution) else np.asarray(posterior_i, dtype=np.float64)
    q_j = posterior_j.weights if isinstance(posterior_j, PosteriorDistribution) else np.asarray(posterior_j, dtype=np.float64)

    if engine is None:
        if not isinstance(posterior_i, PosteriorDistribution):
            raise ValueError("Provide either a ScoreDivergenceEngine or PosteriorDistribution with generator.")
        engine = ScoreDivergenceEngine(posterior_i.generator, config)

    st = score_type.lower()
    same = (q_i.shape == q_j.shape) and np.array_equal(q_i, q_j)
    if st == "es":
        div, min_raw = energy_score_divergence_matrix(q_i, q_j, engine.es_res.G_matrix, neg_tol=engine.neg_tol)
        num_err = float(np.max(engine.es_res.G_std_err))
    elif st == "vs":
        div, min_raw = variogram_score_divergence_matrix(
            q_i, q_j, engine.vs_comp_moments, engine.vs_pairs.weights, neg_tol=engine.neg_tol
        )
        num_err = abs(min(0.0, min_raw))
    elif st == "qs":
        res = quantile_score_divergence_matrix(
            q_i, q_j, engine.generator, taus=engine.qs_levels, marg_params=engine.marg_params,
            neg_tol=engine.neg_tol, same_inputs=same
        )
        div, num_err = res.divergence, res.max_cdf_error
    elif st == "tw":
        res = twcrps_divergence_matrix(
            q_i, q_j, engine.generator, quad=engine.tw_quad, marg_params=engine.marg_params,
            neg_tol=engine.neg_tol, same_inputs=same
        )
        div, num_err = res.divergence, res.max_cdf_error
    elif st in ("es_vs", "es_tw", "fcdm"):
        base = engine.compute_base_divergences(q_i, q_j, same_inputs=same, include_qs=False)
        scales = train_scales if train_scales is not None else engine.fit_train_scales(base)
        combined = engine.build_all_normalized_and_combined(base, scales)
        div = combined[st]
        num_err = max(base["numerical_errors"]["es_max_qmc_se"], base["numerical_errors"]["tw_max_cdf_err"])
    else:
        raise ValueError(f"Unknown score_type: {score_type}")

    valid = bool(np.all(np.isfinite(div)) and np.min(div) >= 0.0)
    return {
        "score_type": st,
        "divergence": div if div.size > 1 else float(div.item()),
        "numerical_error": float(num_err),
        "valid": valid,
    }
