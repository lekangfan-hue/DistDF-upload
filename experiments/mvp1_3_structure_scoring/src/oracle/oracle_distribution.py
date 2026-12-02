"""Oracle distribution factory reusing MVP-1.1/1.2 generators plus optional Scenario E."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from experiments.mvp1_1.src.data_generators import (
    BaseScenarioGenerator,
    MVP11Split,
    SharedHistoryModel,
    build_calibrated_history_model,
    create_scenario_generator,
    generate_mvp1_1_splits,
    make_ar1_corr,
    make_equicorr,
)


class ScenarioECorrTailsGenerator(BaseScenarioGenerator):
    """Optional auxiliary Scenario E: simultaneous AR(1) correlation AND Student-t tail variation.

    Strictly auxiliary for testing score-combination interaction effects (Section 7.1);
    NEVER alters or replaces primary Scenarios A, B, C, D.
    """

    scenario_name = "scenario_e_corr_tails"
    distribution_family = "student_t_mixed"

    def __init__(
        self,
        history_model: SharedHistoryModel,
        prediction_length: int,
        prediction_channels: int,
        base_ar1: float,
        base_ch_corr: float,
        scenario_cfg: Dict[str, Any],
    ):
        super().__init__(
            history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg
        )
        rhos = [float(v) for v in scenario_cfg.get("rhos", [-0.70, -0.35, 0.0, 0.35, 0.70])]
        raw_nus = scenario_cfg.get("nus", [3.0, 4.0, 5.0, 8.0, None])
        self.rhos = rhos
        self.component_nus: List[Optional[float]] = [None if v is None else float(v) for v in raw_nus]
        self.component_means = np.zeros((self.n_states, self.D_Y), dtype=np.float64)

        r_ch = make_equicorr(self.C_Y, base_ch_corr)
        covs = []
        chols = []
        for rho in rhos:
            r_t = make_ar1_corr(self.H, rho)
            cov_k = np.kron(r_t, r_ch)
            covs.append(cov_k)
            chols.append(np.linalg.cholesky(cov_k))
        self.component_covs = np.stack(covs, axis=0)
        self.component_chols = np.stack(chols, axis=0)


def create_mvp1_3_generator(
    scenario_name: str,
    mvp1_1_data_cfg: Dict[str, Any],
    history_model: Optional[SharedHistoryModel] = None,
) -> BaseScenarioGenerator:
    """Create exact preserved MVP-1.1/1.2 generator for A/B/C/D, or auxiliary Scenario E."""
    hm = history_model if history_model is not None else build_calibrated_history_model(mvp1_1_data_cfg)
    if scenario_name == "scenario_e_corr_tails":
        return ScenarioECorrTailsGenerator(
            history_model=hm,
            prediction_length=int(mvp1_1_data_cfg["prediction_length"]),
            prediction_channels=int(mvp1_1_data_cfg["prediction_channels"]),
            base_ar1=float(mvp1_1_data_cfg.get("base_future_ar1", 0.50)),
            base_ch_corr=float(mvp1_1_data_cfg.get("base_future_channel_corr", 0.30)),
            scenario_cfg={
                "rhos": [-0.70, -0.35, 0.0, 0.35, 0.70],
                "nus": [3.0, 4.0, 5.0, 8.0, None],
            },
        )
    return create_scenario_generator(scenario_name, mvp1_1_data_cfg, history_model=hm)


__all__ = [
    "BaseScenarioGenerator",
    "MVP11Split",
    "SharedHistoryModel",
    "ScenarioECorrTailsGenerator",
    "build_calibrated_history_model",
    "create_mvp1_3_generator",
    "generate_mvp1_1_splits",
]
