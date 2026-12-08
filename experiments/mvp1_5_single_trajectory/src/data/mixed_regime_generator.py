"""Controlled Gaussian and covariance-standardized Student-t regime mixtures."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import yaml

from experiments.mvp1_1.src.data_generators import (
    BaseScenarioGenerator,
    SharedHistoryModel,
    build_calibrated_history_model,
    create_scenario_generator,
    make_ar1_corr,
    make_equicorr,
)

from ..utils.reproducibility import ROOT

PURE_SCENARIOS = {
    "A": "scenario_a_mean", "B": "scenario_b_variance",
    "C": "scenario_c_correlation", "D": "scenario_d_tails",
}


class MixedRegimeGenerator(BaseScenarioGenerator):
    """Compose component parameters before drawing a single multivariate future."""

    def __init__(self, regime: str, base: "RegimeFactory", extrapolate: bool) -> None:
        data = base.historical
        super().__init__(
            base.history, data["prediction_length"], data["prediction_channels"],
            data["base_future_ar1"], data["base_future_channel_corr"], {},
        )
        self.scenario_name = regime
        self.distribution_family = "student_t_mixed" if "D" in regime else "gaussian"
        modifiers = base.config["extrapolation"] if extrapolate else {}
        self.component_means = (
            base.pure["A"].component_means * modifiers.get("mean_multiplier", 1.0)
            if "A" in regime else np.zeros((self.n_states, self.D_Y))
        )
        self.sigmas = (
            base.pure["B"].sigmas ** modifiers.get("scale_power", 1.0)
            if "B" in regime else np.ones(self.n_states)
        )
        self.rhos = (
            base.pure["C"].rhos * modifiers.get("rho_multiplier", 1.0)
            if "C" in regime else np.full(self.n_states, data["base_future_ar1"])
        )
        self.component_nus = (
            list(modifiers.get("tail_degrees", base.pure["D"].component_nus))
            if "D" in regime else [None] * self.n_states
        )
        # Coupling is an interaction in C-containing mixtures. Its full range is
        # within the positive definite range of an equicorrelation matrix.
        span = base.config["mixed_coupling_span"] * modifiers.get("coupling_multiplier", 1.0)
        self.coupling = np.full(self.n_states, data["base_future_channel_corr"])
        if "C" in regime:
            self.coupling += np.linspace(-span, span, self.n_states)
        self.component_covs = np.stack([
            sigma ** 2 * np.kron(make_ar1_corr(self.H, rho), make_equicorr(self.C_Y, kappa))
            for sigma, rho, kappa in zip(self.sigmas, self.rhos, self.coupling, strict=True)
        ])
        self.component_chols = np.linalg.cholesky(self.component_covs)


@dataclass
class RegimeFactory:
    config: dict
    historical: dict
    history: SharedHistoryModel
    pure: dict[str, BaseScenarioGenerator]
    fingerprints: dict[str, np.ndarray]
    mixtures: dict[tuple[str, bool], BaseScenarioGenerator]

    @classmethod
    def build(cls, config: dict) -> "RegimeFactory":
        historical = yaml.safe_load((ROOT / config["historical_data_config"]).read_text())["data"]
        historical["history_length"] = config["history_length"]
        if (
            historical["history_channels"] != config["channels"]
            or historical["prediction_channels"] != config["channels"]
            or historical["prediction_length"] != config["forecast_length"]
        ):
            raise ValueError("The forecast shape must agree with the historical generator")
        history = build_calibrated_history_model(historical)
        pure = {
            name: create_scenario_generator(scenario, historical, history)
            for name, scenario in PURE_SCENARIOS.items()
        }
        t = np.arange(history.history_length)
        fingerprints = {}
        for index, factor in enumerate(PURE_SCENARIOS):
            pattern = np.zeros((history.history_length, history.history_channels))
            pattern[:, 2 + index % 2] = np.cos(np.pi * (t + 0.5) * (1 + index // 2) / len(t))
            fingerprints[factor] = pattern / np.linalg.norm(pattern)
        return cls(config, historical, history, pure, fingerprints, {})

    def generator(self, regime: str, extrapolate: bool = False) -> BaseScenarioGenerator:
        if regime in self.pure and not extrapolate:
            return self.pure[regime]
        key = (regime, extrapolate)
        if key not in self.mixtures:
            self.mixtures[key] = MixedRegimeGenerator(regime, self, extrapolate)
        return self.mixtures[key]

    def history_offset(self, regime: str) -> np.ndarray:
        if regime in self.pure:
            return np.zeros_like(self.fingerprints["A"])
        return self.config["mixed_history_signature"] * sum(self.fingerprints[factor] for factor in regime)
