"""Synthetic non-stationary time-series generators and latent-conditional Oracle samplers.

Important scientific note:
    For each episode, `sample_oracle_futures(latent_parameters, num_samples, rng)`
    draws exact samples from the latent-conditional distribution P(Y | c), where c
    denotes the true generative parameters of the episode. Because history X contains
    observation noise, P(Y | c) is the latent-parameter Oracle distribution rather than
    the exact Bayes posterior P(Y | X).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def _make_var_cov(std: float, corr: float, num_vars: int) -> np.ndarray:
    """Create equicorrelated covariance matrix of shape (num_vars, num_vars)."""
    mat = np.full((num_vars, num_vars), corr, dtype=np.float64)
    np.fill_diagonal(mat, 1.0)
    return (std ** 2) * mat


def _make_ar1_corr(horizon: int, rho: float) -> np.ndarray:
    """Create AR(1) correlation matrix of shape (horizon, horizon)."""
    idx = np.arange(horizon)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _sample_correlated_ar1_gaussian(
    num_samples: int,
    horizon: int,
    num_vars: int,
    std: float,
    ar1_rho: float,
    var_corr: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample temporally and cross-variable correlated Gaussian trajectories.

    Returns shape (num_samples, horizon, num_vars).
    """
    r_time = _make_ar1_corr(horizon, ar1_rho)
    r_var = _make_var_cov(std, var_corr, num_vars)
    cov_full = np.kron(r_time, r_var)
    chol = np.linalg.cholesky(cov_full + 1e-10 * np.eye(horizon * num_vars))
    z = rng.standard_normal((num_samples, horizon * num_vars))
    samples = z @ chol.T
    return samples.reshape(num_samples, horizon, num_vars)


@dataclass
class EpisodeSplit:
    """Container for a dataset split with strict episode metadata."""

    split_name: str
    episodes: List[Dict[str, Any]]
    histories: np.ndarray        # (N, L, D)
    futures: np.ndarray          # (N, H, D)
    latent_params: List[Dict[str, Any]]
    episode_ids: List[str]

    def __len__(self) -> int:
        return len(self.episodes)


class BaseNonStationaryGenerator(ABC):
    """Abstract base class for non-stationary synthetic generators."""

    dataset_name: str

    def __init__(self, history_length: int, forecast_horizon: int, num_variables: int, params: Dict[str, Any]):
        self.L = int(history_length)
        self.H = int(forecast_horizon)
        self.D = int(num_variables)
        self.params = dict(params)

    @abstractmethod
    def sample_latent_parameters(self, rng: np.random.Generator) -> Dict[str, Any]:
        """Sample generative latent parameters c for one episode."""

    @abstractmethod
    def generate_history(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        """Generate history window X of shape (L, D) given latent parameters."""

    @abstractmethod
    def generate_future(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        """Generate future target Y of shape (H, D) given latent parameters."""

    @abstractmethod
    def sample_oracle_futures(
        self,
        latent_parameters: Dict[str, Any],
        num_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw exact samples of shape (num_samples, H, D) from latent Oracle P(Y | c)."""

    @abstractmethod
    def latent_distance(self, c1: Dict[str, Any], c2: Dict[str, Any]) -> float:
        """Compute normalized distance between future-relevant latent parameters."""

    @abstractmethod
    def get_regime_scalar(self, c: Dict[str, Any]) -> float:
        """Return primary physical regime scalar for conditional-state error breakdown."""

    def generate_episode(self, episode_id: str, rng: np.random.Generator) -> Dict[str, Any]:
        """Generate one complete episode dictionary."""
        c = self.sample_latent_parameters(rng)
        X = self.generate_history(c, rng)
        Y = self.generate_future(c, rng)
        return {
            "history": X,
            "future": Y,
            "latent_parameters": c,
            "episode_id": episode_id,
        }


class TrendShiftingGenerator(BaseNonStationaryGenerator):
    """Dataset A: Trend-shifting process with future-irrelevant random bias.

    History: X_t = b + s * q * t + eps_t,   t = 0, ..., L-1
    Future:  Y_h = s * q * h + eta_h,       h = 1, ..., H
    """

    dataset_name = "dataset_a_trend"

    def __init__(self, history_length: int, forecast_horizon: int, num_variables: int, params: Dict[str, Any]):
        super().__init__(history_length, forecast_horizon, num_variables, params)
        self.bias_range = tuple(params.get("bias_range", (-6.0, 6.0)))
        self.slope_range = tuple(params.get("slope_range", (-0.15, 0.15)))
        q = np.asarray(params.get("var_coeffs", [1.0, -0.6]), dtype=np.float64)
        if q.shape[0] != self.D:
            raise ValueError(f"var_coeffs length {q.shape[0]} != num_variables {self.D}")
        self.q = q
        self.obs_noise_std = float(params.get("obs_noise_std", 0.25))
        self.obs_noise_corr = float(params.get("obs_noise_corr", 0.30))
        self.future_noise_std = float(params.get("future_noise_std", 0.35))
        self.future_ar1 = float(params.get("future_ar1", 0.60))
        self.future_var_corr = float(params.get("future_var_corr", 0.50))

        self._obs_chol = np.linalg.cholesky(
            _make_var_cov(self.obs_noise_std, self.obs_noise_corr, self.D) + 1e-10 * np.eye(self.D)
        )
        r_time = _make_ar1_corr(self.H, self.future_ar1)
        r_var = _make_var_cov(self.future_noise_std, self.future_var_corr, self.D)
        self._fut_chol = np.linalg.cholesky(np.kron(r_time, r_var) + 1e-10 * np.eye(self.H * self.D))

    def sample_latent_parameters(self, rng: np.random.Generator) -> Dict[str, Any]:
        bias = rng.uniform(self.bias_range[0], self.bias_range[1], size=(self.D,))
        slope = float(rng.uniform(self.slope_range[0], self.slope_range[1]))
        return {
            "bias": bias.tolist(),
            "slope": slope,
            "var_coeffs": self.q.tolist(),
        }

    def generate_history(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        b = np.asarray(latent_parameters["bias"], dtype=np.float64)
        s = float(latent_parameters["slope"])
        t = np.arange(self.L, dtype=np.float64)[:, None]
        mean = b[None, :] + s * t * self.q[None, :]
        eps = rng.standard_normal((self.L, self.D)) @ self._obs_chol.T
        return (mean + eps).astype(np.float32)

    def _future_mean(self, latent_parameters: Dict[str, Any]) -> np.ndarray:
        s = float(latent_parameters["slope"])
        h = np.arange(1, self.H + 1, dtype=np.float64)[:, None]
        return s * h * self.q[None, :]

    def generate_future(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        return self.sample_oracle_futures(latent_parameters, 1, rng)[0]

    def sample_oracle_futures(
        self,
        latent_parameters: Dict[str, Any],
        num_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        mean = self._future_mean(latent_parameters)  # (H, D)
        z = rng.standard_normal((num_samples, self.H * self.D))
        eta = (z @ self._fut_chol.T).reshape(num_samples, self.H, self.D)
        return (mean[None, :, :] + eta).astype(np.float32)

    def latent_distance(self, c1: Dict[str, Any], c2: Dict[str, Any]) -> float:
        slope_span = max(self.slope_range[1] - self.slope_range[0], 1e-8)
        return abs(float(c1["slope"]) - float(c2["slope"])) / slope_span

    def get_regime_scalar(self, c: Dict[str, Any]) -> float:
        return abs(float(c["slope"]))


class FrequencyShiftingGenerator(BaseNonStationaryGenerator):
    """Dataset B: Non-stationary chirp / frequency-shifting process.

    Clean signal:
        m_d(t) = b_d + A_d * sin(2 * pi * (f0 * t + 0.5 * k * t^2) + phi_d)
    History:
        X_t = m(t) + eps_t,                     t = 0, ..., L-1
    Future increment relative to end of history:
        Y_h = (m(L - 1 + h) - m(L - 1)) + eta_h, h = 1, ..., H
    """

    dataset_name = "dataset_b_frequency"

    def __init__(self, history_length: int, forecast_horizon: int, num_variables: int, params: Dict[str, Any]):
        super().__init__(history_length, forecast_horizon, num_variables, params)
        self.bias_range = tuple(params.get("bias_range", (-2.5, 2.5)))
        self.amp_range = tuple(params.get("amp_range", (0.8, 2.2)))
        self.f0_range = tuple(params.get("f0_range", (0.04, 0.16)))
        self.chirp_rate_range = tuple(params.get("chirp_rate_range", (-0.0012, 0.0020)))
        self.freq_bounds = tuple(params.get("freq_bounds", (0.03, 0.35)))
        self.var2_amp_ratio = float(params.get("var2_amp_ratio", 0.80))
        self.var2_phase_shift = float(params.get("var2_phase_shift", np.pi / 3.0))
        self.obs_noise_std = float(params.get("obs_noise_std", 0.15))
        self.obs_noise_corr = float(params.get("obs_noise_corr", 0.25))
        self.future_noise_std = float(params.get("future_noise_std", 0.20))
        self.future_ar1 = float(params.get("future_ar1", 0.40))
        self.future_var_corr = float(params.get("future_var_corr", 0.40))

        self._obs_chol = np.linalg.cholesky(
            _make_var_cov(self.obs_noise_std, self.obs_noise_corr, self.D) + 1e-10 * np.eye(self.D)
        )
        r_time = _make_ar1_corr(self.H, self.future_ar1)
        r_var = _make_var_cov(self.future_noise_std, self.future_var_corr, self.D)
        self._fut_chol = np.linalg.cholesky(np.kron(r_time, r_var) + 1e-10 * np.eye(self.H * self.D))

    def _var_scales_and_shifts(self) -> Tuple[np.ndarray, np.ndarray]:
        scales = np.ones(self.D, dtype=np.float64)
        shifts = np.zeros(self.D, dtype=np.float64)
        for d in range(1, self.D):
            scales[d] = self.var2_amp_ratio ** d
            shifts[d] = self.var2_phase_shift * d
        return scales, shifts

    def sample_latent_parameters(self, rng: np.random.Generator) -> Dict[str, Any]:
        bias = rng.uniform(self.bias_range[0], self.bias_range[1], size=(self.D,))
        amp = float(rng.uniform(self.amp_range[0], self.amp_range[1]))
        f0 = float(rng.uniform(self.f0_range[0], self.f0_range[1]))
        t_max = float(self.L + self.H - 1)
        k_min = max(self.chirp_rate_range[0], (self.freq_bounds[0] - f0) / t_max)
        k_max = min(self.chirp_rate_range[1], (self.freq_bounds[1] - f0) / t_max)
        k = float(rng.uniform(k_min, k_max))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t_end = float(self.L - 1)
        f_end = f0 + k * t_end
        phase_end = float((2.0 * np.pi * (f0 * t_end + 0.5 * k * (t_end ** 2)) + phi) % (2.0 * np.pi))
        return {
            "bias": bias.tolist(),
            "amplitude": amp,
            "f0": f0,
            "chirp_rate": k,
            "phi": phi,
            "f_end": f_end,
            "phase_end": phase_end,
        }

    def _clean_signal(self, t: np.ndarray, c: Dict[str, Any]) -> np.ndarray:
        b = np.asarray(c["bias"], dtype=np.float64)
        amp = float(c["amplitude"])
        f0 = float(c["f0"])
        k = float(c["chirp_rate"])
        phi = float(c["phi"])
        scales, shifts = self._var_scales_and_shifts()
        base_phase = 2.0 * np.pi * (f0 * t + 0.5 * k * (t ** 2)) + phi
        return b[None, :] + (amp * scales[None, :]) * np.sin(base_phase[:, None] + shifts[None, :])

    def generate_history(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        t = np.arange(self.L, dtype=np.float64)
        clean = self._clean_signal(t, latent_parameters)
        eps = rng.standard_normal((self.L, self.D)) @ self._obs_chol.T
        return (clean + eps).astype(np.float32)

    def _future_mean(self, latent_parameters: Dict[str, Any]) -> np.ndarray:
        t_end = np.array([float(self.L - 1)], dtype=np.float64)
        t_fut = np.arange(self.L, self.L + self.H, dtype=np.float64)
        m_end = self._clean_signal(t_end, latent_parameters)  # (1, D)
        m_fut = self._clean_signal(t_fut, latent_parameters)  # (H, D)
        return m_fut - m_end

    def generate_future(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        return self.sample_oracle_futures(latent_parameters, 1, rng)[0]

    def sample_oracle_futures(
        self,
        latent_parameters: Dict[str, Any],
        num_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        mean = self._future_mean(latent_parameters)
        z = rng.standard_normal((num_samples, self.H * self.D))
        eta = (z @ self._fut_chol.T).reshape(num_samples, self.H, self.D)
        return (mean[None, :, :] + eta).astype(np.float32)

    def latent_distance(self, c1: Dict[str, Any], c2: Dict[str, Any]) -> float:
        amp_span = max(self.amp_range[1] - self.amp_range[0], 1e-8)
        f_span = max(self.freq_bounds[1] - self.freq_bounds[0], 1e-8)
        k_span = max(self.chirp_rate_range[1] - self.chirp_rate_range[0], 1e-8)
        d_amp = (float(c1["amplitude"]) - float(c2["amplitude"])) / amp_span
        d_f = (float(c1["f_end"]) - float(c2["f_end"])) / f_span
        d_k = (float(c1["chirp_rate"]) - float(c2["chirp_rate"])) / k_span
        # Circular phase distance on [0, 2*pi) normalized to [0, 1]
        raw_dphi = abs(float(c1["phase_end"]) - float(c2["phase_end"])) % (2.0 * np.pi)
        d_phi = min(raw_dphi, 2.0 * np.pi - raw_dphi) / np.pi
        return float(np.sqrt((d_amp ** 2 + d_f ** 2 + d_k ** 2 + d_phi ** 2) / 4.0))

    def get_regime_scalar(self, c: Dict[str, Any]) -> float:
        return float(c["f_end"])


class HeavyTailedHeteroscedasticGenerator(BaseNonStationaryGenerator):
    """Dataset C: Non-stationary dynamic volatility with multivariate Student-t future noise.

    Volatility profile transitions smoothly across history from sigma_start to sigma_end (sigma_i):
        sigma(t) = sigma_start + (sigma_end - sigma_start) * sigmoid((t - c*L) / (w*L))
    History:
        X_t = b + z_t,  z_t = phi_h * z_{t-1} + sigma(t) * u_t,  u_t ~ t_nu(0, R_var)
    Future:
        Y ~ t_nu(0, sigma_end^2 * (R_time kron R_var)),  nu = 3
    """

    dataset_name = "dataset_c_heteroscedastic"

    def __init__(self, history_length: int, forecast_horizon: int, num_variables: int, params: Dict[str, Any]):
        super().__init__(history_length, forecast_horizon, num_variables, params)
        self.bias_range = tuple(params.get("bias_range", (-3.0, 3.0)))
        self.sigma_range = tuple(params.get("sigma_range", (0.35, 1.50)))
        self.df_nu = float(params.get("df_nu", 3.0))
        if self.df_nu <= 2.0:
            raise ValueError("df_nu must be > 2.0 so second moments (W2) are finite.")
        self.history_ar1 = float(params.get("history_ar1", 0.50))
        self.future_time_corr = float(params.get("future_time_corr", 0.65))
        self.var_corr = float(params.get("var_corr", 0.65))
        self.transition_center = float(params.get("transition_center", 0.55))
        self.transition_width = float(params.get("transition_width", 0.12))

        self._var_chol = np.linalg.cholesky(
            _make_var_cov(1.0, self.var_corr, self.D) + 1e-10 * np.eye(self.D)
        )
        r_time = _make_ar1_corr(self.H, self.future_time_corr)
        r_var = _make_var_cov(1.0, self.var_corr, self.D)
        self._fut_unit_chol = np.linalg.cholesky(np.kron(r_time, r_var) + 1e-10 * np.eye(self.H * self.D))

    def sample_latent_parameters(self, rng: np.random.Generator) -> Dict[str, Any]:
        bias = rng.uniform(self.bias_range[0], self.bias_range[1], size=(self.D,))
        sigma_start = float(rng.uniform(self.sigma_range[0], self.sigma_range[1]))
        sigma_end = float(rng.uniform(self.sigma_range[0], self.sigma_range[1]))
        return {
            "bias": bias.tolist(),
            "sigma_start": sigma_start,
            "sigma_end": sigma_end,
            "df_nu": self.df_nu,
        }

    def _volatility_profile(self, c: Dict[str, Any]) -> np.ndarray:
        t = np.arange(self.L, dtype=np.float64)
        center = self.transition_center * self.L
        width = max(self.transition_width * self.L, 1.0)
        w = 1.0 / (1.0 + np.exp(-(t - center) / width))
        return float(c["sigma_start"]) + (float(c["sigma_end"]) - float(c["sigma_start"])) * w

    def generate_history(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        b = np.asarray(latent_parameters["bias"], dtype=np.float64)
        sig_t = self._volatility_profile(latent_parameters)
        # Multivariate Student-t innovations per step
        g = rng.standard_normal((self.L, self.D)) @ self._var_chol.T
        chi2 = rng.chisquare(self.df_nu, size=(self.L, 1))
        innov = g / np.sqrt(chi2 / self.df_nu)
        innov_scale = np.sqrt(max(1.0 - self.history_ar1 ** 2, 1e-6))

        z = np.zeros((self.L, self.D), dtype=np.float64)
        z[0] = sig_t[0] * innov[0]
        for t_idx in range(1, self.L):
            z[t_idx] = self.history_ar1 * z[t_idx - 1] + innov_scale * sig_t[t_idx] * innov[t_idx]
        return (b[None, :] + z).astype(np.float32)

    def generate_future(self, latent_parameters: Dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        return self.sample_oracle_futures(latent_parameters, 1, rng)[0]

    def sample_oracle_futures(
        self,
        latent_parameters: Dict[str, Any],
        num_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        sigma_end = float(latent_parameters["sigma_end"])
        g = rng.standard_normal((num_samples, self.H * self.D)) @ self._fut_unit_chol.T
        chi2 = rng.chisquare(self.df_nu, size=(num_samples, 1))
        samples = (sigma_end * g) / np.sqrt(chi2 / self.df_nu)
        return samples.reshape(num_samples, self.H, self.D).astype(np.float32)

    def latent_distance(self, c1: Dict[str, Any], c2: Dict[str, Any]) -> float:
        sigma_span = max(self.sigma_range[1] - self.sigma_range[0], 1e-8)
        return abs(float(c1["sigma_end"]) - float(c2["sigma_end"])) / sigma_span

    def get_regime_scalar(self, c: Dict[str, Any]) -> float:
        return float(c["sigma_end"])


GENERATOR_REGISTRY = {
    "dataset_a_trend": TrendShiftingGenerator,
    "dataset_b_frequency": FrequencyShiftingGenerator,
    "dataset_c_heteroscedastic": HeavyTailedHeteroscedasticGenerator,
}


def create_generator(dataset_name: str, data_cfg: Dict[str, Any]) -> BaseNonStationaryGenerator:
    """Instantiate a synthetic generator from experiment configuration."""
    if dataset_name not in GENERATOR_REGISTRY:
        raise ValueError(f"Unknown dataset_name: {dataset_name}. Available: {list(GENERATOR_REGISTRY)}")
    cls = GENERATOR_REGISTRY[dataset_name]
    ds_params = data_cfg.get("datasets", {}).get(dataset_name, {})
    return cls(
        history_length=data_cfg["history_length"],
        forecast_horizon=data_cfg["forecast_horizon"],
        num_variables=data_cfg["num_variables"],
        params=ds_params,
    )


def _generate_single_split(
    generator: BaseNonStationaryGenerator,
    split_name: str,
    size: int,
    seed: int,
    split_index: int,
) -> EpisodeSplit:
    """Generate one independent split using a dedicated SeedSequence child stream."""
    ss = np.random.SeedSequence([int(seed), int(split_index)])
    rng = np.random.default_rng(ss)

    episodes: List[Dict[str, Any]] = []
    histories = np.empty((size, generator.L, generator.D), dtype=np.float32)
    futures = np.empty((size, generator.H, generator.D), dtype=np.float32)
    latent_params: List[Dict[str, Any]] = []
    episode_ids: List[str] = []

    for i in range(size):
        eid = f"{generator.dataset_name}_seed{seed}_{split_name}_{i:05d}"
        ep = generator.generate_episode(eid, rng)
        episodes.append(ep)
        histories[i] = ep["history"]
        futures[i] = ep["future"]
        latent_params.append(ep["latent_parameters"])
        episode_ids.append(eid)

    return EpisodeSplit(
        split_name=split_name,
        episodes=episodes,
        histories=histories,
        futures=futures,
        latent_params=latent_params,
        episode_ids=episode_ids,
    )


def generate_dataset_splits(
    generator: BaseNonStationaryGenerator,
    data_cfg: Dict[str, Any],
    seed: int,
    sizes_override: Dict[str, int] | None = None,
) -> Dict[str, EpisodeSplit]:
    """Generate strictly independent Reference, Metric Train, Validation, and Test splits."""
    sizes = {
        "reference": int(data_cfg["reference_size"]),
        "metric_train": int(data_cfg["metric_train_size"]),
        "validation": int(data_cfg["validation_size"]),
        "test": int(data_cfg["test_size"]),
    }
    if sizes_override:
        sizes.update({k: int(v) for k, v in sizes_override.items()})

    split_order = ["reference", "metric_train", "validation", "test"]
    splits: Dict[str, EpisodeSplit] = {}
    seen_ids = set()

    for idx, name in enumerate(split_order):
        sp = _generate_single_split(generator, name, sizes[name], seed=seed, split_index=100 + idx)
        overlap = seen_ids.intersection(sp.episode_ids)
        if overlap:
            raise RuntimeError(f"Duplicate episode_id detected across splits: {overlap}")
        seen_ids.update(sp.episode_ids)
        splits[name] = sp

    return splits
