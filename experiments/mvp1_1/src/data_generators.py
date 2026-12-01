"""Controlled four-scenario non-stationary generators sharing an identical history process.

All four scenarios share:
    - Discrete latent state z in {0, 1, 2, 3, 4} with uniform prior P(z=k) = 1/5.
    - Identical history observation model X | z=k ~ N(m_k, Sigma_X), X in R^{64 x 4},
      where channels 0-1 carry QR-orthonormalized DCT/sinusoidal templates and channels
      2-3 are state-independent nuisance noise channels.
    - Signal amplitude calibrated on an independent Pilot sample so normalized posterior
      entropy E[H(P(z|X)) / log(5)] lies cleanly inside [0.35, 0.65] (~0.50).

Scenarios differ ONLY in the targeted statistical property of P(Y | z), Y in R^{32 x 4}:
    - Scenario A (Mean):        mean mu_k varies; covariance Sigma_0 & Gaussianity fixed.
    - Scenario B (Variance):    scale sigma_k varies; zero mean, correlation & Gaussianity fixed.
    - Scenario C (Correlation): temporal AR(1) rho_k varies; zero mean, unit marginal var & Gaussianity fixed.
    - Scenario D (Tails):       Student-t df nu_k in {3,4,5,8,inf} varies; zero mean & exact covariance Sigma_0 fixed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp


def make_ar1_corr(length: int, rho: float) -> np.ndarray:
    """Create AR(1) Toeplitz correlation matrix R_{ij} = rho^{|i-j|} and verify SPD."""
    idx = np.arange(length, dtype=np.int64)
    mat = (float(rho) ** np.abs(idx[:, None] - idx[None, :])).astype(np.float64)
    # Verify strict positive definiteness explicitly (especially important for negative rho)
    min_eig = float(np.linalg.eigvalsh(mat).min())
    if min_eig <= 1e-10:
        raise ValueError(f"AR(1) matrix for rho={rho} is not positive definite (min_eig={min_eig}).")
    return mat


def make_equicorr(dim: int, corr: float) -> np.ndarray:
    """Create equicorrelated SPD matrix with unit diagonal."""
    mat = np.full((dim, dim), float(corr), dtype=np.float64)
    np.fill_diagonal(mat, 1.0)
    min_eig = float(np.linalg.eigvalsh(mat).min())
    if min_eig <= 1e-10:
        raise ValueError(f"Equicorr matrix for corr={corr} is not positive definite (min_eig={min_eig}).")
    return mat


def _build_orthonormal_history_templates(
    n_states: int,
    history_length: int,
    history_channels: int,
    signal_channels: int,
    template_seed: int,
) -> np.ndarray:
    """Build n_states orthonormal templates in R^{L x C_X}, active on channels 0..signal_channels-1.

    Uses structured DCT/sinusoidal temporal atoms with localized envelopes so both
    time-domain and STFT representations carry distinct state signatures, then applies
    QR orthonormalization across the K templates so:
        <m_i, m_j>_F = delta_{ij} (unit Frobenius norm, mutually orthogonal).
    """
    rng = np.random.default_rng(int(template_seed))
    t = np.arange(history_length, dtype=np.float64)
    t_norm = t / float(history_length)

    raw_vecs = np.zeros((history_length * signal_channels, n_states), dtype=np.float64)

    # Distinct DCT/sinusoidal frequency atoms & temporal envelopes per state
    freq_pairs = [
        (1.0, 2.0),
        (2.5, 4.0),
        (4.5, 6.5),
        (7.5, 10.0),
        (11.0, 14.0),
    ]
    envelope_centers = np.linspace(0.20, 0.80, n_states)

    for k in range(n_states):
        f1, f2 = freq_pairs[k % len(freq_pairs)]
        env = 0.55 + 0.45 * np.exp(-0.5 * ((t_norm - envelope_centers[k]) / 0.22) ** 2)
        ch0 = env * np.cos(np.pi * f1 * (t + 0.5) / history_length)
        ch1 = env * np.sin(2.0 * np.pi * f2 * t / history_length + 0.4 * k)
        # Small deterministic mixing across channels to avoid trivial alignment
        w_mix = rng.normal(0.0, 0.08, size=(history_length, signal_channels))
        block = np.stack([ch0, ch1], axis=1) + w_mix
        raw_vecs[:, k] = block.reshape(-1)

    q_mat, _ = np.linalg.qr(raw_vecs)  # (L * signal_channels, n_states), exact orthonormal columns
    templates = np.zeros((n_states, history_length, history_channels), dtype=np.float64)
    for k in range(n_states):
        templates[k, :, :signal_channels] = q_mat[:, k].reshape(history_length, signal_channels)
    return templates


@dataclass
class SharedHistoryModel:
    """Shared Gaussian observation model X | z=k ~ N(m_k, Sigma_X) across all 4 scenarios."""

    n_states: int
    history_length: int
    history_channels: int
    signal_channels: int
    unit_templates: np.ndarray        # (K, L, C_X), unit Frobenius norm & orthogonal
    signal_amplitude: float           # calibrated scalar alpha; templates = alpha * unit_templates
    noise_std_per_channel: np.ndarray # (C_X,)
    prior: np.ndarray                 # (K,), sums to 1
    pilot_norm_entropy: float         # verified on independent pilot data

    @property
    def templates(self) -> np.ndarray:
        """Scaled templates m_k of shape (K, L, C_X)."""
        return self.signal_amplitude * self.unit_templates

    @property
    def noise_var_flat(self) -> np.ndarray:
        """Diagonal of Sigma_X flattened in (L, C_X) C-order, shape (L * C_X,)."""
        v = np.broadcast_to(
            (self.noise_std_per_channel ** 2)[None, :],
            (self.history_length, self.history_channels),
        )
        return v.reshape(-1).copy()

    def sample_histories(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample X | z ~ N(m_z, Sigma_X), returning shape (N, L, C_X) float32."""
        states_i = np.asarray(states, dtype=np.int64)
        means = self.templates[states_i]  # (N, L, C_X)
        noise = rng.standard_normal(means.shape) * self.noise_std_per_channel[None, None, :]
        return (means + noise).astype(np.float32)

    def log_likelihood_x_given_z(self, X: np.ndarray) -> np.ndarray:
        """Exact Gaussian log P(X | z=k) for all k, returning shape (N, K) float64."""
        x64 = np.asarray(X, dtype=np.float64)
        if x64.ndim == 2:
            x64 = x64[None, :, :]
        inv_var = 1.0 / (self.noise_std_per_channel ** 2)  # (C_X,)
        log_det = self.history_length * np.sum(np.log(2.0 * np.pi * (self.noise_std_per_channel ** 2)))
        m = self.templates  # (K, L, C_X)
        # diff shape: (N, K, L, C_X)
        diff = x64[:, None, :, :] - m[None, :, :, :]
        quad = np.sum((diff ** 2) * inv_var[None, None, None, :], axis=(2, 3))
        return -0.5 * (quad + log_det)

    def posterior_prob(self, X: np.ndarray) -> np.ndarray:
        """Exact Bayes posterior P(z=k | X) via numerically stable log-sum-exp, shape (N, K)."""
        log_lik = self.log_likelihood_x_given_z(X)
        log_joint = log_lik + np.log(self.prior)[None, :]
        log_norm = logsumexp(log_joint, axis=1, keepdims=True)
        return np.exp(log_joint - log_norm)

    def normalized_posterior_entropy(self, X: np.ndarray) -> np.ndarray:
        """Compute H(P(z | X)) / log(K) per sample in [0, 1]."""
        q = np.clip(self.posterior_prob(X), 1e-15, 1.0)
        ent = -np.sum(q * np.log(q), axis=1)
        return ent / np.log(float(self.n_states))


def build_calibrated_history_model(data_cfg: Dict[str, Any]) -> SharedHistoryModel:
    """Build shared templates and calibrate signal amplitude on independent Pilot data."""
    n_states = int(data_cfg["n_states"])
    L = int(data_cfg["history_length"])
    C_X = int(data_cfg["history_channels"])
    sig_ch = int(data_cfg.get("signal_channels", 2))
    template_seed = int(data_cfg.get("template_seed", 20261101))
    pilot_seed = int(data_cfg.get("pilot_seed", 20261199))
    pilot_size = int(data_cfg.get("pilot_size", 2000))
    target_h = float(data_cfg.get("target_norm_entropy", 0.50))
    h_lo, h_hi = [float(v) for v in data_cfg.get("entropy_bounds", [0.35, 0.65])]
    sig_std = float(data_cfg.get("signal_noise_std", 1.0))
    nuis_std = float(data_cfg.get("nuisance_noise_std", 1.5))

    unit_templates = _build_orthonormal_history_templates(
        n_states=n_states,
        history_length=L,
        history_channels=C_X,
        signal_channels=sig_ch,
        template_seed=template_seed,
    )
    noise_std = np.array(
        [sig_std if c < sig_ch else nuis_std for c in range(C_X)],
        dtype=np.float64,
    )
    prior = np.full(n_states, 1.0 / n_states, dtype=np.float64)

    # Independent Pilot data (fixed latent draws & unit noise for smooth monotone bisection)
    pilot_rng = np.random.default_rng(pilot_seed)
    pilot_z = np.repeat(np.arange(n_states, dtype=np.int64), pilot_size // n_states)
    if len(pilot_z) < pilot_size:
        pilot_z = np.concatenate([pilot_z, pilot_rng.integers(0, n_states, size=pilot_size - len(pilot_z))])
    pilot_rng.shuffle(pilot_z)
    pilot_eps = pilot_rng.standard_normal((pilot_size, L, C_X)) * noise_std[None, None, :]

    def eval_mean_norm_entropy(alpha: float) -> float:
        model = SharedHistoryModel(
            n_states=n_states,
            history_length=L,
            history_channels=C_X,
            signal_channels=sig_ch,
            unit_templates=unit_templates,
            signal_amplitude=alpha,
            noise_std_per_channel=noise_std,
            prior=prior,
            pilot_norm_entropy=0.0,
        )
        X_pilot = alpha * unit_templates[pilot_z] + pilot_eps
        return float(np.mean(model.normalized_posterior_entropy(X_pilot)))

    # Monotone bisection: larger alpha -> lower posterior entropy
    lo, hi = 0.2, 8.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        h_mid = eval_mean_norm_entropy(mid)
        if h_mid > target_h:
            lo = mid
        else:
            hi = mid

    alpha_cal = 0.5 * (lo + hi)
    final_h = eval_mean_norm_entropy(alpha_cal)
    if not (h_lo <= final_h <= h_hi):
        raise RuntimeError(
            f"Pilot calibration failed: normalized entropy {final_h:.4f} outside [{h_lo}, {h_hi}]"
        )

    return SharedHistoryModel(
        n_states=n_states,
        history_length=L,
        history_channels=C_X,
        signal_channels=sig_ch,
        unit_templates=unit_templates,
        signal_amplitude=float(alpha_cal),
        noise_std_per_channel=noise_std,
        prior=prior,
        pilot_norm_entropy=float(final_h),
    )


@dataclass
class MVP11Split:
    """One independent data split (Metric Train / Reference / Validation / Test)."""

    split_name: str
    histories: np.ndarray        # (N, L, C_X), float32
    futures: np.ndarray          # (N, H, C_Y), float32
    states: np.ndarray           # (N,), int64 in {0..4} — ONLY for oracle/diagnostics, NEVER model input
    episode_ids: List[str]

    def __len__(self) -> int:
        return int(self.histories.shape[0])


class BaseScenarioGenerator(ABC):
    """Abstract base for the 4 controlled future distribution scenarios."""

    scenario_name: str
    distribution_family: str  # "gaussian" or "student_t_mixed"

    def __init__(
        self,
        history_model: SharedHistoryModel,
        prediction_length: int,
        prediction_channels: int,
        base_ar1: float,
        base_ch_corr: float,
        scenario_cfg: Dict[str, Any],
    ):
        self.history_model = history_model
        self.n_states = history_model.n_states
        self.L = history_model.history_length
        self.C_X = history_model.history_channels
        self.H = int(prediction_length)
        self.C_Y = int(prediction_channels)
        self.D_Y = self.H * self.C_Y
        self.scenario_cfg = dict(scenario_cfg)

        # Shared base future covariance Sigma_0 = R(base_ar1) kron C(base_ch_corr)
        r_time = make_ar1_corr(self.H, base_ar1)
        r_ch = make_equicorr(self.C_Y, base_ch_corr)
        self.base_cov = np.kron(r_time, r_ch)  # (D_Y, D_Y), unit diagonal
        self.base_chol = np.linalg.cholesky(self.base_cov)

        # Subclasses populate component means, exact covariances, Cholesky factors, and dfs
        self.component_means: np.ndarray       # (K, D_Y)
        self.component_covs: np.ndarray        # (K, D_Y, D_Y) — exact Cov(Y | z=k)
        self.component_chols: np.ndarray       # (K, D_Y, D_Y) — L_k s.t. L_k L_k^T = Cov(Y | z=k)
        self.component_nus: List[Optional[float]]  # None means Gaussian (nu = inf)

    def sample_futures_given_states(self, states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample Y | z for a vector of discrete states, returning (N, H, C_Y) float32."""
        states_i = np.asarray(states, dtype=np.int64)
        n = len(states_i)
        out = np.empty((n, self.D_Y), dtype=np.float64)
        for k in range(self.n_states):
            mask = states_i == k
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            out[mask] = self.sample_component(k, cnt, rng)
        return out.reshape(n, self.H, self.C_Y).astype(np.float32)

    def sample_component(self, k: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n_samples flattened trajectories from P(Y | z=k), shape (n_samples, D_Y)."""
        z_std = rng.standard_normal((n_samples, self.D_Y))
        y = z_std @ self.component_chols[k].T
        nu = self.component_nus[k]
        if nu is not None:
            # Y = sqrt((nu - 2) / chi2_nu) * L Z  =>  Cov(Y) == L L^T == component_covs[k]
            chi2 = rng.chisquare(float(nu), size=(n_samples, 1))
            y = y * np.sqrt((float(nu) - 2.0) / chi2)
        return self.component_means[k][None, :] + y

    def component_marginal_params(self) -> Tuple[np.ndarray, np.ndarray, List[Optional[float]]]:
        """Return (means (K, D_Y), marginal_vars (K, D_Y), nus list) for exact CDF evaluation."""
        vars_k = np.stack([np.diag(self.component_covs[k]) for k in range(self.n_states)], axis=0)
        return self.component_means, vars_k, self.component_nus


class ScenarioAMeanGenerator(BaseScenarioGenerator):
    """Scenario A: Only conditional mean mu_k varies; Sigma_k == Sigma_0 & Gaussianity fixed."""

    scenario_name = "scenario_a_mean"
    distribution_family = "gaussian"

    def __init__(self, history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg):
        super().__init__(history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg)
        a_coeffs = [float(v) for v in scenario_cfg.get("a_coeffs", [-1.0, -0.5, 0.0, 0.5, 1.0])]
        b_coeffs = [float(v) for v in scenario_cfg.get("b_coeffs", [0.5, -0.5, 0.0, -0.5, 0.5])]
        mean_scale = float(scenario_cfg.get("mean_scale", 1.50))

        h = np.linspace(-1.0, 1.0, self.H, dtype=np.float64)
        ch_signs_1 = np.array([1.0, -0.8, 0.6, -0.5][: self.C_Y], dtype=np.float64)
        ch_signs_2 = np.array([0.6, 1.0, -0.7, 0.8][: self.C_Y], dtype=np.float64)

        g1 = h[:, None] * ch_signs_1[None, :]
        g1 = g1 / np.sqrt(np.mean(g1 ** 2))

        raw_g2 = np.sin(2.0 * np.pi * np.arange(self.H) / (self.H / 2.0))[:, None] * ch_signs_2[None, :]
        # Orthogonalize g2 w.r.t. g1
        proj = np.sum(raw_g2 * g1) / np.sum(g1 * g1)
        g2 = raw_g2 - proj * g1
        g2 = g2 / np.sqrt(np.mean(g2 ** 2))

        means = np.zeros((self.n_states, self.D_Y), dtype=np.float64)
        for k in range(self.n_states):
            mu_hc = mean_scale * (a_coeffs[k] * g1 + b_coeffs[k] * g2)
            means[k] = mu_hc.reshape(-1)

        self.component_means = means
        self.component_covs = np.repeat(self.base_cov[None, :, :], self.n_states, axis=0)
        self.component_chols = np.repeat(self.base_chol[None, :, :], self.n_states, axis=0)
        self.component_nus = [None] * self.n_states


class ScenarioBVarianceGenerator(BaseScenarioGenerator):
    """Scenario B: Only conditional scale sigma_k varies; zero mean, fixed correlation & Gaussianity."""

    scenario_name = "scenario_b_variance"
    distribution_family = "gaussian"

    def __init__(self, history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg):
        super().__init__(history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg)
        sigmas = [float(v) for v in scenario_cfg.get("sigmas", [0.5, 0.8, 1.0, 1.5, 2.0])]
        self.sigmas = np.asarray(sigmas, dtype=np.float64)

        self.component_means = np.zeros((self.n_states, self.D_Y), dtype=np.float64)
        self.component_covs = np.stack([(s ** 2) * self.base_cov for s in self.sigmas], axis=0)
        self.component_chols = np.stack([s * self.base_chol for s in self.sigmas], axis=0)
        self.component_nus = [None] * self.n_states


class ScenarioCCorrelationGenerator(BaseScenarioGenerator):
    """Scenario C: Only temporal AR(1) correlation rho_k varies; zero mean, unit marginal var & Gaussianity."""

    scenario_name = "scenario_c_correlation"
    distribution_family = "gaussian"

    def __init__(self, history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg):
        super().__init__(history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg)
        rhos = [float(v) for v in scenario_cfg.get("rhos", [-0.70, -0.35, 0.0, 0.35, 0.70])]
        self.rhos = np.asarray(rhos, dtype=np.float64)

        eye_c = np.eye(self.C_Y, dtype=np.float64)
        covs = []
        chols = []
        for rho in self.rhos:
            r_time = make_ar1_corr(self.H, rho)  # explicitly verifies SPD
            cov_k = np.kron(r_time, eye_c)
            chol_k = np.linalg.cholesky(cov_k)
            covs.append(cov_k)
            chols.append(chol_k)

        self.component_means = np.zeros((self.n_states, self.D_Y), dtype=np.float64)
        self.component_covs = np.stack(covs, axis=0)
        self.component_chols = np.stack(chols, axis=0)
        self.component_nus = [None] * self.n_states


class ScenarioDTailsGenerator(BaseScenarioGenerator):
    """Scenario D: Only tail thickness nu_k varies; zero mean & EXACT identical covariance Sigma_0."""

    scenario_name = "scenario_d_tails"
    distribution_family = "student_t_mixed"

    def __init__(self, history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg):
        super().__init__(history_model, prediction_length, prediction_channels, base_ar1, base_ch_corr, scenario_cfg)
        raw_nus = scenario_cfg.get("nus", [3.0, 4.0, 5.0, 8.0, None])
        nus: List[Optional[float]] = []
        for v in raw_nus:
            if v is None or (isinstance(v, str) and v.lower() in ("inf", "infinity", "null", "none")):
                nus.append(None)
            else:
                fv = float(v)
                if fv <= 2.0:
                    raise ValueError(f"Student-t df nu must be > 2 for finite covariance, got {fv}")
                nus.append(fv)

        self.component_means = np.zeros((self.n_states, self.D_Y), dtype=np.float64)
        self.component_covs = np.repeat(self.base_cov[None, :, :], self.n_states, axis=0)
        self.component_chols = np.repeat(self.base_chol[None, :, :], self.n_states, axis=0)
        self.component_nus = nus


SCENARIO_REGISTRY = {
    "scenario_a_mean": ScenarioAMeanGenerator,
    "scenario_b_variance": ScenarioBVarianceGenerator,
    "scenario_c_correlation": ScenarioCCorrelationGenerator,
    "scenario_d_tails": ScenarioDTailsGenerator,
}


def create_scenario_generator(
    scenario_name: str,
    data_cfg: Dict[str, Any],
    history_model: Optional[SharedHistoryModel] = None,
) -> BaseScenarioGenerator:
    """Instantiate one of the 4 controlled scenario generators."""
    if scenario_name not in SCENARIO_REGISTRY:
        raise ValueError(f"Unknown scenario_name: {scenario_name}. Available: {list(SCENARIO_REGISTRY)}")
    hm = history_model if history_model is not None else build_calibrated_history_model(data_cfg)
    cls = SCENARIO_REGISTRY[scenario_name]
    sc_cfg = data_cfg.get("scenarios", {}).get(scenario_name, {})
    return cls(
        history_model=hm,
        prediction_length=int(data_cfg["prediction_length"]),
        prediction_channels=int(data_cfg["prediction_channels"]),
        base_ar1=float(data_cfg.get("base_future_ar1", 0.50)),
        base_ch_corr=float(data_cfg.get("base_future_channel_corr", 0.30)),
        scenario_cfg=sc_cfg,
    )


def _sample_states(n: int, n_states: int, balanced: bool, rng: np.random.Generator) -> np.ndarray:
    if balanced:
        base = np.repeat(np.arange(n_states, dtype=np.int64), n // n_states)
        rem = n - len(base)
        if rem > 0:
            extra = rng.choice(n_states, size=rem, replace=False)
            states = np.concatenate([base, extra])
        else:
            states = base
        rng.shuffle(states)
        return states
    return rng.integers(0, n_states, size=n, dtype=np.int64)


def generate_mvp1_1_splits(
    generator: BaseScenarioGenerator,
    data_cfg: Dict[str, Any],
    seed: int,
    sizes_override: Optional[Dict[str, int]] = None,
) -> Dict[str, MVP11Split]:
    """Generate strictly independent Metric Train, Reference, Validation, and Test splits."""
    sizes = {
        "metric_train": int(data_cfg["metric_train_size"]),
        "reference": int(data_cfg["reference_size"]),
        "validation": int(data_cfg["validation_size"]),
        "test": int(data_cfg["test_size"]),
    }
    if sizes_override:
        sizes.update({k: int(v) for k, v in sizes_override.items()})

    balanced = bool(data_cfg.get("balanced_states", True))
    split_order = ["metric_train", "reference", "validation", "test"]
    splits: Dict[str, MVP11Split] = {}
    seen_ids = set()

    for idx, name in enumerate(split_order):
        ss = np.random.SeedSequence([int(seed), 500 + idx])
        rng = np.random.default_rng(ss)
        n = sizes[name]
        z = _sample_states(n, generator.n_states, balanced=balanced, rng=rng)
        X = generator.history_model.sample_histories(z, rng)
        Y = generator.sample_futures_given_states(z, rng)
        eids = [f"{generator.scenario_name}_s{seed}_{name}_{i:05d}" for i in range(n)]
        if seen_ids.intersection(eids):
            raise RuntimeError(f"Duplicate episode_id detected in split {name}")
        seen_ids.update(eids)
        splits[name] = MVP11Split(
            split_name=name,
            histories=X,
            futures=Y,
            states=z,
            episode_ids=eids,
        )

    return splits
