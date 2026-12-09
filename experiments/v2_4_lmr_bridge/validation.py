"""Validate the boundary filter using held-out generated histories."""
import numpy as np
from scipy.special import softmax
import torch

from .boundary import BoundaryFilter
from experiments.v2_3_finite_sample_geometry.oracle import build, role_seed


def audit_boundary(cfg, device):
    o = build("garch", cfg["dimension"], {"anchor_history_length": cfg["maximum_history"],
                                         "future_horizon": cfg["future_horizon"]})
    settings = cfg["garch"]
    rows = []
    for seed in cfg["pilot_seeds"]:
        rng = np.random.default_rng(role_seed(("v24_validation", seed), "boundary_holdout"))
        x = np.concatenate([o.sample_history(k, 4, rng) for k in range(o.K)])
        estimators = [
            BoundaryFilter(o, settings[key], role_seed(("v24_validation", seed), key), device)
            for key in ("estimator_particles", "oracle_particles", "validation_particles")
        ]
        for length in cfg["L"]:
            samples = x[:, -length:]
            offset = o.H - length
            fits = [[method.integrate(samples, k, offset, terminal=True) for k in range(o.K)] for method in estimators]
            posteriors = [softmax(np.stack([fit[0] for fit in method], axis=-1) + o.log_prior, axis=-1) for method in fits]
            moments = [sum(weights[:, k, None] * np.sum(fit[1]*fit[2], axis=-1) for k, fit in enumerate(method))
                       for weights, method in zip(posteriors, fits, strict=True)]
            for name, weights, moment in zip(("estimator", "oracle"), posteriors[:2], moments[:2], strict=True):
                posterior_error = float(np.abs(weights-posteriors[2]).mean())
                terminal_error = float(np.quantile(np.abs(np.log(moment / moments[2])), .95))
                old = np.stack([o.log_likelihood_history(samples, k) for k in range(o.K)], axis=-1) if offset == 0 else None
                equality = float(np.max(np.abs(weights-softmax(old+o.log_prior, axis=-1)))) if old is not None else None
                rows.append(dict(seed=seed, L=length, method=name, posterior_abs_mean=posterior_error,
                                 terminal_log_ratio_p95=terminal_error, full_window_error=equality,
                                 passed=posterior_error <= settings["posterior_abs_mean_limit"]
                                 and terminal_error <= settings["terminal_log_ratio_p95_limit"]
                                 and (equality is None or equality < 1e-10)))
    return rows
