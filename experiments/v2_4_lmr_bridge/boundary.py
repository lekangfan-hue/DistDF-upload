"""Importance integration of the GARCH left boundary and predictive variance."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch


@dataclass(eq=False)
class BoundaryFilter:
    oracle: object
    particles: int
    seed: int
    device: str

    @lru_cache(maxsize=12)
    def prior(self, state, offset):
        oracle = self.oracle
        if offset == 0:
            # Match the frozen full-window implementation exactly.
            return None, oracle.stationary_sigma1_samples[state]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, state, offset]))
        x = rng.standard_normal(self.particles)
        variance = oracle._draw_stationary_sigma1_1d(state, self.particles, rng)
        for _ in range(1, offset):
            noise = np.sqrt(variance) * rng.standard_normal(self.particles)
            x = oracle.phi * x + oracle.sqrt_om * noise
            variance = self.update(variance, noise**2, state)
        return x, variance

    def update(self, variance, residual_sq, state):
        o = self.oracle
        value = o.garch_omegas[state] + o.spec.garch_alphas[state] * residual_sq + o.spec.garch_betas[state] * variance
        return value.clamp(1e-5, 1e4) if torch.is_tensor(value) else np.clip(value, 1e-5, 1e4)

    @torch.no_grad()
    def integrate(self, histories, state, offset, terminal=False):
        o = self.oracle
        values = np.asarray(histories)
        if values.ndim == 2:
            values = values[None]
        x = torch.as_tensor(values, device=self.device,
                            dtype=torch.float64 if terminal or len(values) < 64 else torch.float32)
        prev, prior = self.prior(state, offset)
        prior = torch.as_tensor(prior, device=self.device, dtype=x.dtype)
        if offset:
            prev = torch.as_tensor(prev, device=self.device, dtype=x.dtype)
        results, terms, masses = [], [], []
        for batch in x.split(384):
            variance = prior
            if offset:
                first_sq = ((batch[:, 0, :, None] - o.phi * prev) / o.sqrt_om).square()
                log = -0.5 * (torch.log(2 * np.pi * variance) + first_sq / variance) - np.log(o.sqrt_om)
                variance = self.update(variance, first_sq, state)
                log_first = 0
            else:
                log = torch.zeros((len(batch), o.D, len(prior)), device=self.device, dtype=x.dtype)
                log_first = -0.5 * (o.D * np.log(2 * np.pi) + batch[:, 0].square().sum(-1))
            innovation_sq = ((batch[:, 1:] - o.phi * batch[:, :-1]) / o.sqrt_om).square()
            for value in innovation_sq.unbind(1):
                sq = value[:, :, None]
                log = log - 0.5 * (torch.log(2 * np.pi * variance) + sq / variance) - np.log(o.sqrt_om)
                variance = self.update(variance, sq, state)
            results.append((log_first + (torch.logsumexp(log, -1) - np.log(len(prior))).sum(-1)).cpu().numpy())
            if terminal:
                terms.append(variance.cpu().numpy())
                masses.append(log.softmax(-1).cpu().numpy())
        likelihood = np.concatenate(results)
        return (likelihood, np.concatenate(terms), np.concatenate(masses)) if terminal else likelihood

    def state_loglik(self, histories, state, offset):
        return self.integrate(histories, state, offset)

    def terminal(self, history, offset):
        return [self.integrate(history, state, offset, terminal=True) for state in range(self.oracle.K)]

    def future(self, history, condition, offset, weights, samples, seed, terminal=None):
        o = self.oracle
        rng = np.random.default_rng(seed)
        state = rng.choice(o.K, size=samples, p=weights / weights.sum())
        forecast = np.empty((samples, o.T, o.D), dtype=np.float32)
        terminal = terminal if terminal is not None else self.terminal(history, offset)
        for k, (_, variance, mass) in enumerate(terminal):
            selected = state == k
            n = selected.sum()
            if not n:
                continue
            variance = variance[0]
            mass = mass[0]
            # Use role-seeded independent trajectory innovations and per-coordinate posterior draws.
            v = np.stack([variance[d, rng.choice(len(variance[d]), size=n, p=mass[d] / mass[d].sum())]
                          for d in range(o.D)], axis=1)
            x = np.broadcast_to(history[-1], (n, o.D))
            innovation = rng.standard_normal((n, o.T, o.D))
            values = np.empty((n, o.T, o.D))
            for step in range(o.T):
                eps = np.sqrt(v) * innovation[:, step]
                x = o.phi * x + o.sqrt_om * eps
                values[:, step] = x
                v = self.update(v, eps**2, k)
            forecast[selected] = values + o.condition_shift(condition)
        return forecast
