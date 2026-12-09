"""Compute one paired seed panel with immutable targets and nested budgets."""
from dataclasses import dataclass
import hashlib
import json
import time

import numpy as np
from scipy.special import softmax
import torch

from .boundary import BoundaryFilter

from v24_fdg_adapter import BridgeContext, auxiliary_bank
from experiments.v2_3_finite_sample_geometry.estimation import _many_distances, fit_weights, pair_to_triplets
from experiments.v2_3_finite_sample_geometry.oracle import build, reference, role_seed
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories
from fdgnet.v2_2_1.oracle.posterior_sampling import sample_posterior_mixture_futures


@dataclass
class Target:
    key: tuple
    oracle: object
    histories: np.ndarray
    conditions: np.ndarray
    true_weights: np.ndarray
    scales: np.ndarray
    pairs: tuple
    filter: BoundaryFilter | None
    offset: int
    terminals: list | None

    def draw(self, i, size, role, *indices, weights=None):
        h, c = self.histories[i], self.conditions[i]
        seed = role_seed(self.key, role, *indices, i)
        pi = self.true_weights[i] if weights is None else weights
        if self.filter:
            return self.filter.future(h, c, self.offset, pi, size, seed, self.terminals[i])
        return sample_posterior_mixture_futures(self.oracle, h, c, size, seed, posterior=pi)


def _target(key, oracle, histories, conditions, filter_, size, scales, pairs):
    offset = oracle.H - size
    observed = histories[:, -size:]
    terminals = [filter_.terminal(x, offset) for x in observed] if filter_ else None
    if terminals is not None:
        likelihood = np.asarray([[state[0][0] for state in entries] for entries in terminals])
    else:
        # This is the pinned FDG adapter, with the corrected RS-VAR boundary term.
        adapter = BridgeContext(key, oracle, histories[0], conditions[0], 0)
        likelihood = np.stack([adapter.log_likelihood(observed, s) for s in range(oracle.K)], axis=-1)
    weights = softmax(likelihood + oracle.log_prior, axis=-1)
    return Target(key, oracle, observed, conditions, weights, scales, pairs, filter_, offset, terminals)


def setup(family, seed, cfg, device):
    key = ("lmr", family, cfg["dimension"], seed)
    o = build(family, cfg["dimension"], dict(anchor_history_length=cfg["maximum_history"], future_horizon=cfg["future_horizon"]))
    n = cfg["contexts"]
    rng = np.random.default_rng(role_seed(key, "anchor_states"))
    states = rng.permutation(np.arange(n) % o.K)
    anchors = []
    for i, state in enumerate(states):
        local = np.random.default_rng(role_seed(key, "history_stream", i))
        anchors.append(BridgeContext((*key, i), o, o.sample_history(int(state), 1, local)[0],
                                     local.standard_normal(o.q).astype(np.float32), int(state)))
    x = np.stack([a.history for a in anchors])
    c = np.stack([a.condition for a in anchors])
    is_garch = family == "garch"
    oracle_filter = BoundaryFilter(o, cfg["garch"]["oracle_particles"], role_seed(key, "oracle_boundary"), device) if is_garch else None
    estimator_filter = BoundaryFilter(o, cfg["garch"]["estimator_particles"], role_seed(key, "estimator_boundary"), device) if is_garch else None
    pair = np.triu_indices(n, 1)
    blank = _target((family, *key, "A"), o, x, c, oracle_filter, o.H, np.ones(o.D), pair)
    sample = np.concatenate([blank.draw(i, cfg["normalization_draws"], "normalization") for i in range(n)])
    scale = np.maximum(sample.reshape(-1, o.D).std(axis=0), 1e-5)
    blank.scales = scale
    targets = {l: blank if l == o.H else _target((family, *key, "B", l), o, x, c, oracle_filter, l, scale, pair) for l in cfg["L"]}
    return key, o, states, anchors, x, c, scale, pair, blank, targets, estimator_filter


def panel(family, seed, cells, cfg, device, saved=None):
    start = time.perf_counter()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    key, o, states, anchors, x, c, scale, pairs, fixed, targets, filt = setup(family, seed, cfg, device)
    n, b, f = cfg["contexts"], cfg["independent_history_repeats"], cfg["vote_clouds"] + 1
    m_max, r_max = max(cfg["M"]), max(cfg["R"])
    u, candidates = zip(*(auxiliary_bank(a, j, m_max) for a in anchors for j in range(b)), strict=True)
    u = np.asarray(u).reshape(n, b, m_max)
    candidates = np.asarray(candidates).reshape(n*b, o.K, m_max, o.H, o.D)
    candidates = np.moveaxis(candidates, 1, 0).reshape(-1, o.H, o.D)
    left, right = pair_to_triplets(pairs, n)[1:]
    uniforms = np.stack([np.random.default_rng(role_seed(key, "future_stream", i, "state"))
                         .random((b, f, r_max)) for i in range(n)])
    raw = dict(histories=x, conditions=c, states=states, scales=scale, pair_i=pairs[0], pair_j=pairs[1],
               triplet_left=left, triplet_right=right)
    checks = {}
    ref_start = time.perf_counter()
    for name, target in [("A", fixed), *[(f"B{l}", target) for l, target in targets.items()]]:
        cached = saved is not None and f"reference_{name}" in saved
        if cached:
            result = tuple(saved[f"{kind}_{name}"] for kind in ("reference", "streams", "precision", "attempts"))
            details = json.loads(str(saved[f"diagnostics_{name}"]))
        elif name == f"B{o.H}":
            result = tuple(raw[f"{kind}_A"] for kind in ("reference", "streams", "precision", "attempts"))
            details = checks["A"]
        else:
            *result, details = reference(target, cfg, torch.device(device))
        for kind, values in zip(("reference", "streams", "precision", "attempts"), result, strict=True):
            raw[f"{kind}_{name}"] = values
        raw[f"weights_{name}"] = target.true_weights
        raw[f"diagnostics_{name}"] = np.asarray(json.dumps(details))
        checks[name] = details
    ref_seconds = time.perf_counter() - ref_start
    if not np.array_equal(raw["reference_A"], raw[f"reference_B{o.H}"]):
        raise AssertionError("Full-length A and B must have the same Oracle.")
    em = {}
    for l in cfg["L"]:
        active = [(m, r) for ll, m, r in cells if ll == l]
        if not active:
            continue
        new = [(m, r) for m, r in active if saved is None or f"d_A_{l}_{m}_{r}" not in saved]
        for m, r in active:
            if (m, r) not in new:
                for protocol in cfg["protocols"]:
                    for kind in ("d", "w", "em"):
                        label = f"{kind}_{protocol}_{l}_{m}" + (f"_{r}" if kind == "d" else "")
                        raw[label] = saved[label]
        if not new:
            continue
        max_m = max(m for m, _ in new)
        query_adapter = BridgeContext(key, o, x[0], c[0], int(states[0]), filt)
        offsets = np.arange(n*b*m_max).reshape(n, b, m_max)[..., :max_m]
        probs = [fixed.true_weights, targets[l].true_weights]
        codes = [(u[..., :max_m, None] >= np.cumsum(w, axis=-1)[:, None, None, :-1]).sum(-1) for w in probs]
        refs = np.stack(codes) * (n*b*m_max) + offsets
        unique, reverse = np.unique(refs, return_inverse=True)
        sub = candidates[unique, -l:]
        likelihood = np.stack([query_adapter.log_likelihood(sub, state) for state in range(o.K)], axis=-1)
        likelihood = np.exp(likelihood - likelihood.max(-1, keepdims=True))[reverse].reshape(2, n, b, max_m, o.K)
        estimator = _target((family, *key, "prediction"), o, x, c, filt, l, scale, pairs)
        component = np.asarray([
            [estimator.draw(i, b*f*r_max, "state_component", k, weights=np.eye(o.K)[k]).reshape(b, f, r_max, o.T, o.D)
             for k in range(o.K)]
            for i in range(n)
        ])
        i = np.arange(n)[:, None, None, None]
        j = np.arange(b)[None, :, None, None]
        h = np.arange(f)[None, None, :, None]
        for protocol, lik in zip(cfg["protocols"], likelihood, strict=True):
            for m in sorted({m for m, _ in new}):
                weights, residual, epochs = fit_weights(lik[..., :m, :], cfg["EM"])
                raw[f"w_{protocol}_{l}_{m}"] = weights
                raw[f"em_{protocol}_{l}_{m}"] = residual
                em[f"{protocol}/{l}/{m}"] = int(epochs)
                labels = (uniforms[..., None] >= np.cumsum(weights, axis=-1)[:, :, None, None, :-1]).sum(-1)
                for mm, r in new:
                    if mm != m:
                        continue
                    trajectories = component[i, labels[..., :r], j, h, np.arange(r)]
                    cloud = transform_trajectories(trajectories.transpose(1, 2, 0, 3, 4, 5), scale, TRAJECTORY)
                    raw[f"d_{protocol}_{l}_{m}_{r}"] = _many_distances(cloud, pairs, torch.device(device))
    metadata = {
        "mechanism": family, "seed": seed, "budgets": cells, "references": checks,
        "all_references_passed": all(attempts[-1]["passed"] for attempts in checks.values()),
        "controlled_target_sha256": hashlib.sha256(raw["reference_A"].tobytes()).hexdigest(),
        "oracle_seconds": ref_seconds, "seconds": time.perf_counter() - start,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else 0,
        "new_em_iterations": em,
    }
    return raw, metadata
