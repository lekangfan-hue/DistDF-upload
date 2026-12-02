"""PSD/CND geometry audit, Euclidean embedding stress, and triangle-inequality checks."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def audit_divergence_geometry(
    D_matrix: np.ndarray,
    name: str = "divergence",
    n_triangle_triples: int = 10000,
    seed: int = 20261399,
) -> Dict[str, Any]:
    """Audit PSD/CND structure of a symmetric divergence matrix D (treated as candidate squared Euclidean).

    Computes double-centered Gram matrix B = -0.5 * J @ D @ J:
      - D is CND (exact squared Euclidean distance) iff all eigenvalues of B >= 0.
      - Reports negative eigenvalue count, negative spectral mass fraction, best Euclidean
        embedding relative Frobenius stress, and triangle-inequality violation rates for
        both D and sqrt(D).
    """
    d = np.asarray(D_matrix, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError(f"Expected square matrix, got shape {d.shape}")
    n = d.shape[0]
    sym_err = float(np.max(np.abs(d - d.T)))
    d_sym = 0.5 * (d + d.T)
    diag_max = float(np.max(np.abs(np.diag(d_sym))))
    np.fill_diagonal(d_sym, 0.0)

    # Double centering: B = -0.5 * J D J
    row_mean = np.mean(d_sym, axis=1, keepdims=True)
    col_mean = np.mean(d_sym, axis=0, keepdims=True)
    grand_mean = float(np.mean(d_sym))
    B = -0.5 * (d_sym - row_mean - col_mean + grand_mean)
    B = 0.5 * (B + B.T)

    eigvals, eigvecs = np.linalg.eigh(B)
    max_abs = max(float(np.max(np.abs(eigvals))), 1e-15)
    tol = 1e-10 * max_abs

    pos_mask = eigvals > tol
    neg_mask = eigvals < -tol
    total_abs = float(np.sum(np.abs(eigvals)))
    neg_mass = float(np.sum(np.abs(eigvals[neg_mask])))
    neg_mass_ratio = neg_mass / max(total_abs, 1e-15)

    # Best PSD Gram projection -> reconstructed squared Euclidean matrix
    if np.any(pos_mask):
        z = eigvecs[:, pos_mask] * np.sqrt(eigvals[pos_mask])[None, :]
        z_norm = np.sum(z ** 2, axis=1)
        d_euclid = np.maximum(z_norm[:, None] + z_norm[None, :] - 2.0 * (z @ z.T), 0.0)
    else:
        d_euclid = np.zeros_like(d_sym)

    frob_d = max(float(np.linalg.norm(d_sym, ord="fro")), 1e-15)
    euclid_stress = float(np.linalg.norm(d_euclid - d_sym, ord="fro") / frob_d)

    # Triangle inequality check on D and sqrt(D)
    rng = np.random.default_rng(int(seed))
    tri_idx = rng.integers(0, n, size=(int(n_triangle_triples), 3))
    i, j, k = tri_idx[:, 0], tri_idx[:, 1], tri_idx[:, 2]
    d_ij = d_sym[i, j]
    d_ik = d_sym[i, k]
    d_kj = d_sym[k, j]
    tri_viol_raw = float(np.mean(d_ij > (d_ik + d_kj + 1e-10)))

    sd = np.sqrt(np.maximum(d_sym, 0.0))
    tri_viol_sqrt = float(np.mean(sd[i, j] > (sd[i, k] + sd[k, j] + 1e-10)))

    return {
        "name": name,
        "n_points": n,
        "symmetry_max_err": sym_err,
        "diag_max_abs": diag_max,
        "min_eigenvalue": float(np.min(eigvals)),
        "max_eigenvalue": float(np.max(eigvals)),
        "n_positive_eigenvalues": int(np.sum(pos_mask)),
        "n_negative_eigenvalues": int(np.sum(neg_mask)),
        "negative_mass_ratio": neg_mass_ratio,
        "is_cnd_squared_euclidean": bool(neg_mass_ratio < 1e-6),
        "euclidean_embedding_stress": euclid_stress,
        "triangle_viol_rate_raw_D": tri_viol_raw,
        "triangle_viol_rate_sqrt_D": tri_viol_sqrt,
    }
