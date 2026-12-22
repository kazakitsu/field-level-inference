"""Component ``global_affine``: theta' = m + L @ theta, z' = z (design 5.1, ``GlobalAffine``).

``p = {"m": (n_theta,) float64, "L": (n_theta, n_theta) float64}`` with L lower triangular and a
positive diagonal; log|det| = sum(log(diag L)), a constant.  Sampling the unit-metric target in
theta is equivalent to HMC in theta' with the dense mass matrix M of inverse M^-1 = L L^T.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from fli.errors import ConfigError

Array = jax.Array


def _host(p: dict, name: str) -> np.ndarray:
    if name not in p:
        raise ConfigError(f"global_affine params have no {name!r} array; give 'm' and 'L'")
    return np.asarray(p[name], dtype=np.float64)


@dataclass(frozen=True)
class GlobalAffine:
    """theta' = m + L @ theta (L lower triangular, diag L > 0), z' = z."""

    kind: ClassVar[str] = "global_affine"

    def forward(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array, Array]:
        """theta (n_theta,) real -> m + L @ theta; z (ng, ng, ng) unchanged;
        logdet = sum(log(diag L))."""
        L = p["L"]
        theta_new = p["m"] + L @ theta
        logdet = jnp.sum(jnp.log(jnp.diagonal(L)))
        return theta_new, z, logdet

    def inverse(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array]:
        """theta' -> L^-1 (theta' - m) by a lower-triangular solve; z unchanged."""
        return solve_triangular(p["L"], theta - p["m"], lower=True), z

    def validate(self, p: dict, aux: dict) -> None:
        """ConfigError unless m is (n,) and finite, and L is (n, n), finite, with a strictly
        upper part exactly zero and a positive diagonal."""
        m, L = _host(p, "m"), _host(p, "L")
        if m.ndim != 1 or L.shape != (m.size, m.size):
            raise ConfigError(
                f"global_affine m has shape {m.shape} and L {L.shape}; they must be (n,) and "
                f"(n, n) with n = n_theta"
            )
        if not np.all(np.isfinite(m)) or not np.all(np.isfinite(L)):
            raise ConfigError("global_affine m or L has non-finite entries; give finite arrays")
        if np.any(np.triu(L, k=1) != 0.0):
            raise ConfigError(
                "global_affine L has a non-zero strictly upper triangle; L must be lower "
                "triangular (e.g. a Cholesky factor of the inverse mass matrix)"
            )
        diag = np.diagonal(L)
        if not np.all(diag > 0.0):
            raise ConfigError(
                f"global_affine L has diagonal {diag.tolist()}; every diagonal entry must be > 0"
            )

    def identity(self, n_theta: int, ng: int) -> dict:
        """m = 0, L = I (float64)."""
        return {
            "m": jnp.zeros((n_theta,), dtype=jnp.float64),
            "L": jnp.eye(n_theta, dtype=jnp.float64),
        }
