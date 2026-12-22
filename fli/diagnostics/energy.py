"""Energy diagnostics and principal-component ESS (design 2.3, 5.4, 8.1).

These are the diagnostics that identified the slowness of the legacy code: when the potential
energy U is driven by a few global parameters, the HMC energy level moves by about one unit of
n_band per draw and its autocorrelation time follows from the explained variance.  Plain numpy on
host arrays.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from fli.diagnostics.ess import ess_sum
from fli.errors import ConfigError


def _check_energy_inputs(
    theta: np.ndarray,
    u: np.ndarray,
    dim: int,
    n_band: float,
    names: Sequence[str],
    energy: np.ndarray | None,
) -> None:
    """Raise ConfigError on inconsistent shapes or non-positive dim / n_band."""
    if theta.ndim != 3:
        raise ConfigError(f"theta: expected shape (chains, draws, n_theta), got {theta.shape}")
    if u.shape != theta.shape[:2]:
        raise ConfigError(f"U: expected shape {theta.shape[:2]} (chains, draws), got {u.shape}")
    if energy is not None and np.shape(energy) != theta.shape[:2]:
        raise ConfigError(
            f"energy: expected shape {theta.shape[:2]} (chains, draws) or None, "
            f"got {np.shape(energy)}"
        )
    if len(names) != theta.shape[2]:
        raise ConfigError(
            f"names: expected {theta.shape[2]} names (one per theta column), got {len(names)}"
        )
    if not dim > 0:
        raise ConfigError(f"dim: number of degrees of freedom must be > 0, got {dim!r}")
    if not n_band > 0:
        raise ConfigError(f"n_band: must be > 0, got {n_band!r}")


def _regression(tc: np.ndarray, uc: np.ndarray) -> tuple[float, float]:
    """Explained and residual variance (ddof 1) of the least-squares fit of uc on tc.

    tc: (N, n_theta), uc: (N,), both with chain means removed (hence no intercept); constant
    columns are dropped.
    """
    keep = tc.std(axis=0) > 0
    if not np.any(keep):
        return 0.0, float(np.var(uc, ddof=1))
    coef, *_ = np.linalg.lstsq(tc[:, keep], uc, rcond=None)
    yhat = tc[:, keep] @ coef
    return float(np.var(yhat, ddof=1)), float(np.var(uc - yhat, ddof=1))


def _correlations(tc: np.ndarray, uc: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    """{name: pooled correlation of uc (C, n) and tc[:, :, a] (C, n)}, chain means removed."""
    corr = {}
    for a, name in enumerate(names):
        den = math.sqrt(float(np.sum(uc**2) * np.sum(tc[:, :, a] ** 2)))
        corr[name] = float(np.sum(uc * tc[:, :, a]) / den) if den > 0 else float("nan")
    return corr


def _ebfmi(energy: np.ndarray) -> np.ndarray:
    """Per-chain E-BFMI mean(diff(E)^2) / var(E) (ddof 0) of energy: (C, n); returns (C,)."""
    e = np.asarray(energy, dtype=float)
    return np.mean(np.diff(e, axis=1) ** 2, axis=1) / np.var(e, axis=1)


def energy_diagnostics(
    theta: np.ndarray,
    U: np.ndarray,  # noqa: N803  (name of the design)
    dim: int,
    n_band: float,
    names: Sequence[str],
    energy: np.ndarray | None = None,
) -> dict:
    """Energy diagnostics of a run.

    theta: (chains, draws, n_theta) real global parameters; U: (chains, draws) real potential
    energy in sampler coordinates; dim: number of degrees of freedom d; n_band: the per-draw
    energy band N_band; names: n_theta names; energy: (chains, draws) Hamiltonian energy or None.
    Returns
      "var_U": mean over chains of the within-chain variance of U (ddof 1);
      "var_U_pooled": variance of all U (ddof 1); "dim", "n_band": the inputs;
      "var_U_over_half_dim": var_U / (d / 2) (1 for a Gaussian target);
      "corr_U_theta": {name: correlation of U and theta_name, chain means removed, pooled};
      "ess_U", "iat_U": ess_sum of U and C n / ess_U;
      "regression_explained_var", "regression_residual_var", "regression_R2": least squares of
        U on theta (chain means removed, pooled; variances ddof 1; R2 = expl / (expl + resid));
      "tau_energy_pred": 4 explained / n_band - 1, the autocorrelation time of an AR(1) level
        with stationary variance `explained` and per-draw innovation variance n_band;
      "ebfmi_chains": per chain mean(diff(E)^2) / var(E) (ddof 0), "ebfmi": their mean (both
        absent if energy is None; Betancourt arXiv:1604.00695).
    """
    theta = np.asarray(theta, dtype=float)
    u = np.asarray(U, dtype=float)
    _check_energy_inputs(theta, u, dim, n_band, names, energy)
    nch, nd, nth = theta.shape
    var_u = float(np.mean(np.var(u, axis=1, ddof=1)))
    out: dict = {
        "var_U": var_u,
        "var_U_pooled": float(np.var(u, ddof=1)),
        "dim": int(dim),
        "n_band": float(n_band),
        "var_U_over_half_dim": var_u / (dim / 2.0),
    }
    uc = u - u.mean(axis=1, keepdims=True)
    tc = theta - theta.mean(axis=1, keepdims=True)
    out["corr_U_theta"] = _correlations(tc, uc, names)
    ess_u = ess_sum(u)
    out["ess_U"] = ess_u
    out["iat_U"] = nch * nd / ess_u if ess_u > 0 else float("nan")
    explained, resid = _regression(tc.reshape(-1, nth), uc.reshape(-1))
    out["regression_explained_var"] = explained
    out["regression_residual_var"] = resid
    tot = explained + resid
    out["regression_R2"] = explained / tot if tot > 0 else float("nan")
    out["tau_energy_pred"] = 4.0 * explained / n_band - 1.0
    if energy is not None:
        ratio = _ebfmi(energy)
        out["ebfmi_chains"] = [float(r) for r in ratio]
        out["ebfmi"] = float(np.mean(ratio))
    return out


def pca_ess(theta: np.ndarray, standardize: bool = False) -> list[dict]:
    """ESS per draw along the principal directions of the pooled posterior covariance.

    theta: (chains, draws, n_theta) real.  The pooled covariance (or, with `standardize`, the
    correlation matrix) of all draws is diagonalized; for each eigenvector v, largest eigenvalue
    first, the projection (theta - pooled mean) @ v (theta divided by its pooled sd first if
    `standardize`) is passed to ess_sum.  Returns [{"eigval": float, "vector": list (n_theta,),
    "ess_per_draw": ess_sum / (chains draws)}]; the sign of each vector is arbitrary.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.ndim != 3:
        raise ConfigError(f"theta: expected shape (chains, draws, n_theta), got {theta.shape}")
    nch, nd, nth = theta.shape
    tc = theta - theta.mean(axis=(0, 1), keepdims=True)
    if standardize:
        sd = tc.reshape(-1, nth).std(axis=0, ddof=1)
        tc = tc / np.where(sd > 0, sd, 1.0)
    cov = np.atleast_2d(np.cov(tc.reshape(-1, nth), rowvar=False))
    lam, vec = np.linalg.eigh(cov)
    out = []
    for i in np.argsort(lam)[::-1]:
        ess = ess_sum(tc @ vec[:, i])
        out.append(
            {
                "eigval": float(lam[i]),
                "vector": vec[:, i].tolist(),
                "ess_per_draw": ess / (nch * nd),
            }
        )
    return out
