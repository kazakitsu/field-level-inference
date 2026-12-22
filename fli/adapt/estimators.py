"""Host-side estimators that turn the draws of one warmup window into transform arrays (design
5.3): the global affine block (m, L) of ``global_affine`` and the per-mode scale S of
``fourier_diag``.  Rules of ``theta_block_update`` (``scripts/refactor_probes/proto3d/
sampling.py``) and ``adapted_scale`` (``.../proto3d/transforms.py``).

An ``AdaptError`` means the estimate cannot be formed from this window; the caller keeps the
previous arrays.  Malformed arguments (wrong shapes or types) raise ``ConfigError``.
"""

from __future__ import annotations

import numpy as np

from fli.errors import ConfigError
from fli.transforms.fourier_diag import symmetrize_scale

# Stan's covariance shrinkage: weight n / (n + SHRINK_COUNT) on the estimate.
SHRINK_COUNT = 5.0
# Stan's regularization: SHRINK_FLOOR * SHRINK_COUNT / (n + SHRINK_COUNT) added to the variances
# (relative to each variance for the global block, absolute for the Fourier scale; design 5.3).
SHRINK_FLOOR = 1.0e-3
# Lower bound on a per-mode variance before the square root (prototype ``adapted_scale``).
MIN_VARIANCE = 1.0e-12


class AdaptError(RuntimeError):
    """The estimate cannot be formed from this window; the caller keeps the old arrays."""


def _shrink_weights(n: int) -> tuple[float, float]:
    """(weight of the estimate, weight of the floor) = (n / (n + 5), 5 / (n + 5))."""
    return n / (n + SHRINK_COUNT), SHRINK_COUNT / (n + SHRINK_COUNT)


def global_block(theta_u_draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, n_theta) real draws of theta_u of one window (pooled over chains) -> (m, L) of
    ``global_affine``: m (n_theta,) = mean; L (n_theta, n_theta) lower triangular with
    L L^T = C = n/(n+5) Cov + SHRINK_FLOOR * 5/(n+5) * diag(Cov), Cov the unbiased (ddof = 1)
    sample covariance.

    The floor is RELATIVE to each estimated variance (design 5.3: an absolute floor distorts
    parameters whose variance is tiny).  AdaptError if n < 2, if the draws are not finite, if a
    column is constant or its variance is not positive and finite, or if the Cholesky
    factorization fails.  ConfigError if the draws are not a 2-d array."""
    t = np.asarray(theta_u_draws, dtype=np.float64)
    if t.ndim != 2:
        raise ConfigError(f"theta_u_draws has shape {t.shape}; give an (n_draws, n_theta) array")
    n = t.shape[0]
    if n < 2:
        raise AdaptError(f"global block needs >= 2 draws, got {n}")
    if not np.all(np.isfinite(t)):
        raise AdaptError("global block draws are not all finite")
    # A constant column need not give a variance of exactly 0 (the mean of n copies of a
    # non-dyadic value can round), so it is detected directly.
    constant = np.max(t, axis=0) == np.min(t, axis=0)
    if np.any(constant):
        raise AdaptError(f"theta_u columns {np.flatnonzero(constant).tolist()} are constant")
    m = t.mean(axis=0)
    cov = np.atleast_2d(np.cov(t, rowvar=False, ddof=1))
    var = np.diag(cov)
    if not (np.all(np.isfinite(cov)) and np.all(var > 0.0)):
        raise AdaptError(f"global block variances are not positive and finite: {var.tolist()}")
    w_est, w_floor = _shrink_weights(n)
    C = w_est * cov + SHRINK_FLOOR * w_floor * np.diag(var)
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError as err:
        raise AdaptError(f"Cholesky factorization of the global block failed: {err}") from err
    if not np.all(np.isfinite(L)):
        raise AdaptError("Cholesky factor of the global block is not finite")
    return m, L


def fourier_scale(sum_W: np.ndarray, sum_W2: np.ndarray, n: int, band: np.ndarray) -> np.ndarray:
    """Per-mode scale S of ``fourier_diag``, (ng, ng, ng // 2 + 1) real float64.

    sum_W:  (ng, ng, ng // 2 + 1) complex, sum over the n draws of one chain's window of
            W = rfftn(w, norm="ortho") (w unit white noise a priori, so a complex band mode has
            prior variance E|W|^2 = 1);
    sum_W2: same shape, real, the sum of |W|^2;
    band:   same shape, bool, the modes ``fourier_diag`` acts on (``make_aux(...)["band"]``).

    var = (sum_W2 / n - |sum_W / n|^2) * n / (n - 1)          (variance of a complex mode)
    var <- n/(n+5) var + SHRINK_FLOOR * 5/(n+5)    (absolute floor: the prior variance is 1)
    S = sqrt(max(var, MIN_VARIANCE)) on the band, 1 outside, then ``symmetrize_scale`` (exactly
    even on the m_z = 0 plane).  AdaptError if n < 2 or a band value is not finite; ConfigError
    if the shapes differ."""
    sW = np.asarray(sum_W, dtype=np.complex128)
    sW2 = np.asarray(sum_W2, dtype=np.float64)
    band = np.asarray(band, dtype=bool)
    if sW.shape != band.shape or sW2.shape != band.shape:
        raise ConfigError(
            f"fourier_scale sum_W {sW.shape}, sum_W2 {sW2.shape} and band {band.shape} must "
            f"have the same rfftn layout"
        )
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ConfigError(f"fourier_scale n={n!r}; give the number of draws as an int")
    if n < 2:
        raise AdaptError(f"fourier scale needs >= 2 draws, got {n}")
    mean = sW / n
    var = (sW2 / n - np.abs(mean) ** 2) * (n / (n - 1.0))
    if not np.all(np.isfinite(var[band])):
        raise AdaptError("fourier scale sums are not finite on the band")
    w_est, w_floor = _shrink_weights(n)
    var = w_est * var + SHRINK_FLOOR * w_floor
    S = np.where(band, np.sqrt(np.maximum(var, MIN_VARIANCE)), 1.0)
    return symmetrize_scale(S)


def condition_number(L: np.ndarray) -> float:
    """Condition number of C = L L^T for L (n_theta, n_theta) real: (s_max / s_min)^2 with s the
    singular values of L (more accurate than forming C); inf if L is singular."""
    s = np.linalg.svd(np.atleast_2d(np.asarray(L, dtype=np.float64)), compute_uv=False)
    if s[-1] == 0.0:
        return float("inf")
    return float((s[0] / s[-1]) ** 2)
