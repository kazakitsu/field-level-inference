"""Likelihoods of the observed field given the model field (design 4.4), and their registry.

Fourier conventions (layout, forward normalization, multiplicity, Nyquist planes): ``fli.ic``.

Mode set of ``gaussian_k``: among the stored rfftn modes of the output grid, those with
0 < |k| < kmax (strict on both sides) on no Nyquist plane; or, for an integer cut ``ng_max``, the
modes with |m_i| <= ng_max/2 - 1 on every axis without the DC mode.  Weight = multiplicity on the
set, 0 outside; d_obs = sum(weight) is the number of observed real degrees of freedom.  No
self-conjugate point (k and -k the same grid point) is ever in the set.

Real-space kinds (``gaussian_r``, ``poisson``, ``gaussian_rate``; legacy field_level/likelihoods.py
and the r_space branch of field_level/inference.py): the data is a real (n, n, n) field on the
output grid, the model the painted density 1 + delta (``fli.forward.model_field_r``), the cells
independent.  The count kinds use the rate max(N (1 + delta), rate_floor), floor in counts per
cell (design 4.4, 「率の下限」), N the mean count per cell.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

from fli.errors import ConfigError
from fli.ic import ModeTable, hermitize_kz0, int_modes, kz0_mirror

# Relative tolerance of the Hermitian check of the data's m_z = 0 plane: the mock files are
# float32, whose rfftn breaks the symmetry at the 1e-7 relative level (design 4.4; brief).  It is
# relative to max |d| over the whole output-grid field, not over the mode set: data with no power
# inside the set must not fail on round-off.
HERMITIAN_RTOL = 1.0e-5
# The real-space likelihoods of the registry and the noise parameters each can read.  The count
# kinds take the first present of the three, in the priority of fli.params (_NOISE_PRIORITY).
REAL_SPACE_KINDS = ("gaussian_r", "poisson", "gaussian_rate")
COUNT_KINDS = ("poisson", "gaussian_rate")
COUNT_NOISE_PARAMS = ("log_Perr", "log_mean_count", "mean_count")


# ------------------------------------------------------------------------------------------------
# mode set and data (host side)
# ------------------------------------------------------------------------------------------------
class GaussianKData(NamedTuple):
    """Device arrays of the gaussian_k likelihood (a pytree), built once on the host.

    data_k  complex128 (n, n, n // 2 + 1), forward-normalized, 0 outside the mode set
    weight  float64 (n, n, n // 2 + 1), multiplicity * selection
    d_obs   float64 scalar, sum(weight)
    volume  float64 scalar, V [(Mpc/h)^3]"""

    data_k: jax.Array
    weight: jax.Array
    d_obs: jax.Array
    volume: jax.Array


def _integer_cube(table: ModeTable, ng_max: object) -> np.ndarray:
    """|m_i| <= ng_max/2 - 1 on every axis (the cube of an ng_max^3 grid without its own
    Nyquist planes), on the rfftn layout of the table."""
    if isinstance(ng_max, bool) or not isinstance(ng_max, (int, np.integer)):
        raise ConfigError(f"ng_max = {ng_max!r} is not an integer; give an even grid size")
    ng_max = int(ng_max)
    if ng_max <= 0 or ng_max % 2:
        raise ConfigError(
            f"ng_max = {ng_max} is not a positive even grid size; choose an even "
            f"size <= n = {table.n}"
        )
    if ng_max > table.n:
        raise ConfigError(
            f"ng_max = {ng_max} exceeds the output grid n = {table.n}; choose ng_max <= {table.n}"
        )
    h = ng_max // 2 - 1
    mx, my, mz = int_modes(table.n)
    return (np.abs(mx) <= h) & (np.abs(my) <= h) & (mz <= h)


def gaussian_k_weight(
    table: ModeTable, *, kmax: float | None = None, ng_max: int | None = None
) -> np.ndarray:
    """Weight of the gaussian_k mode set on the rfftn layout of the table's grid.

    Exactly one of ``kmax`` [h/Mpc] (set 0 < |k| < kmax, Nyquist planes excluded) or ``ng_max``
    (integer cube |m_i| <= ng_max/2 - 1, DC excluded).  Returns float64 (n, n, n // 2 + 1):
    the multiplicity on the set, 0 outside.  ConfigError if the set is empty or ng_max > n."""
    if (kmax is None) == (ng_max is None):
        raise ConfigError(
            f"give exactly one of kmax (= {kmax!r}) and ng_max (= {ng_max!r}) "
            f"for the gaussian_k mode set"
        )
    if kmax is not None:
        if isinstance(kmax, bool) or not isinstance(kmax, (int, float, np.integer, np.floating)):
            raise ConfigError(f"kmax = {kmax!r} is not a number; give kmax in h/Mpc")
        if not (math.isfinite(float(kmax)) and kmax > 0):
            raise ConfigError(f"kmax = {kmax!r} must be positive and finite (h/Mpc)")
        sel = (table.kmag > 0.0) & (table.kmag < float(kmax)) & ~table.nyquist
        what = f"kmax = {kmax!r}"
        fix = f"raise kmax above the fundamental 2 pi / L = {2.0 * np.pi / table.box:.6g} h/Mpc"
    else:
        sel = _integer_cube(table, ng_max) & (table.kmag > 0.0)
        what = f"ng_max = {ng_max!r}"
        fix = "use ng_max >= 4"
    weight = np.where(sel, table.mult, 0.0).astype(np.float64)
    if not weight.any():
        raise ConfigError(
            f"the gaussian_k mode set of {what} on the n = {table.n} grid is empty; {fix}"
        )
    return weight


def _cut_down_k(big: np.ndarray, n: int) -> np.ndarray:
    """rfftn-layout array of an m^3 grid -> the n^3 grid (m > n), keeping |m_i| < n/2 and
    leaving the Nyquist planes of the n grid at zero.  Forward normalization needs no rescale."""
    h = n // 2
    out = np.zeros((n, n, h + 1), dtype=np.complex128)
    rows = np.r_[0:h, -(h - 1) : 0]  # |m| < n/2 in fftfreq order; index n/2 stays zero
    dst = rows % n
    out[np.ix_(dst, dst, np.arange(h))] = big[np.ix_(rows, rows, np.arange(h))]
    return out


def to_output_grid_k(data: np.ndarray, n: int) -> np.ndarray:
    """Observed field -> complex128 rfftn layout on the n^3 grid, forward-normalized.

    Input: a real (m, m, m) field (transformed with rfftn, norm='forward') or a k-space array
    (m, m, m // 2 + 1) in the same convention.  m > n: keep the modes with |m_i| < n/2 and
    leave the Nyquist planes of the n grid at zero.  m < n: ConfigError.  Any other shape
    (odd m, non-cubic, complex real-space array): ConfigError."""
    d = np.asarray(data)
    shape = d.shape
    m = shape[0] if d.ndim == 3 else -1
    is_real_r = d.ndim == 3 and shape == (m, m, m)
    is_k = d.ndim == 3 and shape == (m, m, m // 2 + 1)
    if not (is_real_r or is_k) or m % 2:
        raise ConfigError(
            f"data has shape {shape}; give a real (m, m, m) field or its rfftn "
            f"layout (m, m, m // 2 + 1) with m even and >= n = {n}"
        )
    if m < n:
        raise ConfigError(
            f"data grid m = {m} is smaller than the output grid n = {n}; use an "
            f"output grid ng_E <= {m}"
        )
    if is_real_r:
        if np.iscomplexobj(d):
            raise ConfigError(
                f"data of shape {shape} is complex; a real-space field must be "
                f"real (or pass the k-space layout (m, m, m // 2 + 1))"
            )
        # float64 before rfftn: np.fft keeps single precision for float32 input
        dk = np.fft.rfftn(d.astype(np.float64), norm="forward")
    else:
        dk = d.astype(np.complex128)
    if m == n:
        return np.array(dk, dtype=np.complex128, copy=True)
    return _cut_down_k(dk, n)


def prepare_gaussian_k(
    data: np.ndarray, table: ModeTable, weight: np.ndarray, *, rtol: float = HERMITIAN_RTOL
) -> GaussianKData:
    """Host side.  The device data of gaussian_k from the observed field.

    data: as :func:`to_output_grid_k`; table: the output grid; weight: from
    :func:`gaussian_k_weight`.  After to_output_grid_k, check that the m_z = 0 plane is
    Hermitian inside the mode set (max |d(k) - conj(d(-k))| over the set <= rtol * max |d| over
    all stored modes of the output-grid field, else ConfigError; an identically zero field
    passes), make it exactly Hermitian (average of the two copies), and set everything outside
    the mode set to 0.  The scale is the whole field so that data with no power inside the set
    do not fail on round-off."""
    weight = np.asarray(weight, dtype=np.float64)
    if weight.shape != table.shape_k:
        raise ConfigError(
            f"weight has shape {weight.shape}; it must have the rfftn layout "
            f"{table.shape_k} of the table (use gaussian_k_weight(table, ...))"
        )
    in_set = weight > 0.0
    if not in_set.any():
        raise ConfigError("weight selects no mode; build it with gaussian_k_weight")
    dk = to_output_grid_k(data, table.n)
    if not np.all(np.isfinite(dk[in_set])):
        raise ConfigError(
            "the data field has non-finite values inside the mode set; check the data file"
        )
    # whole field (see HERMITIAN_RTOL), finite moduli only: a NaN outside the mode set must not
    # turn the check off (max would be NaN and every comparison with it False)
    finite = np.abs(dk)[np.isfinite(dk)]
    scale = float(finite.max()) if finite.size else 0.0
    plane = in_set[..., 0]
    asym = np.abs(dk[..., 0] - np.conj(kz0_mirror(dk)))[plane]
    asym_max = float(asym.max()) if asym.size else 0.0
    if scale > 0.0 and asym_max > rtol * scale:
        raise ConfigError(
            f"the m_z = 0 plane of the data is not Hermitian: max |d(k) - "
            f"conj(d(-k))| = {asym_max:.3g} > rtol * max |d| (whole field) = {rtol * scale:.3g} "
            f"(rtol = {rtol:g}); pass the rfftn of a real field"
        )
    dk = np.where(in_set, hermitize_kz0(dk), 0.0)
    return GaussianKData(
        data_k=jnp.asarray(dk, dtype=jnp.complex128),
        weight=jnp.asarray(weight, dtype=jnp.float64),
        d_obs=jnp.asarray(float(weight.sum()), dtype=jnp.float64),
        volume=jnp.asarray(table.volume, dtype=jnp.float64),
    )


class RealSpaceData(NamedTuple):
    """Device arrays of a real-space likelihood (a pytree), built once on the host.

    data         float64 (n, n, n): the overdensity with its box mean subtracted (gaussian_r)
                 or the counts per cell as given (count kinds)
    cell_volume  float64 scalar, V / n^3 [(Mpc/h)^3]
    n_cells      float64 scalar, n^3
    log_norm     float64 scalar, data-only constant: sum gammaln(d + 1) (poisson), else 0
    rate_floor   float64 scalar, counts per cell (count kinds; unused by gaussian_r)"""

    data: jax.Array
    cell_volume: jax.Array
    n_cells: jax.Array
    log_norm: jax.Array
    rate_floor: jax.Array


def prepare_real_space(
    kind: str, data: np.ndarray, table: ModeTable, rate_floor: float
) -> RealSpaceData:
    """Host side.  The device data of a real-space kind from the observed field.

    data: real (n, n, n) with n = table.n (no regridding: ConfigError for another shape, a
    complex array or non-finite values).  gaussian_r subtracts the box mean (legacy); the count
    kinds keep the counts as they are and refuse negative ones.  rate_floor: counts per cell."""
    if kind not in REAL_SPACE_KINDS:
        raise ConfigError(f"likelihood = {kind!r} is not a real-space kind {REAL_SPACE_KINDS}")
    d = np.asarray(data)
    n = table.n
    if d.shape != (n, n, n) or np.iscomplexobj(d):
        raise ConfigError(
            f"data has shape {d.shape} (dtype {d.dtype}); likelihood = {kind!r} needs the real "
            f"field ({n}, {n}, {n}) of the output grid ng_E = {n} (no regridding)"
        )
    # float64 before any sum: the mock files are float32
    d = d.astype(np.float64)
    if not np.all(np.isfinite(d)):
        raise ConfigError(f"the data field has non-finite values; check the data file ({kind})")
    log_norm = 0.0
    if kind == "gaussian_r":
        d = d - d.mean()
    else:
        if np.any(d < 0.0):
            raise ConfigError(
                f"the data has {int(np.sum(d < 0.0))} negative cells; likelihood = {kind!r} "
                "needs counts >= 0"
            )
        if kind == "poisson":
            log_norm = float(np.sum(special.gammaln(d + 1.0)))
    return RealSpaceData(
        data=jnp.asarray(d, dtype=jnp.float64),
        cell_volume=jnp.asarray(table.volume / n**3, dtype=jnp.float64),
        n_cells=jnp.asarray(float(n**3), dtype=jnp.float64),
        log_norm=jnp.asarray(log_norm, dtype=jnp.float64),
        rate_floor=jnp.asarray(rate_floor, dtype=jnp.float64),
    )


# ------------------------------------------------------------------------------------------------
# log densities (pure, jit / grad / vmap compatible)
# ------------------------------------------------------------------------------------------------
def gaussian_k_loglike(
    model_k: jax.Array, data: GaussianKData, log_Perr: jax.Array
) -> tuple[jax.Array, dict]:
    """Normalized log density of the data given the model field.

    model_k: (n, n, n // 2 + 1) complex, rfftn layout of the output grid, forward-normalized;
    values outside the mode set are ignored (also non-finite ones).  log_Perr: scalar.
        ln L = -1/2 sum_k weight_k |d_k - m_k|^2 V / Perr - 1/2 d_obs ln(pi Perr / V)
    with Perr = exp(log_Perr): the real and the imaginary part of every independent mode are
    N(0, Perr / (2 V)).  Returns (ln L, {"chi2": sum_k weight_k |d_k - m_k|^2 V / Perr}), both
    float64 scalars.  Sums in float64."""
    log_Perr = jnp.asarray(log_Perr, dtype=jnp.float64)
    model_k = jnp.asarray(model_k).astype(jnp.complex128)
    # select before squaring, so that values outside the set reach neither value nor gradient
    r = jnp.where(data.weight > 0.0, data.data_k - model_k, 0.0)
    ssq = jnp.sum(data.weight * (r.real**2 + r.imag**2))
    chi2 = ssq * data.volume * jnp.exp(-log_Perr)
    norm = data.d_obs * (jnp.log(jnp.pi) + log_Perr - jnp.log(data.volume))
    return -0.5 * chi2 - 0.5 * norm, {"chi2": chi2}


def gaussian_r_loglike(
    model_r: jax.Array, data: RealSpaceData, log_Perr: jax.Array
) -> tuple[jax.Array, dict]:
    """Normalized log density of the overdensity data, independent cells.

    model_r: (n, n, n) real, the painted density 1 + delta.  sigma^2 = Perr n^3 / V (white
    noise of power Perr = exp(log_Perr)).  ln L = sum_cells ln N(d; model_r - 1, sigma^2).
    Returns (ln L, {"chi2": sum (d - delta)^2 / sigma^2})."""
    log_sigma2 = jnp.asarray(log_Perr, dtype=jnp.float64) - jnp.log(data.cell_volume)
    r = data.data - (model_r - 1.0)
    chi2 = jnp.sum(r * r) * jnp.exp(-log_sigma2)
    return -0.5 * chi2 - 0.5 * data.n_cells * (jnp.log(2.0 * jnp.pi) + log_sigma2), {"chi2": chi2}


def mean_count(values: Mapping[str, jax.Array], cell_volume: jax.Array) -> jax.Array:
    """Mean count per cell N from the first present noise parameter of COUNT_NOISE_PARAMS:
    cell_volume exp(-log_Perr) (legacy mean_count_from_log_perr), exp(log_mean_count), or
    mean_count itself."""
    if "log_Perr" in values:
        return cell_volume * jnp.exp(-values["log_Perr"])
    if "log_mean_count" in values:
        return jnp.exp(values["log_mean_count"])
    if "mean_count" in values:
        return jnp.asarray(values["mean_count"])
    raise ConfigError(f"values have none of {COUNT_NOISE_PARAMS}; a count likelihood needs one")


def count_rate(model_r: jax.Array, N: jax.Array, rate_floor: jax.Array) -> jax.Array:
    """Expected counts per cell, max(N model_r, rate_floor), model_r = 1 + delta (legacy
    count_rate_from_overdensity).  The floor acts on the rate, in counts per cell."""
    return jnp.maximum(N * model_r, rate_floor)


def _floor_fraction(rate: jax.Array, data: RealSpaceData) -> jax.Array:
    # legacy poisson_rate_floor_fraction / gaussian_rate_floor_fraction
    return jnp.mean((rate <= data.rate_floor).astype(jnp.float64))


def poisson_loglike(
    model_r: jax.Array, data: RealSpaceData, N: jax.Array
) -> tuple[jax.Array, dict]:
    """ln L = sum (d ln rate - rate) - sum gammaln(d + 1), rate = count_rate(model_r, N, floor).
    Returns (ln L, {"rate_floor_fraction": fraction of cells with rate <= floor})."""
    rate = count_rate(model_r, N, data.rate_floor)
    lnl = jnp.sum(data.data * jnp.log(rate) - rate) - data.log_norm
    return lnl, {"rate_floor_fraction": _floor_fraction(rate, data)}


def gaussian_rate_loglike(
    model_r: jax.Array, data: RealSpaceData, N: jax.Array
) -> tuple[jax.Array, dict]:
    """ln L = -1/2 sum ((d - rate)^2 / rate + ln(2 pi rate)): Gaussian of mean and variance
    rate = count_rate(model_r, N, floor).  Returns (ln L, {"rate_floor_fraction": ...})."""
    rate = count_rate(model_r, N, data.rate_floor)
    lnl = -0.5 * jnp.sum((data.data - rate) ** 2 / rate + jnp.log(2.0 * jnp.pi * rate))
    return lnl, {"rate_floor_fraction": _floor_fraction(rate, data)}


# ------------------------------------------------------------------------------------------------
# registry (design 3.4 item 8)
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LikelihoodKind:
    """A likelihood addressed by name.

    name          registry key
    space         "k" | "r": which model output it consumes
    noise_params  parameter names it reads from ``values``
    loglike       (model field, data pytree, parameter values) -> (ln L, aux dict)"""

    name: str
    space: str
    noise_params: tuple[str, ...]
    loglike: Callable[[jax.Array, Any, Mapping[str, jax.Array]], tuple[jax.Array, dict]]


# The registry is the one module-level table of fli.likelihoods; it holds kinds, never arrays.
_REGISTRY: dict[str, LikelihoodKind] = {}


def register(kind: LikelihoodKind) -> None:
    """Add a likelihood kind.  ConfigError on a duplicate name."""
    if kind.name in _REGISTRY:
        raise ConfigError(f"likelihood {kind.name!r} is already registered; choose another name")
    _REGISTRY[kind.name] = kind


def get(name: str) -> LikelihoodKind:
    """The registered kind of that name.  ConfigError that lists the registered names."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ConfigError(
            f"likelihood = {name!r} is not registered; choose one of {sorted(_REGISTRY)}"
        ) from None


def _gaussian_k_from_values(
    model_k: jax.Array, data: GaussianKData, values: Mapping[str, jax.Array]
) -> tuple[jax.Array, dict]:
    """gaussian_k_loglike with log_Perr read from the parameter values."""
    return gaussian_k_loglike(model_k, data, values["log_Perr"])


register(
    LikelihoodKind(
        name="gaussian_k", space="k", noise_params=("log_Perr",), loglike=_gaussian_k_from_values
    )
)


def _gaussian_r_from_values(model_r, data, values):
    return gaussian_r_loglike(model_r, data, values["log_Perr"])


def _poisson_from_values(model_r, data, values):
    return poisson_loglike(model_r, data, mean_count(values, data.cell_volume))


def _gaussian_rate_from_values(model_r, data, values):
    return gaussian_rate_loglike(model_r, data, mean_count(values, data.cell_volume))


register(LikelihoodKind("gaussian_r", "r", ("log_Perr",), _gaussian_r_from_values))
register(LikelihoodKind("poisson", "r", COUNT_NOISE_PARAMS, _poisson_from_values))
register(LikelihoodKind("gaussian_rate", "r", COUNT_NOISE_PARAMS, _gaussian_rate_from_values))
