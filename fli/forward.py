"""Forward model: white noise -> linear field -> model field on the output grid.

Design: notes/refactor_design_ja.md 4.3 (linear field on the linear band) and 4.4 (PT_field
`LPTForward`, operator coefficients, counterterms, damping).  Fourier conventions: `fli.ic`.

The model is PT_field's `LPTForward` (1LPT, matter, Lagrangian bias), a static pytree built once
outside jit.  The operator coefficients reproduce the legacy model (field_level/inference.py,
`model`: `coefficients` of the LPT branch and the counterterms of `_get_final_field_const_kmu`):
`one` -> 1 for a matter model, `delta` -> b1 + (c0 + c2 mu^2 + c4 mu^4) k^2, `delta2` -> b2 / 2,
`G2` -> bG2, all with the PLAIN coefficients (b1, b2, bG2 = scaled / A^power, fli.params);
mu = k_z / |k| (line of sight z).  Bias orders 1 (K-lin) and 2 (K-quad) are implemented; the
third-order operators would join OPERATORS_BY_BIAS_ORDER and `operator_coefficients`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import PT_field
from PT_field import Grid, LPTConfig, LPTForward, linear_field, mode_factor

from fli.config import ConfigError, ModelConfig, RunConfig, UnsupportedError
from fli.ic import ModeTable, w_to_gauss

__all__ = [
    "OPERATORS_BY_BIAS_ORDER",
    "DAMPING_NAMES",
    "lpt_config",
    "build_forward",
    "operator_coefficients",
    "damping_factor",
    "linear_delta_k",
    "model_field_k",
    "model_field_r",
]

# Operators of the LPT model at each bias order (design 4.4); bias order 3 is not implemented.
OPERATORS_BY_BIAS_ORDER = {1: ("one", "delta"), 2: ("one", "delta", "delta2", "G2")}
# Legacy coefficient of delta2 (field_level/inference.py, `coefficients`: 'delta2': 0.5 * b2).
_DELTA2_FACTOR = 0.5
# Damping parameters (legacy Sigma2, Sigma2_mu2, Sigma2_mu4), in the order of their mu power.
DAMPING_NAMES = ("Sigma2", "Sigma2_mu2", "Sigma2_mu4")
# Line of sight of every model (fli.ic convention 4).
LOS = "z"
# Value of an absent damping parameter: exp(0) = 1, no damping (legacy: the factor is applied
# only for the names given in the configuration).
_NO_DAMPING = 0.0
# The only precision policy implemented so far (design 4.5; "f32mixed" comes later).
_SUPPORTED_DTYPE = "f64"


def _check_supported(cfg: RunConfig) -> None:
    """UnsupportedError for every model setting that fli does not implement yet."""
    model = cfg.model
    if model.forward != "lpt":
        raise UnsupportedError(
            f"model.forward = {model.forward!r}: only the LPT forward model is implemented; "
            "use forward = 'lpt'"
        )
    if model.lpt_order != 1:
        raise UnsupportedError(
            f"model.lpt_order = {model.lpt_order!r}: only 1LPT is implemented; use lpt_order = 1"
        )
    if not model.matter:
        raise UnsupportedError(
            f"model.matter = {model.matter!r}: only matter models (operator 'one' with "
            "coefficient 1) are implemented; use matter = true"
        )
    if model.include_G2_zz:
        raise UnsupportedError(
            f"model.include_G2_zz = {model.include_G2_zz!r}: the Route A G2_zz operator is not "
            "implemented in fli; use include_G2_zz = false"
        )
    if model.bias_order not in OPERATORS_BY_BIAS_ORDER:
        raise UnsupportedError(
            f"model.bias_order = {model.bias_order!r}: only bias orders "
            f"{tuple(OPERATORS_BY_BIAS_ORDER)} are implemented; use 1 (K-lin) or 2 (K-quad)"
        )
    if cfg.numerics.dtype != _SUPPORTED_DTYPE:
        raise UnsupportedError(
            f"numerics.dtype = {cfg.numerics.dtype!r}: only float64 is implemented; "
            f"use dtype = {_SUPPORTED_DTYPE!r}"
        )


def lpt_config(cfg: RunConfig) -> LPTConfig:
    """The PT_field LPTConfig of a run.  UnsupportedError for a model fli cannot evaluate:
    forward != "lpt", lpt_order != 1, not matter, include_G2_zz, bias_order not 1 or 2,
    dtype != f64.  (The ng_L rule of the product operators is checked by `build_forward`.)
    """
    _check_supported(cfg)
    model, grid = cfg.model, cfg.grid
    # shift_terms="none": the legacy model drops the second-order RSD shift operator (G2_zz)
    # unless include_G2_zz is set (also in K-quad), while PT_field's default "auto" would add its
    # counterpart (1.psi2n) at bias order 2.  Pinned so that the operator set is exactly
    # `operators`.
    return LPTConfig(
        boxsize=cfg.data.box,
        ng=grid.ng,
        ng_L=grid.ng_L,
        ng_E=grid.ng_E,
        lpt_order=1,
        bias_order=model.bias_order,
        rsd=model.rsd,
        window=model.window,
        interlace=model.interlace,
        operators=OPERATORS_BY_BIAS_ORDER[model.bias_order],
        cutoff_shape=model.linear_band,
        shift_terms="none",
    )


def build_forward(cfg: RunConfig) -> LPTForward:
    """Host side.  The PT_field model of `cfg` (a static pytree, built once outside jit).

    ConfigError naming grid.ng_L when the lattice is too small for the product operators
    (delta2, G2 need ng_L >= 1.5 ng: PT_field's rule, its message is kept)."""
    lc = lpt_config(cfg)
    try:
        return LPTForward(lc)
    except ValueError as err:
        if "ng_L" not in str(err):
            raise
        raise ConfigError(
            f"grid.ng_L = {cfg.grid.ng_L!r}: the particle lattice is too small for the "
            f"operators {lc.operators} (PT_field: {err}); use ng_L >= 1.5 ng, even"
        ) from err


def operator_coefficients(
    grid_out: Grid, values: Mapping[str, jax.Array], bias_order: int
) -> dict[str, Any]:
    """Coefficients of the operators of `OPERATORS_BY_BIAS_ORDER[bias_order]` for `combine`.

    grid_out: the model's output grid (`model.setup.grid_out`).  values: b1 (plain), c0, c2, c4,
    and at bias order 2 the plain b2, bG2.
    Returns {"one": 1.0, "delta": KField} (+ {"delta2": b2 / 2, "G2": bG2}, scalars summed with
    `one` before painting); the delta coefficient is the real k-space factor
    b1 + (c0 + c2 mu^2 + c4 mu^4) k^2 (k in h/Mpc, mu = k_z / |k|, 0 at k = 0) on the rfftn
    layout of grid_out, Nyquist planes zero (PT_field.mode_factor).
    """
    if bias_order not in OPERATORS_BY_BIAS_ORDER:
        raise UnsupportedError(
            f"model.bias_order = {bias_order!r}: only bias orders "
            f"{tuple(OPERATORS_BY_BIAS_ORDER)} are implemented"
        )
    b1, c0, c2, c4 = (values[name] for name in ("b1", "c0", "c2", "c4"))

    def delta_factor(k, mu):
        # mode_factor passes |mu|; only even powers enter, so the sign of mu is irrelevant.
        return b1 + (c0 + c2 * mu**2 + c4 * mu**4) * k**2

    coeffs = _scalar_coefficients(values, bias_order)
    coeffs["delta"] = mode_factor(grid_out, delta_factor, los=LOS)
    return coeffs


def _scalar_coefficients(values: Mapping[str, jax.Array], bias_order: int) -> dict[str, Any]:
    """The coefficients without counterterms: one 1, delta b1 (+ delta2 b2 / 2, G2 bG2)."""
    coeffs = {"one": 1.0, "delta": values["b1"]}
    if bias_order >= 2:
        coeffs["delta2"] = _DELTA2_FACTOR * values["b2"]
        coeffs["G2"] = values["bG2"]
    return coeffs


def damping_factor(
    grid_out: Grid, values: Mapping[str, jax.Array], damping: tuple[str, ...]
) -> jax.Array:
    """exp(-k^2 (Sigma2 + Sigma2_mu2 mu^2 + Sigma2_mu4 mu^4) / 2) on the rfftn layout of
    grid_out, complex (zero imaginary part), 1 at DC, 0 on the Nyquist planes.

    Only the names in `damping` are read from `values`; an absent one counts as 0.  This is
    the legacy factor (field_level/inference.py, k-space branch): exp(-Sigma2_mu4 kz^4 / k^2 / 2)
    = exp(-Sigma2_mu4 k^2 mu^4 / 2) (1 at k = 0 in both forms), exp(-Sigma2_mu2 kz^2 / 2) =
    exp(-Sigma2_mu2 k^2 mu^2 / 2) and exp(-Sigma2 (kx^2 + ky^2 + kz^2) / 2) = exp(-Sigma2 k^2 / 2):
    the same function of (k, mu), as one exponential.
    """
    s0, s2, s4 = (values[name] if name in damping else _NO_DAMPING for name in DAMPING_NAMES)

    def factor(k, mu):
        return jnp.exp(-0.5 * k**2 * (s0 + s2 * mu**2 + s4 * mu**4))

    return mode_factor(grid_out, factor, los=LOS).data


def linear_delta_k(model: LPTForward, pk_table: jax.Array, A: jax.Array, w: jax.Array) -> jax.Array:
    """A * delta_lin on the model's linear band.

    pk_table: (N, 2) [k (h/Mpc), P ((Mpc/h)^3)].  A: scalar.  w: (ng, ng, ng) real, unit white
    noise on the linear grid.  Returns complex (ng, ng, ng // 2 + 1), forward-normalized,
    <|delta_k|^2> = A^2 P(k) / V on the band, 0 outside (DC and Nyquist planes included).
    """
    gauss_k = w_to_gauss(model.setup.grid_lin, w)
    return A * linear_field(model.linear_band, pk_table, gauss_k).data


def model_field_k(
    model: LPTForward,
    cfg_model: ModelConfig,
    damping: tuple[str, ...],
    pk_table: jax.Array,
    values: Mapping[str, jax.Array],
    w: jax.Array,
) -> jax.Array:
    """Model field on the output grid: complex (ng_E, ng_E, ng_E // 2 + 1), forward-normalized,
    DC = 0.  values: A, growth_f, b1, c0, c2, c4 (+ b2, bG2 at bias order 2) and the Sigma2*
    names in `damping`.

    w: (ng, ng, ng) real, unit white noise.  The operators are summed before painting
    (`combine`); growth_f is passed only to a redshift-space model.  Pure; jit / grad
    compatible with `model` static.
    """
    grid_out = model.setup.grid_out
    delta_k = linear_delta_k(model, pk_table, values["A"], w)
    coeffs = operator_coefficients(grid_out, values, cfg_model.bias_order)
    rsd_kw = {"growth_f": values["growth_f"]} if cfg_model.rsd else {}
    field_k = model.combine(delta_k, coeffs, **rsd_kw).data
    if damping:
        field_k = field_k * damping_factor(grid_out, values, damping)
    return field_k


def model_field_r(
    model: LPTForward,
    cfg_model: ModelConfig,
    pk_table: jax.Array,
    values: Mapping[str, jax.Array],
    w: jax.Array,
    table: ModeTable,
    *,
    counterterms: bool = True,
) -> jax.Array:
    """The painted model density in real space: (ng_E, ng_E, ng_E) real, mean 1 (1 + delta), with
    the assignment window in it (legacy `lpt_assigned_field`).  `table`: `fli.ic.mode_table(ng_E,
    box)` arrays for the counterterm (kmag, mu on the whole rfftn layout).

    Scalar coefficients as `operator_coefficients` (one 1, delta b1, delta2 b2 / 2, G2 bG2),
    summed before painting.  The counterterm (c0 + c2 mu^2 + c4 mu^4) k^2 multiplies the
    painted delta row in k space on the WHOLE rfftn layout, Nyquist planes included, with plain
    jnp.fft transforms: the legacy `combine_lpt_assigned_fields` (PT_field's rfft and mode_factor
    would zero the Nyquist planes).  counterterms: static switch; False skips the extra row and
    its two FFTs (the caller passes False when c0, c2, c4 are all fixed at 0).  No damping in
    real space (legacy: k space only).  One `prepare` serves both outputs.
    """
    delta_k = linear_delta_k(model, pk_table, values["A"], w)
    state = model.prepare(delta_k, values["growth_f"] if cfg_model.rsd else None)
    coeffs = _scalar_coefficients(values, cfg_model.bias_order)
    field_r = PT_field.combine(state, coeffs, output="r").data
    if not counterterms:
        return field_r
    row = PT_field.fields(state, keys=["delta"], output="r").data[0]
    k2 = jnp.asarray(table.kmag) ** 2
    mu2 = jnp.asarray(table.mu) ** 2
    ct = (values["c0"] + values["c2"] * mu2 + values["c4"] * mu2 * mu2) * k2
    shape = row.shape
    ct_row = jnp.fft.irfftn(ct * jnp.fft.rfftn(row, norm="forward"), s=shape, norm="forward")
    return field_r + ct_row
