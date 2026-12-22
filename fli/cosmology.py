"""Cosmology layer: the linear power spectrum table, the amplitude A and the growth rate f.

Design: notes/refactor_design_ja.md 4.4 (last bullets: the linear P(k) comes from the legacy
`Pk_Provider`, i.e. cosmopower-jax, or from a file).  The rules reproduce the legacy numpyro
model (field_level/inference.py, `model`: the cosmology block and the growth rate):

- pk = "cosmo": the table is `Pk_Provider.pk_lin_table([ob, oc, hubble, ns, ln1010As, z])`
  (k in h/Mpc, P in (Mpc/h)^3); sigma8 for A = 1 is `sigmaR` of the z = 0 table.  A is either
  primary (sigma8 = A * sigma8_unit) or derived from a primary sigma8 (A = sigma8 / sigma8_unit).
- pk = "file": an (N, 2) table read once; A is primary; there is no sigma8.
- growth_f: primary, the legacy fitting formula of Omega_m = (ob + oc) / hubble^2, or 0 without
  RSD.

`build_cosmology` is host code (reads the file, builds the emulator).  `evaluate` and `sigma8` are
pure functions of explicit arguments, jit- and grad-compatible.  When no cosmological parameter is
sampled ("static"), the tables are computed once on the host and travel in `CosmoArrays`; the
emulator is then never called inside the log density.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from jax import jit

from fli.config import ConfigError, RunConfig, UnsupportedError
from fli.params import ParamSet

__all__ = [
    "CosmologySetup",
    "CosmoArrays",
    "Pk_Provider",
    "build_cosmology",
    "evaluate",
    "growth_f_fitting",
    "sigma8",
]

# Parameters the emulator reads, in the order of Pk_Provider.pk_lin_table (omega_b, omega_c,
# hubble, ns, ln1010As, z).
EMULATOR_PARAMS = ("ob", "oc", "hubble", "ns", "ln1010As")
# Emulator inputs that may be sampled; ln1010As is always fixed (fli.config.FIXED_ONLY).
SAMPLEABLE_COSMO = ("ob", "oc", "hubble", "ns")
# sigma8 is defined by the z = 0 linear power (legacy: the last emulator input set to 0.0).
SIGMA8_REDSHIFT = 0.0
# Growth rate of a real-space model (legacy: growth_f = 0.0 when 'rsd' is not in model_name).
NO_RSD_GROWTH_F = 0.0


# --- Emulator and growth rate ---
@jit
def growth_f_fitting(z, OM0):
    a = 1.0 / (1 + z)
    a3 = a * a * a
    Ea = OM0 / a3 + (1.0 - OM0)
    OM_a = OM0 / a3 / Ea
    return OM_a ** (5.0 / 9.0)


class Pk_Provider:
    """Small helper to supply [k, P(k)] in physical h/Mpc units for Base_Forward.linear_modes."""

    def __init__(self):
        from cosmopower_jax.cosmopower_jax import CosmoPowerJAX as CPJ

        self.cp = CPJ(probe="mpk_lin")

    @partial(jit, static_argnames=("self",))
    def pk_lin_table(self, cosmo_params):
        ### cosmo_params = omega_b, omega_c, hubble, ns, ln1010As, z
        x = jnp.asarray(cosmo_params)
        hubble = x[2]
        # Emulated modes are in 1/Mpc. Convert to h/Mpc.
        k_emu = self.cp.modes
        P_emu = self.cp.predict(x)
        k = k_emu / hubble
        P = P_emu * hubble**3
        return jnp.stack([k, P], axis=0).T  # shape (N, 2)

    @partial(jit, static_argnames=("self",))
    def pow_Pk(self, k, norm=2e4, n_pow=-2.5):
        return norm * (k / 0.1) ** n_pow

    @partial(jit, static_argnames=("self", "R", "integral_type"))
    def sigmaR(self, pk_lin, R=8.0, integral_type="trap"):
        if integral_type == "trap":
            x = pk_lin[:, 0] * R
            wk = 3.0 * (jnp.sin(x) / x / x - jnp.cos(x) / x) / x
            sigma8 = jnp.sqrt(
                jsp.integrate.trapezoid(
                    pk_lin[:, 0] ** 3 * pk_lin[:, 1] * wk**2 / (2.0 * jnp.pi**2),
                    jnp.log(pk_lin[:, 0]),
                )
            )
        return sigma8


@dataclass(frozen=True)
class CosmologySetup:
    """Static, host-side description of the cosmology of a posterior.

    pk        "cosmo" | "file"
    redshift  redshift of the linear power table
    provider  `Pk_Provider` (this module) for pk == "cosmo", else None
    static    True when the linear power does not depend on a sampled variable
    """

    pk: str
    redshift: float
    provider: Any | None
    static: bool


class CosmoArrays(NamedTuple):
    """Device arrays of the cosmology (a pytree); None where not used.

    pk_table     float64 (N, 2) [k (h/Mpc), P ((Mpc/h)^3)] at the redshift (static case)
    sigma8_unit  float64 scalar, sigma8(z = 0) for A = 1 (static case with pk == "cosmo")
    """

    pk_table: jax.Array | None
    sigma8_unit: jax.Array | None


def _emulator_input(primary: Mapping[str, Any], redshift: float) -> jax.Array:
    """(6,) float64 input of Pk_Provider.pk_lin_table."""
    return jnp.stack(
        [jnp.asarray(primary[name], dtype=jnp.float64) for name in EMULATOR_PARAMS]
        + [jnp.asarray(redshift, dtype=jnp.float64)]
    )


def _load_table(path: str) -> np.ndarray:
    """The (N, 2) float64 table of model.pk_file; ConfigError for another shape or values."""
    table = np.asarray(np.load(path), dtype=np.float64)
    if table.ndim != 2 or table.shape[1] != 2 or table.shape[0] < 2:
        raise ConfigError(
            f"model.pk_file = {path!r} holds an array of shape {table.shape}; give an (N, 2) "
            "table of [k (h/Mpc), P ((Mpc/h)^3)]"
        )
    k, p = table[:, 0], table[:, 1]
    if not (np.all(np.isfinite(table)) and np.all(np.diff(k) > 0.0) and np.all(p >= 0.0)):
        raise ConfigError(
            f"model.pk_file = {path!r}: the table needs finite values, strictly increasing k "
            "and non-negative P"
        )
    return table


def build_cosmology(cfg: RunConfig, pset: ParamSet) -> tuple[CosmologySetup, CosmoArrays]:
    """Host side.  The static cosmology description and its device arrays.

    pk == "file": the table of `cfg.model.pk_file` (always static).  pk == "cosmo": a new
    `Pk_Provider`; if none of ob, oc, hubble, ns is sampled, the table at the redshift and
    sigma8_unit are computed here from the fixed values of `pset`.
    """
    redshift = cfg.data.redshift
    if pset.pk == "file":
        table = _load_table(cfg.model.pk_file)
        setup = CosmologySetup(pk="file", redshift=redshift, provider=None, static=True)
        return setup, CosmoArrays(pk_table=jnp.asarray(table), sigma8_unit=None)
    # Pk_Provider loads cosmopower-jax on construction, so only models that use it pay for it.
    provider = Pk_Provider()
    static = not any(name in pset.names for name in SAMPLEABLE_COSMO)
    setup = CosmologySetup(pk="cosmo", redshift=redshift, provider=provider, static=static)
    if not static:
        return setup, CosmoArrays(pk_table=None, sigma8_unit=None)
    fixed = dict(pset.fixed)
    pk_table = provider.pk_lin_table(_emulator_input(fixed, redshift))
    sigma8_unit = provider.sigmaR(provider.pk_lin_table(_emulator_input(fixed, SIGMA8_REDSHIFT)))
    return setup, CosmoArrays(pk_table=pk_table, sigma8_unit=sigma8_unit)


def _sigma8_unit(setup: CosmologySetup, arrays: CosmoArrays, primary: Mapping[str, Any]):
    """sigma8(z = 0) for A = 1 (pk == "cosmo" only)."""
    if setup.static:
        return arrays.sigma8_unit
    table_z0 = setup.provider.pk_lin_table(_emulator_input(primary, SIGMA8_REDSHIFT))
    return setup.provider.sigmaR(table_z0)


def _growth_f(setup: CosmologySetup, pset: ParamSet, primary: Mapping[str, Any]) -> jax.Array:
    if pset.growth_f == "primary":
        return jnp.asarray(primary["growth_f"], dtype=jnp.float64)
    if pset.growth_f == "from_om":
        om = (primary["ob"] + primary["oc"]) / primary["hubble"] ** 2
        return jnp.asarray(growth_f_fitting(setup.redshift, om), dtype=jnp.float64)
    return jnp.asarray(NO_RSD_GROWTH_F, dtype=jnp.float64)


def evaluate(
    setup: CosmologySetup, arrays: CosmoArrays, pset: ParamSet, primary: Mapping[str, jax.Array]
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(pk_table, A, growth_f).  Pure; jit / grad compatible.

    primary: every sampled and fixed non-pair parameter (constrained values, scalars).
    pk_table: float64 (N, 2) [k (h/Mpc), P ((Mpc/h)^3)] at the redshift (the emulator is called
    only when the cosmology is not static).  A: float64 scalar (primary, or sigma8 / sigma8_unit).
    growth_f: float64 scalar (primary, fitting formula of Omega_m, or 0 without RSD).
    """
    if setup.static:
        pk_table = arrays.pk_table
    else:
        pk_table = setup.provider.pk_lin_table(_emulator_input(primary, setup.redshift))
    if pset.amplitude == "sigma8":
        A = primary["sigma8"] / _sigma8_unit(setup, arrays, primary)
    else:
        A = primary["A"]
    return pk_table, jnp.asarray(A, dtype=jnp.float64), _growth_f(setup, pset, primary)


def sigma8(
    setup: CosmologySetup,
    arrays: CosmoArrays,
    pset: ParamSet,
    primary: Mapping[str, jax.Array],
    A: jax.Array,
) -> jax.Array:
    """Derived sigma8 = A * sigma8_unit (float64 scalar).  pk == "cosmo" only.

    UnsupportedError for pk == "file": the table carries no z = 0 normalization.
    """
    if setup.pk != "cosmo":
        raise UnsupportedError(
            f"model.pk = {setup.pk!r}: sigma8 needs the emulator (pk = 'cosmo'); a power "
            "spectrum file has no z = 0 normalization"
        )
    return A * _sigma8_unit(setup, arrays, primary)
