"""The canonical log posterior density ln p(theta_u, w) of a run (design 5.1, first bullet).

    ln p(theta_u, w) = log_like + log_prior + log_jacobian + log_prior_ic
    log_prior_ic     = -1/2 sum w^2 - 1/2 ng^3 ln(2 pi)        (normalized N(0, 1) white noise)

theta_u: (n_theta,) real, the unconstrained sampled parameters in the order of
`ParamSet.names`.  w: (ng, ng, ng) real, the white noise of the linear grid (`fli.ic`).

Order of evaluation: `params.constrain` -> primary parameters -> `cosmology.evaluate` (power
table, A, growth_f) -> `params.resolve` -> the model field of the likelihood's space
(`forward.model_field_k` for "k", `forward.model_field_r` for "r") -> the likelihood.

`Posterior` is the static, host-side description (it may be a static jit argument: it hashes by
identity); every array travels in `PosteriorData`.  No file I/O here: the observed field is
passed to `prepare_data` as an array.  Implemented: bias order 1 and 2 with gaussian_k, and the
real-space kinds (gaussian_r, poisson, gaussian_rate) on the assigned field.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from fli import cosmology, forward, likelihoods, params
from fli.config import ConfigError, RunConfig, UnsupportedError
from fli.cosmology import CosmoArrays, CosmologySetup
from fli.ic import ModeTable, mode_table
from fli.likelihoods import LikelihoodKind
from fli.params import ParamSet

__all__ = [
    "PART_NAMES",
    "Posterior",
    "PosteriorData",
    "build_posterior",
    "prepare_data",
    "parameter_values",
    "log_density_parts",
    "logp_canonical",
]

# The four terms of the canonical density (design 5.1); their sum is logp_canonical.  The
# independent "same target" test (design 9.1) reads these keys.
PART_NAMES = ("log_like", "log_prior", "log_jacobian", "log_prior_ic")
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
# Counterterm coefficients of the delta operator (fli.forward).
_COUNTERTERMS = ("c0", "c2", "c4")


@dataclass(frozen=True, eq=False)
class Posterior:
    """Static description of one posterior (host side).

    cfg         the run configuration
    pset        parameter structure (fli.params)
    cosmo       static cosmology (fli.cosmology)
    model       PT_field LPTForward (static pytree)
    likelihood  the registered likelihood kind
    table       ModeTable of the output grid (ng_E, box)
    """

    cfg: RunConfig
    pset: ParamSet
    cosmo: CosmologySetup
    model: Any
    likelihood: LikelihoodKind
    table: ModeTable

    @property
    def n_theta(self) -> int:
        """Length of theta_u."""
        return self.pset.n_theta

    @property
    def ng(self) -> int:
        """Size of the linear grid: w has shape (ng, ng, ng)."""
        return self.cfg.grid.ng

    @property
    def dim(self) -> int:
        """Dimension of the canonical coordinates (theta_u, w): n_theta + ng^3."""
        return self.n_theta + self.ng**3


class PosteriorData(NamedTuple):
    """Device arrays passed explicitly to the jitted functions (a pytree).

    like   the likelihood's data pytree (GaussianKData for gaussian_k)
    cosmo  CosmoArrays of the cosmology
    """

    like: Any
    cosmo: CosmoArrays


def _check_supported(cfg: RunConfig) -> None:
    """UnsupportedError / ConfigError for the run settings fli does not implement or the legacy
    model refuses (before any build)."""
    lik = cfg.likelihood
    if cfg.ic.mode == "fixed":
        raise UnsupportedError(
            f"ic.mode = {cfg.ic.mode!r}: a fixed IC is not implemented yet; use ic.mode = 'sampled'"
        )
    if likelihoods.get(lik.kind).space == "k":
        if lik.assigned_field:
            raise UnsupportedError(
                f"likelihood.assigned_field = {lik.assigned_field!r}: the assigned real-space "
                "field is not compatible with gaussian_k (legacy: r_space only); set it to false"
            )
        return
    if not lik.assigned_field:
        raise UnsupportedError(
            f"likelihood.assigned_field = {lik.assigned_field!r} with likelihood.kind = "
            f"{lik.kind!r}: the real-space likelihood on a deconvolved field is not implemented; "
            "use gaussian_k with ng_max for the Gaussian case"
        )
    if lik.ng_max != cfg.grid.ng_E:
        raise ConfigError(
            f"likelihood.ng_max = {lik.ng_max!r}: the assigned field lives on the output grid, "
            f"so ng_max must equal grid.ng_E = {cfg.grid.ng_E} (legacy lpt_assigned_field rule)"
        )
    damping = [p.name for p in cfg.params if p.name in forward.DAMPING_NAMES]
    if damping:
        raise ConfigError(
            f"params {damping}: the damping applies in k space only (legacy), not to a "
            f"real-space likelihood ({lik.kind!r}); remove them"
        )


def _has_counterterms(pset: ParamSet) -> bool:
    """False when c0, c2, c4 are all fixed at 0: the real-space field then skips its
    counterterm row (a static decision from the ParamSet)."""
    fixed = dict(pset.fixed)
    return any(fixed.get(name) != 0.0 for name in _COUNTERTERMS)


def build_posterior(cfg: RunConfig) -> tuple[Posterior, CosmoArrays]:
    """Host side.  The posterior of `cfg` and the device arrays of its cosmology.

    UnsupportedError for ic.mode "fixed", gaussian_k with assigned_field, a real-space kind
    without assigned_field, and every model setting `forward.lpt_config` rejects; ConfigError
    for a real-space kind with ng_max != ng_E or with Sigma2* parameters, and from the
    parameter rules.
    """
    _check_supported(cfg)
    model = forward.build_forward(cfg)
    pset = params.build_param_set(cfg)
    cosmo_setup, cosmo_arrays = cosmology.build_cosmology(cfg, pset)
    post = Posterior(
        cfg=cfg,
        pset=pset,
        cosmo=cosmo_setup,
        model=model,
        likelihood=likelihoods.get(cfg.likelihood.kind),
        table=mode_table(cfg.grid.ng_E, cfg.data.box),
    )
    return post, cosmo_arrays


def _prepare_gaussian_k(post: Posterior, observed: np.ndarray) -> likelihoods.GaussianKData:
    lik = post.cfg.likelihood
    weight = likelihoods.gaussian_k_weight(post.table, kmax=lik.kmax, ng_max=lik.ng_max)
    return likelihoods.prepare_gaussian_k(observed, post.table, weight)


def _prepare_real_space(post: Posterior, observed: np.ndarray) -> likelihoods.RealSpaceData:
    lik = post.cfg.likelihood
    return likelihoods.prepare_real_space(lik.kind, observed, post.table, lik.rate_floor)


# Host-side data preparation of each implemented likelihood kind.
_PREPARE: dict[str, Callable[[Posterior, np.ndarray], Any]] = {
    "gaussian_k": _prepare_gaussian_k,
    **{kind: _prepare_real_space for kind in likelihoods.REAL_SPACE_KINDS},
}


def prepare_data(post: Posterior, cosmo_arrays: CosmoArrays, observed: np.ndarray) -> PosteriorData:
    """Host side.  The device data of the posterior.

    observed: gaussian_k: a real (m, m, m) array or its rfftn layout (m, m, m // 2 + 1),
    forward-normalized, m >= ng_E (see `likelihoods.to_output_grid_k`); the mode set is built on
    the output grid from `cfg.likelihood` (kmax or ng_max).  Real-space kinds: the real
    (ng_E, ng_E, ng_E) field (overdensity or counts per cell; `likelihoods.prepare_real_space`),
    with `likelihood.rate_floor` for the count kinds.
    """
    like = _PREPARE[post.likelihood.name](post, observed)
    return PosteriorData(like=like, cosmo=cosmo_arrays)


def parameter_values(
    post: Posterior, data: PosteriorData, theta_u: jax.Array
) -> tuple[dict[str, jax.Array], jax.Array, jax.Array, jax.Array]:
    """(values, pk_table, log_prior, log_jacobian) at theta_u ((n_theta,) real).

    values: everything `params.resolve` returns plus "growth_f" (always; 0 without RSD) -- the
    dict that the forward model and the likelihood read.  pk_table: (N, 2) linear power at the
    redshift.  log_prior: normalized log prior of the prior-carrying variables (params.resolve).
    log_jacobian: log |d sampled values / d theta_u| (params.constrain).
    """
    pset = post.pset
    sampled, log_jacobian = params.constrain(pset, theta_u)
    primary = {**dict(pset.fixed), **sampled}
    pk_table, A, growth_f = cosmology.evaluate(post.cosmo, data.cosmo, pset, primary)
    values, log_prior = params.resolve(pset, sampled, A)
    values["growth_f"] = growth_f
    return values, pk_table, log_prior, log_jacobian


def log_density_parts(
    post: Posterior, data: PosteriorData, theta_u: jax.Array, w: jax.Array
) -> dict[str, jax.Array]:
    """The terms of the canonical density at (theta_u, w), float64 scalars.

    Keys: "log_like", "log_prior", "log_jacobian", "log_prior_ic" (PART_NAMES) and the
    likelihood's aux entries ("chi2" for gaussian_k and gaussian_r, "rate_floor_fraction" for
    the count kinds).  w: (ng, ng, ng) real, unit white noise.
    """
    values, pk_table, log_prior, log_jacobian = parameter_values(post, data, theta_u)
    if post.likelihood.space == "k":
        model_field = forward.model_field_k(
            post.model, post.cfg.model, post.pset.damping, pk_table, values, w
        )
    else:
        model_field = forward.model_field_r(
            post.model,
            post.cfg.model,
            pk_table,
            values,
            w,
            post.table,
            counterterms=_has_counterterms(post.pset),
        )
    log_like, aux = post.likelihood.loglike(model_field, data.like, values)
    w = jnp.asarray(w, dtype=jnp.float64)
    log_prior_ic = -0.5 * jnp.sum(w * w) - w.size * _HALF_LOG_2PI
    parts = {
        "log_like": log_like,
        "log_prior": log_prior,
        "log_jacobian": log_jacobian,
        "log_prior_ic": log_prior_ic,
    }
    clash = set(aux) & set(parts)
    if clash:
        raise ValueError(f"likelihood aux keys {sorted(clash)} collide with the density terms")
    return {**parts, **aux}


def logp_canonical(
    post: Posterior, data: PosteriorData, theta_u: jax.Array, w: jax.Array
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """(ln p(theta_u, w), aux): the sum of the four terms of `log_density_parts` and the
    likelihood's aux entries ({"chi2": ...} for gaussian_k)."""
    parts = log_density_parts(post, data, theta_u, w)
    total = parts["log_like"] + parts["log_prior"] + parts["log_jacobian"] + parts["log_prior_ic"]
    aux = {key: value for key, value in parts.items() if key not in PART_NAMES}
    return total, aux
