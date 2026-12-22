"""The initial canonical state (theta_u, w) of a chain (design 5.3 stage w0, 6.5).

For every sampled variable the first rule that applies gives its constrained value (legacy
`build_init_values`, field_level/inference.py lines 329-415):

1. ``init.values[name]``;
2. a bias pair member whose partner has an init value: scaled = A_init**power * plain
   (A_init = init value of A if given, else 1);
3. ``init.to_truth``: A = 1; oc, hubble, ob, ns = ``params.COSMO_DEFAULTS``; growth_f from the
   legacy fitting formula at the init / default cosmology; plain biases at their defaults (b1 = 1,
   others 0; the scaled member A_init**power times that); c0, c2, c4 and Sigma2* = 0.  The noise
   parameters and sigma8 have no truth default.  ``init.growth_f_from_om0`` gives growth_f from the
   formula even without to_truth;
4. one draw from the variable's prior with the key ``fold_in(k_init, i)``, i the index of the
   variable in theta_u and ``k_init = transition_key(seed, chain, PHASE_INIT, 0,
   PURPOSE_TRAJECTORY)``.

The IC is the file of init.ic_file (as white noise) or unit white noise drawn with
``fold_in(k_init, n_theta)``.
"""

from __future__ import annotations

from collections.abc import Mapping

import jax
import numpy as np

from fli import params
from fli.config import ConfigError, Normal, Uniform
from fli.cosmology import growth_f_fitting
from fli.kernels import PHASE_INIT, PURPOSE_TRAJECTORY, transition_key
from fli.params import BIAS_PAIRS, COSMO_DEFAULTS, ParamSpec

__all__ = ["initial_canonical", "init_key"]

# Truth values of rule 3 that are plain numbers (legacy build_init_values with init_to_truth).
_TRUTH_A = 1.0
_TRUTH_ZERO = ("c0", "c2", "c4", "Sigma2", "Sigma2_mu2", "Sigma2_mu4")
_COSMO_NAMES = ("oc", "hubble", "ob", "ns")
# Default plain value of every bias pair (params.BIAS_PAIRS), by plain and by scaled name.
_PAIR_DEFAULTS = {plain: (scaled, power, d) for scaled, plain, power, d in BIAS_PAIRS}
_SCALED_DEFAULTS = {scaled: (plain, power, d) for scaled, plain, power, d in BIAS_PAIRS}


def init_key(seed: int, chain: int) -> jax.Array:
    """transition_key(seed, chain, PHASE_INIT, 0, PURPOSE_TRAJECTORY): the key of every random
    draw of the initial state (folded with the index of the drawn quantity)."""
    return transition_key(seed, chain, PHASE_INIT, 0, PURPOSE_TRAJECTORY)


def _om0(init: Mapping[str, float]) -> float:
    """Omega_m = (ob + oc) / hubble^2 at the init values, else at COSMO_DEFAULTS."""
    ob, oc, hubble = (init.get(name, COSMO_DEFAULTS[name]) for name in ("ob", "oc", "hubble"))
    return (ob + oc) / hubble**2


def _from_partner(name: str, init: Mapping[str, float], a_init: float) -> float | None:
    """Rule 2: the value of a pair member converted from its partner's init value."""
    if name in _SCALED_DEFAULTS:
        plain, power, _ = _SCALED_DEFAULTS[name]
        return a_init**power * init[plain] if plain in init else None
    if name in _PAIR_DEFAULTS:
        scaled, power, _ = _PAIR_DEFAULTS[name]
        return init[scaled] / a_init**power if scaled in init else None
    return None


def _truth(name: str, cfg, init: Mapping[str, float], a_init: float) -> float | None:
    """Rule 3: the truth value of `name` (None if it has none or the rule is off)."""
    to_truth = cfg.init.to_truth
    if name == "growth_f" and (to_truth or cfg.init.growth_f_from_om0):
        return float(growth_f_fitting(cfg.data.redshift, _om0(init)))
    if not to_truth:
        return None
    if name == "A":
        return _TRUTH_A
    if name in _COSMO_NAMES:
        return COSMO_DEFAULTS[name]
    if name in _TRUTH_ZERO:
        return 0.0
    if name in _PAIR_DEFAULTS:
        return _PAIR_DEFAULTS[name][2]
    if name in _SCALED_DEFAULTS:
        _, power, default = _SCALED_DEFAULTS[name]
        return a_init**power * default
    return None


def _prior_draw(spec: ParamSpec, key: jax.Array, a_init: float) -> float:
    """Rule 4: one draw from the prior; for a pair moved off its prior side the drawn
    prior-carrying member is converted with A_init**power."""
    prior = spec.prior
    if isinstance(prior, Uniform):
        x = float(jax.random.uniform(key, (), minval=prior.lo, maxval=prior.hi))
    elif isinstance(prior, Normal):
        x = prior.mean + prior.sd * float(jax.random.normal(key, ()))
    else:  # pragma: no cover - ParamSpec priors are Uniform or Normal by construction
        raise ConfigError(f"{spec.name}: prior {prior!r} cannot be drawn from")
    pair = spec.pair
    if pair is None or pair.sampled_side == pair.prior_side:
        return x
    factor = a_init**pair.power
    return x / factor if pair.sampled_side == "plain" else factor * x


def _initial_values(ctx, chain: int) -> dict[str, float]:
    cfg, pset = ctx.cfg, ctx.post.pset
    init = dict(cfg.init.values)
    a_init = init.get("A", _TRUTH_A)
    key = init_key(cfg.sampler.seed, chain)
    values = {}
    for i, spec in enumerate(pset.sampled):
        name = spec.name
        value = init.get(name)
        if value is None:
            value = _from_partner(name, init, a_init)
        if value is None:
            value = _truth(name, cfg, init, a_init)
        if value is None:
            value = _prior_draw(spec, jax.random.fold_in(key, i), a_init)
        values[name] = float(value)
    return values


def initial_canonical(ctx, chain: int, ic: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(theta_u (n_theta,) float64, w (ng, ng, ng) float64 unit white noise) of a fresh chain.

    ic: the white noise of init.ic_file (`datafiles.load_initial_ic`) or None (drawn).
    ConfigError if a value lies outside its prior support (`params.unconstrain`) or ic has
    another shape than (ng, ng, ng)."""
    pset, ng = ctx.post.pset, ctx.cfg.grid.ng
    theta_u = params.unconstrain(pset, _initial_values(ctx, chain))
    if ic is not None:
        w = np.asarray(ic, dtype=np.float64)
        if w.shape != (ng, ng, ng):
            raise ConfigError(
                f"init.ic_file = {ctx.cfg.init.ic_file!r} gives white noise of shape {w.shape}; "
                f"the IC grid needs ({ng}, {ng}, {ng}) (a gauss_3d file of grid.ng)"
            )
        return theta_u, w
    key = jax.random.fold_in(init_key(ctx.cfg.sampler.seed, chain), pset.n_theta)
    w = np.asarray(jax.random.normal(key, (ng, ng, ng), dtype=np.float64))
    return theta_u, w
