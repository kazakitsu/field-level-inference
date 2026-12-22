"""Parameter structure of the model and the maps between `theta_u` and parameter values.

Design: notes/refactor_design_ja.md 4.2 (ParamSpec, theta_u) and 4.7 (scaled / plain bias
pairs: which member carries the prior and which one the sampler moves).  The rules reproduce the
legacy numpyro model (field_level/inference.py: `model`, `_resolve_pair_scaled_raw`,
`_resolve_with_tie`): which names are sampled, their defaults and the ties.

`build_param_set` is host code and raises every configuration error.  `constrain` and
`resolve` are pure, jit- and grad-compatible functions with the ParamSet as a static argument.
The canonical log prior of theta_u is `log_prior` (resolve) + `logdet` (constrain).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from fli.config import (
    ConfigError,
    Fixed,
    Normal,
    ParamConfig,
    Prior,
    RunConfig,
    Uniform,
    UnsupportedError,
)

# fmt: off
__all__ = ["BIAS_PAIRS", "PAIRS_BY_BIAS_ORDER", "COSMO_DEFAULTS", "SAMPLED_ORDER", "ScaledPair",
    "ParamSpec", "ParamSet", "build_param_set", "constrain", "unconstrain", "resolve",
    "amplitude_is_primary"]
# fmt: on

Array = jax.Array

# (scaled, plain, power, default plain value), scaled = A**power * plain, in the legacy resolution
# order of field_level/inference.py `model` (a tie may only look backwards in this order).
BIAS_PAIRS = (
    ("Ab1", "b1", 1, 1.0),
    ("A2b2", "b2", 2, 0.0),
    ("A2bG2", "bG2", 2, 0.0),
    ("A3bGamma3", "bGamma3", 3, 0.0),
    ("A3b3", "b3", 3, 0.0),
    ("A3bdG2", "bdG2", 3, 0.0),
    ("A3bG3", "bG3", 3, 0.0),
)
# Number of leading BIAS_PAIRS used at each bias order.
PAIRS_BY_BIAS_ORDER = {1: 1, 2: 3, 3: 7}
# inference.py OMEGA_B_TRUE, OMEGA_C_TRUE, HUBBLE_TRUE, NS_TRUE, LN1010AS_TRUE.
COSMO_DEFAULTS = {"ob": 0.02242, "oc": 0.11933, "hubble": 0.73, "ns": 0.9665, "ln1010As": 3.047}
# fmt: off
SAMPLED_ORDER = (("sigma8", "A", "oc", "hubble", "ob", "ns", "growth_f") + tuple(name for s, p, _, _
    in BIAS_PAIRS for name in (s, p)) + ("c0", "c2", "c4", "Sigma2", "Sigma2_mu2", "Sigma2_mu4",
    "log_Perr", "log_mean_count", "mean_count") )
# fmt: on

_COSMO_NAMES = ("oc", "hubble", "ob", "ns")
_COUNTERTERMS = ("c0", "c2", "c4")
_DAMPING = ("Sigma2", "Sigma2_mu2", "Sigma2_mu4")
# Noise parameters in the legacy priority of the count likelihoods.
_NOISE_PRIORITY = ("log_Perr", "log_mean_count", "mean_count")
_GAUSSIAN_KINDS = ("gaussian_k", "gaussian_r")
# Default amplitude when neither A nor sigma8 is given (inference.py: `A = 1.0`).
_DEFAULT_A = 1.0
# Default of an absent counterterm (inference.py: bias_params.get('c0', 0.0)).
_DEFAULT_COUNTERTERM = 0.0
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


@dataclass(frozen=True)
class ScaledPair:
    """A bias pair scaled = A**power * plain (design 4.7).

    status: "sampled" | "fixed" | "tied"; prior_side: member carrying the prior or the fixed
    value; sampled_side: member the sampler moves (status "sampled" only); prior: Uniform /
    Normal (sampled), Fixed (fixed), None (tied); tied_to: plain name of the target pair.
    """

    scaled: str
    plain: str
    power: int
    status: str
    prior_side: str
    sampled_side: str | None
    prior: Prior | None
    tied_to: str | None

    def member(self, side: str) -> str:
        """Name of the member on `side` ("scaled" | "plain")."""
        return self.scaled if side == "scaled" else self.plain


@dataclass(frozen=True)
class ParamSpec:
    """One sampler coordinate.  bijector: "logit" (uniform prior on this variable) | "identity"."""

    name: str
    prior: Uniform | Normal
    bijector: str
    pair: ScaledPair | None
    linear_in_model: bool


@dataclass(frozen=True)
class ParamSet:
    """Parameter structure of a model; hashable, so it can be a static jit argument."""

    sampled: tuple[ParamSpec, ...]
    fixed: tuple[tuple[str, float], ...]
    pairs: tuple[ScaledPair, ...]
    amplitude: str
    growth_f: str
    noise: str
    pk: str
    damping: tuple[str, ...]

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the sampled variables, in the order of theta_u."""
        return tuple(spec.name for spec in self.sampled)

    @property
    def n_theta(self) -> int:
        """Length of theta_u."""
        return len(self.sampled)


# ---------------------------------------------------------------------------------------------
# build_param_set
# ---------------------------------------------------------------------------------------------


class _Builder:
    """Consumes the ParamConfigs of a RunConfig; every one must be used by some rule."""

    def __init__(self, cfg: RunConfig) -> None:
        self.cfg = cfg
        self.given: dict[str, ParamConfig] = {p.name: p for p in cfg.params}
        self.consumed: set[str] = set()
        self.sampled: dict[str, ParamSpec] = {}
        self.fixed: dict[str, float] = {}

    def take(self, name: str) -> ParamConfig:
        self.consumed.add(name)
        return self.given[name]

    def single(self, name: str, *, linear: bool = False) -> None:
        """A non-pair parameter that is given: sampled or fixed."""
        p = self.take(name)
        if p.tied_to is not None:
            raise ConfigError(
                f"params.{name}.tied_to = {p.tied_to!r}: a tie is allowed only on "
                "a plain bias coefficient (b1, b2, bG2, ...)"
            )
        if isinstance(p.prior, Fixed):
            self.fixed[name] = p.prior.value
        else:
            bijector = "logit" if isinstance(p.prior, Uniform) else "identity"
            self.sampled[name] = ParamSpec(name, p.prior, bijector, None, linear)

    def single_or_default(self, name: str, default: float, *, linear: bool = False) -> None:
        if name in self.given:
            self.single(name, linear=linear)
        else:
            self.fixed[name] = default

    def reject(self, name: str, why: str) -> None:
        if name in self.given:
            raise ConfigError(f"params.{name} = {self.given[name]!r}: {why}")


def _cosmology(b: _Builder) -> None:
    if b.cfg.model.pk == "cosmo":
        for name in _COSMO_NAMES:
            b.single_or_default(name, COSMO_DEFAULTS[name])
        b.single_or_default("ln1010As", COSMO_DEFAULTS["ln1010As"])
    else:
        for name in _COSMO_NAMES + ("ln1010As", "sigma8"):
            b.reject(name, "with model.pk = 'file' the power spectrum is a table; remove it")


def _amplitude(b: _Builder) -> str:
    if "A" in b.given and "sigma8" in b.given:
        raise ConfigError("params.A and params.sigma8 are both given: give only one amplitude")
    if "sigma8" in b.given:
        b.single("sigma8")
        return "sigma8"
    b.single_or_default("A", _DEFAULT_A)
    return "A"


def _growth_f(b: _Builder) -> str:
    model = b.cfg.model
    if not model.rsd:
        b.reject("growth_f", "the model has no RSD (model.rsd = false); remove it")
        return "none"
    if "growth_f" in b.given:
        b.single("growth_f")
        return "primary"
    if model.pk != "cosmo":
        raise ConfigError(
            "params.growth_f is missing: with model.pk = 'file' it cannot be "
            "derived from Omega_m; give a growth_f prior"
        )
    return "from_om"


def _one_pair(b: _Builder, index: int, model_pairs: tuple) -> ScaledPair:
    scaled, plain, power, default = model_pairs[index]
    has_s, has_p = scaled in b.given, plain in b.given
    if has_s and has_p:
        raise ConfigError(
            f"params.{scaled} and params.{plain} are both given: give one member of the pair"
        )
    if has_s and b.given[scaled].tied_to is not None:
        raise ConfigError(
            f"params.{scaled}.tied_to = {b.given[scaled].tied_to!r}: a tie is "
            f"allowed only on the plain member ({plain})"
        )
    if not (has_s or has_p):
        return ScaledPair(scaled, plain, power, "fixed", "plain", None, Fixed(default), None)
    side = "scaled" if has_s else "plain"
    p = b.take(scaled if has_s else plain)
    if p.tied_to is not None:
        earlier = tuple(pair[1] for pair in model_pairs[:index])
        if p.tied_to not in earlier:
            raise ConfigError(
                f"params.{plain}.tied_to = {p.tied_to!r}: the target must be the "
                f"plain member of an earlier pair of the model {earlier}"
            )
        return ScaledPair(scaled, plain, power, "tied", "plain", None, None, p.tied_to)
    if isinstance(p.prior, Fixed):
        return ScaledPair(scaled, plain, power, "fixed", side, None, p.prior, None)
    coords = b.cfg.sampler.bias_coords
    sampled_side = side if coords == "as_prior" else coords
    return ScaledPair(scaled, plain, power, "sampled", side, sampled_side, p.prior, None)


def _bias_pairs(b: _Builder) -> tuple[ScaledPair, ...]:
    order = b.cfg.model.bias_order
    if order not in PAIRS_BY_BIAS_ORDER:
        raise UnsupportedError(
            f"model.bias_order = {order!r}: bias order 0 (no bias operators) "
            "is not supported yet; use 1, 2 or 3"
        )
    n_pairs = PAIRS_BY_BIAS_ORDER[order]
    for scaled, plain, _, _ in BIAS_PAIRS[n_pairs:]:
        for name in (scaled, plain):
            b.reject(name, f"has no effect at bias_order {order}; remove it")
    pairs = tuple(_one_pair(b, i, BIAS_PAIRS[:n_pairs]) for i in range(n_pairs))
    for pair in pairs:
        if pair.status == "sampled":
            name = pair.member(pair.sampled_side)
            logit = isinstance(pair.prior, Uniform) and pair.sampled_side == pair.prior_side
            b.sampled[name] = ParamSpec(
                name, pair.prior, "logit" if logit else "identity", pair, True
            )
    return pairs


def _noise(b: _Builder) -> str:
    kind = b.cfg.likelihood.kind
    if "log_Peded" in b.given:
        raise UnsupportedError(
            f"params.log_Peded = {b.given['log_Peded']!r}: density-"
            "dependent noise is not implemented yet; remove it"
        )
    if kind in _GAUSSIAN_KINDS:
        if "log_Perr" not in b.given:
            raise ConfigError(f"params.log_Perr is missing: likelihood.kind = {kind!r} needs it")
        noise = "log_Perr"
    else:
        present = [name for name in _NOISE_PRIORITY if name in b.given]
        if not present:
            raise ConfigError(
                f"params.log_Perr is missing: likelihood.kind = {kind!r} needs "
                f"one of {_NOISE_PRIORITY}"
            )
        noise = present[0]
    for name in _NOISE_PRIORITY:
        if name != noise:
            b.reject(name, f"likelihood.kind = {kind!r} uses {noise}; remove it")
    if noise == "mean_count":
        # The count rate is mean_count itself (draw_positive_or_fix): it must stay positive.
        prior = b.given[noise].prior
        low = (
            prior.lo
            if isinstance(prior, Uniform)
            else prior.value
            if isinstance(prior, Fixed)
            else None
        )
        if low is None or not low > 0.0:
            raise ConfigError(
                f"params.mean_count = {prior!r}: give a Uniform prior with a "
                "positive lower bound or a positive fixed value"
            )
    b.single(noise)
    return noise


def _check_dense_block(b: _Builder, pairs: tuple[ScaledPair, ...]) -> None:
    block = b.cfg.sampler.dense_block
    if block is None:
        return
    allowed = set(b.sampled) | set(b.fixed)
    for pair in pairs:
        allowed |= {pair.scaled, pair.plain}
    for name in block:
        if name not in allowed:
            raise ConfigError(
                f"sampler.dense_block = {block!r}: {name} is not a parameter of "
                "this model; remove it"
            )


def build_param_set(cfg: RunConfig) -> ParamSet:
    """Parameter structure of `cfg` (legacy rules, design 4.2 / 4.7); ConfigError if invalid."""
    b = _Builder(cfg)
    _cosmology(b)
    amplitude = _amplitude(b)
    growth_f = _growth_f(b)
    pairs = _bias_pairs(b)
    for name in _COUNTERTERMS:
        b.single_or_default(name, _DEFAULT_COUNTERTERM, linear=True)
    damping = tuple(name for name in _DAMPING if name in b.given)
    for name in damping:
        b.single(name)
    noise = _noise(b)
    for name in b.given:
        if name not in b.consumed:
            raise ConfigError(
                f"params.{name} = {b.given[name]!r}: has no effect in this model; remove it"
            )
    _check_dense_block(b, pairs)
    sampled = tuple(sorted(b.sampled.values(), key=lambda s: SAMPLED_ORDER.index(s.name)))
    return ParamSet(
        sampled=sampled,
        fixed=tuple(sorted(b.fixed.items())),
        pairs=pairs,
        amplitude=amplitude,
        growth_f=growth_f,
        noise=noise,
        pk=cfg.model.pk,
        damping=damping,
    )


def amplitude_is_primary(pset: ParamSet) -> bool:
    """True when A itself is sampled or fixed (False: A is derived from sigma8)."""
    return pset.amplitude == "A"


# ---------------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------------


def constrain(pset: ParamSet, theta_u: Array) -> tuple[dict[str, Array], Array]:
    """theta_u (n_theta,) real -> ({sampled name: value}, log|det d values / d theta_u|).

    logit bijector: value = lo + (hi - lo) * sigmoid(t), log-Jacobian
    log(hi - lo) + log_sigmoid(t) + log_sigmoid(-t); identity: value = t.
    """
    values: dict[str, Array] = {}
    logdet = jnp.zeros((), dtype=jnp.result_type(theta_u, float))
    for i, spec in enumerate(pset.sampled):
        t = theta_u[i]
        if spec.bijector == "logit":
            lo, hi = spec.prior.lo, spec.prior.hi
            values[spec.name] = lo + (hi - lo) * jax.nn.sigmoid(t)
            logdet = logdet + math.log(hi - lo) + jax.nn.log_sigmoid(t) + jax.nn.log_sigmoid(-t)
        else:
            values[spec.name] = t
    return values, logdet


def unconstrain(pset: ParamSet, values: Mapping[str, float]) -> np.ndarray:
    """Host-side inverse of `constrain`: (n_theta,) float64.

    ConfigError if a value lies outside a logit support (or a sampled value is missing).
    """
    theta_u = np.empty(pset.n_theta, dtype=np.float64)
    for i, spec in enumerate(pset.sampled):
        if spec.name not in values:
            raise ConfigError(
                f"{spec.name} is missing: give a value for every sampled variable {pset.names}"
            )
        x = float(values[spec.name])
        if spec.bijector == "logit":
            lo, hi = spec.prior.lo, spec.prior.hi
            u = (x - lo) / (hi - lo)
            if not 0.0 < u < 1.0:
                raise ConfigError(
                    f"{spec.name} = {x!r}: outside the open prior support "
                    f"({lo}, {hi}); give a value inside it"
                )
            theta_u[i] = math.log(u) - math.log1p(-u)
        else:
            theta_u[i] = x
    return theta_u


def _log_density(prior: Uniform | Normal, x: Array, check_support: bool) -> Array:
    """Normalized log prior density at x; -inf outside a uniform support if check_support."""
    if isinstance(prior, Uniform):
        lp = -math.log(prior.hi - prior.lo)
        if check_support:
            inside = (x >= prior.lo) & (x <= prior.hi)
            return jnp.where(inside, lp, -jnp.inf)
        return jnp.asarray(lp)
    z = (x - prior.mean) / prior.sd
    return -0.5 * z * z - math.log(prior.sd) - _HALF_LOG_2PI


def _pair_values(
    pair: ScaledPair, sampled: Mapping[str, Array], values: Mapping[str, Array], factor: Array
) -> tuple[Array, Array]:
    """(scaled, plain) of one pair; factor = A**power."""
    if pair.status == "tied":
        plain = values[pair.tied_to]
        return factor * plain, plain
    if pair.status == "fixed":
        v = pair.prior.value
        return (v, v / factor) if pair.prior_side == "scaled" else (factor * v, v)
    x = sampled[pair.member(pair.sampled_side)]
    return (x, x / factor) if pair.sampled_side == "scaled" else (factor * x, x)


def resolve(
    pset: ParamSet, sampled: Mapping[str, Array], A: Array
) -> tuple[dict[str, Array], Array]:
    """(values, log_prior) from the sampled values (constrained space) and the amplitude A.

    values: every sampled variable, every fixed parameter, "A" (the argument) and both members
    of every pair (scaled = A**power * plain; tied: plain = plain of the target).  No
    "growth_f" unless it is primary (the caller adds the derived one).
    log_prior: normalized log density of the prior-carrying variables, plus +power * log(A)
    (sampled plain, prior on scaled) or -power * log(A) (sampled scaled, prior on plain), and
    -inf if such a prior-carrying member is outside its uniform support (design 4.7).
    """
    values: dict[str, Array] = {name: jnp.asarray(v) for name, v in pset.fixed}
    values.update(sampled)
    values["A"] = A
    log_prior = jnp.zeros((), dtype=jnp.result_type(A, float))
    for spec in pset.sampled:
        if spec.pair is None:
            log_prior = log_prior + _log_density(spec.prior, sampled[spec.name], False)
    for pair in pset.pairs:
        scaled, plain = _pair_values(pair, sampled, values, A**pair.power)
        values[pair.scaled], values[pair.plain] = scaled, plain
        if pair.status != "sampled":
            continue
        carrier = scaled if pair.prior_side == "scaled" else plain
        moved = pair.sampled_side != pair.prior_side
        log_prior = log_prior + _log_density(pair.prior, carrier, moved)
        if moved:
            sign = 1.0 if pair.sampled_side == "plain" else -1.0
            log_prior = log_prior + sign * pair.power * jnp.log(A)
    return values, log_prior
