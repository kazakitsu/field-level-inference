"""Step-size adaptation (design 5.3): thin wrappers over blackjax's dual averaging and initial
step-size search, so that the runner does not depend on blackjax names and the state can be
stored in checkpoints.

Dual averaging (Hoffman & Gelman 2014, sec. 3.2.1; blackjax ``dual_averaging_adaptation``), with
H_t = target - a_t, x = log(step size), mu = log(10 eps_0):
    avg_error_t = (1 - 1 / (t + t0)) avg_error_{t-1} + H_t / (t + t0)
    x_t         = mu - sqrt(t) / gamma * avg_error_t
    xbar_t      = t^-kappa x_{t-1} + (1 - t^-kappa) xbar_{t-1}
starting at t = 1 (``step``).  The state is a blackjax ``DualAveragingAdaptationState`` whose
fields are 0-d jax arrays: float64 for all but ``step`` (int64).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.adaptation.step_size import (
    DualAveragingAdaptationState,
    dual_averaging_adaptation,
    find_reasonable_step_size,
)
from blackjax.mcmc import hmc
from jax.flatten_util import ravel_pytree

from fli.errors import ConfigError

# The dual-averaging constants of Hoffman & Gelman (2014), blackjax's defaults, passed explicitly.
DA_T0 = 10
DA_GAMMA = 0.05
DA_KAPPA = 0.75
# Field names of the state, in the order of DualAveragingAdaptationState.
DA_FIELDS = ("log_step_size", "log_step_size_avg", "step", "avg_error", "mu")
# dtypes of the stored fields (x64 is enabled by ``import fli``).
_STEP_DTYPE = jnp.int64
_FLOAT_DTYPE = jnp.float64
# Leapfrog steps of the trial kernel of the initial search (as in Hoffman & Gelman, Alg. 4).
SEARCH_LEAPFROG_STEPS = 1

DAState = DualAveragingAdaptationState


def _check_target(target: float) -> float:
    """target must be a static Python number in (0, 1) (it is closed over, not traced)."""
    try:
        t = float(target)
    except (TypeError, jax.errors.ConcretizationTypeError):
        raise ConfigError(
            f"target acceptance={target!r} must be a static float, not a traced value"
        ) from None
    if not 0.0 < t < 1.0:
        raise ConfigError(f"target acceptance={target!r}; it must lie in (0, 1), e.g. 0.8")
    return t


def _da(target: float):
    return dual_averaging_adaptation(
        target=_check_target(target), t0=DA_T0, gamma=DA_GAMMA, kappa=DA_KAPPA
    )


def _typed(state) -> DAState:
    """The state with every field a 0-d jax array of its fixed dtype (one pytree structure for
    scan carries, jit caches and checkpoints)."""
    return DAState(
        *(
            jnp.asarray(getattr(state, f), _STEP_DTYPE if f == "step" else _FLOAT_DTYPE)
            for f in DA_FIELDS
        )
    )


def da_init(step_size: float, target: float) -> DAState:
    """Dual-averaging state started at ``step_size`` (> 0): log_step_size = log(step_size),
    mu = log(10 step_size), step = 1, log_step_size_avg = avg_error = 0."""
    _check_target(target)
    init, _, _ = _da(target)
    return _typed(init(jnp.asarray(step_size, _FLOAT_DTYPE)))


def da_update(state: DAState, accept_prob: jax.Array, target: float) -> DAState:
    """One dual-averaging update with the acceptance probability ``accept_prob`` (scalar in
    [0, 1], e.g. the mean over chains of one transition).  Jit compatible; ``target`` static."""
    _, update, _ = _da(target)
    return _typed(update(_typed(state), jnp.asarray(accept_prob, _FLOAT_DTYPE)))


def da_current(state: DAState) -> jax.Array:
    """exp(log_step_size): the step size to use for the next transition (0-d float64)."""
    return jnp.exp(jnp.asarray(state.log_step_size, _FLOAT_DTYPE))


def da_final(state: DAState) -> jax.Array:
    """exp(log_step_size_avg): the adapted step size at the end of a segment (0-d float64)."""
    return jnp.exp(jnp.asarray(state.log_step_size_avg, _FLOAT_DTYPE))


def da_to_arrays(state: DAState) -> dict[str, np.ndarray]:
    """{field: 0-d numpy array} of the state, exact (float64, step int64), for checkpoints."""
    typed = _typed(state)
    return {f: np.asarray(getattr(typed, f)) for f in DA_FIELDS}


def da_from_arrays(arrays: Mapping[str, np.ndarray]) -> DAState:
    """Inverse of ``da_to_arrays``; ConfigError if a field is missing or not a scalar."""
    missing = [f for f in DA_FIELDS if f not in arrays]
    if missing:
        raise ConfigError(f"dual-averaging arrays lack {missing}; give all of {DA_FIELDS}")
    for f in DA_FIELDS:
        if np.ndim(arrays[f]) != 0:
            raise ConfigError(f"dual-averaging field {f!r} has shape {np.shape(arrays[f])}")
    return _typed(DAState(*(np.asarray(arrays[f]) for f in DA_FIELDS)))


def find_initial_step_size(
    key: jax.Array,
    position,
    logdensity_fn: Callable,
    step_size0: float,
    target: float,
) -> jax.Array:
    """Coarse search before the warmup (design 5.3, stage w0): blackjax's
    ``find_reasonable_step_size`` with a one-leapfrog HMC kernel of unit metric, started at
    step_size0.  The step size is doubled (halved) while the acceptance of one trial transition
    from ``position`` is above (below) ``target``; the first step size at which it crosses is
    returned (0-d float64).  Costs a few tens of gradients.  The answer is asymmetric: searching
    down it is the first step size whose trial is accepted, searching up the first one whose trial
    fails (whose acceptance can be ~0), so start above the expected answer.

    position: pytree of real arrays (the sampler coordinates); logdensity_fn: position -> scalar."""
    target = _check_target(target)
    state = hmc.init(position, logdensity_fn)
    inverse_mass = jnp.ones(ravel_pytree(position)[0].size, _FLOAT_DTYPE)
    kernel = hmc.build_kernel()

    def kernel_generator(step_size):
        return partial(
            kernel,
            logdensity_fn=logdensity_fn,
            step_size=step_size,
            inverse_mass_matrix=inverse_mass,
            num_integration_steps=SEARCH_LEAPFROG_STEPS,
        )

    return find_reasonable_step_size(
        key, kernel_generator, state, jnp.asarray(step_size0, _FLOAT_DTYPE), target
    )
