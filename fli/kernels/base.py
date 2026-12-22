"""Common kernel interface: StepInfo, the Kernel protocol, a registry and transition keys.

Design 5.2 (one interface for blackjax and in-house kernels), 6.3 (exact checkpoints) and 6.5
(random keys).  A kernel advances a state by one Markov transition that leaves the target density
invariant; the target `logdensity_fn(position) -> scalar` already contains every coordinate
transform, so kernels run with a unit metric (design 5.1).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax
import numpy as np

from fli.errors import ConfigError

# Phase numbers folded into the transition key (design 6.5; phase `init` also draws initial values).
PHASE_INIT = 0
PHASE_WARMUP = 1
PHASE_SAMPLING = 2

# Purpose numbers folded last into the transition key (design 6.5): trajectory (momentum,
# trajectory length, accept/reject), conditional draws at save time, diagnostics.
PURPOSE_TRAJECTORY = 0
PURPOSE_CONDITIONAL_DRAW = 1
PURPOSE_DIAGNOSTIC = 2


class StepInfo(NamedTuple):
    """Statistics of one transition; every field is a 0-d array (a leading chain axis under vmap).

    n_steps:      int32   number of integrator (leapfrog) steps.
    n_grad:       int32   number of gradient evaluations.
    path_length:  float64 trajectory time = sum of the step sizes used.
    accept_prob:  float64 the kernel's acceptance statistic, in [0, 1].
    diverged:     bool    the trajectory hit the divergence criterion.
    energy:       float64 Hamiltonian energy of the new state; nan if the kernel has none.
    tree_depth:   int32   NUTS doublings; 0 for kernels without a tree.
    """

    n_steps: jax.Array
    n_grad: jax.Array
    path_length: jax.Array
    accept_prob: jax.Array
    diverged: jax.Array
    energy: jax.Array
    tree_depth: jax.Array


@runtime_checkable
class Kernel(Protocol):
    """A Markov transition kernel with static settings only.

    Arrays tuned by the warmup (step size, ...) travel in `tuned`, a dict of float64 arrays, so
    that changing them never recompiles.  Positions are dict pytrees
    `{"theta": (n_theta,) real, "z": (ng, ng, ng) real}` in sampler coordinates.
    """

    name: str  # registry name, written to the outputs

    @property
    def max_grad_per_transition(self) -> int | None:
        """Upper bound on the gradient evaluations of one transition; None if the kernel has
        none.  The runner bounds the worst-case wall time of a piece with it."""
        ...

    def init(self, position: dict, logdensity_fn: Callable[[dict], jax.Array]) -> Any:
        """Kernel state (a NamedTuple pytree) at `position`."""
        ...

    def step(
        self,
        key: jax.Array,
        state: Any,
        logdensity_fn: Callable[[dict], jax.Array],
        tuned: Mapping[str, jax.Array],
    ) -> tuple[Any, StepInfo]:
        """One transition from `state` with the random key `key` -> (new state, StepInfo)."""
        ...

    def position(self, state: Any) -> dict:
        """The sampler coordinate of `state`."""
        ...

    def default_tuned(self) -> dict[str, jax.Array]:
        """Initial values of the tuned arrays (float64 0-d arrays)."""
        ...

    def to_arrays(self, state: Any) -> dict[str, np.ndarray]:
        """The complete state as host arrays, dtypes and shapes preserved (for checkpoints)."""
        ...

    def from_arrays(self, arrays: Mapping[str, np.ndarray]) -> Any:
        """Inverse of `to_arrays`: a state that continues bit for bit."""
        ...


_REGISTRY: dict[str, Callable[..., Kernel]] = {}


def register(name: str, factory: Callable[..., Kernel]) -> None:
    """Register `factory(**settings) -> Kernel` under `name`; ConfigError if already taken."""
    if name in _REGISTRY:
        raise ConfigError(
            f"kernel name {name!r} is already registered (by {_REGISTRY[name]!r}); "
            "choose another name"
        )
    _REGISTRY[name] = factory


def registered_names() -> tuple[str, ...]:
    """Names of the registered kernels, sorted."""
    return tuple(sorted(_REGISTRY))


def make_kernel(name: str, **settings: Any) -> Kernel:
    """Build the kernel registered as `name` with static `settings`.

    ConfigError for an unknown name (listing the registered names) or an unknown setting; the
    factory itself raises ConfigError for invalid values.
    """
    if name not in _REGISTRY:
        raise ConfigError(
            f"sampler kernel = {name!r} is not a registered kernel; "
            f"use one of {list(registered_names())}"
        )
    try:
        return _REGISTRY[name](**settings)
    except TypeError as exc:
        # An unexpected keyword is a configuration error, not a programming error.
        raise ConfigError(
            f"invalid settings {sorted(settings)} for kernel {name!r}: {exc}; "
            "remove the settings the kernel does not define"
        ) from exc


def transition_key(
    seed: int, chain: int, phase: int, t: int | jax.Array, purpose: int
) -> jax.Array:
    """Random key of one transition (design 6.5).

    fold_in(fold_in(fold_in(fold_in(PRNGKey(seed), chain), phase), t), purpose), where `t` is
    the number of the transition within the phase.  `t` may be a traced integer (inside
    lax.scan); `seed`, `chain`, `phase` and `purpose` are Python ints.  No key is split and
    carried along the chain, so the chain depends only on (seed, chain, settings), not on the
    batch size, thinning or the number of restarts.
    """
    key = jax.random.PRNGKey(seed)
    key = jax.random.fold_in(key, chain)
    key = jax.random.fold_in(key, phase)
    key = jax.random.fold_in(key, t)
    return jax.random.fold_in(key, purpose)
