"""Markov transition kernels behind one interface (design 5.2).

`make_kernel(name, **settings)` builds a registered kernel; `transition_key` derives the random
key of each transition (design 6.5).  Registered here: `nuts`.

Common kernel interface: StepInfo, the Kernel protocol, a registry and transition keys.

Design 5.2 (one interface for blackjax and in-house kernels), 6.3 (exact checkpoints) and 6.5
(random keys).  A kernel advances a state by one Markov transition that leaves the target density
invariant; the target `logdensity_fn(position) -> scalar` already contains every coordinate
transform, so kernels run with a unit metric (design 5.1).

The `nuts` kernel: blackjax 1.5 multinomial NUTS with a unit metric (design 5.2).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc import hmc as bj_hmc
from blackjax.mcmc import nuts as bj_nuts

from fli.errors import ConfigError

__all__ = [
    "NUTS",
    "PHASE_INIT",
    "PHASE_SAMPLING",
    "PHASE_WARMUP",
    "PURPOSE_CONDITIONAL_DRAW",
    "PURPOSE_DIAGNOSTIC",
    "PURPOSE_TRAJECTORY",
    "Kernel",
    "StepInfo",
    "make_kernel",
    "register",
    "registered_names",
    "transition_key",
]


# Phase numbers folded into the transition key (design 6.5; phase `init` also draws initial values).
PHASE_INIT = 0
PHASE_WARMUP = 1
PHASE_SAMPLING = 2

# Purpose numbers folded last into the transition key (design 6.5): trajectory (momentum,
# trajectory length, accept/reject), conditional draws at save time, diagnostics.
PURPOSE_TRAJECTORY = 0
PURPOSE_CONDITIONAL_DRAW = 1
PURPOSE_DIAGNOSTIC = 2

# Allowed range of max_num_doublings: at least one doubling; 12 doublings already mean up to
# 4095 gradients per transition, beyond any useful setting (design 5.2 default 10, legacy 9).
MIN_DOUBLINGS = 1
MAX_DOUBLINGS = 12

# Default step size before any warmup (brief; the warmup replaces it).
DEFAULT_STEP_SIZE = 0.1

# Prefixes of the array names written by to_arrays.
_POSITION = "position."
_GRAD = "grad."
_LOGDENSITY = "logdensity"


# --- Kernel interface, registry and transition keys ---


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


# --- Kernel nuts ---


@dataclass(frozen=True)
class NUTS:
    """NUTS with a unit metric; holds static settings only.

    max_num_doublings:     maximum number of trajectory doublings (design 5.2; legacy runs use 9).
    divergence_threshold:  energy error above which a transition is flagged divergent.
    name:                  registry name, always "nuts".
    tuned arrays:          {"step_size": float64 0-d}.
    State: blackjax HMCState(position dict, logdensity float64 0-d, logdensity_grad dict).
    """

    max_num_doublings: int = 10
    divergence_threshold: float = 1000.0
    name: str = "nuts"

    def __post_init__(self) -> None:
        d = self.max_num_doublings
        if isinstance(d, bool) or not isinstance(d, int) or not MIN_DOUBLINGS <= d <= MAX_DOUBLINGS:
            raise ConfigError(
                f"nuts max_num_doublings = {d!r} is invalid; "
                f"give an integer in {MIN_DOUBLINGS}..{MAX_DOUBLINGS}"
            )
        thr = self.divergence_threshold
        if (
            isinstance(thr, bool)
            or not isinstance(thr, (int, float))
            or not math.isfinite(thr)
            or thr <= 0
        ):
            raise ConfigError(
                f"nuts divergence_threshold = {thr!r} is invalid; give a positive finite number"
            )
        if self.name != "nuts":
            raise ConfigError(f"nuts name = {self.name!r} is invalid; leave it at 'nuts'")
        # Built once; a non-field attribute, so eq/hash still depend on the settings only.
        object.__setattr__(
            self, "_bj_kernel", bj_nuts.build_kernel(divergence_threshold=float(thr))
        )

    @property
    def max_grad_per_transition(self) -> int:
        """2 ** max_num_doublings: blackjax builds at most 2 ** max_num_doublings - 1 leapfrog
        steps (one gradient each), so the bound holds; it is deliberately not tight."""
        return 2**self.max_num_doublings

    def init(self, position: dict, logdensity_fn: Callable[[dict], jax.Array]) -> bj_hmc.HMCState:
        """HMCState at `position` (log density and its gradient evaluated once)."""
        return bj_nuts.init(position, logdensity_fn)

    def step(
        self,
        key: jax.Array,
        state: bj_hmc.HMCState,
        logdensity_fn: Callable[[dict], jax.Array],
        tuned: Mapping[str, jax.Array],
    ) -> tuple[bj_hmc.HMCState, StepInfo]:
        """One NUTS transition with step size `tuned["step_size"]` and unit inverse mass matrix."""
        if "step_size" not in tuned:
            raise ConfigError(
                f"nuts tuned = {sorted(tuned)} lacks 'step_size'; start from default_tuned()"
            )
        step_size = tuned["step_size"]
        # Static size of the flattened position; blackjax ravels the pytree itself.
        dim = sum(math.prod(jnp.shape(leaf)) for leaf in jax.tree.leaves(state.position))
        new_state, info = self._bj_kernel(
            key,
            state,
            logdensity_fn,
            step_size,
            jnp.ones(dim),
            max_num_doublings=self.max_num_doublings,
        )
        n_steps = jnp.asarray(info.num_integration_steps).astype(jnp.int32)
        step_info = StepInfo(
            n_steps=n_steps,
            # The state carries the gradient of its position: one gradient per leapfrog step.
            n_grad=n_steps,
            path_length=(n_steps * step_size).astype(jnp.float64),
            accept_prob=jnp.asarray(info.acceptance_rate, dtype=jnp.float64),
            diverged=jnp.asarray(info.is_divergent, dtype=bool),
            energy=jnp.asarray(info.energy, dtype=jnp.float64),
            tree_depth=jnp.asarray(info.num_trajectory_expansions).astype(jnp.int32),
        )
        return new_state, step_info

    def position(self, state: bj_hmc.HMCState) -> dict:
        """The sampler coordinate {"theta": ..., "z": ...} of `state`."""
        return state.position

    def default_tuned(self) -> dict[str, jax.Array]:
        """{"step_size": float64 0-d array}."""
        return {"step_size": jnp.asarray(DEFAULT_STEP_SIZE, dtype=jnp.float64)}

    def to_arrays(self, state: bj_hmc.HMCState) -> dict[str, np.ndarray]:
        """Keys "position.<k>", "logdensity", "grad.<k>" for each position key k; exact copies.

        The cached log density and gradient are stored so that a restored state continues bit
        for bit (design 6.3).
        """
        out = {_LOGDENSITY: np.asarray(jax.device_get(state.logdensity))}
        for k, v in state.position.items():
            out[_POSITION + k] = np.asarray(jax.device_get(v))
        for k, v in state.logdensity_grad.items():
            out[_GRAD + k] = np.asarray(jax.device_get(v))
        return out

    def from_arrays(self, arrays: Mapping[str, np.ndarray]) -> bj_hmc.HMCState:
        """Inverse of `to_arrays`; ConfigError for missing, unknown or mismatched keys."""
        pos = {k[len(_POSITION) :]: v for k, v in arrays.items() if k.startswith(_POSITION)}
        grad = {k[len(_GRAD) :]: v for k, v in arrays.items() if k.startswith(_GRAD)}
        unknown = sorted(
            k for k in arrays if k != _LOGDENSITY and not k.startswith((_POSITION, _GRAD))
        )
        if _LOGDENSITY not in arrays or not pos or set(pos) != set(grad) or unknown:
            raise ConfigError(
                f"nuts state arrays {sorted(arrays)} are incomplete or have unknown keys "
                f"{unknown}; give exactly the keys written by NUTS.to_arrays"
            )
        for k in pos:
            if np.shape(pos[k]) != np.shape(grad[k]):
                raise ConfigError(
                    f"nuts state arrays: shape of position.{k} {np.shape(pos[k])} differs from "
                    f"grad.{k} {np.shape(grad[k])}; give the arrays written by NUTS.to_arrays"
                )
        return bj_hmc.HMCState(
            position={k: jnp.asarray(v) for k, v in pos.items()},
            logdensity=jnp.asarray(arrays[_LOGDENSITY]),
            logdensity_grad={k: jnp.asarray(v) for k, v in grad.items()},
        )


# --- Registration ---

register("nuts", NUTS)
