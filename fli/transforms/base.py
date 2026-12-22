"""Coordinate maps T: q -> x of the sampler, built as a chain of components (design 5.1).

Canonical coordinates x = (theta_u, w): ``theta_u`` (n_theta,) real, the unconstrained global
parameters; ``w`` (ng, ng, ng) real, unit white noise (``fli.ic`` convention 7).  Sampler
coordinates q = ``{"theta": (n_theta,), "z": (ng, ng, ng)}`` (a dict pytree, :data:`Position`).
A transform is an exact bijection T with a closed-form log|det dT/dq|; the kernels sample
``logp(q) = logp_canonical(T(q)) + logdet(q)`` with a unit metric, so every preconditioner lives
in T.

Each component maps a pair (theta, z) to (theta', z') and returns its log-determinant.  The
component objects and :class:`Transform` hold no arrays: the arrays of a component (``p``, a dict
of float64 jax arrays) and the static arrays shared by all components (``aux``, built by
:func:`make_aux`) are explicit arguments, so the warmup can change ``p`` without recompiling and
every map is jit / grad / vmap compatible.

The npz spec of a transform (:func:`to_arrays`, :func:`from_arrays`) stores ``"kinds"`` (1-d
unicode array, the component kinds in chain order) and ``"c<i>.<name>"`` for every array
``name`` of component i.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import jax
import jax.numpy as jnp
import numpy as np

from fli.errors import ConfigError
from fli.ic import MIN_GRID_SIZE, ModeTable

Array = jax.Array
Position = dict  # {"theta": Array (n_theta,), "z": Array (ng, ng, ng)}

# Key of the component kinds in the npz spec, and the prefix / separator of the array keys
# ("c<i>.<name>"), as fixed by the stage-2 brief.
KINDS_KEY = "kinds"
COMPONENT_PREFIX = "c"
KEY_SEPARATOR = "."

# Sizes used to ask a component for the names of its arrays (any valid sizes give the same names).
_PROBE_N_THETA = 1
_PROBE_NG = MIN_GRID_SIZE


class Component(Protocol):
    """One link of a transform chain.  ``kind`` is its registry name.

    ``p``: dict of float64 jax arrays of this component; ``aux``: :func:`make_aux` arrays;
    ``theta``: (n_theta,) real; ``z``: (ng, ng, ng) real."""

    kind: str

    def forward(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array, Array]:
        """(theta, z) -> (theta', z', logdet); logdet a real scalar."""
        ...

    def inverse(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array]:
        """(theta', z') -> (theta, z): the inverse of :meth:`forward`."""
        ...

    def validate(self, p: dict, aux: dict) -> None:
        """Host side.  ConfigError unless ``p`` defines an exact bijection with the stated
        log-determinant."""
        ...

    def identity(self, n_theta: int, ng: int) -> dict:
        """Host side.  The arrays of the identity map (float64 jax arrays)."""
        ...


_REGISTRY: dict[str, Callable[[], Component]] = {}


def register(kind: str, factory: Callable[[], Component]) -> None:
    """Register a component factory under ``kind``.  ConfigError if ``kind`` is taken."""
    if kind in _REGISTRY:
        raise ConfigError(
            f"transform component kind {kind!r} is already registered; "
            f"choose a new name (registered: {sorted(_REGISTRY)})"
        )
    _REGISTRY[kind] = factory


def registered_kinds() -> tuple[str, ...]:
    """The registered component kinds, sorted."""
    return tuple(sorted(_REGISTRY))


def make_aux(table: ModeTable) -> dict[str, Array]:
    """Static device arrays shared by the components, on the rfftn layout (n, n, n // 2 + 1).

    "band": bool, True on the modes a Fourier component may change = every stored mode that is
            neither on a Nyquist plane nor the DC mode (``fli.ic`` convention 5);
    "mult": float64, the multiplicity of ``fli.ic`` convention 6 (1 on m_z = 0 and m_z = n/2,
            2 elsewhere).
    The band contains no self-conjugate mode: on the m_z = 0 plane those have every m_i in
    {0, n/2}, i.e. they are the DC mode or lie on a Nyquist plane."""
    band = ~np.asarray(table.nyquist, dtype=bool)
    band[0, 0, 0] = False
    return {
        "band": jnp.asarray(band),
        "mult": jnp.asarray(np.asarray(table.mult, dtype=np.float64)),
    }


def _check_params_length(components: tuple, params: Sequence[dict]) -> None:
    if len(params) != len(components):
        raise ConfigError(
            f"params has {len(params)} entries for a transform of {len(components)} components "
            f"({[c.kind for c in components]}); give one dict of arrays per component"
        )


@dataclass(frozen=True)
class Transform:
    """A chain of components (first to last = q -> x).  Holds no arrays; hashable."""

    components: tuple[Component, ...]

    @property
    def kinds(self) -> tuple[str, ...]:
        """The component kinds in chain order."""
        return tuple(c.kind for c in self.components)

    def forward(
        self, params: tuple[dict, ...], q: Position, aux: dict
    ) -> tuple[Array, Array, Array]:
        """q -> (theta_u, w, logdet): components applied first to last, logdets summed.

        q: {"theta": (n_theta,) real, "z": (ng, ng, ng) real}.  Returns theta_u (n_theta,) real,
        w (ng, ng, ng) real and logdet = log|det dT/dq|, a real scalar."""
        _check_params_length(self.components, params)
        theta, z = q["theta"], q["z"]
        logdet = jnp.zeros((), dtype=jnp.result_type(theta, z, float))
        for comp, p in zip(self.components, params, strict=True):
            theta, z, ld = comp.forward(p, theta, z, aux)
            logdet = logdet + ld
        return theta, z, logdet

    def inverse(self, params: tuple[dict, ...], theta_u: Array, w: Array, aux: dict) -> Position:
        """(theta_u, w) -> q = {"theta": (n_theta,), "z": (ng, ng, ng)}: components inverted
        last to first."""
        _check_params_length(self.components, params)
        theta, z = theta_u, w
        for comp, p in zip(reversed(self.components), reversed(tuple(params)), strict=True):
            theta, z = comp.inverse(p, theta, z, aux)
        return {"theta": theta, "z": z}

    def identity(self, n_theta: int, ng: int) -> tuple[dict, ...]:
        """Host side.  The params of the identity map, one dict per component."""
        return tuple(c.identity(n_theta, ng) for c in self.components)

    def validate(self, params: Sequence[dict], aux: dict) -> None:
        """Host side.  ConfigError on a wrong number of params or invalid component arrays."""
        _check_params_length(self.components, params)
        for comp, p in zip(self.components, params, strict=True):
            comp.validate(p, aux)


def make_transform(kinds: Sequence[str]) -> Transform:
    """The transform of the registered component kinds, in chain order (q -> x).

    ConfigError on an unknown kind, listing the registered kinds.  An empty sequence gives the
    identity map with logdet 0."""
    if isinstance(kinds, str):
        raise ConfigError(
            f"kinds = {kinds!r} is a string; give a sequence of kinds, e.g. [{kinds!r}]"
        )
    comps = []
    for kind in kinds:
        if kind not in _REGISTRY:
            raise ConfigError(
                f"unknown transform component kind {kind!r}; registered kinds: "
                f"{list(registered_kinds())}"
            )
        comps.append(_REGISTRY[kind]())
    return Transform(components=tuple(comps))


def to_arrays(transform: Transform, params: tuple[dict, ...]) -> dict[str, np.ndarray]:
    """npz-ready spec: "kinds" (1-d unicode array) and "c<i>.<name>" for every array of
    component i (host numpy copies, dtype unchanged)."""
    _check_params_length(transform.components, params)
    out: dict[str, np.ndarray] = {KINDS_KEY: np.array(transform.kinds, dtype=np.str_)}
    for i, p in enumerate(params):
        for name, value in p.items():
            out[f"{COMPONENT_PREFIX}{i}{KEY_SEPARATOR}{name}"] = np.array(value)
    return out


def _split_key(key: str, n_comp: int) -> tuple[int, str]:
    """(i, name) of a "c<i>.<name>" key; ConfigError on any other key."""
    head, sep, name = key.partition(KEY_SEPARATOR)
    index = head[len(COMPONENT_PREFIX) :]
    if not (sep and name and head.startswith(COMPONENT_PREFIX) and index.isdigit()):
        raise ConfigError(
            f"transform spec key {key!r} is not '{KINDS_KEY}' or 'c<i>.<name>'; "
            f"write the spec with fli.transforms.to_arrays"
        )
    i = int(index)
    if i >= n_comp:
        raise ConfigError(
            f"transform spec key {key!r} refers to component {i}, but '{KINDS_KEY}' lists only "
            f"{n_comp} components; write the spec with fli.transforms.to_arrays"
        )
    return i, name


def from_arrays(arrays: Mapping[str, np.ndarray]) -> tuple[Transform, tuple[dict, ...]]:
    """Inverse of :func:`to_arrays` (a dict or an ``np.load`` result).

    Returns the transform and its params (dicts of jax arrays, values bit-identical to the
    stored ones).  ConfigError if "kinds" is missing or not 1-d, on a malformed key, or if a
    component's array names differ from those of its identity params."""
    if KINDS_KEY not in arrays:
        raise ConfigError(f"transform spec has no '{KINDS_KEY}' entry; write it with to_arrays")
    kinds_arr = np.asarray(arrays[KINDS_KEY])
    if kinds_arr.ndim != 1:
        raise ConfigError(
            f"transform spec '{KINDS_KEY}' has shape {kinds_arr.shape}; it must be 1-d"
        )
    transform = make_transform([str(k) for k in kinds_arr])
    n_comp = len(transform.components)
    params: list[dict] = [{} for _ in range(n_comp)]
    for key in arrays:
        if key == KINDS_KEY:
            continue
        i, name = _split_key(key, n_comp)
        params[i][name] = jnp.asarray(np.asarray(arrays[key]))
    for i, comp in enumerate(transform.components):
        expected = set(comp.identity(_PROBE_N_THETA, _PROBE_NG))
        if set(params[i]) != expected:
            raise ConfigError(
                f"transform spec component {i} ({comp.kind!r}) has arrays {sorted(params[i])}; "
                f"expected {sorted(expected)}"
            )
    return transform, tuple(params)
