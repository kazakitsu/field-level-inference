"""Coordinate transforms of the sampler (design 5.1): the component protocol, composition, the
npz spec, and the Core components ``global_affine`` and ``fourier_diag``.

Importing this module registers the Core component kinds.

Coordinate maps T: q -> x of the sampler, built as a chain of components (design 5.1).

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

Component ``global_affine``: theta' = m + L @ theta, z' = z (design 5.1, ``GlobalAffine``).

``p = {"m": (n_theta,) float64, "L": (n_theta, n_theta) float64}`` with L lower triangular and a
positive diagonal; log|det| = sum(log(diag L)), a constant.  Sampling the unit-metric target in
theta is equivalent to HMC in theta' with the dense mass matrix M of inverse M^-1 = L L^T.

Component ``fourier_diag``: a diagonal Fourier-space scaling of the IC (design 5.1,
``FourierDiag``), theta' = theta.

With F the orthonormal real FFT (``jnp.fft.rfftn(z, norm="ortho")``), B = ``aux["band"]``,
S = ``p["S"]`` (ng, ng, ng // 2 + 1) real:

    forward:  w = z + F^-1[ where(B, (S - 1) F z, 0) ]
    inverse:  z = w + F^-1[ where(B, (1 / S - 1) F w, 0) ]
    logdet  = sum over B of mult * log(S)

The map is written as the identity plus a correction on the band, not as ``F^-1[S F z]``: the
modes outside the band (the Nyquist planes and the DC mode) pass through unchanged, bit for bit
when S = 1, so the map stays an exact bijection even with an FFT that cannot represent the Nyquist
planes (the slab FFT of lss_utils drops them; design 5.1, 7.3).

S must be positive and even under k -> -k on the m_z = 0 plane within the band.  Then the
correction is the inverse transform of a Hermitian spectrum, w is real, F w = S F z on the band,
and every real degree of freedom of a band mode is scaled by S: hence the multiplicity of
``fli.ic`` convention 6 in the log-determinant.  The band holds no self-conjugate mode
(``make_aux``).  Values of S outside the band are ignored.  Equivalent to HMC with a diagonal
mass matrix of the IC in Fourier space, inverse mass S^2 per mode.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from fli.errors import ConfigError
from fli.ic import MIN_GRID_SIZE, ModeTable, kz0_mirror

__all__ = [
    "CORE_KINDS",
    "Component",
    "FourierDiag",
    "GlobalAffine",
    "Position",
    "Transform",
    "from_arrays",
    "make_aux",
    "make_transform",
    "register",
    "registered_kinds",
    "symmetrize_scale",
    "to_arrays",
]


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

# The components of the Core sampler (dense global block + diagonal Fourier IC metric).
CORE_KINDS = ("global_affine", "fourier_diag")

# The three grid axes of z (also with a leading batch axis under vmap they are the last three).
_FIELD_AXES = (-3, -2, -1)


# --- Component protocol, composition and npz spec ---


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


# --- Component global_affine ---


def _host(p: dict, name: str) -> np.ndarray:
    if name not in p:
        raise ConfigError(f"global_affine params have no {name!r} array; give 'm' and 'L'")
    return np.asarray(p[name], dtype=np.float64)


@dataclass(frozen=True)
class GlobalAffine:
    """theta' = m + L @ theta (L lower triangular, diag L > 0), z' = z."""

    kind: ClassVar[str] = "global_affine"

    def forward(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array, Array]:
        """theta (n_theta,) real -> m + L @ theta; z (ng, ng, ng) unchanged;
        logdet = sum(log(diag L))."""
        L = p["L"]
        theta_new = p["m"] + L @ theta
        logdet = jnp.sum(jnp.log(jnp.diagonal(L)))
        return theta_new, z, logdet

    def inverse(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array]:
        """theta' -> L^-1 (theta' - m) by a lower-triangular solve; z unchanged."""
        return solve_triangular(p["L"], theta - p["m"], lower=True), z

    def validate(self, p: dict, aux: dict) -> None:
        """ConfigError unless m is (n,) and finite, and L is (n, n), finite, with a strictly
        upper part exactly zero and a positive diagonal."""
        m, L = _host(p, "m"), _host(p, "L")
        if m.ndim != 1 or L.shape != (m.size, m.size):
            raise ConfigError(
                f"global_affine m has shape {m.shape} and L {L.shape}; they must be (n,) and "
                f"(n, n) with n = n_theta"
            )
        if not np.all(np.isfinite(m)) or not np.all(np.isfinite(L)):
            raise ConfigError("global_affine m or L has non-finite entries; give finite arrays")
        if np.any(np.triu(L, k=1) != 0.0):
            raise ConfigError(
                "global_affine L has a non-zero strictly upper triangle; L must be lower "
                "triangular (e.g. a Cholesky factor of the inverse mass matrix)"
            )
        diag = np.diagonal(L)
        if not np.all(diag > 0.0):
            raise ConfigError(
                f"global_affine L has diagonal {diag.tolist()}; every diagonal entry must be > 0"
            )

    def identity(self, n_theta: int, ng: int) -> dict:
        """m = 0, L = I (float64)."""
        return {
            "m": jnp.zeros((n_theta,), dtype=jnp.float64),
            "L": jnp.eye(n_theta, dtype=jnp.float64),
        }


# --- Component fourier_diag ---


def _band_correction(x: Array, factor: Array, band: Array) -> Array:
    """F^-1[ where(band, factor * F x, 0) ] for x (ng, ng, ng) real; factor real on the layout."""
    xk = jnp.fft.rfftn(x, axes=_FIELD_AXES, norm="ortho")
    ck = jnp.where(band, factor * xk, 0.0)
    return jnp.fft.irfftn(ck, s=x.shape[-3:], axes=_FIELD_AXES, norm="ortho")


def _band_scale(p: dict, aux: dict) -> Array:
    # S on the band and 1 elsewhere: out-of-band values never reach the value or the gradient.
    return jnp.where(aux["band"], p["S"], 1.0)


def symmetrize_scale(S: np.ndarray) -> np.ndarray:
    """Host side.  A float64 copy of S, (n, n, n // 2 + 1) real, whose m_z = 0 plane is exactly
    even: the average of S(k) and S(-k) there.  Other planes are copied unchanged."""
    out = np.array(S, dtype=np.float64, copy=True)
    # a + b == b + a exactly in floating point, so the result is exactly even.
    out[..., 0] = 0.5 * (out[..., 0] + kz0_mirror(out))
    return out


@dataclass(frozen=True)
class FourierDiag:
    """w = z + F^-1[where(B, (S - 1) F z, 0)], theta' = theta."""

    kind: ClassVar[str] = "fourier_diag"

    def forward(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array, Array]:
        """z (ng, ng, ng) real -> w (ng, ng, ng) real; theta unchanged;
        logdet = sum over the band of mult * log(S)."""
        S = _band_scale(p, aux)
        w = z + _band_correction(z, S - 1.0, aux["band"])
        logdet = jnp.sum(jnp.where(aux["band"], aux["mult"] * jnp.log(S), 0.0))
        return theta, w, logdet

    def inverse(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array]:
        """w (ng, ng, ng) real -> z = w + F^-1[where(B, (1 / S - 1) F w, 0)]; theta unchanged."""
        S = _band_scale(p, aux)
        return theta, z + _band_correction(z, 1.0 / S - 1.0, aux["band"])

    def validate(self, p: dict, aux: dict) -> None:
        """ConfigError unless S has the shape of aux["band"], is finite and > 0 everywhere, and
        is exactly even under k -> -k on the m_z = 0 plane within the band."""
        if "S" not in p:
            raise ConfigError("fourier_diag params have no 'S' array; give 'S'")
        S = np.asarray(p["S"], dtype=np.float64)
        band = np.asarray(aux["band"], dtype=bool)
        if S.shape != band.shape:
            raise ConfigError(
                f"fourier_diag S has shape {S.shape}; it must have the rfftn layout {band.shape}"
            )
        if not np.all(np.isfinite(S)):
            raise ConfigError("fourier_diag S has non-finite entries; give a finite scale")
        if not np.all(S > 0.0):
            raise ConfigError(
                f"fourier_diag S has min {S.min()!r}; every entry must be > 0 (use 1 outside "
                f"the band)"
            )
        band0 = band[..., 0]
        odd = band0 & (S[..., 0] != kz0_mirror(S))
        if np.any(odd):
            raise ConfigError(
                f"fourier_diag S is not even under k -> -k on the m_z = 0 plane at "
                f"{int(odd.sum())} band modes; apply fli.transforms.symmetrize_scale"
            )

    def identity(self, n_theta: int, ng: int) -> dict:
        """S = 1 on the rfftn layout (ng, ng, ng // 2 + 1) (float64)."""
        return {"S": jnp.ones((ng, ng, ng // 2 + 1), dtype=jnp.float64)}


# --- Registration of the Core components ---

register(GlobalAffine.kind, GlobalAffine)
register(FourierDiag.kind, FourierDiag)
