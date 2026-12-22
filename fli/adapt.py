"""Warmup building blocks (design 5.3): the segment schedule, the estimators that turn the draws of
a window into transform arrays, and the step-size adaptation.  The loop that uses them is the
runner's.

Warmup segment schedule (design 5.3): Stan's fast / slow / fast window layout.

A schedule is a tuple of ``Segment``s covering warmup iterations 0 .. n - 1 contiguously.  A
"buffer" adapts the step size only (stages w1 and w3); a "window" also accumulates the statistics
of the transform (stage w2), which is updated at the end of the window.  The rules are those of
``stan_windows`` in ``scripts/refactor_probes/proto3d/sampling.py`` and of Stan's
``windowed_adaptation``.

Host-side estimators that turn the draws of one warmup window into transform arrays (design
5.3): the global affine block (m, L) of ``global_affine`` and the per-mode scale S of
``fourier_diag``.  Rules of ``theta_block_update`` (``scripts/refactor_probes/proto3d/
sampling.py``) and ``adapted_scale`` (``.../proto3d/transforms.py``).

An ``AdaptError`` means the estimate cannot be formed from this window; the caller keeps the
previous arrays.  Malformed arguments (wrong shapes or types) raise ``ConfigError``.

Step-size adaptation (design 5.3): thin wrappers over blackjax's dual averaging and initial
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

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial, reduce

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
from fli.transforms import symmetrize_scale

__all__ = [
    "BASE_WINDOW",
    "DA_FIELDS",
    "DA_GAMMA",
    "DA_KAPPA",
    "DA_T0",
    "INIT_BUFFER",
    "MIN_VARIANCE",
    "SHORT_INIT_FRACTION",
    "SHORT_TERM_FRACTION",
    "SHORT_WARMUP",
    "SHRINK_COUNT",
    "SHRINK_FLOOR",
    "TERM_BUFFER",
    "AdaptError",
    "Segment",
    "condition_number",
    "da_current",
    "da_final",
    "da_from_arrays",
    "da_init",
    "da_to_arrays",
    "da_update",
    "find_initial_step_size",
    "fourier_scale",
    "global_block",
    "locate",
    "piece_length",
    "step_only_schedule",
    "warmup_schedule",
]


# Stan's defaults (numpyro uses the same): initial fast buffer, final fast buffer, first slow
# window.
INIT_BUFFER, TERM_BUFFER, BASE_WINDOW = 75, 50, 25
# Below this many iterations only the step size is adapted (one buffer).
SHORT_WARMUP = 20
# Stan's rule when init_buffer + base_window + term_buffer does not fit into the warmup.
SHORT_INIT_FRACTION, SHORT_TERM_FRACTION = 0.15, 0.10

SEGMENT_KINDS = ("buffer", "window")

# Stan's covariance shrinkage: weight n / (n + SHRINK_COUNT) on the estimate.
SHRINK_COUNT = 5.0
# Stan's regularization: SHRINK_FLOOR * SHRINK_COUNT / (n + SHRINK_COUNT) added to the variances
# (relative to each variance for the global block, absolute for the Fourier scale; design 5.3).
SHRINK_FLOOR = 1.0e-3
# Lower bound on a per-mode variance before the square root (prototype ``adapted_scale``).
MIN_VARIANCE = 1.0e-12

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


# --- Segment schedule ---


@dataclass(frozen=True)
class Segment:
    """One segment of the warmup.

    kind:   "buffer" (step size only) | "window" (step size + transform statistics);
    start:  first warmup iteration of the segment (>= 0);
    length: number of iterations (> 0)."""

    kind: str
    start: int
    length: int

    def __post_init__(self) -> None:
        if self.kind not in SEGMENT_KINDS:
            raise ConfigError(f"Segment kind={self.kind!r}; use one of {SEGMENT_KINDS}")
        if self.start < 0:
            raise ConfigError(f"Segment start={self.start}; it must be >= 0")
        if self.length <= 0:
            raise ConfigError(f"Segment length={self.length}; it must be > 0")

    @property
    def end(self) -> int:
        """One past the last iteration of the segment."""
        return self.start + self.length


def _as_int(value: object, key: str) -> int:
    try:
        return operator.index(value)
    except TypeError:
        raise ConfigError(f"{key}={value!r} is not an integer; give an int") from None


def _build(kinds_lengths: Sequence[tuple[str, int]]) -> tuple[Segment, ...]:
    """Segments laid end to end from (kind, length) pairs; zero lengths are dropped."""
    out = []
    start = 0
    for kind, length in kinds_lengths:
        if length > 0:
            out.append(Segment(kind, start, length))
            start += length
    return tuple(out)


def _slow_windows(start: int, end_slow: int, base_window: int) -> list[tuple[str, int]]:
    """Doubling windows from ``start`` to ``end_slow``; a window absorbs the rest of the slow phase
    when the next one (twice as wide) would not fit entirely (``stan_windows``)."""
    out = []
    width = base_window
    while start < end_slow:
        end = start + width
        if end + 2 * width > end_slow:
            end = end_slow
        out.append(("window", end - start))
        start = end
        width *= 2
    return out


def warmup_schedule(
    n_warmup: int,
    *,
    init_buffer: int = INIT_BUFFER,
    term_buffer: int = TERM_BUFFER,
    base_window: int = BASE_WINDOW,
) -> tuple[Segment, ...]:
    """Stan's warmup schedule of ``n_warmup`` iterations.

    n == 0: (); 0 < n < SHORT_WARMUP: one buffer of n;
    init_buffer + base_window + term_buffer > n: buffer int(0.15 n), window, buffer int(0.10 n);
    otherwise buffer(init_buffer), windows base_window, 2 base_window, ... (the last absorbs the
    rest of the slow phase), buffer(term_buffer).  ConfigError for a negative n or a
    non-positive buffer / window size."""
    n = _as_int(n_warmup, "n_warmup")
    sizes = {"init_buffer": init_buffer, "term_buffer": term_buffer, "base_window": base_window}
    for key, value in sizes.items():
        if _as_int(value, key) <= 0:
            raise ConfigError(f"{key}={value}; it must be a positive number of iterations")
    if n < 0:
        raise ConfigError(f"n_warmup={n}; it must be >= 0")
    if n == 0:
        return ()
    if n < SHORT_WARMUP:
        return _build([("buffer", n)])
    if init_buffer + base_window + term_buffer > n:
        init = int(SHORT_INIT_FRACTION * n)
        term = int(SHORT_TERM_FRACTION * n)
        return _build([("buffer", init), ("window", n - init - term), ("buffer", term)])
    slow = _slow_windows(init_buffer, n - term_buffer, base_window)
    return _build([("buffer", init_buffer), *slow, ("buffer", term_buffer)])


def step_only_schedule(n: int) -> tuple[Segment, ...]:
    """One buffer of n iterations (() for n == 0); ConfigError for a negative n."""
    n = _as_int(n, "n")
    if n < 0:
        raise ConfigError(f"n={n}; it must be >= 0")
    return _build([("buffer", n)])


def piece_length(schedule: Sequence[Segment]) -> int:
    """gcd of the segment lengths (1 for an empty schedule): the length of the jitted scan that
    tiles every segment."""
    if len(schedule) == 0:
        return 1
    return reduce(math.gcd, (s.length for s in schedule))


def locate(schedule: Sequence[Segment], t: int) -> tuple[int, int]:
    """(index of the segment that holds warmup iteration t, offset inside it); t == total length
    returns (len(schedule), 0).  ConfigError for t < 0 or t > total length."""
    t = _as_int(t, "t")
    total = sum(s.length for s in schedule)
    if t < 0 or t > total:
        raise ConfigError(f"t={t} is outside the schedule of {total} iterations")
    for i, seg in enumerate(schedule):
        if seg.start <= t < seg.end:
            return i, t - seg.start
    return len(schedule), 0


# --- Window estimators ---


class AdaptError(RuntimeError):
    """The estimate cannot be formed from this window; the caller keeps the old arrays."""


def _shrink_weights(n: int) -> tuple[float, float]:
    """(weight of the estimate, weight of the floor) = (n / (n + 5), 5 / (n + 5))."""
    return n / (n + SHRINK_COUNT), SHRINK_COUNT / (n + SHRINK_COUNT)


def global_block(theta_u_draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, n_theta) real draws of theta_u of one window (pooled over chains) -> (m, L) of
    ``global_affine``: m (n_theta,) = mean; L (n_theta, n_theta) lower triangular with
    L L^T = C = n/(n+5) Cov + SHRINK_FLOOR * 5/(n+5) * diag(Cov), Cov the unbiased (ddof = 1)
    sample covariance.

    The floor is RELATIVE to each estimated variance (design 5.3: an absolute floor distorts
    parameters whose variance is tiny).  AdaptError if n < 2, if the draws are not finite, if a
    column is constant or its variance is not positive and finite, or if the Cholesky
    factorization fails.  ConfigError if the draws are not a 2-d array."""
    t = np.asarray(theta_u_draws, dtype=np.float64)
    if t.ndim != 2:
        raise ConfigError(f"theta_u_draws has shape {t.shape}; give an (n_draws, n_theta) array")
    n = t.shape[0]
    if n < 2:
        raise AdaptError(f"global block needs >= 2 draws, got {n}")
    if not np.all(np.isfinite(t)):
        raise AdaptError("global block draws are not all finite")
    # A constant column need not give a variance of exactly 0 (the mean of n copies of a
    # non-dyadic value can round), so it is detected directly.
    constant = np.max(t, axis=0) == np.min(t, axis=0)
    if np.any(constant):
        raise AdaptError(f"theta_u columns {np.flatnonzero(constant).tolist()} are constant")
    m = t.mean(axis=0)
    cov = np.atleast_2d(np.cov(t, rowvar=False, ddof=1))
    var = np.diag(cov)
    if not (np.all(np.isfinite(cov)) and np.all(var > 0.0)):
        raise AdaptError(f"global block variances are not positive and finite: {var.tolist()}")
    w_est, w_floor = _shrink_weights(n)
    C = w_est * cov + SHRINK_FLOOR * w_floor * np.diag(var)
    try:
        L = np.linalg.cholesky(C)
    except np.linalg.LinAlgError as err:
        raise AdaptError(f"Cholesky factorization of the global block failed: {err}") from err
    if not np.all(np.isfinite(L)):
        raise AdaptError("Cholesky factor of the global block is not finite")
    return m, L


def fourier_scale(sum_W: np.ndarray, sum_W2: np.ndarray, n: int, band: np.ndarray) -> np.ndarray:
    """Per-mode scale S of ``fourier_diag``, (ng, ng, ng // 2 + 1) real float64.

    sum_W:  (ng, ng, ng // 2 + 1) complex, sum over the n draws of one chain's window of
            W = rfftn(w, norm="ortho") (w unit white noise a priori, so a complex band mode has
            prior variance E|W|^2 = 1);
    sum_W2: same shape, real, the sum of |W|^2;
    band:   same shape, bool, the modes ``fourier_diag`` acts on (``make_aux(...)["band"]``).

    var = (sum_W2 / n - |sum_W / n|^2) * n / (n - 1)          (variance of a complex mode)
    var <- n/(n+5) var + SHRINK_FLOOR * 5/(n+5)    (absolute floor: the prior variance is 1)
    S = sqrt(max(var, MIN_VARIANCE)) on the band, 1 outside, then ``symmetrize_scale`` (exactly
    even on the m_z = 0 plane).  AdaptError if n < 2 or a band value is not finite; ConfigError
    if the shapes differ."""
    sW = np.asarray(sum_W, dtype=np.complex128)
    sW2 = np.asarray(sum_W2, dtype=np.float64)
    band = np.asarray(band, dtype=bool)
    if sW.shape != band.shape or sW2.shape != band.shape:
        raise ConfigError(
            f"fourier_scale sum_W {sW.shape}, sum_W2 {sW2.shape} and band {band.shape} must "
            f"have the same rfftn layout"
        )
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ConfigError(f"fourier_scale n={n!r}; give the number of draws as an int")
    if n < 2:
        raise AdaptError(f"fourier scale needs >= 2 draws, got {n}")
    mean = sW / n
    var = (sW2 / n - np.abs(mean) ** 2) * (n / (n - 1.0))
    if not np.all(np.isfinite(var[band])):
        raise AdaptError("fourier scale sums are not finite on the band")
    w_est, w_floor = _shrink_weights(n)
    var = w_est * var + SHRINK_FLOOR * w_floor
    S = np.where(band, np.sqrt(np.maximum(var, MIN_VARIANCE)), 1.0)
    return symmetrize_scale(S)


def condition_number(L: np.ndarray) -> float:
    """Condition number of C = L L^T for L (n_theta, n_theta) real: (s_max / s_min)^2 with s the
    singular values of L (more accurate than forming C); inf if L is singular."""
    s = np.linalg.svd(np.atleast_2d(np.asarray(L, dtype=np.float64)), compute_uv=False)
    if s[-1] == 0.0:
        return float("inf")
    return float((s[0] / s[-1]) ** 2)


# --- Step-size adaptation ---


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
