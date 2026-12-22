"""The two compiled loops of a chain (design 3.4, 6.1, 6.5) and their small jitted helpers.

Both loops have a STATIC number of iterations and a traced ``n_valid``: iteration i runs only if
i < n_valid (``lax.cond``); a skipped iteration leaves the carry bit for bit unchanged and writes
zeros.  One compilation therefore serves every piece / batch of a phase, including the short
last one.  Every transition t draws its key from ``transition_key(seed, chain, phase, t,
PURPOSE_TRAJECTORY)`` (t counted within the phase), and every saved quantity is computed from the
state after the transition without feeding back, so the chain does not depend on the piece /
batch length, the thinning grouping, the window flag ``collect`` or the IC power output.

The jitted functions are memoized on what their traces read (the posterior object, transform,
kernel, seed, target acceptance, thinning, ic_pk, chain and length), not on the run directory, so
that contexts of one posterior in several run directories share one compilation.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable

import jax
import jax.numpy as jnp

from fli.adapt import da_current, da_update
from fli.ic import w_to_gauss
from fli.kernels import PHASE_SAMPLING, PHASE_WARMUP, PURPOSE_TRAJECTORY, transition_key
from fli.runner.target import canonical, draw_outputs, logdensity_fn

__all__ = [
    "MIN_SCAN_LENGTH",
    "WARMUP_TRACE_NAMES",
    "STAT_NAMES",
    "zero_window",
    "zero_ic",
    "make_warmup_piece",
    "make_sampling_batch",
    "first_call",
    "int_arg",
    "init_state_fn",
    "canonical_fn",
    "inverse_fn",
]

# Smallest scan length actually compiled.  A precaution, not an observed failure: XLA may
# simplify a loop of trip count 1 into straight-line code of the caller, whose fusion could
# differ from the loop body of longer batches; with at least 2 iterations every length runs the
# same loop body (the extra iteration is skipped).
MIN_SCAN_LENGTH = 2
# Columns of the warmup trace (one row per iteration).
WARMUP_TRACE_NAMES = ("theta_u", "step_size", "accept_prob", "n_grad", "diverged")
# Per-draw statistics over the `thin` transitions of a draw.
STAT_NAMES = ("n_grad", "n_steps", "path_length", "accept_prob", "diverged", "tree_depth", "energy")

# Memo of the jitted functions (see the module docstring); holds compiled code, never chain state.
_COMPILED: dict[Hashable, Callable] = {}
# ids of the memoized functions already called in this process (their first call compiles).
_CALLED: set[int] = set()


def _memo(key: Hashable, build: Callable[[], Callable]) -> Callable:
    fn = _COMPILED.get(key)
    if fn is None:
        fn = _COMPILED[key] = build()
    return fn


def int_arg(x: int) -> jax.Array:
    """An int64 0-d array: the type of t_start and n_valid (a Python int would be weak-typed)."""
    return jnp.asarray(x, dtype=jnp.int64)


def first_call(fn: Callable) -> bool:
    """True the first time it is asked about a memoized function in this process (that call
    includes the compilation, so its wall time is not a measure of the transitions)."""
    new = id(fn) not in _CALLED
    _CALLED.add(id(fn))
    return new


def _trace_key(ctx) -> tuple:
    """What the traces of a context read; the run directory is not part of it."""
    s = ctx.cfg.sampler
    return (ctx.post, ctx.transform, ctx.kernel, id(ctx.taux), s.seed, s.target_accept)


def _zeros(shapes):
    return jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)


def _skipping(run: Callable) -> Callable:
    """(carry, x) -> run(carry, x) if valid else (carry unchanged, zeros of run's output)."""

    def skip(carry, x):
        return carry, _zeros(jax.eval_shape(run, carry, x)[1])

    def body(valid, carry, x):
        return jax.lax.cond(valid, run, skip, carry, x)

    return body


def zero_window(ctx) -> dict:
    """Empty window statistics: {"n": 0.0, "sum_W": complex128 (ng, ng, ng // 2 + 1) zeros,
    "sum_W2": float64 zeros} (W = rfftn(w, norm="ortho"))."""
    ng = ctx.cfg.grid.ng
    shape = (ng, ng, ng // 2 + 1)
    return {
        "n": jnp.zeros((), jnp.float64),
        "sum_W": jnp.zeros(shape, jnp.complex128),
        "sum_W2": jnp.zeros(shape, jnp.float64),
    }


def zero_ic(ctx) -> dict:
    """Empty IC reductions: count (int64), sum_g (complex128 (ng, ng, ng // 2 + 1)), sum_g2
    (float64), map_logp (-inf), map_w (float64 (ng, ng, ng) zeros)."""
    ng = ctx.cfg.grid.ng
    shape = (ng, ng, ng // 2 + 1)
    return {
        "count": jnp.zeros((), jnp.int64),
        "sum_g": jnp.zeros(shape, jnp.complex128),
        "sum_g2": jnp.zeros(shape, jnp.float64),
        "map_logp": jnp.asarray(-jnp.inf, jnp.float64),
        "map_w": jnp.zeros((ng, ng, ng), jnp.float64),
    }


def _build_warmup_piece(ctx, chain: int, length: int) -> Callable:
    kernel, seed = ctx.kernel, ctx.cfg.sampler.seed
    target = ctx.cfg.sampler.target_accept
    n_scan = max(length, MIN_SCAN_LENGTH)

    def piece(kstate, da, acc, tparams, data, t_start, n_valid, collect):
        logdensity = logdensity_fn(ctx, tparams, data)

        def transition(carry, i):
            kstate, da, acc = carry
            key = transition_key(seed, chain, PHASE_WARMUP, t_start + i, PURPOSE_TRAJECTORY)
            eps = da_current(da)
            kstate, info = kernel.step(key, kstate, logdensity, {"step_size": eps})
            da = da_update(da, info.accept_prob, target)
            theta_u, w, _ = canonical(ctx, tparams, kernel.position(kstate))
            W = jnp.fft.rfftn(w, norm="ortho")
            acc = {
                "n": acc["n"] + collect,
                "sum_W": acc["sum_W"] + collect * W,
                "sum_W2": acc["sum_W2"] + collect * (W.real**2 + W.imag**2),
            }
            row = {
                "theta_u": theta_u,
                "step_size": eps,
                "accept_prob": info.accept_prob,
                "n_grad": info.n_grad,
                "diverged": info.diverged,
            }
            return (kstate, da, acc), row

        guarded = _skipping(transition)

        def body(carry, i):
            return guarded(i < n_valid, carry, i)

        (kstate, da, acc), trace = jax.lax.scan(body, (kstate, da, acc), jnp.arange(n_scan))
        return kstate, da, acc, jax.tree.map(lambda x: x[:length], trace)

    return jax.jit(piece)


def make_warmup_piece(ctx, chain: int, length: int) -> Callable:
    """jitted f(kstate, da, acc, tparams, data, t_start, n_valid, collect) -> (kstate, da, acc,
    trace) running warmup iterations t_start .. t_start + n_valid - 1 (static `length` >=
    n_valid).

    Iteration t: key = transition_key(seed, chain, PHASE_WARMUP, t, PURPOSE_TRAJECTORY); eps =
    da_current(da); one kernel step with {"step_size": eps}; da = da_update(da, accept_prob,
    target); the window sums of W = rfftn(w, norm="ortho") of the new canonical w gain collect *
    (1, W, |W|^2) (collect: float64 0 or 1).  trace: {"theta_u" (length, n_theta), "step_size",
    "accept_prob", "n_grad", "diverged" (length,)}, zero rows for skipped iterations.
    t_start, n_valid: int64 0-d arrays.  Memoized (one compilation per length)."""
    key = ("warmup", _trace_key(ctx), chain, length)
    return _memo(key, lambda: _build_warmup_piece(ctx, chain, length))


def _ic_update(ctx, ic: dict, w: jax.Array, logp: jax.Array) -> dict:
    """The IC reductions after one draw: count, sum of gauss_k and |gauss_k|^2, and the state of
    largest logp so far (strictly larger replaces, so ties keep the earlier state)."""
    g = w_to_gauss(ctx.post.model.setup.grid_lin, w)
    better = logp > ic["map_logp"]
    return {
        "count": ic["count"] + 1,
        "sum_g": ic["sum_g"] + g,
        "sum_g2": ic["sum_g2"] + (g.real**2 + g.imag**2),
        "map_logp": jnp.where(better, logp, ic["map_logp"]),
        "map_w": jnp.where(better, w, ic["map_w"]),
    }


def _draw_stats(infos, length: int, thin: int) -> dict:
    """Per-draw statistics from the per-transition StepInfo rows (length * thin, ...)."""
    f = {name: getattr(infos, name).reshape(length, thin) for name in infos._fields}
    return {
        "n_grad": jnp.sum(f["n_grad"].astype(jnp.int64), axis=1),
        "n_steps": jnp.sum(f["n_steps"].astype(jnp.int64), axis=1),
        "path_length": jnp.sum(f["path_length"], axis=1),
        "accept_prob": jnp.mean(f["accept_prob"], axis=1),
        "diverged": jnp.any(f["diverged"], axis=1),
        "tree_depth": jnp.max(f["tree_depth"], axis=1),
        "energy": f["energy"][:, -1],
    }


def _build_sampling_batch(ctx, chain: int, length: int) -> Callable:
    kernel, seed, thin = ctx.kernel, ctx.cfg.sampler.seed, ctx.cfg.output.thin
    n_trans = length * thin
    n_scan = max(n_trans, MIN_SCAN_LENGTH)

    def batch(kstate, tuned, tparams, data, t_start, n_valid, ic):
        logdensity = logdensity_fn(ctx, tparams, data)

        def step(kstate, j):
            key = transition_key(seed, chain, PHASE_SAMPLING, t_start + j, PURPOSE_TRAJECTORY)
            return kernel.step(key, kstate, logdensity, tuned)

        def save(ic, kstate):
            q = kernel.position(kstate)
            out = draw_outputs(ctx, tparams, data, q)
            _, w, _ = canonical(ctx, tparams, q)
            return _ic_update(ctx, ic, w, out["logp"]), out

        guarded_step, guarded_save = _skipping(step), _skipping(save)

        def body(carry, j):
            kstate, ic = carry
            valid = j < n_valid * thin
            kstate, info = guarded_step(valid, kstate, j)
            ic, out = guarded_save(valid & (j % thin == thin - 1), ic, kstate)
            return (kstate, ic), (info, out)

        (kstate, ic), (infos, outs) = jax.lax.scan(body, (kstate, ic), jnp.arange(n_scan))
        infos = jax.tree.map(lambda x: x[:n_trans], infos)
        outputs = jax.tree.map(
            lambda x: x[:n_trans].reshape(length, thin, *x.shape[1:])[:, -1], outs
        )
        return kstate, ic, outputs, _draw_stats(infos, length, thin)

    return jax.jit(batch)


def make_sampling_batch(ctx, chain: int, length: int) -> Callable:
    """jitted f(kstate, tuned, tparams, data, t_start, n_valid, ic) -> (kstate, ic, outputs,
    stats) running draws 0 .. n_valid - 1 of a batch of static `length` draws.

    Draw d: `thin` transitions with keys transition_key(seed, chain, PHASE_SAMPLING, t_start +
    d * thin + j, PURPOSE_TRAJECTORY), j = 0 .. thin - 1, at the fixed `tuned`; outputs (each
    (length, ...)): `target.draw_outputs` of the state after the last of them; stats (each
    (length,)): n_grad, n_steps, path_length (sums, int64 / int64 / float64), accept_prob
    (mean), diverged (any), tree_depth (max), energy (last); ic: `zero_ic` layout, updated with
    gauss_k = w_to_gauss(grid_lin, w) of every draw.  Rows of skipped draws are zero.
    t_start, n_valid: int64 0-d arrays.  Memoized (one compilation per length)."""
    out = ctx.cfg.output
    key = ("sampling", _trace_key(ctx), out.thin, out.ic_pk, chain, length)
    return _memo(key, lambda: _build_sampling_batch(ctx, chain, length))


def init_state_fn(ctx) -> Callable:
    """jitted (tparams, data, q) -> kernel.init(q, logdensity_fn(ctx, tparams, data))."""

    def build():
        def init(tparams, data, q):
            return ctx.kernel.init(q, logdensity_fn(ctx, tparams, data))

        return jax.jit(init)

    return _memo(("init", _trace_key(ctx)), build)


def canonical_fn(ctx) -> Callable:
    """jitted (tparams, q) -> (theta_u (n_theta,), w (ng, ng, ng)) = T(q)."""

    def build():
        return jax.jit(lambda tparams, q: canonical(ctx, tparams, q)[:2])

    return _memo(("canonical", _trace_key(ctx)), build)


def inverse_fn(ctx) -> Callable:
    """jitted (tparams, theta_u, w) -> q = T^-1(theta_u, w)."""

    def build():
        return jax.jit(
            lambda tparams, theta_u, w: ctx.transform.inverse(tparams, theta_u, w, ctx.taux)
        )

    return _memo(("inverse", _trace_key(ctx)), build)
