"""The warmup phase of a chain (design 5.3, 6.7): pieces, segment ends, the end of the warmup.

Every function takes the runner of one `advance` call (`fli.runner.chain.Runner`: ctx, chain,
st, budget, lock, commit, event).  A piece of `piece_length(schedule)` iterations runs in the
compiled loop of `batches.make_warmup_piece`; the work of a segment end (step size, transform
estimate, re-expression, kernel re-init, dual-averaging restart) and of the warmup end (tuning
file) is done before the commit of that piece, so a checkpoint never holds a pending segment end.
"""

from __future__ import annotations

import math
import time

import jax.numpy as jnp
import numpy as np

from fli import adapt
from fli.runner import batches
from fli.runner.budget import heartbeat_cap, worst_seconds
from fli.runner.chain_state import schedule_list
from fli.runner.tuning import read_tuning, write_tuning

__all__ = ["REEXPRESS_RTOL", "run_warmup", "finish_warmup"]

# Relative round-trip tolerance of the re-expression after a transform update (prototype
# `reexpress`: max |dx| / (1 + |x|) for theta_u, max |dw| / (1 + max |w|) for w).
REEXPRESS_RTOL = 1.0e-9


def piece_cap(seconds_per_iteration: float | None, batch_seconds: float) -> int:
    """Most iterations of one warmup piece by the expected time: floor(batch_seconds / seconds
    per iteration), at least 1; 1 while no measurement exists (a commit about every
    batch_seconds, as sampling).  `run_warmup` further bounds the piece by the worst case
    (`budget.heartbeat_cap`) and shrinks it to the time left (`TimeBudget.fit`)."""
    if not seconds_per_iteration:
        return 1
    return max(1, math.floor(batch_seconds / seconds_per_iteration))


def run_warmup(r) -> bool:
    """Pieces until the warmup ends (True) or the budget leaves no time (False).

    The compiled piece has the static length P = piece_length(schedule).  Each piece runs
    n_valid = budget.fit(spi, worst, n_max) iterations with
    n_max = min(P, rest of the segment, piece_cap(spi), heartbeat_cap(worst)): spi is the
    seconds per iteration (0 if unknown), worst = seconds per gradient times the kernel's
    max_grad_per_transition (None if unknown), so a piece is shrunk to the time left and its
    worst case is bounded.  Both measures come from the previous piece of this process (the
    first call of the compiled piece compiles and measures nothing), else from the header of an
    earlier job.  Cutting the warmup into other pieces does not change the chain."""
    st, ctx = r.st, r.ctx
    total = sum(seg.length for seg in st.schedule)
    length = adapt.piece_length(st.schedule)
    fn = batches.make_warmup_piece(ctx, r.chain, length)
    while st.phase == "warmup" and st.t_warmup < total:
        index, _ = adapt.locate(st.schedule, st.t_warmup)
        seg = st.schedule[index]
        spi = st.seconds_per_transition
        worst = worst_seconds(st.seconds_per_gradient, ctx.kernel.max_grad_per_transition)
        n_max = min(
            length,
            seg.end - st.t_warmup,
            piece_cap(spi, ctx.cfg.output.batch_seconds),
            heartbeat_cap(worst) or length,
        )
        n_valid = r.budget.fit(spi or 0.0, worst, n_max)
        if n_valid < 1:
            return False
        compiling = batches.first_call(fn)
        t0 = time.monotonic()
        st.kstate, st.da, st.acc, trace = fn(
            st.kstate, st.da, st.acc, st.tparams, ctx.data, batches.int_arg(st.t_warmup),
            batches.int_arg(n_valid), jnp.asarray(float(seg.kind == "window"), jnp.float64),
        )  # fmt: skip
        trace = {k: np.asarray(v)[:n_valid] for k, v in trace.items()}
        seconds = time.monotonic() - t0
        n_grad = _record_piece(r, seg, trace, n_valid, seconds)
        if not compiling:
            st.seconds_per_transition = seconds / n_valid
            if n_grad > 0:
                st.seconds_per_gradient = seconds / n_grad
        if st.t_warmup == seg.end:
            eps = _end_segment(r, index, seg)
            if st.t_warmup == total:
                finish_warmup(r, eps)
        r.commit()  # also refreshes the lock (Runner.commit)
    return st.phase != "warmup"


def _record_piece(r, seg, trace: dict, n_valid: int, seconds: float) -> int:
    """Append the trace rows (and the window's theta_u rows), count, log the piece; returns
    the number of gradients of the piece."""
    st = r.st
    st.trace = {k: np.concatenate([st.trace[k], trace[k]]) for k in st.trace}
    if seg.kind == "window":
        st.window_theta = np.concatenate([st.window_theta, trace["theta_u"]])
    st.t_warmup += n_valid
    n_grad = int(np.sum(trace["n_grad"], dtype=np.int64))
    st.n_grad_warmup += n_grad
    st.seconds_warmup += seconds
    r.event(
        "warmup_piece",
        iteration=st.t_warmup,
        step_size=float(trace["step_size"][-1]),
        mean_accept=float(np.mean(trace["accept_prob"])),
        grads_per_iteration=n_grad / n_valid,
        divergences=int(np.sum(trace["diverged"])),
        seconds=seconds,
    )
    return n_grad


def _end_segment(r, index: int, seg):
    """Step size of the segment; for a window new transform arrays and the re-expressed
    position; the dual averaging restarts at the segment's step size.  Returns that step size."""
    st, ctx = r.st, r.ctx
    eps = adapt.da_final(st.da)
    summary = {
        "segment": index,
        "segment_kind": seg.kind,
        "end": seg.end,
        "step_size": float(eps),
        "mean_accept": float(np.mean(st.trace["accept_prob"][seg.start : seg.end])),
    }
    if seg.kind == "window":
        new, errors = _adapted(r)
        q_new, err = _reexpress(r, new)
        st.tparams = new
        st.kstate = batches.init_state_fn(ctx)(new, ctx.data, q_new)
        st.window_theta = np.zeros((0, ctx.post.n_theta), np.float64)
        st.acc = batches.zero_window(ctx)
        summary.update(adapt_errors=errors, reexpress_error=err)
        if "global_affine" in ctx.transform.kinds:
            L = new[ctx.transform.kinds.index("global_affine")]["L"]
            summary["condition_number"] = adapt.condition_number(np.asarray(L))
    st.windows.append(summary)
    r.event("segment_end", **summary)
    st.da = adapt.da_init(eps, ctx.cfg.sampler.target_accept)
    return eps


def _adapted(r) -> tuple[tuple, list]:
    """New transform arrays from the window (old arrays of a component on AdaptError)."""
    st, ctx = r.st, r.ctx
    new, errors = list(st.tparams), []
    for i, kind in enumerate(ctx.transform.kinds):
        try:
            if kind == "global_affine":
                m, L = adapt.global_block(st.window_theta)
                new[i] = {"m": jnp.asarray(m), "L": jnp.asarray(L)}
            elif kind == "fourier_diag":
                n = int(round(float(st.acc["n"])))
                sums = (np.asarray(st.acc["sum_W"]), np.asarray(st.acc["sum_W2"]))
                S = adapt.fourier_scale(*sums, n, np.asarray(ctx.taux["band"]))
                new[i] = {"S": jnp.asarray(S)}
        except adapt.AdaptError as exc:
            errors.append({"component": kind, "error": str(exc)})
            r.event("adapt_error", component=kind, error=str(exc), iteration=st.t_warmup)
    new = tuple(new)
    ctx.transform.validate(new, ctx.taux)
    return new, errors


def _reexpress(r, new: tuple) -> tuple[dict, float]:
    """q_new = T_new^-1(T_old(q)); RuntimeError unless T_new(q_new) reproduces x."""
    st, ctx = r.st, r.ctx
    canonical = batches.canonical_fn(ctx)
    theta_u, w = canonical(st.tparams, ctx.kernel.position(st.kstate))
    q_new = batches.inverse_fn(ctx)(new, theta_u, w)
    theta2, w2 = canonical(new, q_new)
    theta_u, w = np.asarray(theta_u), np.asarray(w)
    err_theta = np.max(np.abs(np.asarray(theta2) - theta_u) / (1.0 + np.abs(theta_u)))
    err_w = np.max(np.abs(np.asarray(w2) - w)) / (1.0 + np.max(np.abs(w)))
    err = float(max(err_theta, err_w))
    if not err <= REEXPRESS_RTOL:
        raise RuntimeError(
            f"re-expression after the window ending at iteration {st.t_warmup} has round-trip "
            f"error {err:.3g} > {REEXPRESS_RTOL:g}; the new transform is ill-conditioned"
        )
    return q_new, err


def finish_warmup(r, eps) -> None:
    """tuned = {"step_size": eps}, the tuning file, phase "tuned" (committed by the caller)."""
    st = r.st
    st.tuned = {"step_size": jnp.asarray(eps, jnp.float64)}
    summary = {
        "schedule": schedule_list(st.schedule),
        "windows": st.windows,
        "n_grad_warmup": st.n_grad_warmup,
        "t_warmup": st.t_warmup,
        "follower": st.follower,
    }
    path = write_tuning(r.ctx, r.chain, st.tuned, st.tparams, st.trace, summary)
    st.tuning_checksum = read_tuning(path, model_hash=r.ctx.model_hash)[2]["checksum"]
    st.phase = "tuned"
    st.da = st.acc = st.window_theta = None
    st.trace = {}
    r.event("tuned", step_size=float(eps), n_grad_warmup=st.n_grad_warmup, path=str(path))
