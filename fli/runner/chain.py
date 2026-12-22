"""The state machine of one chain: init -> warmup -> tuned -> sampling (design 3.4, 5.3, 6).

`advance` takes a chain from wherever its last committed checkpoint left it towards a goal,
committing after every warmup piece and every sampling batch (part -> checkpoint -> LATEST,
`fli.io.commit`), so that a stop at any point loses no committed work and a resumed chain is bit
for bit the uninterrupted one: the checkpoint holds the complete kernel state, the dual-averaging
state, the window statistics and the trace, and keys depend on the transition index only.

Modules: `chain_state` (what a chain carries, its checkpoint form, the resume checks); this
module holds the lock, the start or restore, the phase loop and the stopping, and the two
phases.

The warmup phase of a chain (design 5.3, 6.7): pieces, segment ends, the end of the warmup.

Every function takes the runner of one `advance` call (`fli.runner.chain.Runner`: ctx, chain,
st, budget, lock, commit, event).  A piece of `piece_length(schedule)` iterations runs in the
compiled loop of `batches.make_warmup_piece`; the work of a segment end (step size, transform
estimate, re-expression, kernel re-init, dual-averaging restart) and of the warmup end (tuning
file) is done before the commit of that piece, so a checkpoint never holds a pending segment end.

The sampling phase of a chain (design 6.4, 6.6): the batch length, one batch and its commit.

Every function takes the runner of one `advance` call (`fli.runner.chain.Runner`).  A batch runs
in the compiled loop of `batches.make_sampling_batch`; its part holds the first n_valid rows of
the outputs and statistics plus "transition" (index of the last transition of each draw), and is
committed together with the checkpoint and the IC sidecars.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from fli import adapt, io
from fli.config import ConfigError
from fli.runner import batches
from fli.runner.budget import TimeBudget, heartbeat_cap, worst_seconds
from fli.runner.chain_state import (
    ChainState,
    check_header,
    check_run_record,
    checkpoint_arrays,
    checkpoint_header,
    checkpoint_sidecars,
    fresh_state,
    restore_state,
    schedule_list,
)
from fli.runner.context import RunContext
from fli.runner.tuning import read_tuning, write_tuning

__all__ = [
    "GOALS",
    "MAX_BATCH_DRAWS",
    "REEXPRESS_RTOL",
    "Runner",
    "advance",
    "run_warmup",
    "finish_warmup",
    "batch_draws",
    "run_sampling",
]


GOALS = ("tuned", "draws")

# Relative round-trip tolerance of the re-expression after a transform update (prototype
# `reexpress`: max |dx| / (1 + |x|) for theta_u, max |dw| / (1 + max |w|) for w).
REEXPRESS_RTOL = 1.0e-9

# Largest sampling batch (stage-2 runner brief, section 8).
MAX_BATCH_DRAWS = 1000
# Batch length chosen once per process and chain (design 6.6: never changed within a job, so the
# sampling loop compiles once).
_BATCH_DRAWS: dict[tuple[str, int], int] = {}


# --- The state machine ---


@dataclass
class Runner:
    """One call of `advance` on one chain: the context, the chain directory and its lock, the
    budget and the chain state; `commit` and `event` write through fli.io."""

    ctx: RunContext
    chain: int
    cdir: Path
    lock: io.ChainLock
    budget: Any
    st: ChainState

    def commit(self, part: tuple | None = None) -> None:
        """One durable step (fli.io.commit) with the next seq; `part` = (k, arrays, meta).
        Every commit refreshes the lock (heartbeat), in both phases."""
        st = self.st
        io.commit(
            self.cdir,
            part=part,
            seq=st.seq + 1,
            header=checkpoint_header(self.ctx, self.chain, st),
            arrays=checkpoint_arrays(self.ctx, st),
            sidecars=checkpoint_sidecars(st),
        )
        st.seq += 1
        if part is not None:
            st.n_parts += 1
            st.n_draws += len(part[1]["transition"])
        self.lock.heartbeat()

    def event(self, kind: str, **fields) -> None:
        """Append an event of this chain to events.jsonl."""
        io.log_event(self.cdir, kind, chain=self.chain, **fields)


def _result(status: str, st: ChainState) -> dict:
    return {
        "status": status,
        "phase": st.phase,
        "n_draws": st.n_draws,
        "t_warmup": st.t_warmup,
        "t_sampling": st.t_sampling,
        "n_grad_warmup": st.n_grad_warmup,
        "n_grad_sampling": st.n_grad_sampling,
        "seq": st.seq,
    }


def _check_arguments(goal: str, n_draws, batch_draws) -> None:
    if goal not in GOALS:
        raise ConfigError(f"goal = {goal!r}: use one of {GOALS}")
    if n_draws is not None and (not isinstance(n_draws, int) or n_draws < 0):
        raise ConfigError(f"n_draws = {n_draws!r}: give an integer >= 0 (total draws)")
    if batch_draws is not None and (not isinstance(batch_draws, int) or batch_draws < 1):
        raise ConfigError(f"batch_draws = {batch_draws!r}: give an integer >= 1")


def _start_or_restore(ctx, chain, cdir, lock, budget, tuning_from, job) -> Runner:
    """Recover the directory, then restore the committed state or start a fresh chain (whose
    state is committed as seq 0 before the first transition; an empty schedule is "tuned")."""
    recovered = io.recover(cdir)
    loaded = io.load_latest(cdir)
    if loaded is None:
        st, eps = fresh_state(ctx, chain, tuning_from)
        runner = Runner(ctx, chain, cdir, lock, budget, st)
        if not st.schedule:
            finish_warmup(runner, eps)
        runner.commit()
        runner.event("start", phase=st.phase, follower=st.follower, job=job)
        return runner
    header, arrays, _ = loaded
    check_header(ctx, chain, header, tuning_from)
    st = restore_state(ctx, chain, cdir, header, arrays)
    runner = Runner(ctx, chain, cdir, lock, budget, st)
    runner.event("resume", phase=st.phase, seq=st.seq, job=job, **recovered)
    return runner


def advance(
    ctx: RunContext,
    chain: int,
    *,
    goal: str,
    n_draws: int | None = None,
    budget: TimeBudget | None = None,
    tuning_from: Path | None = None,
    job: str = "",
    batch_draws: int | None = None,
) -> dict:
    """goal "tuned": run the warmup to its end.  goal "draws": continue until `n_draws` draws
    are committed in total (default cfg.sampler.draws).  Returns {"status": "complete" |
    "paused", "phase", "n_draws", "t_warmup", "t_sampling", "n_grad_warmup", "n_grad_sampling",
    "seq"}.  Calling it again continues; a finished goal returns "complete" at once.

    tuning_from: a tuning file of the same model_hash; a fresh chain borrows its transform and
    step size and adapts the step size only (cfg.sampler.follower_warmup).  batch_draws:
    overrides the batch length of the sampling (tests).  Works under the chain lock
    (ChainBusyError if another process holds it).  Does not write run.json
    (`context.init_run_dir`, the caller's job) but refuses a run directory whose run.json has
    another model_hash or run_hash."""
    _check_arguments(goal, n_draws, batch_draws)
    target = ctx.cfg.sampler.draws if n_draws is None else n_draws
    budget = TimeBudget() if budget is None else budget
    check_run_record(ctx)
    cdir = io.chain_dir(ctx.run_dir, chain)
    with io.ChainLock(cdir, job=job) as lock:
        runner = _start_or_restore(ctx, chain, cdir, lock, budget, tuning_from, job)
        done = run_warmup(runner)
        if done and goal == "draws":
            done = run_sampling(runner, target, batch_draws)
        status = "complete" if done else "paused"
        runner.event(status, goal=goal, phase=runner.st.phase, n_draws=runner.st.n_draws)
        return _result(status, runner.st)


# --- Warmup phase ---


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


# --- Sampling phase ---


def batch_draws(r, override: int | None) -> int:
    """round(batch_seconds / (thin * seconds per transition)) clipped to 1..MAX_BATCH_DRAWS (1
    if the seconds per transition are unknown), chosen once per process; `override` wins."""
    if override is not None:
        return override
    key = (str(r.ctx.run_dir), r.chain)
    if key not in _BATCH_DRAWS:
        spt, out = r.st.seconds_per_transition, r.ctx.cfg.output
        n = 1 if not spt else round(out.batch_seconds / (out.thin * spt))
        _BATCH_DRAWS[key] = int(min(max(n, 1), MAX_BATCH_DRAWS))
    return _BATCH_DRAWS[key]


def run_sampling(r, target: int, override: int | None) -> bool:
    """Batches until `target` draws are committed (True) or the budget leaves no time (False).

    The static batch length (`batch_draws`) is unchanged; each batch runs
    n_valid = budget.fit(expected_each, worst_each, n_max) draws with
    n_max = min(length, target - n_draws, heartbeat_cap(worst_each)): expected_each is the wall
    time per draw of the previous non-compiling batch including its commit (before any
    measurement seconds_per_transition * thin, 0 if unknown), worst_each the seconds per
    gradient times the kernel's max_grad_per_transition times thin (None if unknown)."""
    st, ctx = r.st, r.ctx
    if st.n_draws >= target:
        return True
    length, thin = batch_draws(r, override), ctx.cfg.output.thin
    fn = batches.make_sampling_batch(ctx, r.chain, length)
    expected_each = (st.seconds_per_transition or 0.0) * thin
    while st.n_draws < target:
        worst = worst_seconds(st.seconds_per_gradient, ctx.kernel.max_grad_per_transition)
        worst_each = None if worst is None else worst * thin
        n_max = min(length, target - st.n_draws, heartbeat_cap(worst_each) or length)
        n_valid = r.budget.fit(expected_each, worst_each, n_max)
        if n_valid < 1:
            return False
        if st.phase == "tuned":
            st.phase, st.ic, st.t_sampling = "sampling", batches.zero_ic(ctx), 0
        compiling = batches.first_call(fn)
        t0 = time.monotonic()
        _one_batch(r, fn, n_valid, compiling)
        if not compiling:
            expected_each = (time.monotonic() - t0) / n_valid
    return True


def _one_batch(r, fn, n_valid: int, compiling: bool) -> None:
    """Run one batch of n_valid draws, commit its part, log it."""
    st, ctx = r.st, r.ctx
    thin = ctx.cfg.output.thin
    t0 = time.monotonic()
    st.kstate, st.ic, outputs, stats = fn(
        st.kstate, st.tuned, st.tparams, ctx.data, batches.int_arg(st.t_sampling),
        batches.int_arg(n_valid), st.ic,
    )  # fmt: skip
    if set(outputs) & set(stats):
        raise RuntimeError(f"output names {sorted(set(outputs) & set(stats))} clash")
    part = {k: np.asarray(v)[:n_valid] for k, v in {**outputs, **stats}.items()}
    seconds = time.monotonic() - t0
    n_grad = int(np.sum(part["n_grad"]))
    if not compiling:
        st.seconds_per_transition = seconds / (n_valid * thin)
        if n_grad > 0:
            st.seconds_per_gradient = seconds / n_grad
    first = st.t_sampling
    part["transition"] = first + np.arange(n_valid, dtype=np.int64) * thin + thin - 1
    st.t_sampling += n_valid * thin
    st.n_grad_sampling += n_grad
    st.seconds_sampling += seconds
    meta = {"chain": r.chain, "first_transition": first, "thin": thin}
    r.commit(part=(st.n_parts, part, meta))  # also refreshes the lock (Runner.commit)
    r.event(
        "sampling_batch",
        n_draws=st.n_draws,
        mean_accept=float(np.mean(part["accept_prob"])),
        grads_per_draw=float(np.mean(part["n_grad"])),
        divergences=int(np.sum(part["diverged"])),
        seconds=seconds,
    )
