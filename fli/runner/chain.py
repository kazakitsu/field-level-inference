"""The state machine of one chain: init -> warmup -> tuned -> sampling (design 3.4, 5.3, 6).

`advance` takes a chain from wherever its last committed checkpoint left it towards a goal,
committing after every warmup piece and every sampling batch (part -> checkpoint -> LATEST,
`fli.io.commit`), so that a stop at any point loses no committed work and a resumed chain is bit
for bit the uninterrupted one: the checkpoint holds the complete kernel state, the dual-averaging
state, the window statistics and the trace, and keys depend on the transition index only.

Modules: `chain_state` (what a chain carries, its checkpoint form, the resume checks),
`warmup_phase` and `sampling_phase` (the two phases); this module holds the lock, the start or
restore, the phase loop and the stopping.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fli import io
from fli.config import ConfigError
from fli.runner.budget import TimeBudget
from fli.runner.chain_state import (
    ChainState,
    check_header,
    check_run_record,
    checkpoint_arrays,
    checkpoint_header,
    checkpoint_sidecars,
    fresh_state,
    restore_state,
)
from fli.runner.context import RunContext
from fli.runner.sampling_phase import MAX_BATCH_DRAWS, run_sampling
from fli.runner.warmup_phase import REEXPRESS_RTOL, finish_warmup, run_warmup

__all__ = ["GOALS", "MAX_BATCH_DRAWS", "REEXPRESS_RTOL", "Runner", "advance"]

GOALS = ("tuned", "draws")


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
