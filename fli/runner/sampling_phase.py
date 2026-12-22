"""The sampling phase of a chain (design 6.4, 6.6): the batch length, one batch and its commit.

Every function takes the runner of one `advance` call (`fli.runner.chain.Runner`).  A batch runs
in the compiled loop of `batches.make_sampling_batch`; its part holds the first n_valid rows of
the outputs and statistics plus "transition" (index of the last transition of each draw), and is
committed together with the checkpoint and the IC sidecars.
"""

from __future__ import annotations

import time

import numpy as np

from fli.runner import batches
from fli.runner.budget import heartbeat_cap, worst_seconds

__all__ = ["MAX_BATCH_DRAWS", "batch_draws", "run_sampling"]

# Largest sampling batch (stage-2 runner brief, section 8).
MAX_BATCH_DRAWS = 1000
# Batch length chosen once per process and chain (design 6.6: never changed within a job, so the
# sampling loop compiles once).
_BATCH_DRAWS: dict[tuple[str, int], int] = {}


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
