"""Time budget of a job, its stop requests and the sizing of pieces (design 6.6).

Before every warmup piece and sampling batch the runner asks ``budget.fit(expected_each,
worst_each, n_max)`` for the largest number of iterations (draws) that fit into the time left:
the expected rule uses the measured seconds per iteration with SAFETY_FACTOR, the worst-case rule
the seconds of a transition in which every step costs the kernel's maximum number of gradients.
A piece is thus shrunk to the time left instead of being refused; 0 ends the call with status
"paused" after everything done so far is committed.  SIGTERM and SIGUSR1 request a stop at the
next boundary.  `heartbeat_cap` keeps the worst case of one piece below HEARTBEAT_SECONDS, so
that the commits, which refresh the chain lock, come often enough.
"""

from __future__ import annotations

import math
import os
import signal
import time
from collections.abc import Callable

__all__ = [
    "DEFAULT_MARGIN_SECONDS",
    "HARD_RESERVE_SECONDS",
    "HEARTBEAT_SECONDS",
    "SAFETY_FACTOR",
    "TimeBudget",
    "heartbeat_cap",
    "install_signal_handlers",
    "slurm_seconds_left",
    "worst_seconds",
]

# Margin kept free at the end of the job for the last commit and the teardown (design 6.6:
# --margin, default 10 minutes).
DEFAULT_MARGIN_SECONDS = 600.0
# The next piece is assumed to take up to 1.2 times as long as the previous one (stage-2 brief).
SAFETY_FACTOR = 1.2
# Time kept for the last commit even when every transition of the last piece costs its worst
# case (budget-fix brief): the worst-case rule keeps min(margin, this) free.
HARD_RESERVE_SECONDS = 60.0
# A commit refreshes the lock; in the worst case a piece lasts at most this long, well inside
# the 1800 s after which a lock counts as stale (fli.io.rundir).  One transition longer than
# this cannot be split, then the piece is one transition (budget-fix brief).
HEARTBEAT_SECONDS = 600.0
# Signals that request a stop (design 6.6: SIGTERM, and SIGUSR1 sent by `--signal=B:USR1@600`).
STOP_SIGNALS = (signal.SIGTERM, signal.SIGUSR1)
# Environment variable holding the job end time (unix seconds) under SLURM.
SLURM_END_TIME_VAR = "SLURM_JOB_END_TIME"


def _check_seconds(name: str, value: float | None) -> None:
    if value is not None and not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} = {value!r}: give a finite number of seconds >= 0")


class TimeBudget:
    """Wall-time budget measured from construction with `clock` (seconds).

    limit_seconds None means no limit (only a stop request ends the work)."""

    def __init__(
        self,
        limit_seconds: float | None = None,
        margin_seconds: float = DEFAULT_MARGIN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit_seconds = None if limit_seconds is None else float(limit_seconds)
        self.margin_seconds = float(margin_seconds)
        self.clock = clock
        self.start = clock()
        self.stop_requested = False

    def elapsed(self) -> float:
        """Seconds since construction."""
        return self.clock() - self.start

    def allows(self, expected_seconds: float) -> bool:
        """False once a stop was requested, or if elapsed + 1.2 * expected > limit - margin."""
        if self.stop_requested:
            return False
        if self.limit_seconds is None:
            return True
        need = self.elapsed() + SAFETY_FACTOR * float(expected_seconds)
        return not need > self.limit_seconds - self.margin_seconds

    def fit(self, expected_each: float, worst_each: float | None, n_max: int) -> int:
        """Largest n in 0..n_max that fits into the time left (0 once a stop was requested;
        n_max without a limit):

        expected rule  elapsed + SAFETY_FACTOR * n * expected_each <= limit - margin
                       (expected_each 0 = unknown: then only elapsed <= limit - margin);
        worst rule     elapsed + n * worst_each <= limit - min(margin, HARD_RESERVE_SECONDS)
                       (only if worst_each is not None and > 0).

        The clock is read once.  fit(e, None, 1) == 1 exactly when allows(e) (same arithmetic).
        ValueError for a negative or non-finite expected_each / worst_each."""
        _check_seconds("expected_each", expected_each)
        _check_seconds("worst_each", worst_each)
        if self.stop_requested or n_max < 1:
            return 0
        if self.limit_seconds is None:
            return int(n_max)
        elapsed = self.elapsed()
        limit, margin = self.limit_seconds, self.margin_seconds
        expected_each = float(expected_each)
        use_worst = worst_each is not None and worst_each > 0.0

        def ok(n: int) -> bool:
            # The expression of `allows` for n = 1 (SAFETY_FACTOR * (1 * e) == SAFETY_FACTOR * e).
            if elapsed + SAFETY_FACTOR * (n * expected_each) > limit - margin:
                return False
            if use_worst:
                reserve = min(margin, HARD_RESERVE_SECONDS)
                return not elapsed + n * float(worst_each) > limit - reserve
            return True

        # Both rules are monotone in n (floating-point + and * are monotone): bisect for the
        # largest n with ok(n), so the result agrees with the comparisons exactly.
        if not ok(0):
            return 0
        lo, hi = 0, int(n_max)  # ok(lo) holds; the answer is in lo..hi
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if ok(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def request_stop(self) -> None:
        """Make every later `allows` return False and `fit` return 0."""
        self.stop_requested = True


def worst_seconds(seconds_per_gradient: float | None, max_grad: int | None) -> float | None:
    """Worst-case seconds of one transition: seconds_per_gradient * max_grad, or None if either
    is None or not > 0."""
    if seconds_per_gradient is None or max_grad is None:
        return None
    if not (seconds_per_gradient > 0 and max_grad > 0):
        return None
    return float(seconds_per_gradient) * max_grad


def heartbeat_cap(worst_each: float | None) -> int | None:
    """Most iterations whose worst case fits into HEARTBEAT_SECONDS: None if worst_each is None,
    else max(1, floor(HEARTBEAT_SECONDS / worst_each))."""
    if worst_each is None:
        return None
    return max(1, math.floor(HEARTBEAT_SECONDS / worst_each))


def install_signal_handlers(budget: TimeBudget) -> None:
    """SIGTERM and SIGUSR1 -> budget.request_stop() (call from the main thread)."""

    def handler(signum, frame) -> None:
        budget.request_stop()

    for sig in STOP_SIGNALS:
        signal.signal(sig, handler)


def slurm_seconds_left() -> float | None:
    """Seconds until SLURM_JOB_END_TIME (unix seconds); None if it is not set or not a number."""
    value = os.environ.get(SLURM_END_TIME_VAR)
    if value is None:
        return None
    try:
        return float(value) - time.time()
    except ValueError:
        return None
