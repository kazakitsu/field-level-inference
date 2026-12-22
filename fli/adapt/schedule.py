"""Warmup segment schedule (design 5.3): Stan's fast / slow / fast window layout.

A schedule is a tuple of ``Segment``s covering warmup iterations 0 .. n - 1 contiguously.  A
"buffer" adapts the step size only (stages w1 and w3); a "window" also accumulates the statistics
of the transform (stage w2), which is updated at the end of the window.  The rules are those of
``stan_windows`` in ``scripts/refactor_probes/proto3d/sampling.py`` and of Stan's
``windowed_adaptation``.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from functools import reduce

from fli.errors import ConfigError

# Stan's defaults (numpyro uses the same): initial fast buffer, final fast buffer, first slow
# window.
INIT_BUFFER, TERM_BUFFER, BASE_WINDOW = 75, 50, 25
# Below this many iterations only the step size is adapted (one buffer).
SHORT_WARMUP = 20
# Stan's rule when init_buffer + base_window + term_buffer does not fit into the warmup.
SHORT_INIT_FRACTION, SHORT_TERM_FRACTION = 0.15, 0.10

SEGMENT_KINDS = ("buffer", "window")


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
