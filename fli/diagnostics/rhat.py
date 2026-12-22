"""Split R-hat: classical (BDA3) and rank-normalized (Vehtari et al. 2021, arXiv:1903.08008).

Inputs are `x: (chains, draws)` real host arrays (a single chain is `(1, draws)`; splitting gives
two half-chains, so R-hat is defined for it).  Results are floats, nan when undefined (fewer than
4 draws, non-finite draws, zero within-chain variance).
"""

from __future__ import annotations

import math

import numpy as np

from fli.diagnostics.ess import _as_chains, _is_degenerate, _split_chains, _z_scale


def _rhat_of_split(s: np.ndarray) -> float:
    """sqrt(var_plus / W) of already split chains s: (M, N), var_plus = (N-1)/N W + B/N."""
    n = s.shape[1]
    w = float(np.mean(np.var(s, axis=1, ddof=1)))
    if not w > 0.0:
        return float("nan")
    b = n * float(np.var(s.mean(axis=1), ddof=1))
    return math.sqrt(((n - 1) / n * w + b / n) / w)


def split_rhat(x: np.ndarray) -> float:
    """Classical split R-hat (Gelman et al. BDA3) of x: (chains, draws) real.

    Each chain is cut into its first and last n // 2 draws (middle draw dropped if n is odd);
    W = mean within-half variance (ddof 1), B = N var(half means, ddof 1),
    R = sqrt(((N-1)/N W + B/N) / W).
    """
    x = _as_chains(x)
    if _is_degenerate(x):
        return float("nan")
    return _rhat_of_split(_split_chains(x))


def rank_normalized_rhat_bulk(x: np.ndarray) -> float:
    """Bulk part of the rank-normalized split R-hat: split R-hat of z = Phi^-1((r - 3/8)/(S+1/4))
    of the split chains, ranks over all draws pooled.  Invariant under any strictly increasing
    transform of x."""
    x = _as_chains(x)
    if _is_degenerate(x):
        return float("nan")
    return _rhat_of_split(_z_scale(_split_chains(x)))


def rank_normalized_rhat_tail(x: np.ndarray) -> float:
    """Tail part (Vehtari et al. 2021 sec. 4.2): the bulk statistic of the folded draws
    |x - median(x)| (median of all draws pooled).  Folding happens on the original scale, so it is
    invariant under increasing affine maps of x but not under nonlinear monotone ones."""
    x = _as_chains(x)
    if _is_degenerate(x):
        return float("nan")
    return rank_normalized_rhat_bulk(np.abs(x - np.median(x)))


def rank_normalized_split_rhat(x: np.ndarray) -> float:
    """Rank-normalized split R-hat (Vehtari et al. 2021): max of rank_normalized_rhat_bulk and
    rank_normalized_rhat_tail.  x: (chains, draws) real.  nan if either part is undefined."""
    parts = (rank_normalized_rhat_bulk(x), rank_normalized_rhat_tail(x))
    return float(max(parts)) if np.all(np.isfinite(parts)) else float("nan")
