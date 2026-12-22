"""Effective sample size, Monte Carlo standard errors and efficiencies of scalar MCMC output.

Every function takes `x: (chains, draws)` real (one scalar quantity; a single chain is `(1, draws)`)
as a host numpy array and returns plain floats, nan when the quantity is undefined (fewer than
`MIN_DRAWS` draws per chain, zero variance, non-finite draws).  Four ESS estimators are provided
because they disagree exactly when something is wrong (design 5.4): (1) hides a slow chain behind
fast ones, (2) does not, (3) and (4) also count a disagreement between chain means.  Pass / fail
decisions use the smallest of the four (`ess_min`).  The Stan estimators (`ess_multichain`,
`ess_bulk`, `ess_tail`) follow Vehtari et al. 2021 (arXiv:1903.08008) and the truncation rules
of the R package `posterior` as stated in their docstrings (biased lagged autocovariances, not
rescaled by n / (n - 1); differences from `posterior` are O(1/n)).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special, stats

from fli.errors import ConfigError

# Brief (fli stage 2 DIAGNOSTICS): every estimator is undefined below 4 draws per chain.
MIN_DRAWS = 4
# Design 5.4 / prototype: batch-means estimator uses 20 batches per chain by default.
DEFAULT_N_BATCHES = 20
# Vehtari et al. 2021 eq. (14) (Blom 1958): z = Phi^-1((r - 3/8) / (S + 1/4)).
RANK_OFFSET = 3.0 / 8.0
RANK_DENOM_OFFSET = 1.0 / 4.0
# Vehtari et al. 2021 sec. 4.3: tail ESS uses the 5 % and 95 % quantiles.
DEFAULT_TAIL_PROB = 0.05
# R package posterior, .ess(): the Geyer pair loop runs while lag < n - 5.
STAN_LAG_MARGIN = 5
# Efficiency units (design 5.4): ESS per 1000 gradient evaluations and per GPU hour.
GRADS_PER_UNIT = 1000.0
SECONDS_PER_HOUR = 3600.0


def _as_chains(x: np.ndarray) -> np.ndarray:
    """Validate and convert to a float (chains, draws) array."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ConfigError(
            f"x: expected an array of shape (chains, draws), got shape {arr.shape}; "
            "pass a single chain as x[None, :]"
        )
    return arr


def _is_degenerate(x: np.ndarray) -> bool:
    """True if too short, non-finite or constant (no estimator is defined)."""
    return x.shape[-1] < MIN_DRAWS or not np.all(np.isfinite(x)) or np.ptp(x) == 0.0


def autocovariance(x: np.ndarray, centre: float | None = None) -> np.ndarray:
    """Biased autocovariance of one chain at lags 0 .. n-1, by FFT.

    x: (n,) real.  acov[t] = (1/n) sum_{i<n-t} (x_i - c)(x_{i+t} - c) with c = `centre` (the chain
    mean if None); the divisor is n at every lag.  Returns (n,) real.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ConfigError(f"x: autocovariance takes one chain of shape (n,), got {x.shape}")
    n = x.size
    if n == 0:
        return np.zeros(0)
    xc = x - (x.mean() if centre is None else float(centre))
    # zero padding to >= 2n removes the circular wrap-around of the FFT correlation
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfft(xc, nfft)
    return np.fft.irfft(f * np.conj(f), nfft)[:n] / n


def geyer_tau(acov: np.ndarray) -> float:
    """Integrated autocorrelation time by Geyer's initial positive sequence.

    acov: (n,) real autocovariance at lags 0 .. n-1.  With rho_t = acov[t] / acov[0],
    tau = -1 + 2 sum_{m} (rho_2m + rho_2m+1) over the pairs before the first pair sum <= 0.
    tau is floored at 1 / log10(n) (the ESS <= n log10 n cap of Vehtari et al. 2021) so that a
    strongly antithetic sequence cannot give tau <= 0.  nan if n < 4 or acov[0] <= 0.
    """
    acov = np.asarray(acov, dtype=float)
    n = acov.size
    if n < MIN_DRAWS or not np.isfinite(acov[0]) or acov[0] <= 0.0:
        return float("nan")
    rho = acov / acov[0]
    m = n // 2
    pairs = rho[0 : 2 * m : 2] + rho[1 : 2 * m : 2]
    nonpos = np.flatnonzero(~(pairs > 0.0))
    stop = nonpos[0] if nonpos.size else m
    tau = -1.0 + 2.0 * float(np.sum(pairs[:stop]))
    return max(tau, 1.0 / math.log10(n))


def _tau_per_chain(x: np.ndarray) -> np.ndarray:
    """Geyer tau of every chain about its own mean; nan for a degenerate chain."""
    return np.array(
        [float("nan") if _is_degenerate(xc) else geyer_tau(autocovariance(xc)) for xc in x]
    )


def ess_per_chain(x: np.ndarray) -> np.ndarray:
    """n / tau_c of every chain (autocovariance about the chain's own mean).

    x: (chains, draws) real.  Returns (chains,) real, nan for a degenerate chain.
    """
    x = _as_chains(x)
    return x.shape[1] / _tau_per_chain(x)


def ess_sum(x: np.ndarray) -> float:
    """(1) sum_c n / tau_c, the estimator of the baseline measurements (design 5.4 (1)).

    nan if any chain is degenerate (a stuck chain must not be dropped silently).
    """
    x = _as_chains(x)
    tau = _tau_per_chain(x)
    return float(np.sum(x.shape[1] / tau)) if np.all(np.isfinite(tau)) else float("nan")


def ess_equal_weight_mean(x: np.ndarray) -> float:
    """(2) C^2 n / sum_c tau_c: the ESS of the equal-weight mean of all chains (design 5.4 (2)).

    Var(mean) = sigma^2 sum_c tau_c / (C^2 n) for chains of equal variance; by Cauchy-Schwarz the
    result is <= ess_sum.  nan if any chain is degenerate.
    """
    x = _as_chains(x)
    tau = _tau_per_chain(x)
    if not np.all(np.isfinite(tau)):
        return float("nan")
    return float(x.shape[0] ** 2 * x.shape[1] / np.sum(tau))


def ess_pooled_mean(x: np.ndarray) -> float:
    """(3) C n / tau, tau by Geyer on the chain-averaged autocovariance about the POOLED mean.

    Centring on the pooled mean makes a disagreement between chain means appear as a slowly
    decaying autocovariance, so displaced chains lower the ESS (design 5.4 (3)).
    """
    x = _as_chains(x)
    if _is_degenerate(x):
        return float("nan")
    mu = float(x.mean())
    acov = np.mean([autocovariance(xc, centre=mu) for xc in x], axis=0)
    tau = geyer_tau(acov)
    return float(x.size / tau) if np.isfinite(tau) else float("nan")


def ess_batch_means(x: np.ndarray, n_batches: int = DEFAULT_N_BATCHES) -> float:
    """(4) Batch-means ESS: C n s2 / (b v) (design 5.4 (4)).

    Each chain is cut into `n_batches` batches of length b = n // n_batches (the last
    n - n_batches b draws are unused for the batch means); s2 = variance (ddof 1) of all pooled
    draws; v = mean over the C n_batches batches of (batch mean - pooled mean)^2.  nan if b < 1.
    The relative sampling scatter of v is about sqrt(2 / (C n_batches)).
    """
    x = _as_chains(x)
    if not isinstance(n_batches, (int, np.integer)) or n_batches < 2:
        raise ConfigError(f"n_batches: must be an integer >= 2, got {n_batches!r}")
    c, n = x.shape
    b = n // n_batches
    if _is_degenerate(x) or b < 1:
        return float("nan")
    mu = float(x.mean())
    s2 = float(np.var(x, ddof=1))
    bm = x[:, : n_batches * b].reshape(c, n_batches, b).mean(axis=2)
    v = float(np.mean((bm - mu) ** 2))
    return c * n * s2 / (b * v) if v > 0.0 else float("nan")


def ess_min(x: np.ndarray, n_batches: int = DEFAULT_N_BATCHES) -> dict[str, float]:
    """The four ESS estimators and their minimum, the one used for pass / fail (design 5.4).

    Returns {"sum", "equal_weight", "pooled_mean", "batch_means", "min"}; nan entries are
    ignored for "min", which is nan only if all four are nan.
    """
    x = _as_chains(x)
    out = {
        "sum": ess_sum(x),
        "equal_weight": ess_equal_weight_mean(x),
        "pooled_mean": ess_pooled_mean(x),
        "batch_means": ess_batch_means(x, n_batches),
    }
    finite = [v for v in out.values() if np.isfinite(v)]
    out["min"] = float(min(finite)) if finite else float("nan")
    return out


def mcse_mean(x: np.ndarray, n_batches: int = DEFAULT_N_BATCHES) -> float:
    """MCSE of the mean: sd (ddof 1) of the pooled draws / sqrt(ess_min(x)["min"])."""
    x = _as_chains(x)
    ess = ess_min(x, n_batches)["min"]
    if not np.isfinite(ess) or ess <= 0.0:
        return float("nan")
    return float(np.std(x, ddof=1) / math.sqrt(ess))


def _split_chains(x: np.ndarray) -> np.ndarray:
    """(C, n) -> (2C, n // 2): first and last halves; the middle draw is dropped if n is odd."""
    h = x.shape[1] // 2
    return np.concatenate([x[:, :h], x[:, x.shape[1] - h :]], axis=0)


def _z_scale(x: np.ndarray) -> np.ndarray:
    """Rank normalization over all draws pooled (average ranks for ties), same shape as x."""
    r = stats.rankdata(x, method="average", axis=None).reshape(x.shape)
    return special.ndtri((r - RANK_OFFSET) / (x.size + RANK_DENOM_OFFSET))


def _stan_rho(rho_all: np.ndarray) -> tuple[np.ndarray, int]:
    """Geyer initial positive + initial monotone sequence on pairs (2m, 2m+1), as `posterior`.

    rho_all: (N,) combined autocorrelations.  Returns the truncated rho and max_t such that
    tau = -1 + 2 sum(rho[:max_t]) + rho[max_t].
    """
    n = rho_all.size
    rho = np.zeros(n)
    rho[0] = 1.0
    rho_even, rho_odd = 1.0, float(rho_all[1])
    rho[1] = rho_odd
    t = 0
    while t < n - STAN_LAG_MARGIN and rho_even + rho_odd > 0.0:
        t += 2
        rho_even, rho_odd = float(rho_all[t]), float(rho_all[t + 1])
        if rho_even + rho_odd >= 0.0:
            rho[t], rho[t + 1] = rho_even, rho_odd
    max_t = t
    if rho_even > 0.0:  # improved (antithetic-safe) estimate of the truncated tail
        rho[max_t] = rho_even
    t = 0
    while t <= max_t - 4:
        t += 2
        if rho[t] + rho[t + 1] > rho[t - 2] + rho[t - 1]:
            rho[t] = rho[t + 1] = 0.5 * (rho[t - 2] + rho[t - 1])
    return rho, max_t


def _ess_stan(s: np.ndarray) -> float:
    """Stan's multi-chain ESS of already split chains s: (M, N) real."""
    m, n = s.shape
    if n < 2 or not np.all(np.isfinite(s)) or np.ptp(s) == 0.0:
        return float("nan")
    acov = np.array([autocovariance(sc) for sc in s])
    w = float(np.mean(acov[:, 0])) * n / (n - 1)  # mean within-chain variance (ddof 1)
    var_plus = w * (n - 1) / n
    if m > 1:
        var_plus += float(np.var(s.mean(axis=1), ddof=1))
    rho_all = 1.0 - (w - acov.mean(axis=0)) / var_plus
    rho, max_t = _stan_rho(rho_all)
    tau = -1.0 + 2.0 * float(np.sum(rho[:max_t])) + float(rho[max_t])
    tau = max(tau, 1.0 / math.log10(m * n))
    return m * n / tau


def ess_multichain(x: np.ndarray) -> float:
    """Stan's combined ESS (Vehtari et al. 2021 eqs. 10-11) of x: (chains, draws) real.

    The chains are split in halves (2C chains of length N = n // 2), W = mean within-chain
    variance (ddof 1), var_plus = (N-1)/N W + var(chain means, ddof 1),
    rho_t = 1 - (W - mean_c acov_c(t)) / var_plus with biased acov_c, Geyer's initial positive
    sequence on pairs (2m, 2m+1) followed by the initial monotone sequence,
    tau = -1 + 2 sum_{t<T} rho_t + rho_T, tau >= 1 / log10(2C N), ESS = 2C N / tau.  With
    fewer than 12 draws per chain the pair loop never starts and ESS = 2C N log10(2C N).
    """
    x = _as_chains(x)
    if _is_degenerate(x):
        return float("nan")
    return _ess_stan(_split_chains(x))


def ess_bulk(x: np.ndarray) -> float:
    """Stan's bulk ESS: ess_multichain of the split chains after rank normalization.

    The split is done first and the ranks are taken over all remaining draws pooled;
    z = Phi^-1((r - 3/8) / (S + 1/4)).  x: (chains, draws) real.
    """
    x = _as_chains(x)
    if _is_degenerate(x):
        return float("nan")
    return _ess_stan(_z_scale(_split_chains(x)))


def ess_tail(x: np.ndarray, prob: float = DEFAULT_TAIL_PROB) -> float:
    """Stan's tail ESS: min of ess_multichain of the indicators x <= q_prob and x <= q_(1-prob).

    The quantiles are those of all draws pooled (linear interpolation, R type 7).  nan if either
    indicator is constant.  x: (chains, draws) real.
    """
    x = _as_chains(x)
    if not 0.0 < prob < 0.5:
        raise ConfigError(f"prob: tail probability must lie in (0, 0.5), got {prob!r}")
    if _is_degenerate(x):
        return float("nan")
    out = []
    for q in (np.quantile(x, prob), np.quantile(x, 1.0 - prob)):
        out.append(_ess_stan(_split_chains((x <= q).astype(float))))
    return float(min(out)) if np.all(np.isfinite(out)) else float("nan")


def tail_probability(
    x: np.ndarray, threshold: float, upper: bool = False, n_batches: int = DEFAULT_N_BATCHES
) -> dict[str, float]:
    """Tail probability with its MCSE (design 5.4, 9.2).

    p = fraction of the draws with x <= threshold (x > threshold if `upper`, so the two are
    complementary); ess = ess_min of the 0/1 indicator; mcse = sqrt(p (1 - p) / ess).  Returns
    {"p", "ess", "mcse"}; ess and mcse are nan if no draw (or every draw) is in the tail.
    """
    x = _as_chains(x)
    ind = (x > threshold) if upper else (x <= threshold)
    ind = ind.astype(float)
    p = float(ind.mean()) if x.size else float("nan")
    ess = ess_min(ind, n_batches)["min"]
    ok = np.isfinite(ess) and ess > 0.0
    mcse = math.sqrt(p * (1.0 - p) / ess) if ok else float("nan")
    return {"p": p, "ess": ess, "mcse": mcse}


def efficiency(
    ess: float, n_grad_total: float, gpu_seconds: float | None = None
) -> dict[str, float]:
    """Efficiencies with the denominators of design 5.4.

    n_grad_total: gradient evaluations summed over ALL chains (not per chain); gpu_seconds:
    occupied GPU seconds summed over all chains / devices, or None.  Returns
    {"ess_per_1000_grad": 1000 ess / n_grad_total, "ess_per_gpu_hour": 3600 ess / gpu_seconds}
    with nan for a missing or non-positive denominator.
    """
    per_grad = GRADS_PER_UNIT * ess / n_grad_total if n_grad_total > 0 else float("nan")
    ok = gpu_seconds is not None and gpu_seconds > 0
    per_hour = SECONDS_PER_HOUR * ess / gpu_seconds if ok else float("nan")
    return {"ess_per_1000_grad": float(per_grad), "ess_per_gpu_hour": float(per_hour)}
