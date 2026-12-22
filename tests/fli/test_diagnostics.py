"""Specification of fli.diagnostics: ESS estimators, R-hat, energy and PCA diagnostics (design 5.4).

Synthetic chains of known autocorrelation: AR(1) x_t = phi x_{t-1} + sqrt(1 - phi^2) e_t started
from the stationary N(0, 1) has tau = (1 + phi) / (1 - phi).  Every random test uses a fixed seed;
the margins quoted are the expected sampling scatter at that size.
"""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import math

import numpy as np
import pytest
from scipy.signal import lfilter
from scipy.stats import norm

from fli.diagnostics import (
    autocovariance,
    efficiency,
    energy_diagnostics,
    ess_batch_means,
    ess_bulk,
    ess_equal_weight_mean,
    ess_min,
    ess_multichain,
    ess_per_chain,
    ess_pooled_mean,
    ess_sum,
    ess_tail,
    geyer_tau,
    mcse_mean,
    pca_ess,
    rank_normalized_rhat_bulk,
    rank_normalized_split_rhat,
    split_rhat,
    tail_probability,
)
from fli.errors import ConfigError


def ar1(rng: np.random.Generator, chains: int, n: int, phi: float) -> np.ndarray:
    """(chains, n) stationary AR(1) with unit marginal variance."""
    s = math.sqrt(1.0 - phi**2)
    e = rng.normal(size=(chains, n))
    e[:, 0] /= s  # x_0 = s e_0 ~ N(0, 1): start in the stationary distribution
    return lfilter([s], [1.0, -phi], e, axis=-1)


def ar1_tau(phi: float) -> float:
    return (1.0 + phi) / (1.0 - phi)


def test_all_estimators_recover_the_ar1_autocorrelation_time():
    rng = np.random.default_rng(1)
    c, n = 4, 40_000
    # Batch means: with the default 20 batches per chain v has a relative scatter of
    # sqrt(2 / 80) = 16 %, comparable to the tolerances, so more batches are used here
    # (b = 200 >> tau = 19 for phi = 0.9: bias ~ 2 phi / ((1 - phi)^2 b tau) = 5 %, scatter
    # sqrt(2 / 800) = 5 %; white noise has no bias, so 2000 batches: scatter 1.6 %, checked over
    # 200 seeds as 1.001 +- 0.016).
    for phi, tol, n_batches in ((0.9, 0.20, 200), (0.0, 0.10, 2000)):
        x = ar1(rng, c, n, phi)
        target = c * n / ar1_tau(phi)
        values = {
            "sum": ess_sum(x),
            "equal_weight": ess_equal_weight_mean(x),
            "pooled_mean": ess_pooled_mean(x),
            "batch_means": ess_batch_means(x, n_batches=n_batches),
            "multichain": ess_multichain(x),
        }
        for name, v in values.items():
            assert abs(v / target - 1.0) < tol, (phi, name, v / target)


def test_slow_chain_example_of_the_design():
    rng = np.random.default_rng(2)
    n = 200_000
    x = np.vstack([ar1(rng, 1, n, 0.0), ar1(rng, 1, n, 99.0 / 101.0)])  # tau = (1, 100)
    # design 5.4: (1) = n (1/1 + 1/100) = 1.01 n, (2) = 2^2 n / 101 = 0.0396 n.  The Geyer tau
    # of the slow chain scatters by ~ 7.5 % at this n (20 seeds: 103.8 +- 7.7), so rel 0.2 for (2)
    # is ~ 2.7 sigma; 1 of 20 alternative seeds falls outside.
    assert ess_sum(x) / n == pytest.approx(1.01, rel=0.2)
    assert ess_equal_weight_mean(x) / n == pytest.approx(4.0 / 101.0, rel=0.2)
    assert ess_equal_weight_mean(x) <= ess_sum(x)
    # (2) <= (1) is Cauchy-Schwarz on the same per-chain taus, so it holds for any input
    for seed in range(5):
        r = np.random.default_rng(100 + seed)
        y = np.vstack([ar1(r, 1, 2000, phi) for phi in r.uniform(-0.5, 0.95, size=3)])
        assert ess_equal_weight_mean(y) <= ess_sum(y) * (1.0 + 1e-12)


def test_pooled_mean_estimator_sees_disagreeing_chain_means():
    rng = np.random.default_rng(3)
    c, n, nb = 4, 10_000, 20
    x = rng.normal(size=(c, n)) + np.array([0.0, 0.0, 0.0, 3.0])[:, None]
    # D = mean_c (m_c - pooled mean)^2 = (3 * 0.75^2 + 2.25^2) / 4 = 1.6875; the pooled-mean
    # autocorrelation is ~ D / (1 + D) at every lag, so tau ~ n D / (1 + D) and
    # (3) ~ C (1 + D) / D = 6.37, (4) ~ C nb (1 + D) / D = 127, independent of n.
    d = (3 * 0.75**2 + 2.25**2) / 4
    res = ess_min(x, n_batches=nb)
    assert res["sum"] == pytest.approx(c * n, rel=0.1)
    assert res["pooled_mean"] == pytest.approx(c * (1 + d) / d, rel=0.2)
    assert res["batch_means"] == pytest.approx(c * nb * (1 + d) / d, rel=0.2)
    # asserted factors: (3) below (1) by > 1000, (4) below (1) by > 100
    assert res["pooled_mean"] < res["sum"] / 1000
    assert res["batch_means"] < res["sum"] / 100
    assert res["min"] == res["pooled_mean"] < res["sum"]
    assert mcse_mean(x, n_batches=nb) == pytest.approx(np.std(x, ddof=1) / math.sqrt(res["min"]))


def test_single_chain_inputs_work():
    x = ar1(np.random.default_rng(4), 1, 5000, 0.5)
    e1, e2, e3 = ess_sum(x), ess_equal_weight_mean(x), ess_pooled_mean(x)
    assert e1 == pytest.approx(e2, rel=1e-10)
    assert e1 == pytest.approx(e3, rel=1e-10)
    assert ess_per_chain(x).shape == (1,)
    assert ess_per_chain(x)[0] == pytest.approx(e1, rel=1e-10)
    for v in (split_rhat(x), rank_normalized_split_rhat(x), ess_bulk(x), ess_multichain(x)):
        assert np.isfinite(v)
    assert np.isfinite(ess_batch_means(x)) and np.isfinite(ess_tail(x))


def test_geyer_tau_of_a_known_autocovariance():
    t = np.arange(5000)
    for phi in (0.0, 0.5, 0.9, 0.99):
        # tail beyond the sequence ~ phi^5000 / (1 - phi) <= 1e-19 for phi = 0.99
        assert geyer_tau(phi**t) == pytest.approx(ar1_tau(phi), rel=1e-6)
    # the overall scale of the autocovariance does not matter
    assert geyer_tau(7.0 * 0.9**t) == pytest.approx(19.0, rel=1e-6)


def test_autocovariance_matches_the_direct_definition():
    x = np.random.default_rng(6).normal(size=200) + 0.3
    n = x.size
    for centre in (None, 0.0, 1.2):
        c = x.mean() if centre is None else centre
        direct = np.array(
            [sum((x[i] - c) * (x[i + t] - c) for i in range(n - t)) / n for t in range(n)]
        )
        np.testing.assert_allclose(autocovariance(x, centre), direct, rtol=0, atol=1e-12)


def test_rhat_is_one_for_identical_distributions_and_large_for_shifted_chains():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 2000))
    assert abs(split_rhat(x) - 1.0) < 0.01
    assert abs(rank_normalized_split_rhat(x) - 1.0) < 0.01
    shifted = x + np.array([0.0, 0.0, 0.0, 2.0])[:, None]
    assert split_rhat(shifted) > 1.3
    assert rank_normalized_split_rhat(shifted) > 1.3
    # a chain with a larger scale but the same centre is seen by the folded (tail) part
    wide = x * np.array([1.0, 1.0, 1.0, 3.0])[:, None]
    assert rank_normalized_split_rhat(wide) > 1.1
    # invariance: the rank-normalized bulk statistic under any increasing map (x -> exp x); the
    # full statistic (bulk and tail, Vehtari et al. 2021 folding |x - median| on the original
    # scale) under increasing affine maps.  The classical split R-hat is not invariant.
    # An odd total number of draws (3 x 1999) makes the median a single draw: with an even total
    # the two middle draws fold to an exact tie |a - m| = |b - m| that rounding in 2 y + 1 can
    # break, moving one extreme rank (observed effect up to ~2e-5).
    y = x[:3, :1999] * np.array([1.0, 1.0, 1.5])[:, None]
    assert rank_normalized_rhat_bulk(np.exp(y)) == pytest.approx(
        rank_normalized_rhat_bulk(y), rel=1e-10
    )
    assert rank_normalized_split_rhat(2.0 * y + 1.0) == pytest.approx(
        rank_normalized_split_rhat(y), rel=1e-10
    )
    assert abs(split_rhat(np.exp(y)) - split_rhat(y)) > 1e-3


def test_bulk_and_tail_ess_on_white_noise():
    x = np.random.default_rng(8).normal(size=(4, 20_000))
    assert ess_bulk(x) == pytest.approx(x.size, rel=0.15)
    assert ess_tail(x) == pytest.approx(x.size, rel=0.15)


def test_tail_ess_drops_for_heavy_tailed_sticky_chains():
    # Stochastic-volatility chain x_t = exp(s_t) z_t, z_t iid N(0, 1), s_t AR(1) (phi = 0.99,
    # sd 1): the marginal is a heavy-tailed scale mixture, x_t and x_t+k are uncorrelated (sign
    # of z) so the bulk mixes like white noise, but while s_t is high the chain stays in the
    # tails for ~100 draws, so the 5 % / 95 % indicators are strongly autocorrelated.
    # Observed at this size: bulk ~ 0.99 C n, tail ~ 0.04 C n (factor ~ 25 vs the asserted 3).
    rng = np.random.default_rng(9)
    s = ar1(rng, 4, 20_000, 0.99)
    x = np.exp(s) * rng.normal(size=s.shape)
    bulk, tail = ess_bulk(x), ess_tail(x)
    assert bulk == pytest.approx(x.size, rel=0.15)
    assert tail < bulk / 3


def test_tail_probability_mcse_is_calibrated():
    rng = np.random.default_rng(10)
    q = norm.ppf(0.05)
    ps, mcses = [], []
    for _ in range(200):
        r = tail_probability(ar1(rng, 4, 2000, 0.5), q)
        ps.append(r["p"])
        mcses.append(r["mcse"])
    # the sd of 200 estimates has a relative error of ~ 1 / sqrt(2 * 199) = 5 %
    assert np.mean(ps) == pytest.approx(0.05, rel=0.05)
    assert np.std(ps, ddof=1) == pytest.approx(np.mean(mcses), rel=0.25)
    up = tail_probability(ar1(rng, 4, 2000, 0.5), q, upper=True)
    assert 0.9 < up["p"] < 1.0


def test_energy_diagnostics_on_a_constructed_example():
    rng = np.random.default_rng(11)
    c, n, dim, n_band = 4, 5000, 10, 3.0
    theta = rng.normal(size=(c, n, 3))
    u = 2.0 * theta[:, :, 0] + rng.normal(size=(c, n)) + 50.0
    energy = rng.normal(size=(c, n))
    names = ("a", "b", "c")
    out = energy_diagnostics(theta, u, dim, n_band, names, energy=energy)
    err = 4.0 / math.sqrt(c * n)  # 4 sigma of a sample correlation near 0
    # Var(U) = 4 + 1 = 5; corr(U, theta_0) = 2 / sqrt(5); R2 = 4 / 5; explained = 4
    assert out["corr_U_theta"]["a"] == pytest.approx(2.0 / math.sqrt(5.0), abs=err)
    assert abs(out["corr_U_theta"]["b"]) < err and abs(out["corr_U_theta"]["c"]) < err
    assert out["regression_R2"] == pytest.approx(0.8, abs=err)
    assert out["regression_explained_var"] == pytest.approx(4.0, rel=0.05)
    assert out["var_U"] == pytest.approx(5.0, rel=0.05)
    assert out["var_U_over_half_dim"] == pytest.approx(out["var_U"] / (dim / 2.0), rel=1e-14)
    expected_tau = 4.0 * out["regression_explained_var"] / n_band - 1.0
    assert out["tau_energy_pred"] == pytest.approx(expected_tau, rel=1e-14)
    # white-noise energy: E[(E_t+1 - E_t)^2] = 2 Var(E)
    assert out["ebfmi"] == pytest.approx(2.0, rel=0.05)
    assert len(out["ebfmi_chains"]) == c
    no_e = energy_diagnostics(theta, u, dim, n_band, names)
    assert "ebfmi" not in no_e and "ebfmi_chains" not in no_e
    with pytest.raises(ConfigError, match="names"):
        energy_diagnostics(theta, u, dim, n_band, ("a", "b"))


def test_pca_ess_orders_eigenvalues_and_finds_the_slow_direction():
    rng = np.random.default_rng(12)
    c, n = 4, 20_000
    fast = ar1(rng, c, n, 0.0)
    slow = 3.0 * ar1(rng, c, n, 0.95)  # distinct scales so the eigenvectors are well defined
    ang = math.radians(30.0)
    v_slow = np.array([math.cos(ang), math.sin(ang)])
    v_fast = np.array([-math.sin(ang), math.cos(ang)])
    theta = slow[..., None] * v_slow + fast[..., None] * v_fast
    res = pca_ess(theta)
    assert [r["eigval"] for r in res] == sorted((r["eigval"] for r in res), reverse=True)
    assert res[0]["eigval"] == pytest.approx(9.0, rel=0.1)
    assert abs(np.dot(res[0]["vector"], v_slow)) > 0.999
    assert res[0]["ess_per_draw"] == pytest.approx(1.0 / ar1_tau(0.95), rel=0.25)
    assert res[1]["ess_per_draw"] == pytest.approx(1.0, rel=0.1)
    assert res[0]["ess_per_draw"] < res[1]["ess_per_draw"] / 10
    res_std = pca_ess(theta, standardize=True)
    assert res_std[0]["eigval"] >= res_std[1]["eigval"]
    assert sum(r["eigval"] for r in res_std) == pytest.approx(2.0, rel=1e-10)


def test_efficiency_uses_the_gradients_of_all_chains():
    chains, grads_per_chain, ess = 4, 1000.0, 500.0
    out = efficiency(ess, chains * grads_per_chain, gpu_seconds=7200.0)
    assert out["ess_per_1000_grad"] == pytest.approx(125.0)  # not 500 (per-chain denominator)
    assert out["ess_per_gpu_hour"] == pytest.approx(250.0)
    assert math.isnan(efficiency(ess, 4000.0)["ess_per_gpu_hour"])
    assert math.isnan(efficiency(ess, 0.0)["ess_per_1000_grad"])


def test_short_or_constant_input_gives_nan():
    short = np.random.default_rng(13).normal(size=(2, 3))
    const = np.full((4, 100), 1.7)
    funcs = (
        ess_sum,
        ess_equal_weight_mean,
        ess_pooled_mean,
        ess_batch_means,
        ess_multichain,
        ess_bulk,
        ess_tail,
        split_rhat,
        rank_normalized_split_rhat,
        mcse_mean,
    )
    for x in (short, const):
        for f in funcs:
            assert math.isnan(f(x)), f.__name__
        assert math.isnan(ess_min(x)["min"])
        assert np.all(np.isnan(ess_per_chain(x)))
    assert math.isnan(geyer_tau(np.zeros(10)))
    # a stuck chain among good ones: (1) and (2) are nan, (3) and (4) still decide
    x = np.random.default_rng(14).normal(size=(4, 2000))
    x[3] = 0.0
    res = ess_min(x)
    assert math.isnan(res["sum"]) and math.isnan(res["equal_weight"])
    assert res["min"] == min(res["pooled_mean"], res["batch_means"])
    # no draw in the tail: p = 0 with undefined ess and mcse
    r = tail_probability(x, -100.0)
    assert r["p"] == 0.0 and math.isnan(r["ess"]) and math.isnan(r["mcse"])
    with pytest.raises(ConfigError, match="chains, draws"):
        ess_sum(np.zeros(100))
