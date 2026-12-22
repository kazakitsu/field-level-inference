"""Tests of fli.adapt: warmup schedule, window estimators, step-size adaptation (design 5.3)."""

import fli  # noqa: F401  (enables x64 before any array is created)

# isort: split
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc import hmc

from fli.adapt import (
    DA_FIELDS,
    SHRINK_FLOOR,
    AdaptError,
    Segment,
    condition_number,
    da_current,
    da_final,
    da_from_arrays,
    da_init,
    da_to_arrays,
    da_update,
    find_initial_step_size,
    fourier_scale,
    global_block,
    locate,
    piece_length,
    step_only_schedule,
    warmup_schedule,
)
from fli.errors import ConfigError
from fli.ic import kz0_mirror, mode_table
from fli.transforms import make_aux, symmetrize_scale

BOX = 1000.0


def _kinds_lengths(schedule):
    return [(s.kind, s.length) for s in schedule]


def _band(ng):
    return np.asarray(make_aux(mode_table(ng, BOX))["band"])


# ------------------------------------------------------------------------------------------------
# schedule
# ------------------------------------------------------------------------------------------------
EXPECTED_SCHEDULES = {
    0: [],
    10: [("buffer", 10)],
    19: [("buffer", 19)],
    # 75 + 25 + 50 > n: int(0.15 n), the rest, int(0.10 n)
    20: [("buffer", 3), ("window", 15), ("buffer", 2)],
    100: [("buffer", 15), ("window", 75), ("buffer", 10)],
    149: [("buffer", 22), ("window", 113), ("buffer", 14)],
    150: [("buffer", 75), ("window", 25), ("buffer", 50)],
    1000: [("buffer", 75), ("window", 25), ("window", 50), ("window", 100), ("window", 200),
           ("window", 500), ("buffer", 50)],
    2000: [("buffer", 75), ("window", 25), ("window", 50), ("window", 100), ("window", 200),
           ("window", 400), ("window", 1100), ("buffer", 50)],
}  # fmt: skip


def test_schedule_tables():
    for n, expected in EXPECTED_SCHEDULES.items():
        assert _kinds_lengths(warmup_schedule(n)) == expected, n
    for n in range(2501):
        sched = warmup_schedule(n)
        start = 0
        for seg in sched:
            assert seg.start == start and seg.length > 0
            start += seg.length
        assert start == n
    assert step_only_schedule(0) == ()
    assert step_only_schedule(7) == (Segment("buffer", 0, 7),)
    for bad in (dict(n_warmup=-1), dict(n_warmup=100, init_buffer=0),
                dict(n_warmup=100, term_buffer=-5), dict(n_warmup=100, base_window=0)):  # fmt: skip
        with pytest.raises(ConfigError):
            warmup_schedule(**bad)


def test_piece_length_and_locate():
    sched = warmup_schedule(2000)
    assert piece_length(sched) == 25
    assert piece_length(warmup_schedule(1000)) == 25
    assert piece_length(()) == 1
    assert piece_length(warmup_schedule(149)) == 1
    for i, seg in enumerate(sched):
        assert locate(sched, seg.start) == (i, 0)
        assert locate(sched, seg.end - 1) == (i, seg.length - 1)
    assert locate(sched, 2000) == (len(sched), 0)
    assert locate(sched, 130) == (2, 30)
    assert locate((), 0) == (0, 0)
    for bad in (-1, 2001):
        with pytest.raises(ConfigError):
            locate(sched, bad)


# ------------------------------------------------------------------------------------------------
# global block
# ------------------------------------------------------------------------------------------------
def test_global_block_recovers_a_known_covariance():
    rng = np.random.default_rng(1)
    sd = np.array([1e-4, 1e-2, 1.0, 10.0, 3e-3])
    # A random correlation matrix with correlations of order 0.5.
    A = rng.standard_normal((len(sd), len(sd)))
    G = A @ A.T + 0.5 * np.eye(len(sd))
    corr = G / np.sqrt(np.outer(np.diag(G), np.diag(G)))
    C = corr * np.outer(sd, sd)
    mu = np.array([3.0, -1.0, 0.5, 20.0, 1e-3])
    n = 4000
    draws = mu + rng.standard_normal((n, len(sd))) @ np.linalg.cholesky(C).T
    m, L = global_block(draws)
    assert np.allclose(L, np.tril(L), rtol=0, atol=0)
    LLt = L @ L.T
    cov = np.cov(draws, rowvar=False)
    expected = n / (n + 5) * cov + SHRINK_FLOOR * 5 / (n + 5) * np.diag(np.diag(cov))
    # Entries are compared in units of sqrt(C_ii C_jj): an absolute tolerance would test nothing
    # for the 1e-4 parameter.
    norm_s = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    assert np.max(np.abs(LLt - expected) / norm_s) < 1e-12
    norm_t = np.outer(sd, sd)
    assert np.max(np.abs(LLt - C) / norm_t) < 0.10
    assert np.allclose(m, draws.mean(axis=0), rtol=1e-14, atol=0)
    assert abs(condition_number(L) - np.linalg.cond(LLt)) < 1e-6 * np.linalg.cond(LLt)


def test_global_block_floor_is_relative():
    # The regularized variance is n/(n+5) times the sample variance plus a floor; the relative
    # floor moves it by 5e-5 of itself, whereas the absolute floor 1e-3 * 5/(n+5) ~ 5e-5 would
    # inflate a variance of 1e-8 about 5000 times.  (The shrinkage n/(n+5) = 0.952 itself is the
    # same for both and is divided out.)
    rng = np.random.default_rng(2)
    n = 100
    draws = np.column_stack([1e-4 * rng.standard_normal(n), rng.standard_normal(n)])
    _, L = global_block(draws)
    var_sample = np.var(draws[:, 0], ddof=1)
    var_reg = (L @ L.T)[0, 0]
    shrunk = n / (n + 5) * var_sample
    assert abs(var_reg / shrunk - 1) < 0.01
    var_absolute = shrunk + SHRINK_FLOOR * 5 / (n + 5)
    assert var_absolute / shrunk > 1000


def test_global_block_errors():
    rng = np.random.default_rng(3)
    with pytest.raises(AdaptError):
        global_block(rng.standard_normal((1, 3)))
    const = rng.standard_normal((50, 3))
    const[:, 1] = 0.1  # non-dyadic: the computed variance need not be exactly 0
    with pytest.raises(AdaptError):
        global_block(const)
    bad = rng.standard_normal((50, 3))
    bad[7, 2] = np.nan
    with pytest.raises(AdaptError):
        global_block(bad)
    bad[7, 2] = np.inf
    with pytest.raises(AdaptError):
        global_block(bad)
    with pytest.raises(ConfigError):
        global_block(rng.standard_normal(10))


# ------------------------------------------------------------------------------------------------
# Fourier scale
# ------------------------------------------------------------------------------------------------
def _window_sums(S_true, n, ng, rng):
    """Sums of W and |W|^2 over n fields w_i = irfftn(S_true rfftn(z_i)), z_i unit white noise."""
    z = rng.standard_normal((n, ng, ng, ng))
    w = np.fft.irfftn(S_true * np.fft.rfftn(z, axes=(1, 2, 3), norm="ortho"),
                      s=(ng, ng, ng), axes=(1, 2, 3), norm="ortho")  # fmt: skip
    W = np.fft.rfftn(w, axes=(1, 2, 3), norm="ortho")
    return W.sum(axis=0), (np.abs(W) ** 2).sum(axis=0)


def _expected_and_sigma(S_true, n):
    """Expected estimate with the shrinkage, and its standard deviation: the window variance of a
    complex Gaussian mode has 2 (n - 1) degrees of freedom, so sd(var) / var = 1 / sqrt(n - 1)
    and sd(S) = S / (2 sqrt(n - 1))."""
    expected = np.sqrt(n / (n + 5) * S_true**2 + SHRINK_FLOOR * 5 / (n + 5))
    return expected, expected / (2 * np.sqrt(n - 1))


def test_fourier_scale_recovers_planted_scales():
    ng, n = 8, 400
    rng = np.random.default_rng(4)
    band = _band(ng)
    S_true = symmetrize_scale(np.where(band, np.exp(0.5 * rng.standard_normal(band.shape)), 1.0))
    sW, sW2 = _window_sums(S_true, n, ng, rng)
    S = fourier_scale(sW, sW2, n, band)
    expected, sigma = _expected_and_sigma(S_true, n)
    assert np.all(np.abs(S - expected)[band] < 5 * sigma[band])
    assert np.all(S[~band] == 1.0)
    assert np.array_equal(S[..., 0], kz0_mirror(S))
    assert S.dtype == np.float64


def test_fourier_scale_of_unit_noise_is_one_within_errors():
    ng, n = 8, 200
    rng = np.random.default_rng(5)
    band = _band(ng)
    sW, sW2 = _window_sums(np.ones(band.shape), n, ng, rng)
    S = fourier_scale(sW, sW2, n, band)
    expected, sigma = _expected_and_sigma(np.ones(band.shape), n)
    assert np.all(np.abs(S - expected)[band] < 5 * sigma[band])
    # The mean over the band is far more precise than one mode.
    pull = (S[band] - expected[band]) / sigma[band]
    assert abs(pull.mean()) < 5 / np.sqrt(band.sum() / 2)
    assert np.all(S[~band] == 1.0)


def test_fourier_scale_errors():
    ng = 4
    band = _band(ng)
    sW = np.zeros(band.shape, complex)
    sW2 = np.ones(band.shape)
    with pytest.raises(AdaptError):
        fourier_scale(sW, sW2, 1, band)
    bad = sW2.copy()
    bad[np.argwhere(band)[0][0], np.argwhere(band)[0][1], np.argwhere(band)[0][2]] = np.nan
    with pytest.raises(AdaptError):
        fourier_scale(sW, bad, 10, band)
    off = sW2.copy()
    off[~band] = np.inf  # values outside the band are ignored
    assert np.all(fourier_scale(sW, off, 10, band)[~band] == 1.0)
    with pytest.raises(ConfigError):
        fourier_scale(sW[:-1], sW2[:-1], 10, band)


# ------------------------------------------------------------------------------------------------
# step size
# ------------------------------------------------------------------------------------------------
def _run_da(target, n_updates, eps0=1.0):
    """Dual averaging against the deterministic acceptance curve a(eps) = exp(-eps^2)."""

    def body(state, _):
        eps = da_current(state)
        return da_update(state, jnp.exp(-(eps**2)), target), None

    state, _ = jax.lax.scan(body, da_init(eps0, target), None, length=n_updates)
    return state


@pytest.mark.parametrize("target", [0.8, 0.65])
def test_dual_averaging_finds_the_target_acceptance(target):
    state = _run_da(target, 500)
    eps_star = np.sqrt(-np.log(target))
    assert abs(float(da_final(state)) / eps_star - 1) < 0.05
    assert int(state.step) == 501


def test_dual_averaging_state_round_trips_exactly(tmp_path):
    target = 0.8
    state = _run_da(target, 37, eps0=0.3)
    arrays = da_to_arrays(state)
    assert tuple(arrays) == DA_FIELDS
    assert arrays["step"].dtype == np.int64 and arrays["mu"].dtype == np.float64
    np.savez(tmp_path / "da.npz", **arrays)
    with np.load(tmp_path / "da.npz") as z:
        loaded = {k: z[k] for k in z.files}
    for f in DA_FIELDS:
        assert loaded[f].dtype == arrays[f].dtype
        assert loaded[f].tobytes() == arrays[f].tobytes()
    restored = da_from_arrays(loaded)
    a = da_to_arrays(da_update(state, 0.731, target))
    b = da_to_arrays(da_update(restored, 0.731, target))
    for f in DA_FIELDS:
        assert a[f].dtype == b[f].dtype and a[f].tobytes() == b[f].tobytes()
    with pytest.raises(ConfigError):
        da_from_arrays({k: v for k, v in loaded.items() if k != "mu"})
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ConfigError):
            da_init(0.1, bad)


def _gaussian(scale):
    return lambda x: -0.5 * jnp.sum((x / scale) ** 2)


# 16 independent searches per problem: one search returns a power-of-2 multiple of step_size0
# chosen by one momentum draw per trial, so single results scatter by factors of 2.
N_SEARCHES = 16
# Above the answer of both problems, so that both searches halve and return the first step size
# whose trial is accepted.
STEP_SIZE0 = 10.0


def _search_and_accept(scale, keys, x_unit, target):
    """Searches from scale * x_unit (one per key) on N(0, scale^2 I), and the one-leapfrog
    acceptance at each result for 64 momentum draws.  ``scale`` is traced: one compilation."""
    ld = _gaussian(scale)
    d = x_unit.shape[-1]
    kernel = hmc.build_kernel()

    def one(k, x):
        eps = find_initial_step_size(k, x, ld, STEP_SIZE0, target)
        st = hmc.init(x, ld)
        ks = jax.random.split(jax.random.fold_in(k, 1), 64)
        acc = jax.vmap(lambda kk: kernel(kk, st, ld, eps, jnp.ones(d), 1)[1].acceptance_rate)(ks)
        return eps, acc

    return jax.vmap(one)(keys, scale * x_unit)


def test_initial_step_size_search_on_gaussians():
    d, target = 100, 0.8
    keys = jax.random.split(jax.random.key(11), N_SEARCHES)
    x_unit = jax.random.normal(jax.random.key(12), (N_SEARCHES, d))
    run = jax.jit(_search_and_accept, static_argnums=3)
    results = {}
    for scale in (1.0, 0.01):
        eps, acc = run(jnp.asarray(scale), keys, x_unit, target)
        assert 0.2 < float(jnp.mean(acc)) < 0.99, (scale, float(jnp.mean(acc)))
        results[scale] = float(jnp.exp(jnp.mean(jnp.log(eps))))
    ratio = results[1.0] / results[0.01]
    assert 50.0 < ratio < 200.0, ratio


def test_step_size_functions_are_jit_compatible():
    target = 0.8
    state = da_init(0.5, target)
    upd = jax.jit(lambda s, a: da_update(s, a, target))
    s1 = upd(state, 0.4)
    s2 = da_update(state, 0.4, target)
    for f in DA_FIELDS:
        assert np.asarray(getattr(s1, f)).tobytes() == np.asarray(getattr(s2, f)).tobytes()
    s3 = upd(s1, jnp.asarray(0.9))  # same pytree structure and dtypes: no retrace needed
    assert jax.tree.structure(s3) == jax.tree.structure(state)
    assert float(jax.jit(da_current)(s3)) == float(da_current(s3))
    assert float(jax.jit(da_final)(s3)) == float(da_final(s3))
    ld = _gaussian(1.0)
    x0 = jnp.ones(5)
    key = jax.random.key(0)
    e_jit = jax.jit(lambda k, x: find_initial_step_size(k, x, ld, 1.0, target))(key, x0)
    e_eager = find_initial_step_size(key, x0, ld, 1.0, target)
    assert float(e_jit) == float(e_eager) and float(e_jit) > 0
