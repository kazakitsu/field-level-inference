"""Tests of fli.likelihoods: the gaussian_k mode set and log density (design 4.4, 9.1)."""

import fli  # noqa: F401  (enables x64 before any JAX array is made)

# isort: split

import itertools
import uuid

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fli import likelihoods
from fli.errors import ConfigError
from fli.ic import int_modes, mode_table
from fli.likelihoods import (
    GaussianKData,
    LikelihoodKind,
    gaussian_k_loglike,
    gaussian_k_weight,
    prepare_gaussian_k,
    to_output_grid_k,
)

BOX = 1000.0
KF = 2 * np.pi / BOX


def _random_real(n, seed, scale=1.0):
    return scale * np.random.default_rng(seed).normal(size=(n, n, n))


def _rfft(x):
    return np.fft.rfftn(x, norm="forward")


def _setup(n=16, kmax=0.045, seed=0):
    """A data set: data = model + noise of power Perr (real fields)."""
    table = mode_table(n, BOX)
    weight = gaussian_k_weight(table, kmax=kmax)
    model_r = _random_real(n, seed, 0.3)
    return table, weight, model_r


def test_chi2_per_dof_is_one_for_noise_of_power_perr():
    # real white noise of variance Perr n^3 / V per cell -> <|n_k|^2> = Perr / V (norm forward)
    n, perr = 16, 2.0e4
    table, weight, model_r = _setup(n)
    noise_r = _random_real(n, 1, np.sqrt(perr * n**3 / table.volume))
    data = prepare_gaussian_k(model_r + noise_r, table, weight)
    lnl, aux = gaussian_k_loglike(jnp.asarray(_rfft(model_r)), data, np.log(perr))
    d_obs = float(data.d_obs)
    assert d_obs > 1000
    assert abs(float(aux["chi2"]) / d_obs - 1.0) < 5 * np.sqrt(2.0 / d_obs)
    expected = -0.5 * float(aux["chi2"]) - 0.5 * d_obs * np.log(np.pi * perr / table.volume)
    np.testing.assert_allclose(float(lnl), expected, rtol=1e-13)


def test_loglike_at_zero_residual_is_the_normalization_term():
    table, weight, model_r = _setup(8, kmax=0.02)
    data = prepare_gaussian_k(model_r, table, weight)
    for log_perr in (0.0, 7.3, 10.0):
        lnl, aux = gaussian_k_loglike(data.data_k, data, log_perr)
        assert float(aux["chi2"]) == 0.0
        norm = -0.5 * float(np.sum(weight)) * np.log(np.pi * np.exp(log_perr) / BOX**3)
        np.testing.assert_allclose(float(lnl), norm, rtol=1e-14)


def test_loglike_gradients_match_finite_differences():
    n = 8
    table, weight, model_r = _setup(n, kmax=0.025)
    data = prepare_gaussian_k(model_r + _random_real(n, 2, 0.05), table, weight)
    model = jnp.asarray(_rfft(model_r))
    rng = np.random.default_rng(3)
    v = jnp.asarray(rng.normal(size=model.shape) + 1j * rng.normal(size=model.shape))
    # away from chi2 = d_obs, where d lnL / d log_Perr = (chi2 - d_obs) / 2 nearly cancels
    log_perr = 8.0

    def f(t, lp):
        return gaussian_k_loglike(model + t * v, data, lp)[0]

    eps = 1e-4
    fd_lp = (f(0.0, log_perr + eps) - f(0.0, log_perr - eps)) / (2 * eps)
    ad_lp = jax.grad(f, argnums=1)(0.0, log_perr)
    np.testing.assert_allclose(float(ad_lp), float(fd_lp), rtol=1e-6)
    fd_t = (f(eps, log_perr) - f(-eps, log_perr)) / (2 * eps)
    np.testing.assert_allclose(float(jax.grad(f)(0.0, log_perr)), float(fd_t), rtol=1e-6)

    # reverse mode with respect to the real and imaginary parts of the model field
    def g(re, im):
        return gaussian_k_loglike(re + 1j * im, data, log_perr)[0]

    gre, gim = jax.grad(g, argnums=(0, 1))(model.real, model.imag)
    np.testing.assert_allclose(float(jnp.sum(gre * v.real + gim * v.imag)), float(fd_t), rtol=1e-6)


def test_weight_excludes_dc_nyquist_planes_and_the_kmax_boundary():
    n = 8
    table = mode_table(n, BOX)
    mx, my, mz = (np.broadcast_to(a, table.shape_k) for a in int_modes(n))
    kmax = float(table.kmag[1, 1, 0])  # |m|^2 = 2 exactly on the cut: out
    weight = gaussian_k_weight(table, kmax=kmax)
    m2 = mx**2 + my**2 + mz**2
    assert weight[0, 0, 0] == 0.0
    assert np.all(weight[table.nyquist] == 0.0)
    assert np.all(weight[m2 == 2] == 0.0)
    assert np.all(weight[(m2 == 1) & (mz == 0)] == 1.0)
    assert np.all(weight[(m2 == 1) & (mz == 1)] == 2.0)
    assert float(np.sum(weight)) == 6  # the six unit vectors
    # with a cut above the corner of the cube, still no Nyquist plane and no DC
    big = gaussian_k_weight(table, kmax=10.0)
    assert big[0, 0, 0] == 0.0 and np.all(big[table.nyquist] == 0.0)
    assert float(np.sum(big)) == (n - 1) ** 3 - 1


def test_weight_arguments_are_validated():
    table = mode_table(8, BOX)
    for kwargs in (
        {},
        {"kmax": 0.1, "ng_max": 4},
        {"kmax": -1.0},
        {"kmax": 0.5 * KF},
        {"ng_max": 10},
        {"ng_max": 5},
        {"ng_max": 2},
    ):
        with pytest.raises(ConfigError):
            gaussian_k_weight(table, **kwargs)


@pytest.mark.parametrize("ng_max", [4, 8, 16])
def test_integer_cut_is_the_cube_without_its_nyquist_planes(ng_max):
    table = mode_table(16, BOX)
    weight = gaussian_k_weight(table, ng_max=ng_max)
    assert float(np.sum(weight)) == (ng_max - 1) ** 3 - 1
    assert np.all(weight[table.nyquist] == 0.0) and weight[0, 0, 0] == 0.0


def _brute_force_count(n, keep):
    """Integer vectors m of the full n^3 grid (|m_i| < n/2: no Nyquist plane) with keep(m)."""
    ms = [i if i < n // 2 else i - n for i in range(n)]
    return sum(
        1
        for m in itertools.product(ms, repeat=3)
        if max(abs(c) for c in m) < n // 2 and any(m) and keep(m)
    )


@pytest.mark.parametrize("kmax", [0.011, 0.02, 0.0265, 0.1])
def test_d_obs_equals_the_number_of_integer_vectors_in_the_cut(kmax):
    n = 8
    table, weight, model_r = _setup(n, kmax=kmax)
    data = prepare_gaussian_k(model_r, table, weight)
    expected = _brute_force_count(n, lambda m: KF * np.sqrt(sum(c * c for c in m)) < kmax)
    assert float(data.d_obs) == expected
    cube = _brute_force_count(n, lambda m: max(abs(c) for c in m) <= 2)
    assert float(np.sum(gaussian_k_weight(table, ng_max=6))) == cube


def test_real_and_k_space_input_give_the_same_data():
    table, weight, model_r = _setup(8, kmax=0.03)
    a = prepare_gaussian_k(model_r, table, weight)
    b = prepare_gaussian_k(_rfft(model_r), table, weight)
    c = prepare_gaussian_k(model_r.astype(np.float32), table, weight)
    np.testing.assert_allclose(np.asarray(a.data_k), np.asarray(b.data_k), rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(a.data_k), np.asarray(c.data_k), rtol=0, atol=1e-7)
    assert a.data_k.dtype == jnp.complex128 and a.weight.dtype == jnp.float64
    assert np.all(np.asarray(a.data_k)[weight == 0] == 0)
    np.testing.assert_allclose(
        np.asarray(a.data_k)[weight > 0], _rfft(model_r)[weight > 0], rtol=0, atol=1e-15
    )


def test_larger_data_grid_is_cut_down():
    n, m = 8, 16
    big_r = _random_real(m, 4)
    big_k = _rfft(big_r)
    out = to_output_grid_k(big_r, n)
    np.testing.assert_array_equal(out, to_output_grid_k(big_k, n))
    assert out.shape == (n, n, n // 2 + 1) and out.dtype == np.complex128
    for i, j, p in itertools.product(range(n), range(n), range(n // 2 + 1)):
        mx = i if i < n // 2 else i - n
        my = j if j < n // 2 else j - n
        if n // 2 in (abs(mx), abs(my), p):
            assert out[i, j, p] == 0
        else:
            assert out[i, j, p] == big_k[mx % m, my % m, p]


def test_smaller_data_grid_is_an_error():
    with pytest.raises(ConfigError, match="smaller"):
        to_output_grid_k(_random_real(4, 0), 8)
    for shape in [(8, 8), (8, 8, 6), (7, 7, 7), (8, 6, 8)]:
        with pytest.raises(ConfigError):
            to_output_grid_k(np.zeros(shape), 8)


def test_non_hermitian_plane_is_an_error():
    table, weight, model_r = _setup(8, kmax=0.03)
    dk = _rfft(model_r)
    bad = dk.copy()
    bad[1, 0, 0] += 1e-3 * np.max(np.abs(dk))  # m = (1, 0, 0) is in the set
    # the planted asymmetry exceeds rtol times the whole-field maximum (the check's scale)
    asym = abs(bad[1, 0, 0] - np.conj(bad[-1, 0, 0]))
    assert asym > 10 * likelihoods.HERMITIAN_RTOL * np.max(np.abs(bad))
    with pytest.raises(ConfigError, match="Hermitian"):
        prepare_gaussian_k(bad, table, weight)
    # float32-level asymmetry passes and is averaged away
    ok = dk.copy()
    ok[1, 0, 0] += 1e-7 * np.max(np.abs(dk))
    d = np.asarray(prepare_gaussian_k(ok, table, weight).data_k)
    assert d[1, 0, 0] == np.conj(d[-1, 0, 0])


def test_nan_outside_the_mode_set_does_not_switch_the_hermitian_check_off():
    table, weight, model_r = _setup(8, kmax=0.03)
    bad = _rfft(model_r)
    bad[1, 0, 0] += 1e-3 * np.max(np.abs(bad))  # non-Hermitian inside the set
    outside = np.argwhere(weight == 0)
    i, j, k = outside[-1]
    assert weight[i, j, k] == 0
    bad[i, j, k] = np.nan  # a NaN outside the set: the scale is the largest FINITE modulus
    with pytest.raises(ConfigError, match="Hermitian"):
        prepare_gaussian_k(bad, table, weight)
    good = _rfft(model_r)
    good[i, j, k] = np.nan  # allowed outside the set, and set to 0 there
    d = np.asarray(prepare_gaussian_k(good, table, weight).data_k)
    assert np.all(np.isfinite(d))


def test_data_without_power_in_the_mode_set_is_accepted():
    # all power at |m| = 3 (k = 0.0188 h/Mpc), outside kmax = 0.013: the in-set values are FFT
    # round-off, whose asymmetry exceeded rtol * max |d| over the set before the scale became the
    # whole field.  Inside the set the data must be zero to 1e-14 x the whole-field maximum (0.5).
    n = 16
    table = mode_table(n, BOX)
    weight = gaussian_k_weight(table, kmax=0.013)
    i = np.indices((n, n, n))[0]
    field = np.cos(2 * np.pi * 3 * i / n)
    data = prepare_gaussian_k(field, table, weight)
    assert float(np.max(np.abs(np.asarray(data.data_k)))) <= 1e-14 * 0.5
    assert float(np.max(np.abs(_rfft(field)))) == pytest.approx(0.5, rel=1e-14)


def test_model_values_outside_the_mode_set_do_not_matter():
    table, weight, model_r = _setup(8, kmax=0.03)
    data = prepare_gaussian_k(model_r + _random_real(8, 5, 0.1), table, weight)
    model = _rfft(model_r)
    rng = np.random.default_rng(6)
    other = model + np.where(weight > 0, 0.0, rng.normal(size=model.shape) * 1e3)
    nan_out = np.where(weight > 0, model, np.nan)
    ref = gaussian_k_loglike(jnp.asarray(model), data, 7.0)[0]
    for m in (other, nan_out):
        assert float(gaussian_k_loglike(jnp.asarray(m), data, 7.0)[0]) == float(ref)
    grad = jax.grad(lambda re: gaussian_k_loglike(re + 1j * model.imag, data, 7.0)[0])(
        jnp.asarray(nan_out.real)
    )
    assert np.all(np.isfinite(grad)) and np.all(np.asarray(grad)[weight == 0] == 0)


def test_registry_lookup_and_duplicate_name(monkeypatch):
    # work on a copy of the registry, so the kind registered below does not outlive the test
    monkeypatch.setattr(likelihoods, "_REGISTRY", dict(likelihoods._REGISTRY))
    kind = likelihoods.get("gaussian_k")
    assert kind.space == "k" and kind.noise_params == ("log_Perr",)
    table, weight, model_r = _setup(8, kmax=0.03)
    data = prepare_gaussian_k(model_r, table, weight)
    model = jnp.asarray(_rfft(model_r) * 1.1)
    lnl, aux = kind.loglike(model, data, {"log_Perr": jnp.asarray(6.0)})
    ref, ref_aux = gaussian_k_loglike(model, data, 6.0)
    assert float(lnl) == float(ref) and float(aux["chi2"]) == float(ref_aux["chi2"])
    with pytest.raises(ConfigError, match="already registered"):
        likelihoods.register(kind)
    with pytest.raises(ConfigError, match="gaussian_k"):
        likelihoods.get("no_such_likelihood")
    name = f"test_kind_{uuid.uuid4().hex}"
    new = LikelihoodKind(name=name, space="r", noise_params=(), loglike=kind.loglike)
    likelihoods.register(new)
    assert likelihoods.get(name) is new


def test_loglike_is_jittable_and_vmappable_over_log_perr():
    table, weight, model_r = _setup(8, kmax=0.03)
    data = prepare_gaussian_k(model_r + _random_real(8, 8, 0.1), table, weight)
    model = jnp.asarray(_rfft(model_r))
    lps = jnp.linspace(5.0, 9.0, 4)
    jitted = jax.jit(gaussian_k_loglike)
    batched = jax.jit(
        jax.vmap(lambda lp, d: gaussian_k_loglike(model, d, lp)[0], in_axes=(0, None))
    )(lps, data)
    for lp, b in zip(lps, batched, strict=True):
        ref = gaussian_k_loglike(model, data, lp)[0]
        np.testing.assert_allclose(float(b), float(ref), rtol=1e-14)
        np.testing.assert_allclose(float(jitted(model, data, lp)[0]), float(ref), rtol=1e-14)
    assert isinstance(data, GaussianKData) and len(jax.tree_util.tree_leaves(data)) == 4
