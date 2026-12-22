"""Tests of fli.ic: the Fourier / white-noise conventions (design 4.3, 9.1 row `ic`)."""

import fli  # noqa: F401  (enables x64 before any JAX array is made)

# isort: split

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PT_field import Box, Grid, LinearBand, white_noise

from fli.errors import ConfigError
from fli.ic import (
    count_real_dof,
    gauss_to_w,
    hermitize_kz0,
    int_modes,
    legacy_ic_to_w,
    mode_table,
    w_to_gauss,
)

BOX = 1000.0


def _grid(n):
    return Grid(n, Box(BOX))


def _nyquist_mask(n):
    mx, my, mz = int_modes(n)
    return (np.abs(mx) == n // 2) | (np.abs(my) == n // 2) | (mz == n // 2)


def test_int_modes_have_broadcast_shapes_and_fftfreq_order():
    mx, my, mz = int_modes(8)
    assert mx.shape == (8, 1, 1) and my.shape == (1, 8, 1) and mz.shape == (1, 1, 5)
    np.testing.assert_array_equal(mx.ravel(), np.rint(np.fft.fftfreq(8) * 8).astype(int))
    np.testing.assert_array_equal(mz.ravel(), np.arange(5))


def test_w_to_gauss_round_trips_pt_field_white_noise():
    # PT_field.white_noise keeps the DC mode (real, nonzero) and zeroes the Nyquist planes; the
    # DC is in the image of w_to_gauss (the mean of w), so the round trip is exact there too.
    grid = _grid(8)
    g = white_noise(grid, jax.random.key(3))
    assert abs(complex(g[0, 0, 0])) > 0.0 and abs(float(g[0, 0, 0].imag)) == 0.0
    w = gauss_to_w(grid, g)
    assert w.shape == (8, 8, 8) and not jnp.iscomplexobj(w)
    g2 = w_to_gauss(grid, w)
    assert float(jnp.max(jnp.abs(g2 - g))) <= 1e-13


def test_w_to_gauss_reproduces_pt_field_white_noise_draw():
    # PT_field.white_noise draws plane i of w with fold_in(key, i): rebuild w and compare.
    n = 8
    grid = _grid(n)
    key = jax.random.key(11)
    w = jnp.stack([jax.random.normal(jax.random.fold_in(key, i), (n, n)) for i in range(n)])
    assert float(jnp.max(jnp.abs(w_to_gauss(grid, w) - white_noise(grid, key)))) <= 1e-13


def test_gauss_k_of_unit_white_noise_has_mean_square_two():
    # Over the independent complex modes (multiplicity-weighted, no DC, no Nyquist plane) each
    # |g|^2 is 2 x Exp(1): mean 2, standard deviation 2.  With N_c = ((n-1)^3 - 1) / 2 modes
    # the sample mean has sigma = 2 / sqrt(N_c) (0.049 at n = 16); tolerance 5 sigma.
    n = 16
    grid = _grid(n)
    table = mode_table(n, BOX)
    w = jax.random.normal(jax.random.key(0), (n, n, n))
    g = np.asarray(w_to_gauss(grid, w))
    sel = (table.kmag > 0) & ~table.nyquist
    n_complex = ((n - 1) ** 3 - 1) / 2
    assert np.sum(table.mult[sel]) == 2 * n_complex
    mean_sq = np.sum(table.mult[sel] * np.abs(g[sel]) ** 2) / np.sum(table.mult[sel])
    assert abs(mean_sq - 2.0) < 5 * 2.0 / np.sqrt(n_complex)
    assert np.all(g[table.nyquist] == 0)


def test_w_round_trip_loses_only_the_nyquist_planes():
    n = 8
    grid = _grid(n)
    w = np.asarray(jax.random.normal(jax.random.key(1), (n, n, n)))
    w2 = np.asarray(gauss_to_w(grid, w_to_gauss(grid, w)))
    wk = np.fft.rfftn(w, norm="forward")
    nyq_part = np.fft.irfftn(
        np.where(_nyquist_mask(n), wk, 0.0), s=(n, n, n), axes=(0, 1, 2), norm="forward"
    )
    np.testing.assert_allclose(w - w2, nyq_part, rtol=0, atol=1e-13)
    assert np.linalg.norm(nyq_part) > 0.1  # the lost part is not trivially zero
    w3 = np.asarray(gauss_to_w(grid, w_to_gauss(grid, w2)))
    np.testing.assert_allclose(w3, w2, rtol=0, atol=1e-13)


def test_mode_table_matches_brute_force_loops():
    n = 6
    table = mode_table(n, BOX)
    kf = 2 * np.pi / BOX
    assert table.kmag.shape == (n, n, n // 2 + 1) and table.volume == BOX**3
    for i, j, p in itertools.product(range(n), range(n), range(n // 2 + 1)):
        mx = i if i < n // 2 else i - n
        my = j if j < n // 2 else j - n
        k = kf * np.sqrt(mx * mx + my * my + p * p)
        assert table.kmag[i, j, p] == pytest.approx(k, rel=1e-15, abs=0)
        mu = 0.0 if k == 0 else kf * p / k
        assert table.mu[i, j, p] == pytest.approx(mu, rel=1e-14, abs=1e-15)
        assert table.mult[i, j, p] == (1.0 if p in (0, n // 2) else 2.0)
        assert table.nyquist[i, j, p] == (n // 2 in (abs(mx), abs(my), p))


def test_mode_table_rejects_bad_grid_and_box():
    for n in (5, 2, 8.0, True):
        with pytest.raises(ConfigError, match="n ="):
            mode_table(n, BOX)
    for box in (0.0, -1.0, float("inf"), "1000"):
        with pytest.raises(ConfigError, match="box ="):
            mode_table(8, box)


def test_multiplicity_counts_n_cubed_real_dof():
    for n in (6, 8, 16):
        assert np.sum(mode_table(n, BOX).mult) == n**3


@pytest.mark.parametrize("shape", ["cube", "sphere"])
def test_cube_and_sphere_band_dof(shape):
    n = 6
    table = mode_table(n, BOX)
    band = LinearBand(_grid(n), shape)
    K = n // 2 - 1
    vecs = itertools.product(range(-K, K + 1), repeat=3)
    m2s = [a * a + b * b + c * c for a, b, c in vecs]
    expected = sum(1 for m2 in m2s if m2 > 0 and (shape == "cube" or m2 <= K * K))
    if shape == "cube":
        assert expected == (n - 1) ** 3 - 1
    assert count_real_dof(np.asarray(band.mask()), table) == expected


def test_count_real_dof_rejects_wrong_shape():
    with pytest.raises(ConfigError, match="mask has shape"):
        count_real_dof(np.ones((8, 8, 8), bool), mode_table(8, BOX))


def test_legacy_ic_to_w_round_trip():
    n = 8
    grid = _grid(n)
    # a clean legacy array (PT_field convention) round-trips exactly, DC included
    g = np.asarray(white_noise(grid, jax.random.key(5)))
    w = legacy_ic_to_w(g)
    assert w.dtype == np.float64 and w.shape == (n, n, n)
    np.testing.assert_allclose(np.asarray(w_to_gauss(grid, w)), g, rtol=0, atol=1e-13)
    # a float32 file reduced from a finer grid: Nyquist planes are dropped and the m_z = 0
    # plane is averaged with its conjugate partner
    rng = np.random.default_rng(7)
    dirty = (rng.normal(size=g.shape) + 1j * rng.normal(size=g.shape)).astype(np.complex64)
    expected = hermitize_kz0(np.where(_nyquist_mask(n), 0.0, dirty.astype(np.complex128)))
    got = np.asarray(w_to_gauss(grid, legacy_ic_to_w(dirty)))
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-13)


def test_legacy_ic_wrong_shape_is_an_error():
    for shape in [(8, 8, 8), (8, 8), (8, 6, 5), (7, 7, 4), (2, 2, 2)]:
        with pytest.raises(ConfigError):
            legacy_ic_to_w(np.zeros(shape, np.complex128))


def test_w_to_gauss_is_differentiable_and_jittable():
    n = 8
    grid = _grid(n)
    table = mode_table(n, BOX)
    weight = jnp.asarray(np.where(table.kmag > 0, table.mult * (1.0 + table.mu**2), 0.0))

    def energy(w):
        g = w_to_gauss(grid, w)
        return jnp.sum(weight * (g.real**2 + g.imag**2 + g.real))

    w = jax.random.normal(jax.random.key(2), (n, n, n))
    v = jax.random.normal(jax.random.key(4), (n, n, n))
    np.testing.assert_allclose(jax.jit(energy)(w), energy(w), rtol=1e-14)
    grad = jax.jit(jax.grad(energy))(w)
    eps = 1e-5
    fd = (energy(w + eps * v) - energy(w - eps * v)) / (2 * eps)
    np.testing.assert_allclose(float(jnp.sum(grad * v)), float(fd), rtol=1e-8)
    gw = jax.jit(lambda gk: gauss_to_w(grid, gk))(w_to_gauss(grid, w))
    np.testing.assert_allclose(gw, gauss_to_w(grid, w_to_gauss(grid, w)), atol=1e-14)
