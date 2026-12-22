"""Independent check of the gaussian_k likelihood (design 4.4) against its definition.

Every expected number here comes from the definition, by explicit sums:
    f_m = (1 / g^3) sum_j f(j) exp(-2 pi i m.j / g)            (g the grid size of f)
    S   = { integer m : |m_i| <= n/2 - 1, 0 < k_f |m| < kmax }   (or the ng_max cube, m != 0)
    ln L = sum over one representative of each pair {m, -m} of S of
           logN(Re r_m; 0, Perr / (2 V)) + logN(Im r_m; 0, Perr / (2 V)),   r = d - mu
    chi2 = sum over the representatives of 2 |r_m|^2 V / Perr,    d_obs = #S.
The reference side uses no FFT, no rfftn layout and no multiplicity table; the code under test
is used only through its public functions.  np.fft.rfftn appears only to build the model_k input,
which is the documented input convention of gaussian_k_loglike.
"""

import fli  # noqa: F401  (enables x64 before any JAX array is made)

# isort: split

import itertools

import jax
import numpy as np
import pytest
from scipy.stats import norm

from fli.ic import mode_table
from fli.likelihoods import gaussian_k_loglike, gaussian_k_weight, prepare_gaussian_k

BOX = 100.0  # box side L [Mpc/h] of every test
K_F = 2.0 * np.pi / BOX  # fundamental wave number k_f = 2 pi / L
VOLUME = BOX**3
RTOL = 1.0e-10  # relative agreement required between the code and the direct sums
# a leaked mode would add chi2 = a^2 V / (2 Perr) ~ 1e2 here; round-off is ~1e-30
LEAK_ATOL = 1.0e-8


# ------------------------------------------------------------------------------------------------
# reference side: direct sums from the definition
# ------------------------------------------------------------------------------------------------
def ref_mode_set(n: int, *, kmax: float | None = None, ng_max: int | None = None) -> np.ndarray:
    """All integer m of S as an (M, 3) int array, by brute-force enumeration."""
    h = (ng_max if ng_max is not None else n) // 2 - 1
    out = []
    for m in itertools.product(range(-h, h + 1), repeat=3):
        m2 = m[0] ** 2 + m[1] ** 2 + m[2] ** 2
        if m2 == 0:
            continue
        if kmax is not None and not (K_F * np.sqrt(m2) < kmax):
            continue
        out.append(m)
    return np.array(out, dtype=np.int64).reshape(-1, 3)


def ref_representatives(modes: np.ndarray) -> np.ndarray:
    """One m of each pair {m, -m}: the one whose first nonzero component (x first) is positive."""
    keep = []
    for m in modes:
        first = next(c for c in m if c != 0)
        if first > 0:
            keep.append(m)
    reps = np.array(keep, dtype=np.int64).reshape(-1, 3)
    # S is symmetric under m -> -m, so exactly half of it are representatives
    assert 2 * len(reps) == len(modes)
    return reps


def ref_coefficients(field: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """f_m = (1 / g^3) sum_j f(j) exp(-2 pi i m.j / g) for each row m, by direct summation."""
    g = field.shape[0]
    j = np.indices((g, g, g)).reshape(3, -1).T  # (g^3, 3), C order like field.reshape(-1)
    phase = np.exp(-2j * np.pi * (modes @ j.T) / g)  # (M, g^3)
    return phase @ field.reshape(-1) / g**3


def ref_loglike(
    d: np.ndarray, mu: np.ndarray, perr: float, modes: np.ndarray
) -> tuple[float, float, int]:
    """(ln L, chi2, d_obs) of the definition, with d and mu each on its own grid."""
    reps = ref_representatives(modes)
    r = ref_coefficients(d, reps) - ref_coefficients(mu, reps)
    sigma = np.sqrt(perr / (2.0 * VOLUME))
    lnl = np.sum(norm.logpdf(r.real, 0.0, sigma)) + np.sum(norm.logpdf(r.imag, 0.0, sigma))
    chi2 = np.sum(2.0 * np.abs(r) ** 2 * VOLUME / perr)
    return float(lnl), float(chi2), len(modes)


def plane_wave(g: int, m, a: float, phi: float) -> np.ndarray:
    """a cos(k.x + phi) on a g^3 grid, k = k_f m and x = L j / g, so k.x = 2 pi m.j / g."""
    j = np.indices((g, g, g))
    return a * np.cos(2.0 * np.pi * (m[0] * j[0] + m[1] * j[1] + m[2] * j[2]) / g + phi)


# ------------------------------------------------------------------------------------------------
# code side: public functions only
# ------------------------------------------------------------------------------------------------
def code_loglike(
    d: np.ndarray, mu: np.ndarray, perr: float, *, kmax=None, ng_max=None
) -> tuple[float, float, float]:
    """(ln L, chi2, d_obs) from fli; mu lives on the n grid of the model."""
    n = mu.shape[0]
    table = mode_table(n, BOX)
    if kmax is not None:
        weight = gaussian_k_weight(table, kmax=kmax)
    else:
        weight = gaussian_k_weight(table, ng_max=ng_max)
    data = prepare_gaussian_k(d, table, weight)
    model_k = np.fft.rfftn(mu, norm="forward")  # the input convention of gaussian_k_loglike
    lnl, aux = gaussian_k_loglike(model_k, data, np.log(perr))
    return float(lnl), float(aux["chi2"]), float(data.d_obs)


def random_setup(seed: int, n: int):
    rng = np.random.default_rng(seed)
    d = rng.standard_normal((n, n, n))
    mu = rng.standard_normal((n, n, n))
    perr = float(rng.uniform(1.0e3, 5.0e3))
    return rng, d, mu, perr


# ------------------------------------------------------------------------------------------------
# tests
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kmax_over_kf", [2.5, 10.0])  # inside the grid; beyond the cube corner
def test_random_fields_match_the_direct_sum_density(kmax_over_kf):
    n = 6
    _, d, mu, perr = random_setup(11, n)
    kmax = kmax_over_kf * K_F
    lnl_ref, chi2_ref, dobs_ref = ref_loglike(d, mu, perr, ref_mode_set(n, kmax=kmax))
    lnl, chi2, d_obs = code_loglike(d, mu, perr, kmax=kmax)
    assert d_obs == dobs_ref
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)
    assert chi2 == pytest.approx(chi2_ref, rel=RTOL)
    if kmax_over_kf == 10.0:
        # beyond the corner sqrt(3) (n/2 - 1) k_f: the whole Nyquist-free cube minus DC
        assert dobs_ref == (n - 1) ** 3 - 1


@pytest.mark.parametrize("m", [(1, -2, 0), (1, -1, 2)])  # m_z = 0 plane and m_z > 0
def test_single_interior_plane_wave(m):
    # r(x) = a cos(k.x + phi) = (a/2) e^{i phi} e^{i k.x} + (a/2) e^{-i phi} e^{-i k.x}, so
    # r_m = (a/2) e^{i phi}, r_{-m} = conj(r_m), and every other r_m' = 0.  One representative
    # of the pair {m, -m} contributes 2 |r_m|^2 V / Perr = 2 (a/2)^2 V / Perr = a^2 V / (2 Perr).
    n, a, phi = 6, 0.7, 0.4
    _, _, mu, perr = random_setup(12, n)
    d = mu + plane_wave(n, m, a, phi)
    kmax = 10.0 * K_F
    expected = a**2 * VOLUME / (2.0 * perr)
    lnl_ref, chi2_ref, _ = ref_loglike(d, mu, perr, ref_mode_set(n, kmax=kmax))
    lnl, chi2, _ = code_loglike(d, mu, perr, kmax=kmax)
    assert chi2_ref == pytest.approx(expected, rel=RTOL)
    assert chi2 == pytest.approx(expected, rel=RTOL)
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)


def test_constant_residual_contributes_nothing():
    n = 6
    _, _, mu, perr = random_setup(13, n)
    kmax = 10.0 * K_F
    lnl0, chi20, _ = code_loglike(mu, mu, perr, kmax=kmax)
    d = mu + 0.9  # a leaked DC would give chi2 = 2 * 0.9^2 V / Perr ~ 1e2
    lnl_ref, chi2_ref, _ = ref_loglike(d, mu, perr, ref_mode_set(n, kmax=kmax))
    lnl, chi2, _ = code_loglike(d, mu, perr, kmax=kmax)
    assert chi2_ref == pytest.approx(0.0, abs=LEAK_ATOL)
    assert chi2 == pytest.approx(0.0, abs=LEAK_ATOL)
    assert chi20 == pytest.approx(0.0, abs=LEAK_ATOL)
    assert lnl == pytest.approx(lnl0, rel=1.0e-12)
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)


@pytest.mark.parametrize("which", ["alternating_x", "n/2,1,0", "n/2,n/2,n/2"])
def test_nyquist_plane_waves_contribute_nothing(which):
    n, a, phi = 6, 0.8, 0.3
    h = n // 2
    _, _, mu, perr = random_setup(14, n)
    if which == "alternating_x":
        wave = a * (-1.0) ** np.indices((n, n, n))[0]  # (-1)^(j_x): m = (n/2, 0, 0)
    elif which == "n/2,1,0":
        wave = plane_wave(n, (h, 1, 0), a, phi)
    else:
        wave = plane_wave(n, (h, h, h), a, phi)  # cos(phi) != 0, so the wave is not zero
    assert np.max(np.abs(wave)) > 0.5 * a
    # kmax above |k| of every Nyquist mode (sqrt(3) n/2 k_f): only the Nyquist rule removes them
    kmax = 10.0 * K_F
    d = mu + wave
    lnl0, _, _ = code_loglike(mu, mu, perr, kmax=kmax)
    lnl_ref, chi2_ref, _ = ref_loglike(d, mu, perr, ref_mode_set(n, kmax=kmax))
    lnl, chi2, _ = code_loglike(d, mu, perr, kmax=kmax)
    assert chi2_ref == pytest.approx(0.0, abs=LEAK_ATOL)
    assert chi2 == pytest.approx(0.0, abs=LEAK_ATOL)
    assert lnl == pytest.approx(lnl0, rel=1.0e-12)
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)


def test_a_mode_exactly_on_the_cut_is_excluded():
    n, a, phi = 6, 0.6, 1.1
    _, _, mu, perr = random_setup(15, n)
    kmax = 2.0 * K_F  # exactly |k| of the axis mode (2, 0, 0); the cut is strict
    modes = ref_mode_set(n, kmax=kmax)
    # |m|^2 < 4 with |m_i| <= 2: 6 (|m|^2 = 1) + 12 (|m|^2 = 2) + 8 (|m|^2 = 3) = 26
    assert len(modes) == 26
    assert np.all(np.sum(modes**2, axis=1) < 4)

    d_on = mu + plane_wave(n, (2, 0, 0), a, phi)
    lnl_ref, chi2_ref, dobs_ref = ref_loglike(d_on, mu, perr, modes)
    lnl, chi2, d_obs = code_loglike(d_on, mu, perr, kmax=kmax)
    assert d_obs == dobs_ref
    assert chi2_ref == pytest.approx(0.0, abs=LEAK_ATOL)
    assert chi2 == pytest.approx(0.0, abs=LEAK_ATOL)
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)

    d_in = mu + plane_wave(n, (1, 1, 1), a, phi)  # |m|^2 = 3 < 4: inside
    expected = a**2 * VOLUME / (2.0 * perr)
    lnl_ref, chi2_ref, _ = ref_loglike(d_in, mu, perr, modes)
    lnl, chi2, _ = code_loglike(d_in, mu, perr, kmax=kmax)
    assert chi2_ref == pytest.approx(expected, rel=RTOL)
    assert chi2 == pytest.approx(expected, rel=RTOL)
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)


@pytest.mark.parametrize("inside", [True, False])
def test_corner_mode_of_the_nyquist_free_cube(inside):
    n, a, phi = 6, 0.5, 0.9
    c = n // 2 - 1
    corner = (c, c, c)
    k_corner = K_F * np.sqrt(3.0 * c**2)
    # just below: the next shell down inside the cube is |m|^2 = 9 (e.g. (2, 2, 1)), far away
    kmax = 10.0 * K_F if inside else k_corner * (1.0 - 1.0e-9)
    _, _, mu, perr = random_setup(16, n)
    d = mu + plane_wave(n, corner, a, phi)
    modes = ref_mode_set(n, kmax=kmax)
    in_ref = any(tuple(m) == corner for m in modes)
    assert in_ref == inside
    # the 8 sign variants of the corner enter or leave together: 124 = 5^3 - 1 vs 116
    assert len(modes) == (124 if inside else 116)
    lnl_ref, chi2_ref, dobs_ref = ref_loglike(d, mu, perr, modes)
    lnl, chi2, d_obs = code_loglike(d, mu, perr, kmax=kmax)
    expected = a**2 * VOLUME / (2.0 * perr) if inside else 0.0
    assert d_obs == dobs_ref
    assert chi2_ref == pytest.approx(expected, rel=RTOL, abs=LEAK_ATOL)
    assert chi2 == pytest.approx(expected, rel=RTOL, abs=LEAK_ATOL)
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)


def test_integer_cut():
    n, ng_max = 8, 4
    _, d, mu, perr = random_setup(17, n)
    modes = ref_mode_set(n, ng_max=ng_max)
    assert len(modes) == 26  # 3^3 - 1: every m != 0 with |m_i| <= 1
    lnl_ref, chi2_ref, dobs_ref = ref_loglike(d, mu, perr, modes)
    lnl, chi2, d_obs = code_loglike(d, mu, perr, ng_max=ng_max)
    assert d_obs == dobs_ref
    assert lnl == pytest.approx(lnl_ref, rel=RTOL)
    assert chi2 == pytest.approx(chi2_ref, rel=RTOL)


def test_finer_data_grid_is_cut_down_to_the_same_modes():
    n, g = 6, 12
    rng = np.random.default_rng(18)
    waves = [(1, 0, 0), (2, -1, 1), (0, 2, -2), (1, 1, 0), (-2, 2, 2), (5, 0, 0)]
    d = sum(plane_wave(g, m, rng.uniform(0.3, 1.0), rng.uniform(0.0, 2.0 * np.pi)) for m in waves)
    mu = rng.standard_normal((n, n, n))
    perr = float(rng.uniform(1.0e3, 5.0e3))
    for kmax in (2.5 * K_F, 10.0 * K_F):
        modes = ref_mode_set(n, kmax=kmax)
        # d_m from the 12^3 field, mu_m from the 6^3 field, both by direct sums
        lnl_ref, chi2_ref, dobs_ref = ref_loglike(d, mu, perr, modes)
        lnl, chi2, d_obs = code_loglike(d, mu, perr, kmax=kmax)
        assert d_obs == dobs_ref
        assert lnl == pytest.approx(lnl_ref, rel=RTOL)
        assert chi2 == pytest.approx(chi2_ref, rel=RTOL)


@pytest.mark.parametrize("n", [6, 8])
def test_d_obs_for_several_cuts(n):
    table = mode_table(n, BOX)
    rng = np.random.default_rng(19)
    d = rng.standard_normal((n, n, n))
    # between shells, except 1 and 2 (axis modes, exact in floating point); all above k_f
    for kmax_over_kf in (1.0 + 1.0e-6, 1.5, 2.0, 2.5, 3.3, 4.2, 5.1, 10.0):
        kmax = kmax_over_kf * K_F
        weight = gaussian_k_weight(table, kmax=kmax)
        data = prepare_gaussian_k(d, table, weight)
        assert float(data.d_obs) == len(ref_mode_set(n, kmax=kmax)), kmax_over_kf


def test_log_perr_dependence():
    n = 6
    _, d, mu, perr = random_setup(20, n)
    kmax = 3.3 * K_F
    table = mode_table(n, BOX)
    data = prepare_gaussian_k(d, table, gaussian_k_weight(table, kmax=kmax))
    model_k = np.fft.rfftn(mu, norm="forward")
    grad = jax.grad(lambda lp: gaussian_k_loglike(model_k, data, lp)[0])(np.log(perr))
    _, chi2_ref, dobs_ref = ref_loglike(d, mu, perr, ref_mode_set(n, kmax=kmax))
    # ln L = sum logN(x; 0, s^2) with s^2 = Perr / (2V): d/d ln Perr of each term is
    # x^2 / (2 s^2) - 1/2, so d ln L / d ln Perr = chi2 / 2 - d_obs / 2.
    expected = 0.5 * chi2_ref - 0.5 * dobs_ref
    assert float(grad) == pytest.approx(expected, rel=RTOL)
    # cross-check the derivative of the reference itself by central differences
    eps = 1.0e-5
    modes = ref_mode_set(n, kmax=kmax)
    hi = ref_loglike(d, mu, perr * np.exp(eps), modes)[0]
    lo = ref_loglike(d, mu, perr * np.exp(-eps), modes)[0]
    assert (hi - lo) / (2.0 * eps) == pytest.approx(expected, rel=1.0e-6)
