"""Tests of fli.transforms: the component chain, its log-determinant, and the npz spec."""

import fli  # noqa: F401  (enables x64 before any other JAX use)

# isort: split
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from fli.errors import ConfigError
from fli.ic import count_real_dof, mode_table
from fli.transforms import (
    CORE_KINDS,
    from_arrays,
    make_aux,
    make_transform,
    register,
    symmetrize_scale,
    to_arrays,
)
from fli.transforms.fourier_diag import FourierDiag
from fli.transforms.global_affine import GlobalAffine

N_THETA = 5
NG = 8
NG_JAC = 6
BOX = 1000.0
ROUND_TRIP_TOL = 1e-12
LOGDET_TOL = 1e-9
PASS_THROUGH_TOL = 1e-14
MULTIPLICATIVE_TOL = 1e-12
GAUSSIAN_TOL = 1e-10
N_DRAWS = 200
N_SIGMA = 5.0
# Random valid arrays of the brief: L = tril(0.05 randn), diag 0.1 + 0.2 rand; S = exp(0.4 randn).
L_OFFDIAG_SCALE = 0.05
L_DIAG_MIN, L_DIAG_SPAN = 0.1, 0.2
LOG_S_SCALE = 0.4


def _random_params(seed, ng, n_theta=N_THETA):
    rng = np.random.default_rng(seed)
    L = np.tril(L_OFFDIAG_SCALE * rng.standard_normal((n_theta, n_theta)))
    L[np.diag_indices(n_theta)] = L_DIAG_MIN + L_DIAG_SPAN * rng.random(n_theta)
    m = rng.standard_normal(n_theta)
    S = symmetrize_scale(np.exp(LOG_S_SCALE * rng.standard_normal((ng, ng, ng // 2 + 1))))
    ga = {"m": jnp.asarray(m), "L": jnp.asarray(L)}
    fd = {"S": jnp.asarray(S)}
    return ga, fd


def _random_q(seed, ng, n_theta=N_THETA):
    rng = np.random.default_rng(seed)
    return {
        "theta": jnp.asarray(rng.standard_normal(n_theta)),
        "z": jnp.asarray(rng.standard_normal((ng, ng, ng))),
    }


def _setup(ng, seed=0):
    table = mode_table(ng, BOX)
    aux = make_aux(table)
    ga, fd = _random_params(seed, ng)
    return table, aux, make_transform(CORE_KINDS), (ga, fd)


def _outside_band(table):
    """Nyquist planes plus DC, built independently of make_aux."""
    out = np.array(table.nyquist, copy=True)
    out[0, 0, 0] = True
    return out


def _F(x):
    return np.fft.rfftn(np.asarray(x), norm="ortho")


def test_band_has_the_expected_number_of_real_degrees_of_freedom():
    for ng in (NG_JAC, NG):
        table = mode_table(ng, BOX)
        band = np.asarray(make_aux(table)["band"])
        assert count_real_dof(band, table) == (ng - 1) ** 3 - 1
        assert not np.any(band & _outside_band(table))


def test_inverse_undoes_forward_and_forward_undoes_inverse():
    _, aux, tr, params = _setup(NG)
    q = _random_q(1, NG)
    for comp, p in ((GlobalAffine(), params[0]), (FourierDiag(), params[1])):
        t1, z1, _ = comp.forward(p, q["theta"], q["z"], aux)
        t0, z0 = comp.inverse(p, t1, z1, aux)
        np.testing.assert_allclose(t0, q["theta"], rtol=0, atol=ROUND_TRIP_TOL)
        np.testing.assert_allclose(z0, q["z"], rtol=0, atol=ROUND_TRIP_TOL)
        t2, z2 = comp.inverse(p, q["theta"], q["z"], aux)
        t3, z3, _ = comp.forward(p, t2, z2, aux)
        np.testing.assert_allclose(t3, q["theta"], rtol=0, atol=ROUND_TRIP_TOL)
        np.testing.assert_allclose(z3, q["z"], rtol=0, atol=ROUND_TRIP_TOL)
    theta_u, w, _ = tr.forward(params, q, aux)
    back = tr.inverse(params, theta_u, w, aux)
    np.testing.assert_allclose(back["theta"], q["theta"], rtol=0, atol=ROUND_TRIP_TOL)
    np.testing.assert_allclose(back["z"], q["z"], rtol=0, atol=ROUND_TRIP_TOL)
    q2 = tr.inverse(params, q["theta"], q["z"], aux)
    theta_u2, w2, _ = tr.forward(params, q2, aux)
    np.testing.assert_allclose(theta_u2, q["theta"], rtol=0, atol=ROUND_TRIP_TOL)
    np.testing.assert_allclose(w2, q["z"], rtol=0, atol=ROUND_TRIP_TOL)


def test_logdet_matches_the_jacobian_determinant():
    _, aux, tr, params = _setup(NG_JAC, seed=3)
    q = _random_q(4, NG_JAC)
    flat_q, unravel = ravel_pytree(q)
    assert flat_q.shape == (N_THETA + NG_JAC**3,)

    def flat_forward(x):
        theta_u, w, _ = tr.forward(params, unravel(x), aux)
        return jnp.concatenate([theta_u, jnp.ravel(w)])

    jac = jax.jacfwd(flat_forward)(flat_q)
    sign, logabs = np.linalg.slogdet(np.asarray(jac))
    _, _, logdet = tr.forward(params, q, aux)
    assert sign == 1.0
    assert abs(logabs - float(logdet)) < LOGDET_TOL


def test_identity_arrays_give_the_identity_map_bit_for_bit():
    _, aux, tr, _ = _setup(NG)
    params = tr.identity(N_THETA, NG)
    q = _random_q(5, NG)
    theta_u, w, logdet = tr.forward(params, q, aux)
    assert np.array_equal(np.asarray(theta_u), np.asarray(q["theta"]))
    assert np.array_equal(np.asarray(w), np.asarray(q["z"]))
    assert float(logdet) == 0.0
    back = tr.inverse(params, q["theta"], q["z"], aux)
    assert np.array_equal(np.asarray(back["theta"]), np.asarray(q["theta"]))
    assert np.array_equal(np.asarray(back["z"]), np.asarray(q["z"]))


def test_modes_outside_the_band_pass_through_unchanged():
    table, aux, _, (_, fd) = _setup(NG, seed=6)
    comp = FourierDiag()
    theta = jnp.zeros(N_THETA)
    outside = _outside_band(table)
    rng = np.random.default_rng(7)
    shape_k = table.shape_k
    zk = rng.standard_normal(shape_k) + 1j * rng.standard_normal(shape_k)
    zk = np.where(table.nyquist, zk, 0.0)
    zk[0, 0, 0] = 0.0
    z_nyq = (
        np.fft.irfftn(zk, s=(NG, NG, NG), axes=(0, 1, 2), norm="ortho") + 0.7
    )  # Nyquist content + constant
    _, w, _ = comp.forward(fd, theta, jnp.asarray(z_nyq), aux)
    np.testing.assert_allclose(w, z_nyq, rtol=0, atol=PASS_THROUGH_TOL)
    z = _random_q(8, NG)["z"]
    _, w, _ = comp.forward(fd, theta, z, aux)
    np.testing.assert_allclose(_F(w)[outside], _F(z)[outside], rtol=0, atol=PASS_THROUGH_TOL)


def test_fourier_diag_equals_the_multiplicative_form_inside_the_band():
    _, aux, _, (_, fd) = _setup(NG, seed=9)
    band = np.asarray(aux["band"])
    z = _random_q(10, NG)["z"]
    _, w, _ = FourierDiag().forward(fd, jnp.zeros(N_THETA), z, aux)
    S = np.asarray(fd["S"])
    np.testing.assert_allclose(_F(w)[band], (S * _F(z))[band], rtol=0, atol=MULTIPLICATIVE_TOL)


def test_real_input_gives_real_output_with_the_stated_logdet_only_for_an_even_scale():
    _, aux, tr, (ga, fd) = _setup(NG, seed=11)
    tr.validate((ga, fd), aux)  # the valid arrays pass
    S = np.array(fd["S"])
    odd = S.copy()
    odd[1, 2, 0] *= 1.1  # (1, 2, 0) is in the band; its mirror (-1, -2, 0) keeps the old value
    with pytest.raises(ConfigError, match="even"):
        FourierDiag().validate({"S": jnp.asarray(odd)}, aux)
    # why: irfftn keeps only the Hermitian part of the m_z = 0 plane, so F w != S F z there
    z = _random_q(12, NG)["z"]
    _, w, _ = FourierDiag().forward({"S": jnp.asarray(odd)}, jnp.zeros(N_THETA), z, aux)
    assert abs(_F(w)[1, 2, 0] - odd[1, 2, 0] * _F(z)[1, 2, 0]) > MULTIPLICATIVE_TOL
    for bad_value, where in ((0.0, (0, 0, 0)), (-0.5, (1, 1, 1)), (np.nan, (2, 1, 1))):
        bad = S.copy()
        bad[where] = bad_value
        with pytest.raises(ConfigError):
            FourierDiag().validate({"S": jnp.asarray(bad)}, aux)
    with pytest.raises(ConfigError):
        FourierDiag().validate({"S": jnp.ones((NG, NG, NG))}, aux)
    L = np.array(ga["L"])
    upper = L.copy()
    upper[0, 3] = 1e-3
    with pytest.raises(ConfigError, match="upper"):
        GlobalAffine().validate({"m": ga["m"], "L": jnp.asarray(upper)}, aux)
    for diag_value in (0.0, -0.2):
        bad_diag = L.copy()
        bad_diag[2, 2] = diag_value
        with pytest.raises(ConfigError, match="diagonal"):
            GlobalAffine().validate({"m": ga["m"], "L": jnp.asarray(bad_diag)}, aux)
    with pytest.raises(ConfigError):
        tr.validate((ga,), aux)


def test_unit_gaussian_stays_unit_gaussian_outside_the_band():
    table, aux, _, (_, fd) = _setup(NG, seed=13)
    rng = np.random.default_rng(14)
    zs = jnp.asarray(rng.standard_normal((N_DRAWS, NG, NG, NG)))
    fwd = jax.vmap(lambda z: FourierDiag().forward(fd, jnp.zeros(N_THETA), z, aux)[1])
    power = np.mean(np.abs(_F_batch(fwd(zs))) ** 2, axis=0)  # <|F w|^2> per stored mode
    mx, my, mz = (np.asarray(a) for a in np.meshgrid(*_int_modes(NG), indexing="ij"))
    half = NG // 2
    self_conj = np.isin(mx, (0, -half)) & np.isin(my, (0, -half)) & np.isin(mz, (0, half))
    # |F w|^2 of a real (self-conjugate) mode is chi2_1 (sd sqrt 2), of a complex one Exp(1)
    sigma = np.where(self_conj, np.sqrt(2.0), 1.0) / np.sqrt(N_DRAWS)
    outside = _outside_band(table)
    assert np.all(np.abs(power[outside] - 1.0) < N_SIGMA * sigma[outside])
    S = np.asarray(fd["S"])
    for mode in ((1, 0, 0), (1, 2, 0), (2, 3, 1), (7, 5, 3), (3, 3, 2)):
        assert np.asarray(aux["band"])[mode]
        assert abs(power[mode] - S[mode] ** 2) < N_SIGMA * S[mode] ** 2 / np.sqrt(N_DRAWS)


def _F_batch(x):
    return np.fft.rfftn(np.asarray(x), axes=(-3, -2, -1), norm="ortho")


def _int_modes(n):
    m = np.fft.fftfreq(n, 1.0 / n).astype(int)
    return m, m, np.arange(n // 2 + 1)


def test_spec_round_trips_through_npz(tmp_path):
    _, aux, tr, params = _setup(NG, seed=15)
    path = tmp_path / "transform.npz"
    np.savez(path, **to_arrays(tr, params))
    with np.load(path, allow_pickle=False) as data:
        tr2, params2 = from_arrays(data)
    assert tr2.kinds == tr.kinds == CORE_KINDS
    for p, p2 in zip(params, params2, strict=True):
        assert set(p) == set(p2)
        for name in p:
            a, b = np.asarray(p[name]), np.asarray(p2[name])
            assert a.dtype == b.dtype and np.array_equal(a, b)
    q = _random_q(16, NG)
    for x, y in zip(tr.forward(params, q, aux), tr2.forward(params2, q, aux), strict=True):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    bad = dict(to_arrays(tr, params))
    bad["c2.S"] = bad.pop("c1.S")
    with pytest.raises(ConfigError):
        from_arrays(bad)


def test_forward_is_jit_grad_and_vmap_compatible():
    _, aux, tr, params = _setup(NG, seed=17)
    q = _random_q(18, NG)
    eager = tr.forward(params, q, aux)
    jitted = jax.jit(tr.forward)(params, q, aux)
    for a, b in zip(eager, jitted, strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=ROUND_TRIP_TOL)
    batch = [_random_q(19 + i, NG) for i in range(3)]
    qb = jax.tree.map(lambda *xs: jnp.stack(xs), *batch)
    tb, wb, ldb = jax.vmap(tr.forward, in_axes=(None, 0, None))(params, qb, aux)
    for i, qi in enumerate(batch):
        ti, wi, ldi = tr.forward(params, qi, aux)
        np.testing.assert_allclose(tb[i], ti, rtol=0, atol=ROUND_TRIP_TOL)
        np.testing.assert_allclose(wb[i], wi, rtol=0, atol=ROUND_TRIP_TOL)
        np.testing.assert_allclose(ldb[i], ldi, rtol=0, atol=ROUND_TRIP_TOL)

    def scalar(prm, qq):
        theta_u, w, logdet = tr.forward(prm, qq, aux)
        return jnp.sum(jnp.sin(theta_u)) + jnp.sum(w**3) + logdet

    g_p, g_q = jax.jit(jax.grad(scalar, argnums=(0, 1)))(params, q)
    # directional finite-difference check of both gradients
    eps = 1e-6
    rng = np.random.default_rng(23)
    dp = jax.tree.map(lambda x: jnp.asarray(rng.standard_normal(x.shape)), params)
    dp = (dict(dp[0], L=jnp.tril(dp[0]["L"])), dp[1])
    dq = jax.tree.map(lambda x: jnp.asarray(rng.standard_normal(x.shape)), q)
    shift = lambda t, d, s: jax.tree.map(lambda a, b: a + s * b, t, d)  # noqa: E731
    for grad, d, f in (
        (g_p, dp, lambda s: scalar(shift(params, dp, s), q)),
        (g_q, dq, lambda s: scalar(params, shift(q, dq, s))),
    ):
        analytic = sum(
            jnp.vdot(a, b) for a, b in zip(*map(jax.tree.leaves, (grad, d)), strict=True)
        )
        numeric = (f(eps) - f(-eps)) / (2 * eps)
        assert np.isfinite(float(analytic))
        assert abs(float(analytic) - float(numeric)) < 1e-6 * max(1.0, abs(float(numeric)))


def test_unknown_kind_and_duplicate_registration_are_errors():
    with pytest.raises(ConfigError, match="global_affine"):
        make_transform(["no_such_kind"])
    with pytest.raises(ConfigError, match="already registered"):
        register("global_affine", GlobalAffine)
    with pytest.raises(ConfigError):
        from_arrays({"kinds": np.array(["no_such_kind"])})


def test_global_affine_is_a_dense_mass_matrix():
    # logN(m + L t; mu, C) + logdet == logN(t; 0, I) with normalized densities: the logdet
    # sum(log diag L) = 0.5 log det C must cancel the normalization of N(mu, C).
    rng = np.random.default_rng(24)
    A = rng.standard_normal((N_THETA, N_THETA))
    C = A @ A.T + 0.5 * np.eye(N_THETA)
    mu = rng.standard_normal(N_THETA)
    p = {"m": jnp.asarray(mu), "L": jnp.asarray(np.linalg.cholesky(C))}
    mvn = jax.scipy.stats.multivariate_normal.logpdf
    comp = GlobalAffine()
    z = jnp.zeros((NG, NG, NG))
    for _ in range(10):
        t = jnp.asarray(rng.standard_normal(N_THETA) * 2.0)
        theta, _, logdet = comp.forward(p, t, z, {})
        lhs = mvn(theta, jnp.asarray(mu), jnp.asarray(C)) + logdet
        rhs = mvn(t, jnp.zeros(N_THETA), jnp.eye(N_THETA))
        assert abs(float(lhs - rhs)) < GAUSSIAN_TOL
