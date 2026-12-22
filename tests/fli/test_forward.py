"""Specification of fli.forward: PT_field model, coefficients, counterterms, damping (4.4)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import PT_field
from fli_testing import PK_FILE, TRUTH, kquad_config, small_config
from PT_field import linear_field

from fli import forward, posterior
from fli.config import ConfigError, UnsupportedError
from fli.params import unconstrain
from fli.ic import mode_table, w_to_gauss

PK_TABLE = jnp.asarray(np.load(PK_FILE))
# Order-one parameter values; the counterterms make (c0 + c2 mu^2 + c4 mu^4) k^2 of order 0.1 at
# the largest |k| of the ng = 8, box = 1000 grid (k^2 <= 1.1e-3 (h/Mpc)^2).
VALUES = {"A": 0.9, "growth_f": 0.7, "b1": 1.3, "c0": 300.0, "c2": -500.0, "c4": 200.0}
# Damping lengths^2 (Mpc/h)^2 that make the exponent of order 0.1 there.
DAMPING = {"Sigma2": 400.0, "Sigma2_mu2": -150.0, "Sigma2_mu4": 250.0}

# Linear-theory limit (brief, test 2): a small amplitude, linear bias and counterterms large
# enough that each k^2 term is of order 0.1 to 1 below a third of the Nyquist frequency of the
# ng = 16, box = 1000 grid (k^2 <= 2.4e-4 (h/Mpc)^2 there), with different signs.
LIN_NG = 16
LIN_A = 1.0e-3
LIN_VALUES = {"b1": 1.5, "growth_f": 0.7, "c0": 3000.0, "c2": -4000.0, "c4": 2500.0}
# Tolerances of the linear-theory tests: least-squares amplitude of each term, and the median /
# maximum per-mode deviation of the full model (the CIC leakage between modes; see the test).
LIN_AMP_TOL = 0.01
LIN_MEDIAN_TOL = 0.01
LIN_MAX_TOL = 0.15


def random_w(ng, seed):
    return jnp.asarray(np.random.default_rng(seed).standard_normal((ng, ng, ng)))


def nyquist_only_field(ng, seed):
    """A real (ng, ng, ng) field whose Fourier content lies only on the Nyquist planes."""
    r = np.random.default_rng(seed).standard_normal((ng, ng, ng))
    rk = np.fft.rfftn(r)
    rk = np.where(mode_table(ng, 1.0).nyquist, rk, 0.0)
    return np.fft.irfftn(rk, s=(ng, ng, ng), axes=(0, 1, 2))


def rel_max(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


# ---------------------------------------------------------------------------------------------
# Same field as direct PT_field calls
# ---------------------------------------------------------------------------------------------


def test_model_field_equals_direct_pt_field_calls():
    cfg = small_config()
    model = forward.build_forward(cfg)
    w = random_w(cfg.grid.ng, 1)
    got = forward.model_field_k(model, cfg.model, (), PK_TABLE, VALUES, w)

    v = VALUES
    gauss_k = w_to_gauss(model.setup.grid_lin, w)
    delta_k = v["A"] * linear_field(model.linear_band, PK_TABLE, gauss_k).data
    state = model.prepare(delta_k, v["growth_f"])
    stack = PT_field.fields(state)  # every row painted on its own
    names = [row.name for row in model.layout()]
    assert names == ["one", "delta"]
    t = mode_table(cfg.grid.ng_E, cfg.data.box)
    coef_delta = v["b1"] + (v["c0"] + v["c2"] * t.mu**2 + v["c4"] * t.mu**4) * t.kmag**2
    expected = np.asarray(stack.data[0]) + coef_delta * np.asarray(stack.data[1])
    expected = np.where(t.nyquist, 0.0, expected)
    assert rel_max(got, expected) < 1e-12


# ---------------------------------------------------------------------------------------------
# Linear-theory limit: signs and the mu convention, independent of the code path
# ---------------------------------------------------------------------------------------------


def _lin_setup(rsd):
    cfg = small_config(ng=LIN_NG, rsd=rsd)
    model = forward.build_forward(cfg)
    w = random_w(LIN_NG, 7)
    t = mode_table(LIN_NG, cfg.data.box)
    k_nyq = np.pi * LIN_NG / cfg.data.box
    sel = (t.kmag > 0) & (t.kmag < k_nyq / 3)
    delta_lin = np.asarray(forward.linear_delta_k(model, PK_TABLE, 1.0, w))  # A = 1
    return cfg, model, w, t, sel, delta_lin


def _lin_model(cfg, model, w, values, sel):
    """The model field at A = LIN_A on the selected modes."""
    values = {"A": LIN_A, **values}
    return np.asarray(forward.model_field_k(model, cfg.model, (), PK_TABLE, values, w))[sel]


def _term_amplitudes(cfg, model, w, t, sel, delta_lin, values, terms):
    """{term: a_t}, the complex least-squares amplitude of each term against linear theory.

    m_t is isolated exactly by differences (the model is linear in b1, c0, c2, c4; `one` is
    the field with all of them 0); target_t = c_t e_t with e_t = A delta_lin times
    (1 + f mu^2) or 1 (`one`, RSD or real space), 1 (b1), k^2, k^2 mu^2, k^2 mu^4 (c0, c2, c4).
    a_t = sum mult conj(target) m_t / sum mult |target|^2."""
    f = values["growth_f"]
    k2, mu2, mult = t.kmag[sel] ** 2, t.mu[sel] ** 2, t.mult[sel]
    base = LIN_A * delta_lin[sel]
    zero = {"b1": 0.0, "growth_f": f, "c0": 0.0, "c2": 0.0, "c4": 0.0}
    m_one = _lin_model(cfg, model, w, zero, sel)
    shape = {"b1": 1.0 + 0.0 * k2, "c0": k2, "c2": k2 * mu2, "c4": k2 * mu2**2}
    out = {}
    for name in terms:
        if name == "one":
            m_t, target = m_one, base * (1.0 + f * mu2 if cfg.model.rsd else 1.0)
        else:
            m_t = _lin_model(cfg, model, w, zero | {name: values[name]}, sel) - m_one
            target = values[name] * base * shape[name]
        num = np.sum(mult * np.conj(target) * m_t)
        out[name] = complex(num / np.sum(mult * np.abs(target) ** 2))
    return out


def _check_linear_limit(cfg, model, w, t, sel, delta_lin, values, terms):
    amps = _term_amplitudes(cfg, model, w, t, sel, delta_lin, values, terms)
    bad = {name: a for name, a in amps.items() if not abs(a - 1.0) <= LIN_AMP_TOL}
    assert not bad, f"a_t outside 1 +- {LIN_AMP_TOL}: {amps}"
    k2, mu2 = t.kmag[sel] ** 2, t.mu[sel] ** 2
    v = values
    rsd_factor = 1.0 + v["growth_f"] * mu2 if cfg.model.rsd else 1.0
    expected = (
        LIN_A
        * delta_lin[sel]
        * (rsd_factor + v["b1"] + (v["c0"] + v["c2"] * mu2 + v["c4"] * mu2**2) * k2)
    )
    err = np.abs(_lin_model(cfg, model, w, v, sel) / expected - 1.0)
    assert np.median(err) <= LIN_MEDIAN_TOL, (np.median(err), amps)
    assert err.max() <= LIN_MAX_TOL, (err.max(), amps)


def test_linear_theory_limit():
    """First-order Lagrangian matter plus linear Lagrangian bias in redshift space: each term's
    least-squares amplitude against linear theory is 1 to 1 %, which pins its sign and its
    power of k and mu (a sign error gives -1).  The per-mode ratio is not used for that: at
    ng = 16 each mode receives an additive contribution from other modes through the particle
    lattice and the CIC painting, uncorrelated with the target mode.  Measured (CIC with
    interlacing, ng_L = 24): max per-mode deviation 4-9 % per term (median about 0.7 %),
    depending on ng_L (`one`: 14 / 7 / 13 / 4.6 % at ng_L = 16 / 24 / 32 / 48), 15 % without
    interlacing, about 1 % with TSC.  Hence median <= 1 % and max <= 15 % for the full model."""
    cfg, model, w, t, sel, delta_lin = _lin_setup(rsd=True)
    assert sel.sum() >= 40 and len(np.unique(np.round(t.mu[sel], 12))) >= 5
    terms = ("one", "b1", "c0", "c2", "c4")
    _check_linear_limit(cfg, model, w, t, sel, delta_lin, LIN_VALUES, terms)


def test_real_space_model_has_no_mu_dependence():
    """The real-space model: terms `one` (A delta_lin), b1 and c0 k^2, with the criteria and the
    CIC leakage of `test_linear_theory_limit`; growth_f has no effect at all."""
    cfg, model, w, t, sel, delta_lin = _lin_setup(rsd=False)
    v = LIN_VALUES | {"c2": 0.0, "c4": 0.0}
    # a real-space model ignores growth_f
    np.testing.assert_array_equal(
        _lin_model(cfg, model, w, v, sel),
        _lin_model(cfg, model, w, v | {"growth_f": 1.9}, sel),
    )
    _check_linear_limit(cfg, model, w, t, sel, delta_lin, v, ("one", "b1", "c0"))


# ---------------------------------------------------------------------------------------------
# Damping
# ---------------------------------------------------------------------------------------------


def legacy_damping(n, box, s0, s2, s4):
    """The legacy k-space damping (field_level/inference.py, k_space branch), written out."""
    kf = 2.0 * np.pi / box
    m = np.fft.fftfreq(n, 1.0 / n)
    kx2 = (kf * m)[:, None, None] ** 2
    ky2 = (kf * m)[None, :, None] ** 2
    kz2 = (kf * np.arange(n // 2 + 1))[None, None, :] ** 2
    k2 = kx2 + ky2 + kz2
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(k2 > 0.0, np.exp(-0.5 * s4 * (kz2 * kz2) / k2), 1.0)
    factor = factor * np.exp(-0.5 * s2 * kz2)
    factor = factor * np.exp(-0.5 * s0 * kx2) * np.exp(-0.5 * s0 * ky2) * np.exp(-0.5 * s0 * kz2)
    return factor


def test_damping_factor_matches_the_legacy_formula():
    cfg = small_config()
    model = forward.build_forward(cfg)
    n, box = cfg.grid.ng_E, cfg.data.box
    nyq = mode_table(n, box).nyquist
    names = tuple(DAMPING)
    d = DAMPING
    legacy = legacy_damping(n, box, d["Sigma2"], d["Sigma2_mu2"], d["Sigma2_mu4"])
    assert np.min(legacy[~nyq]) < 0.9  # the factor matters on the grid
    got = np.asarray(forward.damping_factor(model.setup.grid_out, VALUES | d, names))
    np.testing.assert_allclose(got[~nyq].real, legacy[~nyq], rtol=1e-13, atol=0)
    assert np.all(got.imag == 0) and np.all(got[nyq] == 0)
    # one name at a time: the others count as 0
    only = np.asarray(forward.damping_factor(model.setup.grid_out, d, ("Sigma2_mu2",)))
    legacy_mu2 = legacy_damping(n, box, 0.0, d["Sigma2_mu2"], 0.0)
    np.testing.assert_allclose(only[~nyq].real, legacy_mu2[~nyq], rtol=1e-13, atol=0)
    # and the model field carries exactly that factor
    w = random_w(cfg.grid.ng, 2)
    plain = np.asarray(forward.model_field_k(model, cfg.model, (), PK_TABLE, VALUES, w))
    damped = np.asarray(forward.model_field_k(model, cfg.model, names, PK_TABLE, VALUES | d, w))
    assert rel_max(damped, plain * np.where(nyq, 0.0, legacy)) < 1e-13


# ---------------------------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------------------------


def _check_forward_gradients(cfg, p_values):
    """jax.grad of a random projection of the model field vs central differences."""
    model = forward.build_forward(cfg)
    names = tuple(DAMPING)
    rng = np.random.default_rng(3)
    shape = mode_table(cfg.grid.ng_E, cfg.data.box).shape_k
    probe = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    def scalar(p, w):
        m = forward.model_field_k(model, cfg.model, names, PK_TABLE, p, w)
        return jnp.sum(jnp.real(jnp.conj(probe) * m))

    p0 = {k: jnp.asarray(v) for k, v in p_values.items()}
    w0 = random_w(cfg.grid.ng, 4)
    fun = jax.jit(scalar)
    grad_p, grad_w = jax.jit(jax.grad(scalar, argnums=(0, 1)))(p0, w0)
    # eps = 1e-6 (relative): A and growth_f move the particles, and the painting makes the field
    # only piecewise smooth in them (probe report, "Deviations" item 6)
    for name, x in p0.items():
        eps = 1e-6 * max(1.0, abs(float(x)))
        fd = (float(fun(p0 | {name: x + eps}, w0)) - float(fun(p0 | {name: x - eps}, w0))) / (
            2 * eps
        )
        assert float(grad_p[name]) == pytest.approx(fd, rel=1e-6), name
    u = random_w(cfg.grid.ng, 5)
    eps = 1e-6
    fd = (float(fun(p0, w0 + eps * u)) - float(fun(p0, w0 - eps * u))) / (2 * eps)
    assert float(jnp.sum(grad_w * u)) == pytest.approx(fd, rel=1e-6)


def _check_pair_gradients_through_the_posterior():
    """d ln p / d theta_u along the A2b2 and A2bG2 coordinates of a K-quad posterior."""
    post, arrays = posterior.build_posterior(kquad_config())
    rng = np.random.default_rng(31)
    shape = post.table.shape_k
    observed = 1e-2 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    observed[..., 0] = 0.0  # a Hermitian m_z = 0 plane without effort; the rest is arbitrary
    data = posterior.prepare_data(post, arrays, observed)
    truth = TRUTH | {"A2b2": 0.8, "A2bG2": -1.1}
    theta_u = jnp.asarray(unconstrain(post.pset, {n: truth[n] for n in post.pset.names}))
    w = random_w(post.ng, 32)

    def value(t):
        return posterior.logp_canonical(post, data, t, w)[0]

    grad = jax.jit(jax.grad(value))(theta_u)
    fun = jax.jit(value)
    eps = 1e-6
    for name in ("A2b2", "A2bG2"):
        i = post.pset.names.index(name)
        e = jnp.zeros(post.n_theta).at[i].set(eps)
        fd = (float(fun(theta_u + e)) - float(fun(theta_u - e))) / (2 * eps)
        assert float(grad[i]) == pytest.approx(fd, rel=1e-6), name


def test_gradients_match_finite_differences():
    _check_forward_gradients(small_config(), VALUES | DAMPING)
    _check_forward_gradients(kquad_config(), VALUES | DAMPING | {"b2": 0.7, "bG2": -0.9})
    _check_pair_gradients_through_the_posterior()


# ---------------------------------------------------------------------------------------------
# Nyquist planes and DC
# ---------------------------------------------------------------------------------------------


def test_nyquist_content_of_w_does_not_change_the_model():
    cfg = small_config()
    model = forward.build_forward(cfg)
    w = random_w(cfg.grid.ng, 6)
    nyq = nyquist_only_field(cfg.grid.ng, 7)
    assert np.sqrt(np.mean(nyq**2)) > 0.1
    names = tuple(DAMPING)
    a = forward.model_field_k(model, cfg.model, names, PK_TABLE, VALUES | DAMPING, w)
    b = forward.model_field_k(model, cfg.model, names, PK_TABLE, VALUES | DAMPING, w + nyq)
    assert rel_max(b, a) < 1e-12


def test_dc_of_the_model_is_zero():
    for rsd in (True, False):
        cfg = small_config(rsd=rsd)
        model = forward.build_forward(cfg)
        w = random_w(cfg.grid.ng, 8)
        for names in ((), tuple(DAMPING)):
            m = forward.model_field_k(model, cfg.model, names, PK_TABLE, VALUES | DAMPING, w)
            assert m.shape == (cfg.grid.ng_E,) * 2 + (cfg.grid.ng_E // 2 + 1,)
            assert m.dtype == jnp.complex128
            assert complex(m[0, 0, 0]) == 0.0
            assert float(jnp.max(jnp.abs(m))) > 0.0


# ---------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------


def test_lpt_config_follows_the_run_config():
    cfg = small_config(model={"window": 3, "interlace": False, "linear_band": "sphere"})
    lc = forward.lpt_config(cfg)
    assert (lc.boxsize, lc.ng, lc.ng_L, lc.ng_E) == (1000.0, 8, 12, 8)
    assert (lc.lpt_order, lc.bias_order, lc.rsd) == (1, 1, True)
    assert (lc.window, lc.interlace, lc.cutoff_shape) == (3, False, "sphere")
    assert lc.operators == ("one", "delta") and lc.shift_terms == "none"


@pytest.mark.parametrize(
    "block, fields, key",
    [
        ("model", {"forward": "ept", "lpt_order": 0, "pt_order": 1}, "model.forward"),
        ("model", {"lpt_order": 2}, "model.lpt_order"),
        ("model", {"matter": False}, "model.matter"),
        ("model", {"include_G2_zz": True}, "model.include_G2_zz"),
        ("model", {"bias_order": 3}, "model.bias_order"),
        ("model", {"bias_order": 2, "include_G2_zz": True}, "model.include_G2_zz"),
        ("numerics", {"dtype": "f32mixed"}, "numerics.dtype"),
    ],
)
def test_unsupported_models_raise(block, fields, key):
    cfg = small_config(**{block: fields})
    with pytest.raises(UnsupportedError, match=key):
        forward.build_forward(cfg)


@pytest.mark.parametrize("bias_order", [0, 3])
def test_operator_coefficients_reject_an_unsupported_bias_order(bias_order):
    model = forward.build_forward(small_config())
    with pytest.raises(UnsupportedError, match="model.bias_order"):
        forward.operator_coefficients(model.setup.grid_out, VALUES, bias_order)


# ---------------------------------------------------------------------------------------------
# Second-order bias (K-quad)
# ---------------------------------------------------------------------------------------------

QUAD_VALUES = VALUES | {"b2": 0.7, "bG2": -0.9}
QUAD_TERMS = ("b2", "bG2")
# Second-order test (brief 4a, test 4): tolerance of the least-squares amplitudes.
QUAD_AMP_TOL = 0.03
# Ratio of the second-order terms between A = 2e-3 and 1e-3, and its tolerance (brief, test 3).
QUAD_A_PAIR = (1.0e-3, 2.0e-3)
QUAD_SCALING_TOL = 0.01


def _quad_term(cfg, model, w, values, name):
    """The contribution of the b2 or bG2 term, isolated exactly by a difference."""

    def field(v):
        return np.asarray(forward.model_field_k(model, cfg.model, (), PK_TABLE, v, w))

    return field(values) - field(values | {name: 0.0})


def test_quadratic_model_equals_direct_pt_field_calls():
    for rsd in (True, False):
        cfg = kquad_config(rsd=rsd)
        model = forward.build_forward(cfg)
        w = random_w(cfg.grid.ng, 41)
        got = forward.model_field_k(model, cfg.model, (), PK_TABLE, QUAD_VALUES, w)
        v = QUAD_VALUES
        gauss_k = w_to_gauss(model.setup.grid_lin, w)
        delta_k = v["A"] * linear_field(model.linear_band, PK_TABLE, gauss_k).data
        state = model.prepare(delta_k, v["growth_f"] if rsd else None)
        stack = PT_field.fields(state)  # every row painted on its own
        rows = {row.name: np.asarray(stack.data[i]) for i, row in enumerate(model.layout())}
        t = mode_table(cfg.grid.ng_E, cfg.data.box)
        coef_delta = v["b1"] + (v["c0"] + v["c2"] * t.mu**2 + v["c4"] * t.mu**4) * t.kmag**2
        expected = (
            rows["one"] + coef_delta * rows["delta"] + 0.5 * v["b2"] * rows["delta2"]
            + v["bG2"] * rows["G2"]
        )  # fmt: skip
        expected = np.where(t.nyquist, 0.0, expected)
        assert rel_max(got, expected) < 1e-12, rsd


def test_no_shift_row_is_built_at_bias_order_two():
    for rsd in (True, False):
        model = forward.build_forward(kquad_config(rsd=rsd))
        assert [row.name for row in model.layout()] == ["one", "delta", "delta2", "G2"]


def test_small_lattice_raises_a_config_error_naming_ng_l():
    cfg = kquad_config(grid={"ng": 8, "ng_L": 8, "ng_E": 8})
    with pytest.raises(ConfigError, match="grid.ng_L") as info:
        forward.build_forward(cfg)
    assert "1.5 ng" in str(info.value) and not isinstance(info.value, UnsupportedError)
    forward.build_forward(small_config(grid={"ng": 8, "ng_L": 8, "ng_E": 8}))  # K-lin: fine


def test_second_order_terms_scale_as_amplitude_squared():
    cfg = kquad_config(ng=LIN_NG)
    model = forward.build_forward(cfg)
    w = random_w(LIN_NG, 42)
    t = mode_table(LIN_NG, cfg.data.box)
    use = ~t.nyquist & (t.kmag > 0)
    for name in QUAD_TERMS:
        small, large = (
            _quad_term(cfg, model, w, QUAD_VALUES | {"A": a}, name)[use] for a in QUAD_A_PAIR
        )
        ratio = np.sum(np.conj(small) * large).real / np.sum(np.abs(small) ** 2)
        assert ratio == pytest.approx(4.0, rel=QUAD_SCALING_TOL), name
        # exactly linear in its coefficient
        doubled = _quad_term(cfg, model, w, QUAD_VALUES | {name: 2 * QUAD_VALUES[name]}, name)
        single = _quad_term(cfg, model, w, QUAD_VALUES, name)
        assert rel_max(doubled, 2.0 * single) < 1e-10, name
    # with b2 = bG2 = 0 the K-quad model is the K-lin model (`one` and `delta` unchanged)
    lin_cfg = small_config(ng=LIN_NG)
    lin = forward.model_field_k(forward.build_forward(lin_cfg), lin_cfg.model, (), PK_TABLE,
                                VALUES, w)  # fmt: skip
    quad = forward.model_field_k(model, cfg.model, (), PK_TABLE, VALUES | {"b2": 0.0, "bG2": 0.0},
                                 w)  # fmt: skip
    assert rel_max(quad, lin) < 1e-12


def _textbook_second_order(delta_l_k, n, box):
    """(delta^2, G2) on the rfftn layout of the n grid from delta_L (rfftn layout, forward
    normalization).  Products on a 3n/2 grid: a product of band-limited fields (|m_i| < n/2)
    holds |m_i| < n, which folds onto |m_i| > n/2 - 1 of the 3n/2 grid at worst, so the modes
    |m_i| < n/2 the test compares are free of aliasing.  G2 = (d_i d_j Phi)^2 - (Lap Phi)^2,
    Lap Phi = delta_L, i.e. Pi_ij(k) = k_i k_j / k^2 delta_L(k)."""
    big = 3 * n // 2
    h = n // 2
    kf = 2.0 * np.pi / box

    def pad(a):
        out = np.zeros((big, big, big // 2 + 1), dtype=np.complex128)
        rows = np.r_[0:h, -(h - 1) : 0]  # |m| < n/2; the Nyquist plane of delta_L is zero
        out[np.ix_(rows % big, rows % big, np.arange(h))] = a[
            np.ix_(rows % n, rows % n, np.arange(h))
        ]
        return out

    def to_r(a):
        return np.fft.irfftn(pad(a), s=(big,) * 3, axes=(0, 1, 2), norm="forward")

    def back(r):
        rk = np.fft.rfftn(r, norm="forward")
        out = np.zeros((n, n, h + 1), dtype=np.complex128)
        rows = np.r_[0:h, -(h - 1) : 0]
        out[np.ix_(rows % n, rows % n, np.arange(h))] = rk[
            np.ix_(rows % big, rows % big, np.arange(h))
        ]
        return out

    m = np.fft.fftfreq(n, 1.0 / n)
    k = [kf * m[:, None, None], kf * m[None, :, None], kf * np.arange(h + 1)[None, None, :]]
    k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    k2 = np.where(k2 > 0, k2, 1.0)
    delta_r = to_r(delta_l_k)
    pi_pi = sum(to_r(k[i] * k[j] / k2 * delta_l_k) ** 2 for i in range(3) for j in range(3))
    return back(delta_r**2), back(pi_pi - delta_r**2)


def test_second_order_operators_match_their_definitions():
    """Lowest order in real space: the b2 term is (b2 / 2) (delta_L^2 - <delta_L^2>) and the
    bG2 term bG2 G2[delta_L], G2 = (d_i d_j Phi)^2 - (Lap Phi)^2, Lap Phi = delta_L; compared by
    the complex least-squares amplitude over 0 < |k| < k_Nyq / 3 (the mean <delta_L^2> only
    touches DC).  Pins the factor 1/2 of b2 and the sign and normalization of G2."""
    cfg = kquad_config(ng=LIN_NG, rsd=False)
    model = forward.build_forward(cfg)
    w = random_w(LIN_NG, 43)
    t = mode_table(LIN_NG, cfg.data.box)
    sel = (t.kmag > 0) & (t.kmag < np.pi * LIN_NG / cfg.data.box / 3)
    values = QUAD_VALUES | {"A": LIN_A}
    delta_l = np.asarray(forward.linear_delta_k(model, PK_TABLE, LIN_A, w))
    d2, g2 = _textbook_second_order(delta_l, LIN_NG, cfg.data.box)
    expected = {"b2": 0.5 * values["b2"] * d2, "bG2": values["bG2"] * g2}
    amps = {}
    for name in QUAD_TERMS:
        m = _quad_term(cfg, model, w, values, name)[sel]
        e = expected[name][sel]
        amps[name] = complex(
            np.sum(t.mult[sel] * np.conj(e) * m) / np.sum(t.mult[sel] * np.abs(e) ** 2)
        )
    assert all(abs(a - 1.0) <= QUAD_AMP_TOL for a in amps.values()), amps
