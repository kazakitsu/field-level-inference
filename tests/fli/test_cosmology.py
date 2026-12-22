"""Specification of fli.cosmology: emulator / file tables, amplitude, growth rate (design 4.4)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from field_level.cosmo_util import Pk_Provider, growth_f_fitting
from fli_testing import PK_FILE, REDSHIFT, TRUTH, small_config

from fli import cosmology
from fli.config import Fixed, Uniform, UnsupportedError
from fli.params import COSMO_DEFAULTS, build_param_set, constrain, unconstrain

# Legacy sigma8 of the fiducial cosmology (notes; field_level/cosmo_util.Pk_Provider.sigmaR).
SIGMA8_FIDUCIAL = 0.8350
K_PROBE = 0.1  # h/Mpc, where d P / d theta is checked


def build(cfg):
    pset = build_param_set(cfg)
    setup, arrays = cosmology.build_cosmology(cfg, pset)
    return pset, setup, arrays


def primary_at(pset, values):
    """primary dict of the posterior's order of evaluation at constrained `values`."""
    sampled, _ = constrain(pset, jnp.asarray(unconstrain(pset, values)))
    return {**dict(pset.fixed), **sampled}


def fiducial_input(z):
    c = COSMO_DEFAULTS
    return jnp.asarray([c["ob"], c["oc"], c["hubble"], c["ns"], c["ln1010As"], z])


def test_emulator_table_has_the_expected_shape_and_units():
    pset, setup, arrays = build(small_config(pk="cosmo", sampled=("A", "Ab1", "log_Perr")))
    assert setup.static and setup.pk == "cosmo"
    table = np.asarray(arrays.pk_table)
    assert table.ndim == 2 and table.shape[1] == 2 and table.shape[0] > 100
    assert table.dtype == np.float64
    k, p = table[:, 0], table[:, 1]
    assert np.all(np.diff(k) > 0) and np.all(p > 0)
    # h/Mpc units: the emulator k range (1/Mpc) divided by h covers the linear scales
    assert k[0] < 1e-3 and k[-1] > 1.0
    # (Mpc/h)^3: the linear P(k) at z = 0.5 peaks at a few 1e4 near k ~ 0.02 h/Mpc
    assert 1e4 < p.max() < 1e5 and 0.005 < k[np.argmax(p)] < 0.05


def test_sigma8_matches_the_provider_at_the_default_cosmology():
    pset, setup, arrays = build(small_config(pk="cosmo", sampled=("A", "Ab1", "log_Perr")))
    primary = dict(pset.fixed)
    s8 = cosmology.sigma8(setup, arrays, pset, primary, jnp.asarray(1.0))
    assert abs(float(s8) - SIGMA8_FIDUCIAL) < 1e-3
    provider = Pk_Provider()
    direct = provider.sigmaR(provider.pk_lin_table(fiducial_input(0.0)))
    assert float(s8) == float(direct)
    assert float(arrays.sigma8_unit) == float(direct)


def test_static_and_sampled_cosmology_give_the_same_table():
    fixed_cfg = small_config(pk="cosmo", sampled=("A", "growth_f", "Ab1", "log_Perr"))
    sampled_cfg = small_config(pk="cosmo")
    pset_f, setup_f, arrays_f = build(fixed_cfg)
    pset_s, setup_s, arrays_s = build(sampled_cfg)
    assert setup_f.static and not setup_s.static
    assert arrays_s.pk_table is None and arrays_s.sigma8_unit is None
    truth = {n: TRUTH[n] for n in pset_s.names}
    table_f, A_f, f_f = cosmology.evaluate(setup_f, arrays_f, pset_f, primary_at(pset_f, truth))
    run = jax.jit(lambda p: cosmology.evaluate(setup_s, arrays_s, pset_s, p))
    table_s, A_s, f_s = run(primary_at(pset_s, truth))
    np.testing.assert_allclose(np.asarray(table_s), np.asarray(table_f), rtol=1e-12, atol=0)
    assert float(A_s) == pytest.approx(float(A_f), rel=1e-14)
    assert float(f_s) == pytest.approx(float(f_f), rel=1e-14)


def test_amplitude_from_sigma8():
    params = {"A": None, "sigma8": Uniform(0.6, 1.0)}
    cfg = small_config(pk="cosmo", sampled=("Ab1", "log_Perr"), params=params)
    pset, setup, arrays = build(cfg)
    assert pset.amplitude == "sigma8"
    primary = primary_at(pset, {"sigma8": 0.78, "Ab1": 1.0, "log_Perr": 8.0})
    _, A, _ = cosmology.evaluate(setup, arrays, pset, primary)
    assert float(A) == pytest.approx(0.78 / float(arrays.sigma8_unit), rel=1e-14)
    s8 = cosmology.sigma8(setup, arrays, pset, primary, A)
    assert float(s8) == pytest.approx(0.78, rel=1e-14)
    # the same with oc sampled: sigma8_unit is recomputed from the z = 0 table
    cfg2 = small_config(pk="cosmo", sampled=("oc", "Ab1", "log_Perr"), params=params)
    pset2, setup2, arrays2 = build(cfg2)
    primary2 = primary_at(pset2, {"sigma8": 0.78, "oc": TRUTH["oc"], "Ab1": 1.0, "log_Perr": 8.0})
    _, A2, _ = cosmology.evaluate(setup2, arrays2, pset2, primary2)
    assert float(A2) == pytest.approx(float(A), rel=1e-12)


def test_growth_f_from_om_matches_the_fitting_formula():
    cfg = small_config(pk="cosmo", params={"growth_f": None, "oc": Uniform(0.05, 0.255)})
    pset, setup, arrays = build(cfg)
    assert pset.growth_f == "from_om"
    for oc in (0.10, 0.13):
        values = {n: TRUTH[n] for n in pset.names} | {"oc": oc}
        _, _, f = cosmology.evaluate(setup, arrays, pset, primary_at(pset, values))
        om = (COSMO_DEFAULTS["ob"] + oc) / TRUTH["hubble"] ** 2
        assert float(f) == pytest.approx(float(growth_f_fitting(REDSHIFT, om)), rel=1e-14)
    real = small_config(pk="cosmo", rsd=False)
    pset_r, setup_r, arrays_r = build(real)
    _, _, f_r = cosmology.evaluate(setup_r, arrays_r, pset_r, primary_at(pset_r, TRUTH))
    assert pset_r.growth_f == "none" and float(f_r) == 0.0


def test_table_gradient_matches_finite_differences():
    pset, setup, arrays = build(small_config(pk="cosmo"))
    base = primary_at(pset, {n: TRUTH[n] for n in pset.names})

    def p_at_kprobe(oc, hubble):
        primary = base | {"oc": oc, "hubble": hubble}
        table, _, _ = cosmology.evaluate(setup, arrays, pset, primary)
        return jnp.interp(K_PROBE, table[:, 0], table[:, 1])

    x0 = (jnp.asarray(TRUTH["oc"]), jnp.asarray(TRUTH["hubble"]))
    grad = jax.jit(jax.grad(p_at_kprobe, argnums=(0, 1)))(*x0)
    fun = jax.jit(p_at_kprobe)
    eps = 1e-5
    for i in range(2):
        up = [x0[0], x0[1]]
        dn = [x0[0], x0[1]]
        up[i] = up[i] + eps
        dn[i] = dn[i] - eps
        fd = (float(fun(*up)) - float(fun(*dn))) / (2 * eps)
        assert float(grad[i]) == pytest.approx(fd, rel=1e-5), (i, float(grad[i]), fd)


def test_pk_file_table_equals_the_emulator_at_the_fiducial_cosmology():
    pset, setup, arrays = build(small_config(pk="file"))
    assert setup.static and setup.provider is None and arrays.sigma8_unit is None
    file_table = np.asarray(arrays.pk_table)
    np.testing.assert_array_equal(file_table, np.load(PK_FILE))
    emu = np.asarray(Pk_Provider().pk_lin_table(fiducial_input(REDSHIFT)))
    np.testing.assert_allclose(file_table, emu, rtol=1e-10, atol=0)
    primary = primary_at(pset, {n: TRUTH[n] for n in pset.names})
    table, A, f = cosmology.evaluate(setup, arrays, pset, primary)
    assert table is arrays.pk_table
    assert float(A) == TRUTH["A"] and float(f) == pytest.approx(TRUTH["growth_f"], rel=1e-14)
    with pytest.raises(UnsupportedError, match="sigma8"):
        cosmology.sigma8(setup, arrays, pset, primary, A)


def test_fixed_amplitude_is_read_from_the_fixed_parameters():
    cfg = small_config(pk="file", sampled=("Ab1", "log_Perr"), params={"A": Fixed(0.8)})
    pset, setup, arrays = build(cfg)
    primary = primary_at(pset, {"Ab1": 1.0, "log_Perr": 8.0})
    _, A, f = cosmology.evaluate(setup, arrays, pset, primary)
    assert float(A) == 0.8 and float(f) == pytest.approx(TRUTH["growth_f"], rel=1e-14)
