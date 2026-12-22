"""Specification of fli.posterior: the canonical log density of K-lin and K-quad (5.1, 9.1)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fli_testing import TRUTH, kquad_config, make_mock, small_config
from scipy import special, stats

from fli import posterior
from fli.config import LikelihoodConfig, Normal, Uniform, UnsupportedError
from fli.ic import mode_table
from fli.params import constrain, resolve, unconstrain

# d_obs of the default small configuration (fli_testing docstring): 7^3 - 1 - 8.
D_OBS_SMALL = 334
# A point away from the truth, inside every prior support (constrained values).
OFF_TRUTH = TRUTH | {"A": 1.07, "growth_f": 0.66, "Ab1": 1.25, "c0": 4.0, "c2": -6.0, "c4": 3.0}
OFF_TRUTH = OFF_TRUTH | {"log_Perr": 8.2, "oc": 0.125, "hubble": 0.71}

logp_jit = jax.jit(posterior.logp_canonical, static_argnums=0)
parts_jit = jax.jit(posterior.log_density_parts, static_argnums=0)


def _value(post, data, theta_u, w):
    return posterior.logp_canonical(post, data, theta_u, w)[0]


value_and_grad_jit = jax.jit(jax.value_and_grad(_value, argnums=(2, 3)), static_argnums=0)
value_jit = jax.jit(_value, static_argnums=0)


@pytest.fixture(scope="module")
def klin():
    """(post, data, mock) of the default small K-lin configuration (pk = 'file')."""
    post, arrays = posterior.build_posterior(small_config())
    mock = make_mock(post, arrays, TRUTH, seed_ic=11, seed_noise=12)
    data = posterior.prepare_data(post, arrays, mock["data_k"])
    return post, data, mock


def theta_at(post, values):
    return jnp.asarray(unconstrain(post.pset, {n: values[n] for n in post.pset.names}))


def test_posterior_shapes():
    post, _ = posterior.build_posterior(small_config())
    assert post.pset.names == ("A", "growth_f", "Ab1", "c0", "c2", "c4", "log_Perr")
    assert (post.n_theta, post.ng, post.dim) == (7, 8, 7 + 8**3)
    assert post.table.n == 8 and post.likelihood.name == "gaussian_k"


def test_parts_sum_to_the_canonical_density(klin):
    post, data, mock = klin
    theta_u = theta_at(post, OFF_TRUTH)
    w = jnp.asarray(mock["w_true"])
    parts = parts_jit(post, data, theta_u, w)
    assert set(parts) == set(posterior.PART_NAMES) | {"chi2"}
    total, _ = logp_jit(post, data, theta_u, w)
    expected = sum(float(parts[name]) for name in posterior.PART_NAMES)
    assert float(total) == pytest.approx(expected, rel=1e-14)
    eager = posterior.log_density_parts(post, data, theta_u, w)
    for name, value in parts.items():
        assert float(value) == pytest.approx(float(eager[name]), rel=1e-12), name


def test_aux_carries_chi2(klin):
    post, data, mock = klin
    theta_u = theta_at(post, OFF_TRUTH)
    w = jnp.asarray(mock["w_true"])
    _, aux = logp_jit(post, data, theta_u, w)
    parts = parts_jit(post, data, theta_u, w)
    assert set(aux) == {"chi2"}
    assert float(aux["chi2"]) == float(parts["chi2"])


def test_chi2_per_dof_is_one_at_the_truth(klin):
    post, data, mock = klin
    d_obs = float(data.like.d_obs)
    assert d_obs == D_OBS_SMALL
    parts = parts_jit(post, data, jnp.asarray(mock["theta_u_true"]), jnp.asarray(mock["w_true"]))
    chi2_per_dof = float(parts["chi2"]) / d_obs
    assert abs(chi2_per_dof - 1.0) < 5.0 * math.sqrt(2.0 / d_obs), chi2_per_dof


def test_prior_and_jacobian_match_scipy(klin):
    post, data, mock = klin
    theta_u = jnp.asarray(np.random.default_rng(21).normal(0.0, 0.8, post.n_theta))
    w = jnp.asarray(mock["w_true"])
    parts = parts_jit(post, data, theta_u, w)
    sampled, _ = constrain(post.pset, theta_u)
    log_prior, log_jac = 0.0, 0.0
    for spec, t in zip(post.pset.sampled, np.asarray(theta_u), strict=True):
        x = float(sampled[spec.name])
        prior = spec.prior
        if isinstance(prior, Uniform):
            width = prior.hi - prior.lo
            log_prior += stats.uniform.logpdf(x, loc=prior.lo, scale=width)
            s = special.expit(t)
            log_jac += math.log(width * s * (1.0 - s))
        else:
            assert isinstance(prior, Normal)
            log_prior += stats.norm.logpdf(x, loc=prior.mean, scale=prior.sd)
    assert float(parts["log_prior"]) == pytest.approx(log_prior, rel=1e-13)
    assert float(parts["log_jacobian"]) == pytest.approx(log_jac, rel=1e-13)
    log_ic = float(np.sum(stats.norm.logpdf(np.asarray(w))))
    assert float(parts["log_prior_ic"]) == pytest.approx(log_ic, rel=1e-13)


def test_log_density_and_gradient_are_finite_and_jittable(klin):
    post, data, mock = klin
    for values in (TRUTH, OFF_TRUTH):
        theta_u = theta_at(post, values)
        w = jnp.asarray(mock["w_true"])
        value, (g_theta, g_w) = value_and_grad_jit(post, data, theta_u, w)
        assert np.isfinite(float(value))
        assert g_theta.shape == (post.n_theta,) and g_w.shape == (post.ng,) * 3
        assert np.all(np.isfinite(np.asarray(g_theta))) and np.all(np.isfinite(np.asarray(g_w)))
        eager = posterior.logp_canonical(post, data, theta_u, w)[0]
        assert float(value) == pytest.approx(float(eager), rel=1e-12)


def test_gradient_matches_finite_differences(klin):
    post, data, mock = klin
    theta_u = theta_at(post, OFF_TRUTH)
    w = jnp.asarray(mock["w_true"]) + 0.1 * jnp.asarray(
        np.random.default_rng(22).standard_normal((post.ng,) * 3)
    )
    _, (g_theta, g_w) = value_and_grad_jit(post, data, theta_u, w)
    # eps = 1e-6: A and growth_f move the particles and the painting makes the density only
    # piecewise smooth in them (probe report, "Deviations" item 6)
    eps = 1e-6
    for i, name in enumerate(post.pset.names):
        e = jnp.zeros(post.n_theta).at[i].set(eps)
        fd = (
            float(value_jit(post, data, theta_u + e, w))
            - float(value_jit(post, data, theta_u - e, w))
        ) / (2 * eps)
        assert float(g_theta[i]) == pytest.approx(fd, rel=1e-5), name
    u = jnp.asarray(np.random.default_rng(23).standard_normal((post.ng,) * 3))
    fd = (
        float(value_jit(post, data, theta_u, w + eps * u))
        - float(value_jit(post, data, theta_u, w - eps * u))
    ) / (2 * eps)
    assert float(jnp.sum(g_w * u)) == pytest.approx(fd, rel=1e-5)


def test_production_like_configuration(klin):
    post_f, data_f, mock = klin
    post_c, arrays_c = posterior.build_posterior(small_config(pk="cosmo"))
    assert post_c.pset.names == (
        "A", "oc", "hubble", "growth_f", "Ab1", "c0", "c2", "c4", "log_Perr"
    )  # fmt: skip
    assert not post_c.cosmo.static
    data_c = posterior.prepare_data(post_c, arrays_c, mock["data_k"])
    w = jnp.asarray(mock["w_true"])
    theta_c = theta_at(post_c, OFF_TRUTH)
    value, (g_theta, g_w) = value_and_grad_jit(post_c, data_c, theta_c, w)
    assert np.isfinite(float(value))
    assert np.all(np.isfinite(np.asarray(g_theta))) and np.all(np.isfinite(np.asarray(g_w)))
    # at the fiducial cosmology the emulator table equals the file table: the same log_like
    at_fid = OFF_TRUTH | {"oc": TRUTH["oc"], "hubble": TRUTH["hubble"]}
    theta_c = theta_at(post_c, at_fid)
    parts_c = parts_jit(post_c, data_c, theta_c, w)
    parts_f = parts_jit(post_f, data_f, theta_at(post_f, at_fid), w)
    assert float(parts_c["log_like"]) == pytest.approx(float(parts_f["log_like"]), rel=1e-9)
    # the rest differs by the prior and Jacobian terms of oc and hubble only
    extra_prior, extra_jac = 0.0, 0.0
    for i, spec in enumerate(post_c.pset.sampled):
        if spec.name in ("oc", "hubble"):
            width = spec.prior.hi - spec.prior.lo
            s = special.expit(float(theta_c[i]))
            extra_prior += -math.log(width)
            extra_jac += math.log(width * s * (1.0 - s))
    assert float(parts_c["log_prior"]) == pytest.approx(
        float(parts_f["log_prior"]) + extra_prior, rel=1e-12
    )
    assert float(parts_c["log_jacobian"]) == pytest.approx(
        float(parts_f["log_jacobian"]) + extra_jac, rel=1e-12
    )
    assert float(parts_c["log_prior_ic"]) == float(parts_f["log_prior_ic"])


def test_nyquist_content_of_w_changes_only_the_ic_prior(klin):
    post, data, mock = klin
    n = post.ng
    theta_u = theta_at(post, OFF_TRUTH)
    w = jnp.asarray(mock["w_true"])
    r = np.fft.rfftn(np.random.default_rng(24).standard_normal((n, n, n)))
    nyq = np.fft.irfftn(np.where(mode_table(n, 1.0).nyquist, r, 0.0), s=(n, n, n), axes=(0, 1, 2))
    a = parts_jit(post, data, theta_u, w)
    b = parts_jit(post, data, theta_u, w + jnp.asarray(nyq))
    for name in ("log_like", "log_prior", "log_jacobian", "chi2"):
        assert float(b[name]) == pytest.approx(float(a[name]), rel=1e-12), name
    w_np = np.asarray(w)
    d_ic = -0.5 * (np.sum((w_np + nyq) ** 2) - np.sum(w_np**2))
    assert abs(d_ic) > 1.0
    assert float(b["log_prior_ic"]) - float(a["log_prior_ic"]) == pytest.approx(d_ic, rel=1e-10)


@pytest.mark.parametrize(
    "overrides, key",
    [
        ({"ic": {"mode": "fixed", "fixed_file": "unused_ic.npy"}}, "ic.mode"),
        ({"likelihood": LikelihoodConfig("poisson", ng_max=8)}, "deconvolved field"),
        ({"likelihood": {"assigned_field": True}}, "likelihood.assigned_field"),
    ],
)
def test_unsupported_configurations_raise(overrides, key):
    with pytest.raises(UnsupportedError, match=key):
        posterior.build_posterior(small_config(**overrides))


# ---------------------------------------------------------------------------------------------
# K-quad (bias order 2)
# ---------------------------------------------------------------------------------------------


def test_kquad_posterior_parts():
    post, arrays = posterior.build_posterior(kquad_config())
    assert post.pset.names == (
        "A", "growth_f", "Ab1", "A2b2", "A2bG2", "c0", "c2", "c4", "log_Perr"
    )  # fmt: skip
    mock = make_mock(post, arrays, TRUTH, seed_ic=51, seed_noise=52)
    data = posterior.prepare_data(post, arrays, mock["data_k"])
    w = jnp.asarray(mock["w_true"])
    parts = parts_jit(post, data, jnp.asarray(mock["theta_u_true"]), w)
    total, aux = logp_jit(post, data, jnp.asarray(mock["theta_u_true"]), w)
    expected = sum(float(parts[name]) for name in posterior.PART_NAMES)
    assert float(total) == pytest.approx(expected, rel=1e-14) and set(aux) == {"chi2"}
    d_obs = float(data.like.d_obs)
    chi2_per_dof = float(parts["chi2"]) / d_obs
    assert abs(chi2_per_dof - 1.0) < 5.0 * math.sqrt(2.0 / d_obs), chi2_per_dof
    # gradient: finite, and equal to central differences along every theta_u coordinate
    theta_u = theta_at(post, OFF_TRUTH | {"A2b2": -0.2, "A2bG2": -0.8})
    _, (g_theta, g_w) = value_and_grad_jit(post, data, theta_u, w)
    assert np.all(np.isfinite(np.asarray(g_theta))) and np.all(np.isfinite(np.asarray(g_w)))
    eps = 1e-6  # A and growth_f move the particles (probe report, "Deviations" item 6)
    for i, name in enumerate(post.pset.names):
        e = jnp.zeros(post.n_theta).at[i].set(eps)
        fd = (
            float(value_jit(post, data, theta_u + e, w))
            - float(value_jit(post, data, theta_u - e, w))
        ) / (2 * eps)
        assert float(g_theta[i]) == pytest.approx(fd, rel=1e-5), name


def _plain_to_scaled_theta(pset_plain, pset_scaled):
    """theta_u of the plain coordinates -> theta_u of the scaled ones (same physical point)."""

    def fn(theta_plain):
        sampled, _ = constrain(pset_plain, theta_plain)
        values, _ = resolve(pset_plain, sampled, sampled["A"])
        out = []
        for spec in pset_scaled.sampled:
            x = values[spec.name]
            if spec.bijector == "logit":
                u = (x - spec.prior.lo) / (spec.prior.hi - spec.prior.lo)
                x = jnp.log(u) - jnp.log1p(-u)
            out.append(x)
        return jnp.stack(out)

    return fn


def test_plain_and_scaled_bias_coordinates_give_the_same_likelihood():
    posts = {}
    for coords in ("plain", "scaled"):
        posts[coords], arrays = posterior.build_posterior(
            kquad_config(sampler={"bias_coords": coords})
        )
    p_plain, p_scaled = posts["plain"], posts["scaled"]
    assert p_plain.pset.names == (
        "A", "growth_f", "b1", "b2", "bG2", "c0", "c2", "c4", "log_Perr"
    )  # fmt: skip
    mock = make_mock(p_scaled, arrays, TRUTH, seed_ic=53, seed_noise=54)
    data = posterior.prepare_data(p_scaled, arrays, mock["data_k"])
    w = jnp.asarray(mock["w_true"])
    point = OFF_TRUTH | {"A2b2": -0.2, "A2bG2": -0.8}
    A = point["A"]
    plain_point = point | {"b1": point["Ab1"] / A, "b2": point["A2b2"] / A**2}
    plain_point = plain_point | {"bG2": point["A2bG2"] / A**2}
    theta_plain = theta_at(p_plain, plain_point)
    to_scaled = _plain_to_scaled_theta(p_plain.pset, p_scaled.pset)
    theta_scaled = to_scaled(theta_plain)
    np.testing.assert_allclose(
        np.asarray(theta_scaled), np.asarray(theta_at(p_scaled, point)), rtol=1e-12, atol=1e-12
    )
    parts_p = parts_jit(p_plain, data, theta_plain, w)
    parts_s = parts_jit(p_scaled, data, theta_scaled, w)
    assert float(parts_p["log_like"]) == pytest.approx(float(parts_s["log_like"]), rel=1e-12)
    _, log_det = jnp.linalg.slogdet(jax.jacfwd(to_scaled)(theta_plain))
    total_p = float(logp_jit(p_plain, data, theta_plain, w)[0])
    total_s = float(logp_jit(p_scaled, data, theta_scaled, w)[0])
    assert total_p == pytest.approx(total_s + float(log_det), rel=1e-9)
