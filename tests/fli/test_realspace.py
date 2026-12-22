"""Specification of the real-space likelihoods on the assigned field (design 4.4, 9.1): the model
field `forward.model_field_r`, the kinds gaussian_r / poisson / gaussian_rate of
`fli.likelihoods` and their posterior (slice 4b)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import dataclasses
import functools
import math
import re
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import PT_field
from fli_testing import (
    COUNT_TRUTH,
    PK_FILE,
    count_config,
    kquad_config,
    small_config,
)
from scipy import special, stats

from fli import forward, likelihoods, posterior
from fli.config import ConfigError, LikelihoodConfig, Normal, UnsupportedError
from fli.config_legacy import load_legacy
from fli.ic import mode_table
from fli.likelihoods import (
    count_rate,
    gaussian_r_loglike,
    gaussian_rate_loglike,
    mean_count,
    poisson_loglike,
    prepare_real_space,
)
from fli.params import unconstrain

PK_TABLE = jnp.asarray(np.load(PK_FILE))
VALUES = {"A": 0.9, "growth_f": 0.7, "b1": 1.3, "c0": 300.0, "c2": -500.0, "c4": 200.0}
QUAD = {"b2": 0.7, "bG2": -0.9}
# Seeds of the count mock (numpy default_rng): IC and Poisson draw.
SEED_IC, SEED_COUNTS = 61, 62
# Measured relative size of the Nyquist-plane part of the real-space counterterm at ng = 8,
# box 1000, VALUES, seed 63: |ct(full) - ct(Nyquist masked)| / |ct(full)| = 0.206.
NYQUIST_PART_MIN = 0.1

logp_jit = jax.jit(posterior.logp_canonical, static_argnums=0)
parts_jit = jax.jit(posterior.log_density_parts, static_argnums=0)


def _value(post, data, theta_u, w):
    return posterior.logp_canonical(post, data, theta_u, w)[0]


value_jit = jax.jit(_value, static_argnums=0)
grad_jit = jax.jit(jax.grad(_value, argnums=(2, 3)), static_argnums=0)


def random_w(ng, seed):
    return jnp.asarray(np.random.default_rng(seed).standard_normal((ng, ng, ng)))


def rel_max(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


def painted_rows(model, values, w, rsd):
    delta_k = forward.linear_delta_k(model, PK_TABLE, values["A"], w)
    state = model.prepare(delta_k, values["growth_f"] if rsd else None)
    stack = PT_field.fields(state, output="r")  # every row painted on its own
    return {row.name: np.asarray(stack.data[i]) for i, row in enumerate(model.layout())}


def counterterm_term(row, table, values, *, mask_nyquist=False):
    """irfftn(ct * rfftn(row)) with explicit numpy arrays, ct = (c0 + c2 mu^2 + c4 mu^4) k^2."""
    mu2 = table.mu**2
    ct = (values["c0"] + values["c2"] * mu2 + values["c4"] * mu2**2) * table.kmag**2
    if mask_nyquist:
        ct = np.where(table.nyquist, 0.0, ct)
    n = row.shape[0]
    return np.fft.irfftn(ct * np.fft.rfftn(row), s=(n, n, n), axes=(0, 1, 2))


# ---------------------------------------------------------------------------------------------
# Model field in real space
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rsd", [True, False])
@pytest.mark.parametrize("bias_order", [1, 2])
def test_model_field_r_equals_the_sum_of_painted_rows(rsd, bias_order):
    cfg = small_config(rsd=rsd) if bias_order == 1 else kquad_config(rsd=rsd)
    model = forward.build_forward(cfg)
    table = mode_table(cfg.grid.ng_E, cfg.data.box)
    values = VALUES | QUAD
    w = random_w(cfg.grid.ng, 60 + bias_order)
    got = np.asarray(forward.model_field_r(model, cfg.model, PK_TABLE, values, w, table))
    rows = painted_rows(model, values, w, rsd)
    expected = rows["one"] + values["b1"] * rows["delta"]
    if bias_order == 2:
        expected = expected + 0.5 * values["b2"] * rows["delta2"] + values["bG2"] * rows["G2"]
    expected = expected + counterterm_term(rows["delta"], table, values)
    assert got.shape == (cfg.grid.ng_E,) * 3 and got.dtype == np.float64
    assert rel_max(got, expected) < 1e-12
    assert abs(got.mean() - 1.0) < 1e-14
    # without counterterms (static switch) the counterterm row is left out
    plain = forward.model_field_r(model, cfg.model, PK_TABLE, values, w, table, counterterms=False)
    no_ct = expected - counterterm_term(rows["delta"], table, values)
    assert rel_max(plain, no_ct) < 1e-12


def test_real_space_counterterm_keeps_the_nyquist_planes():
    cfg = small_config(rsd=False)
    model = forward.build_forward(cfg)
    table = mode_table(cfg.grid.ng_E, cfg.data.box)
    w = random_w(cfg.grid.ng, 63)
    full = forward.model_field_r(model, cfg.model, PK_TABLE, VALUES, w, table)
    plain = forward.model_field_r(model, cfg.model, PK_TABLE, VALUES, w, table, counterterms=False)
    got_ct = np.asarray(full) - np.asarray(plain)
    row = painted_rows(model, VALUES, w, False)["delta"]
    expected = counterterm_term(row, table, VALUES)
    masked = counterterm_term(row, table, VALUES, mask_nyquist=True)
    assert rel_max(got_ct, expected) < 1e-12
    nyquist_part = np.linalg.norm(expected - masked) / np.linalg.norm(expected)
    assert nyquist_part > NYQUIST_PART_MIN, nyquist_part  # measured 0.206


# ---------------------------------------------------------------------------------------------
# Rate, floor and the count densities
# ---------------------------------------------------------------------------------------------


def _real_data(kind, d, floor=1.0e-8, n=4, box=10.0):
    return prepare_real_space(kind, np.asarray(d, dtype=np.float64), mode_table(n, box), floor)


def test_count_rate_matches_the_legacy_formula_on_both_sides_of_the_floor():
    """Rate max(N (1 + delta), floor) (legacy count_rate_from_overdensity).  Above the floor
    d rate / d(1 + delta) = N and d rate / d N = 1 + delta; below both are 0.  Exactly at the
    floor the left finite difference is 0 and the right one N (resp. 1 + delta); JAX's
    convention for jnp.maximum at a tie is the mean of the two sides: N / 2 and (1 + delta) / 2
    (lax.max splits the cotangent equally between equal operands)."""
    N, floor = 4.0, 0.5  # exact in binary: N * 0.125 == floor
    x = jnp.asarray([2.0, 0.125, 0.01, -0.5])  # 1 + delta: above, at, below, negative
    rate = count_rate(x, N, floor)
    np.testing.assert_array_equal(np.asarray(rate), np.maximum(N * np.asarray(x), floor))
    assert float(rate[1]) == floor
    d_dx = jax.vmap(jax.grad(count_rate, argnums=0), in_axes=(0, None, None))(x, N, floor)
    d_dn = jax.vmap(jax.grad(count_rate, argnums=1), in_axes=(0, None, None))(x, N, floor)
    np.testing.assert_array_equal(np.asarray(d_dx), [N, N / 2, 0.0, 0.0])
    np.testing.assert_array_equal(np.asarray(d_dn), [2.0, 0.125 / 2, 0.0, 0.0])
    eps = 1e-7
    right = (float(count_rate(x[1] + eps, N, floor)) - floor) / eps
    left = (floor - float(count_rate(x[1] - eps, N, floor))) / eps
    assert right == pytest.approx(N, rel=1e-6) and left == 0.0
    assert float(d_dx[1]) == pytest.approx(0.5 * (left + right), rel=1e-6)
    # densities: empty (d = 0) and non-empty cells against the legacy expressions
    d = np.asarray([0.0, 3.0, 0.0, 5.0])
    r = np.maximum(N * np.asarray(x), floor)
    pois = np.sum(d * np.log(r) - r - special.gammaln(d + 1.0))
    grate = -0.5 * np.sum((d - r) ** 2 / r + np.log(2.0 * np.pi * r))
    for kind, fn, ref in (
        ("poisson", poisson_loglike, pois),
        ("gaussian_rate", gaussian_rate_loglike, grate),
    ):
        # the densities are elementwise: four cells in a flat array (data replaced by hand)
        data = _real_data(kind, np.zeros((4, 4, 4)), floor)._replace(
            data=jnp.asarray(d),
            log_norm=jnp.asarray(np.sum(special.gammaln(d + 1.0)) if kind == "poisson" else 0.0),
        )
        lnl, aux = fn(x, data, N)
        assert float(lnl) == pytest.approx(ref, rel=1e-14), kind
        assert float(aux["rate_floor_fraction"]) == 0.75  # at, below and negative


def test_poisson_and_gaussian_rate_match_scipy():
    n = 8
    rng = np.random.default_rng(64)
    model_r = 1.0 + 0.3 * rng.standard_normal((n, n, n))
    N = 37.0
    rate = np.maximum(N * model_r, 1e-8)
    counts = rng.poisson(rate).astype(np.float64)
    table = mode_table(n, 100.0)
    data_p = prepare_real_space("poisson", counts, table, 1e-8)
    lnl, _ = poisson_loglike(jnp.asarray(model_r), data_p, N)
    assert float(lnl) == pytest.approx(np.sum(stats.poisson.logpmf(counts, rate)), rel=1e-12)
    data_g = prepare_real_space("gaussian_rate", counts, table, 1e-8)
    lnl, _ = gaussian_rate_loglike(jnp.asarray(model_r), data_g, N)
    ref = np.sum(stats.norm.logpdf(counts, loc=rate, scale=np.sqrt(rate)))
    assert float(lnl) == pytest.approx(ref, rel=1e-12)


def test_gaussian_r_matches_scipy():
    n, box, log_perr = 8, 200.0, 7.0
    rng = np.random.default_rng(65)
    model_r = 1.0 + 0.2 * rng.standard_normal((n, n, n))
    table = mode_table(n, box)
    sigma2 = math.exp(log_perr) * n**3 / box**3
    obs = rng.normal(0.0, 1.0, (n, n, n))
    data = prepare_real_space("gaussian_r", obs, table, 1e-8)
    lnl, aux = gaussian_r_loglike(jnp.asarray(model_r), data, log_perr)
    d = obs - obs.mean()
    ref = np.sum(stats.norm.logpdf(d, loc=model_r - 1.0, scale=math.sqrt(sigma2)))
    assert float(lnl) == pytest.approx(ref, rel=1e-12)
    assert float(aux["chi2"]) == pytest.approx(np.sum((d - model_r + 1.0) ** 2) / sigma2, 1e-12)


def test_mean_count_from_each_noise_parameter():
    cell = 30517.578125  # (2000 / 64)^3
    lp = jnp.asarray(3.4183028495650944)
    assert float(mean_count({"log_Perr": lp}, cell)) == pytest.approx(
        cell * math.exp(-3.4183028495650944), rel=1e-15
    )
    assert float(mean_count({"log_Perr": lp}, cell)) == pytest.approx(1000.0, rel=1e-6)
    assert float(mean_count({"log_mean_count": jnp.asarray(math.log(7.5))}, cell)) == (
        pytest.approx(7.5, rel=1e-15)
    )
    assert float(mean_count({"mean_count": jnp.asarray(12.0)}, cell)) == 12.0
    # priority of fli.params: log_Perr first
    both = {"log_Perr": lp, "mean_count": jnp.asarray(12.0)}
    assert float(mean_count(both, cell)) == pytest.approx(1000.0, rel=1e-6)
    with pytest.raises(ConfigError, match="log_Perr"):
        mean_count({"A": 1.0}, cell)
    # the registered count kinds read it through the values
    for name in likelihoods.COUNT_KINDS:
        assert likelihoods.get(name).noise_params == likelihoods.COUNT_NOISE_PARAMS
    assert likelihoods.get("gaussian_r").noise_params == ("log_Perr",)


def test_data_conventions():
    n = 4
    table = mode_table(n, 100.0)
    counts = np.random.default_rng(66).poisson(3.0, (n, n, n)).astype(np.float32)
    g = prepare_real_space("gaussian_r", counts, table, 1e-8)
    assert abs(float(jnp.mean(g.data))) < 1e-15
    np.testing.assert_allclose(np.asarray(g.data), counts - counts.astype(np.float64).mean())
    for kind in likelihoods.COUNT_KINDS:
        d = prepare_real_space(kind, counts, table, 1e-8)
        np.testing.assert_array_equal(np.asarray(d.data), counts.astype(np.float64))
        assert d.data.dtype == jnp.float64 and float(d.rate_floor) == 1e-8
        assert float(d.cell_volume) == 100.0**3 / n**3 and float(d.n_cells) == n**3
    poisson = prepare_real_space("poisson", counts, table, 1e-8)
    ref_norm = np.sum(special.gammaln(counts.astype(np.float64) + 1))
    assert float(poisson.log_norm) == pytest.approx(ref_norm, rel=1e-14)
    bad = {
        "shape": np.zeros((n, n, n // 2 + 1)),
        "grid": np.zeros((2 * n,) * 3),
        "complex": np.zeros((n, n, n), complex),
        "nan": np.where(np.arange(n**3).reshape(n, n, n) == 5, np.nan, 1.0),
    }
    for kind in likelihoods.REAL_SPACE_KINDS:
        for what, arr in bad.items():
            with pytest.raises(ConfigError):
                prepare_real_space(kind, arr, table, 1e-8)
            assert what
    negative = np.ones((n, n, n))
    negative[1, 2, 3] = -1.0
    for kind in likelihoods.COUNT_KINDS:
        with pytest.raises(ConfigError, match="negative"):
            prepare_real_space(kind, negative, table, 1e-8)
    prepare_real_space("gaussian_r", negative, table, 1e-8)  # an overdensity may be negative


# ---------------------------------------------------------------------------------------------
# Posterior
# ---------------------------------------------------------------------------------------------


def count_mock(post, arrays, truth, *, seed_ic=SEED_IC, seed_counts=SEED_COUNTS, floor=None):
    """w_true ~ N(0, 1) (seed_ic) and counts ~ Poisson(rate at the truth) (seed_counts)."""
    n = post.ng
    w_true = np.random.default_rng(seed_ic).standard_normal((n, n, n))
    theta_u = unconstrain(post.pset, {name: truth[name] for name in post.pset.names})
    data0 = posterior.PosteriorData(like=None, cosmo=arrays)
    values, pk_table, _, _ = posterior.parameter_values(post, data0, theta_u)
    model_r = forward.model_field_r(
        post.model, post.cfg.model, pk_table, values, w_true, post.table
    )
    N = float(mean_count(values, post.table.volume / post.table.n**3))
    floor = post.cfg.likelihood.rate_floor if floor is None else floor
    rate = np.maximum(N * np.asarray(model_r), floor)
    counts = np.random.default_rng(seed_counts).poisson(rate).astype(np.float64)
    return {"w_true": w_true, "theta_u_true": theta_u, "counts": counts, "rate": rate}


@functools.cache
def count_posterior(kind="poisson"):
    post, arrays = posterior.build_posterior(count_config(kind=kind))
    mock = count_mock(post, arrays, COUNT_TRUTH)
    return post, posterior.prepare_data(post, arrays, mock["counts"]), mock


@pytest.mark.parametrize("kind", ["poisson", "gaussian_rate"])
def test_count_posterior_parts_and_gradients(kind):
    post, data, mock = count_posterior(kind)
    assert post.pset.names == ("A", "Ab1", "c0", "log_Perr")
    assert post.likelihood.space == "r"
    off = COUNT_TRUTH | {
        "A": 1.05,
        "Ab1": 0.6,
        "c0": 3.0,
        "log_Perr": COUNT_TRUTH["log_Perr"] + 0.02,
    }
    theta_u = jnp.asarray(unconstrain(post.pset, {n: off[n] for n in post.pset.names}))
    w = jnp.asarray(mock["w_true"]) + 0.05 * random_w(post.ng, 67)
    parts = parts_jit(post, data, theta_u, w)
    assert set(parts) == set(posterior.PART_NAMES) | {"rate_floor_fraction"}
    total, aux = logp_jit(post, data, theta_u, w)
    assert float(total) == pytest.approx(sum(float(parts[k]) for k in posterior.PART_NAMES))
    assert set(aux) == {"rate_floor_fraction"} and float(aux["rate_floor_fraction"]) == 0.0
    g_theta, g_w = grad_jit(post, data, theta_u, w)
    assert np.all(np.isfinite(np.asarray(g_theta))) and np.all(np.isfinite(np.asarray(g_w)))
    eps = 1e-6  # A moves the particles: the painted field is only piecewise smooth
    for i, name in enumerate(post.pset.names):
        e = jnp.zeros(post.n_theta).at[i].set(eps)
        fd = (
            float(value_jit(post, data, theta_u + e, w))
            - float(value_jit(post, data, theta_u - e, w))
        ) / (2 * eps)
        assert float(g_theta[i]) == pytest.approx(fd, rel=1e-5), name
    u = random_w(post.ng, 68)
    fd = (
        float(value_jit(post, data, theta_u, w + eps * u))
        - float(value_jit(post, data, theta_u, w - eps * u))
    ) / (2 * eps)
    assert float(jnp.sum(g_w * u)) == pytest.approx(fd, rel=1e-5)


def test_gaussian_r_posterior_parts():
    cfg = count_config(kind="gaussian_r", params={"log_Perr": Normal(8.0, 1.0)})
    post, arrays = posterior.build_posterior(cfg)
    obs = np.random.default_rng(69).standard_normal((post.table.n,) * 3)
    data = posterior.prepare_data(post, arrays, obs)
    theta_u = jnp.asarray(unconstrain(post.pset, {"A": 1.0, "Ab1": 0.5, "c0": 0.0,
                                                  "log_Perr": 8.0}))  # fmt: skip
    parts = parts_jit(post, data, theta_u, random_w(post.ng, 70))
    assert set(parts) == set(posterior.PART_NAMES) | {"chi2"}
    assert np.isfinite(float(parts["log_like"]))


def test_floor_fraction_is_zero_for_a_dense_mock_and_positive_when_forced():
    post, data, mock = count_posterior("poisson")
    theta_u, w = jnp.asarray(mock["theta_u_true"]), jnp.asarray(mock["w_true"])
    _, aux = logp_jit(post, data, theta_u, w)
    assert float(aux["rate_floor_fraction"]) == 0.0
    assert mock["rate"].min() > 100.0  # mean count 1000 per cell
    # a floor of the median rate: about half of the cells sit at or below it
    forced = data._replace(like=data.like._replace(rate_floor=jnp.asarray(np.median(mock["rate"]))))
    _, aux = logp_jit(post, forced, theta_u, w)
    assert 0.3 < float(aux["rate_floor_fraction"]) < 0.7


def test_unsupported_and_invalid_real_space_configurations():
    for kind in likelihoods.REAL_SPACE_KINDS:
        lik = LikelihoodConfig(kind, ng_max=8, assigned_field=False)
        with pytest.raises(UnsupportedError, match="deconvolved field"):
            posterior.build_posterior(count_config(kind=kind, likelihood=lik))
        lik = LikelihoodConfig(kind, ng_max=4, assigned_field=True)
        with pytest.raises(ConfigError, match="ng_max") as info:
            posterior.build_posterior(count_config(kind=kind, likelihood=lik))
        assert not isinstance(info.value, UnsupportedError)
        with pytest.raises(ConfigError, match="Sigma2") as info:
            posterior.build_posterior(count_config(kind=kind, params={"Sigma2": Normal(0, 10)}))
        assert not isinstance(info.value, UnsupportedError)
    lik = LikelihoodConfig("gaussian_k", kmax=0.03, assigned_field=True)
    with pytest.raises(UnsupportedError, match="assigned_field"):
        posterior.build_posterior(small_config(likelihood=lik))


# ---------------------------------------------------------------------------------------------
# Corpus: every distinct configuration builds or is refused for a documented reason
# ---------------------------------------------------------------------------------------------

CORPUS_DIR = Path(__file__).resolve().parents[2] / "scripts" / "slurm"
# Largest linear grid of the reduced corpus configurations.
CORPUS_MAX_NG = 16
# Documented refusals (UnsupportedError / ConfigError messages of fli.forward, fli.posterior,
# fli.params and fli.config).
DOCUMENTED_REASONS = (
    r"model\.forward = ",
    r"model\.lpt_order = ",
    r"model\.matter = ",
    r"model\.include_G2_zz = ",
    r"model\.bias_order = ",
    r"numerics\.dtype = ",
    r"ic\.mode = ",
    r"likelihood\.assigned_field = ",
    r"likelihood\.ng_max = ",
    r"params \[.*Sigma2",
    r"params\.log_Peded = ",
    r"grid\.ng_L = ",
    r"params\.\w+ = .*has no effect",
)


def corpus_key(cfg):
    lik, grid = cfg.likelihood, cfg.grid
    return (cfg.model.name, lik.kind, lik.kmax, lik.ng_max, lik.assigned_field,
            grid.ng, grid.ng_L, grid.ng_E, cfg.model.include_G2_zz)  # fmt: skip


def reduced(cfg):
    """Grid sizes divided by the smallest power of two s with ng / s <= CORPUS_MAX_NG (ng_L,
    ng_E and ng_max too, kept even and >= 4 / 2); kmax (h/Mpc) divided by s as well, so that it
    keeps its place relative to the Nyquist frequency of the same box."""
    s = 1
    while cfg.grid.ng // s > CORPUS_MAX_NG:
        s *= 2

    def div(x, lo):
        return max(lo, 2 * round(x / s / 2))

    grid = dataclasses.replace(
        cfg.grid, ng=div(cfg.grid.ng, 4), ng_L=div(cfg.grid.ng_L, 4), ng_E=div(cfg.grid.ng_E, 4)
    )
    lik = cfg.likelihood
    if lik.kmax is not None:
        lik = dataclasses.replace(lik, kmax=lik.kmax / s)
    else:
        lik = dataclasses.replace(lik, ng_max=div(lik.ng_max, 2))
    return dataclasses.replace(cfg, grid=grid, likelihood=lik), s


@functools.cache
def corpus_outcomes():
    """{key: (file name, outcome)}; outcome "builds" or "<ErrorClass>: <message>"."""
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in sorted(CORPUS_DIR.glob("**/params_*.dat")):
            try:
                cfg = load_legacy(str(path))
            except ConfigError:
                continue  # load failures: tests/fli/test_config.py
            key = corpus_key(cfg)
            if key in out:
                continue
            small, _ = reduced(cfg)
            try:
                posterior.build_posterior(small)
                outcome = "builds"
            except ConfigError as err:  # UnsupportedError is a ConfigError
                outcome = f"{type(err).__name__}: {err}"
            out[key] = (path.name, outcome)
    return out


def test_distinct_corpus_configurations_build_or_are_refused_for_a_stated_reason():
    if not CORPUS_DIR.is_dir():
        pytest.skip("scripts/slurm is absent")
    outcomes = corpus_outcomes()
    assert outcomes
    for key, (name, outcome) in outcomes.items():
        if outcome == "builds":
            continue
        assert any(re.search(p, outcome) for p in DOCUMENTED_REASONS), (key, name, outcome)
    assert any(o == "builds" for _, o in outcomes.values())


def test_reduced_grid_rule():
    cfg = count_config()
    big = dataclasses.replace(
        cfg,
        grid=dataclasses.replace(cfg.grid, ng=128, ng_L=192, ng_E=64),
        likelihood=dataclasses.replace(cfg.likelihood, ng_max=64),
    )
    small, s = reduced(big)
    assert s == 8 and (small.grid.ng, small.grid.ng_L, small.grid.ng_E) == (16, 24, 8)
    assert small.likelihood.ng_max == 8
