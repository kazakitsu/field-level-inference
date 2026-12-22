"""Specification of fli.params: ParamSet rules, bijectors, scaled pairs (design 4.2, 4.7)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import collections
import contextlib
import functools
import math
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from fli.config import (
    PLAIN_BIAS_NAMES,
    ConfigError,
    DataConfig,
    Fixed,
    GridConfig,
    LikelihoodConfig,
    ModelConfig,
    Normal,
    OutputConfig,
    ParamConfig,
    RunConfig,
    SamplerConfig,
    Uniform,
    UnsupportedError,
)
from fli.config_legacy import load_legacy
from fli.params import (
    BIAS_PAIRS,
    COSMO_DEFAULTS,
    ParamSet,
    amplitude_is_primary,
    build_param_set,
    constrain,
    resolve,
    unconstrain,
)

REPO = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO / "scripts" / "slurm"
KLIN_FILE = (
    CORPUS_DIR
    / "gaussian_mocks"
    / "params_1lpt_matter_rsd_lin_d512_s1995_ng128_k0.1_k_space_b1_0_0_logPerr_free_"
    "chain0_restart0.dat"
)

U = Uniform
N = Normal
F = Fixed


def make_cfg(
    params,
    *,
    bias_order=1,
    rsd=True,
    kind="gaussian_k",
    bias_coords="as_prior",
    pk="cosmo",
    dense=None,
):
    """A small RunConfig with the given {name: prior or 'tie:<target>'}."""
    pcs = tuple(
        ParamConfig(name, tied_to=p[4:]) if isinstance(p, str) else ParamConfig(name, prior=p)
        for name, p in params.items()
    )
    lik = (
        LikelihoodConfig(kind, kmax=0.1)
        if kind == "gaussian_k"
        else LikelihoodConfig(kind, ng_max=8)
    )
    model = ModelConfig(
        pk=pk, pk_file="/p.txt" if pk == "file" else None, rsd=rsd, bias_order=bias_order
    )
    return RunConfig(
        data=DataConfig("/d.npy", 1000.0, 0.5),
        grid=GridConfig(8, 12, 8),
        model=model,
        likelihood=lik,
        params=pcs,
        sampler=SamplerConfig(dense_block=dense, bias_coords=bias_coords),
        output=OutputConfig("/r"),
    )


def amplitude(pset: ParamSet, sampled):
    return sampled["A"] if "A" in sampled else dict(pset.fixed)["A"]


def canonical(pset: ParamSet, theta_u):
    """Canonical log prior of theta_u: log_prior + logdet."""
    sampled, logdet = constrain(pset, theta_u)
    _, log_prior = resolve(pset, sampled, amplitude(pset, sampled))
    return log_prior + logdet


QUAD = {
    "A": U(0.5, 1.5),
    "Ab1": U(0.0, 4.0),
    "A2b2": N(0.0, 2.0),
    "A2bG2": N(0.0, 2.0),
    "c0": N(0.0, 20.0),
    "log_Perr": N(8.0, 1.0),
}
QUAD_PLAIN = {
    "A": U(0.5, 1.5),
    "b1": U(0.0, 4.0),
    "b2": N(0.0, 2.0),
    "bG2": N(0.0, 2.0),
    "c0": N(0.0, 20.0),
    "log_Perr": N(8.0, 1.0),
}


@functools.lru_cache(maxsize=1)
def corpus_configs():
    configs = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # most files have a non-zero i_contd
        for path in sorted(CORPUS_DIR.glob("**/params_*.dat")):
            # Load failures are reported by test_config.test_every_corpus_file_loads.
            with contextlib.suppress(ConfigError):
                configs[str(path)] = load_legacy(str(path))
    return configs


# ---------------------------------------------------------------------------------------------
# Corpus and production file
# ---------------------------------------------------------------------------------------------


def uncommented_tokens(path):
    """Token lists of the lines of a params file with '#' comments removed (plain text scan)."""
    lines = Path(path).read_text().splitlines()
    return [line.split("#", 1)[0].split() for line in lines if line.split("#", 1)[0].strip()]


def corpus_defects(path):
    """(a) bias order 1 with A2b2 / A2bG2 lines, (b) growth_f without RSD (legacy substrings)."""
    toks = uncommented_tokens(path)
    keys = {t[0] for t in toks}
    model = " ".join(t[1] for t in toks if t[0] == "model_name" and len(t) > 1).lower()
    lin_only = "lin" in model and "quad" not in model and "cubic" not in model
    a = lin_only and bool(keys & {"A2b2", "A2bG2"})
    b = "rsd" not in model and "growth_f" in keys
    return a, b


# Counts of the known corpus defects (a change of the corpus must be noticed).
N_DEFECT_A_ONLY = 8
N_DEFECT_B = 2


def test_every_corpus_file_builds_a_param_set():
    if not CORPUS_DIR.is_dir():
        pytest.skip("scripts/slurm is absent")
    configs = corpus_configs()
    assert configs
    n_a_only = n_b = unsampled = 0
    names = collections.Counter()
    for path, cfg in configs.items():
        a, b = corpus_defects(path)
        n_a_only += a and not b
        n_b += b
        if a or b:
            with pytest.raises(ConfigError) as info:
                build_param_set(cfg)
            msg = str(info.value)
            if b:
                assert "growth_f" in msg and "RSD" in msg, (path, msg)
            else:
                assert "no effect" in msg, (path, msg)
            continue
        pset = build_param_set(cfg)
        names[pset.names] += 1
        members = set(pset.names) | {m for p in pset.pairs for m in (p.scaled, p.plain)}
        known = members | {name for name, _ in pset.fixed}
        block = cfg.sampler.dense_block or ()
        assert set(block) <= known, (path, set(block) - known)
        partners = {m for p in pset.pairs if p.status == "sampled" for m in (p.scaled, p.plain)}
        unsampled += bool(set(block) - set(pset.names) - partners)
    assert (n_a_only, n_b) == (N_DEFECT_A_ONLY, N_DEFECT_B)
    summary = "\n".join(f"{n:5d} x {t}" for t, n in names.most_common())
    print(
        f"\n{sum(names.values())}/{len(configs)} build a ParamSet; dense_mass lists a "
        f"non-sampled name in {unsampled} files; sampled-name tuples:\n{summary}"
    )


def test_kl_production_parameters():
    if not KLIN_FILE.is_file():
        pytest.skip("production K-lin params file is absent")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        pset = build_param_set(load_legacy(str(KLIN_FILE)))
    assert pset.names == ("A", "oc", "hubble", "growth_f", "Ab1", "c0", "c2", "c4", "log_Perr")
    priors = {s.name: s.prior for s in pset.sampled}
    assert priors == {
        "A": U(0.5, 1.5),
        "oc": U(0.05, 0.255),
        "hubble": U(0.64, 0.82),
        "growth_f": U(0.0, 2.0),
        "Ab1": U(0.0, 4.0),
        "c0": N(0.0, 20.0),
        "c2": N(0.0, 20.0),
        "c4": N(0.0, 20.0),
        "log_Perr": N(8.0, 1.0),
    }
    assert [s.bijector for s in pset.sampled] == ["logit"] * 5 + ["identity"] * 4
    assert [s.linear_in_model for s in pset.sampled] == [False] * 4 + [True] * 4 + [False]
    assert dict(pset.fixed) == {"ob": 0.02242, "ns": 0.9665, "ln1010As": 3.047}
    assert (pset.amplitude, pset.growth_f, pset.noise, pset.pk, pset.damping) == (
        "A",
        "primary",
        "log_Perr",
        "cosmo",
        (),
    )
    assert amplitude_is_primary(pset)


def test_plain_bias_names_match_bias_pairs():
    assert tuple(p for _, p, _, _ in BIAS_PAIRS) == PLAIN_BIAS_NAMES


# ---------------------------------------------------------------------------------------------
# Bijectors
# ---------------------------------------------------------------------------------------------


def mixed_pset():
    # Uniform logit, Normal identity, and an identity coordinate on a uniform-prior pair.
    return build_param_set(make_cfg(QUAD, bias_order=2, bias_coords="plain"))


def test_unconstrain_inverts_constrain():
    pset = mixed_pset()
    theta = np.random.default_rng(1).normal(size=pset.n_theta)
    values, _ = constrain(pset, jnp.asarray(theta))
    back = unconstrain(pset, {k: float(v) for k, v in values.items()})
    np.testing.assert_allclose(back, theta, rtol=0, atol=1e-12)
    with pytest.raises(ConfigError, match="A = 1.5"):
        unconstrain(pset, {**{k: float(v) for k, v in values.items()}, "A": 1.5})


def test_constrain_logdet_matches_autodiff():
    pset = mixed_pset()
    theta = jnp.asarray(np.random.default_rng(2).normal(size=pset.n_theta))

    def vector(t):
        values, _ = constrain(pset, t)
        return jnp.stack([values[name] for name in pset.names])

    _, logdet = constrain(pset, theta)
    sign, expected = jnp.linalg.slogdet(jax.jacfwd(vector)(theta))
    assert sign == 1.0
    np.testing.assert_allclose(float(logdet), float(expected), rtol=0, atol=1e-12)


@pytest.mark.parametrize("name, prior", [("oc", U(0.05, 0.255)), ("log_Perr", N(8.0, 1.0))])
def test_each_prior_integrates_to_one_in_unconstrained_space(name, prior):
    params = {"A": F(1.0), "Ab1": F(1.0), "log_Perr": F(8.0), name: prior}
    pset = build_param_set(make_cfg(params, rsd=False))
    assert pset.names == (name,)

    def density(t):
        return math.exp(float(canonical(pset, jnp.asarray([t]))))

    total, _ = integrate.quad(density, -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200)
    assert abs(total - 1.0) < 1e-6


# ---------------------------------------------------------------------------------------------
# Scaled pairs
# ---------------------------------------------------------------------------------------------


def test_scaled_pair_values():
    A = 1.3
    # Ab1 sampled with the prior on the scaled side, b2 sampled with the prior on the plain
    # side, bG2 tied to b1.
    pset = build_param_set(
        make_cfg(
            {"A": F(A), "Ab1": U(0.0, 4.0), "b2": N(0.0, 1.0), "bG2": "tie:b1", "log_Perr": F(8.0)},
            bias_order=2,
        )
    )
    status = {p.plain: (p.status, p.prior_side, p.sampled_side) for p in pset.pairs}
    assert status == {
        "b1": ("sampled", "scaled", "scaled"),
        "b2": ("sampled", "plain", "plain"),
        "bG2": ("tied", "plain", None),
    }
    values, _ = resolve(pset, {"Ab1": 2.6, "b2": 0.4}, A)
    expected = {
        "Ab1": 2.6,
        "b1": 2.0,
        "A2b2": A**2 * 0.4,
        "b2": 0.4,
        "A2bG2": A**2 * 2.0,
        "bG2": 2.0,
    }
    for name, value in expected.items():
        np.testing.assert_allclose(float(values[name]), value, rtol=1e-14)
    # Fixed on the scaled side, fixed on the plain side, and the default pair.
    pset = build_param_set(
        make_cfg({"A": F(A), "A2b2": F(0.3), "b1": F(1.2), "log_Perr": F(8.0)}, bias_order=2)
    )
    assert [(p.status, p.prior_side, p.prior) for p in pset.pairs] == [
        ("fixed", "plain", F(1.2)),
        ("fixed", "scaled", F(0.3)),
        ("fixed", "plain", F(0.0)),
    ]
    values, log_prior = resolve(pset, {}, A)
    expected = {
        "Ab1": A * 1.2,
        "b1": 1.2,
        "A2b2": 0.3,
        "b2": 0.3 / A**2,
        "A2bG2": 0.0,
        "bG2": 0.0,
        "A": A,
        "c0": 0.0,
        "log_Perr": 8.0,
        "oc": COSMO_DEFAULTS["oc"],
    }
    for name, value in expected.items():
        np.testing.assert_allclose(float(values[name]), value, rtol=1e-14)
    assert "growth_f" not in values and float(log_prior) == 0.0
    # The default plain value of the first pair is 1.
    pset = build_param_set(make_cfg({"A": F(A), "log_Perr": F(8.0)}))
    values, _ = resolve(pset, {}, A)
    assert (float(values["b1"]), float(values["Ab1"])) == (1.0, A)


def transfer(pset_from, pset_to, theta):
    """theta_u of pset_to at the same parameter point as theta (pset_from), differentiable."""
    sampled, _ = constrain(pset_from, theta)
    values, _ = resolve(pset_from, sampled, amplitude(pset_from, sampled))
    out = []
    for spec in pset_to.sampled:
        x = values[spec.name]
        if spec.bijector == "logit":
            u = (x - spec.prior.lo) / (spec.prior.hi - spec.prior.lo)
            x = jnp.log(u) - jnp.log1p(-u)
        out.append(x)
    return jnp.stack(out)


@pytest.mark.parametrize("params", [QUAD, QUAD_PLAIN], ids=["prior_scaled", "prior_plain"])
def test_bias_coords_change_of_variables(params):
    ps = build_param_set(make_cfg(params, bias_order=2, bias_coords="scaled"))
    pp = build_param_set(make_cfg(params, bias_order=2, bias_coords="plain"))
    assert ps.names[:4] == ("A", "Ab1", "A2b2", "A2bG2")
    assert pp.names[:4] == ("A", "b1", "b2", "bG2")
    rng = np.random.default_rng(3)
    for _ in range(4):
        # Start from the coordinates that carry the logit, so both points are in the support.
        start = ps if params is QUAD else pp
        theta = jnp.asarray(rng.normal(scale=0.7, size=start.n_theta))
        theta_s = theta if start is ps else transfer(pp, ps, theta)
        theta_p = transfer(ps, pp, theta_s)
        jac = jax.jacfwd(lambda t: transfer(ps, pp, t))(theta_s)
        sign, log_abs_det = jnp.linalg.slogdet(jac)
        assert sign != 0.0
        diff = canonical(ps, theta_s) - canonical(pp, theta_p)
        np.testing.assert_allclose(float(diff), float(log_abs_det), rtol=0, atol=1e-10)


def test_uniform_prior_outside_support_is_minus_infinity():
    pset = build_param_set(
        make_cfg({"A": U(0.5, 1.5), "Ab1": U(0.0, 4.0), "log_Perr": F(8.0)}, bias_coords="plain")
    )
    spec = dict(zip(pset.names, pset.sampled, strict=True))["b1"]
    assert spec.bijector == "identity" and spec.prior == U(0.0, 4.0)
    for b1, finite in ((2.0, True), (4.5, False), (-0.1, False)):
        _, log_prior = resolve(pset, {"A": 1.0, "b1": b1}, 1.0)
        assert bool(np.isfinite(float(log_prior))) is finite
    # Inside: -log(1) (A) - log(4) (Ab1) + log(A) (Jacobian, A = 1.2).
    _, log_prior = resolve(pset, {"A": 1.2, "b1": 1.0}, 1.2)
    np.testing.assert_allclose(float(log_prior), -math.log(4.0) + math.log(1.2), rtol=1e-14)


def test_resolve_is_jit_and_grad_compatible():
    pset = mixed_pset()
    # Positive coordinates keep the identity-sampled b1 inside the support of the Ab1 prior.
    theta = jnp.asarray(np.random.default_rng(4).uniform(0.1, 1.5, size=pset.n_theta))
    f = jax.jit(canonical, static_argnums=0)
    np.testing.assert_allclose(float(f(pset, theta)), float(canonical(pset, theta)), rtol=1e-14)
    grad = jax.jit(jax.grad(canonical, argnums=1), static_argnums=0)(pset, theta)
    assert grad.shape == (pset.n_theta,) and bool(jnp.all(jnp.isfinite(grad)))
    eps = 1e-6
    for i in range(pset.n_theta):
        step = jnp.zeros(pset.n_theta).at[i].set(eps)
        fd = (canonical(pset, theta + step) - canonical(pset, theta - step)) / (2 * eps)
        np.testing.assert_allclose(float(grad[i]), float(fd), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------------------------
# Errors of build_param_set (the offending name is in the message)
# ---------------------------------------------------------------------------------------------

LOGP = {"log_Perr": N(8.0, 1.0)}

ERROR_CASES = {
    "A_and_sigma8": (dict(params={"A": U(0.5, 1.5), "sigma8": U(0.6, 1.0), **LOGP}), "sigma8"),
    "cosmo_with_pk_file": (
        dict(params={"oc": U(0.1, 0.2), "growth_f": U(0, 2), **LOGP}, pk="file"),
        "oc",
    ),
    "sigma8_with_pk_file": (
        dict(params={"sigma8": U(0.6, 1.0), "growth_f": U(0, 2), **LOGP}, pk="file"),
        "sigma8",
    ),
    "growth_f_not_derivable": (dict(params=LOGP, pk="file"), "growth_f"),
    "growth_f_without_rsd": (dict(params={"growth_f": U(0, 2), **LOGP}, rsd=False), "growth_f"),
    "later_pair_member": (dict(params={"A2b2": N(0, 1), **LOGP}), "A2b2"),
    "both_members": (dict(params={"Ab1": U(0, 4), "b1": U(0, 4), **LOGP}), "b1"),
    "tie_on_scaled_member": (dict(params={"A2bG2": "tie:b1", **LOGP}, bias_order=2), "A2bG2"),
    "tie_to_later_pair": (dict(params={"b2": "tie:bG2", **LOGP}, bias_order=2), "bG2"),
    "tie_to_pair_outside_model": (dict(params={"bG2": "tie:b3", **LOGP}, bias_order=2), "b3"),
    "tie_on_non_pair": (dict(params={"c0": "tie:b1", **LOGP}), "c0"),
    "gaussian_without_log_Perr": (dict(params={}), "log_Perr"),
    "count_without_noise": (dict(params={}, kind="poisson"), "log_Perr"),
    "mean_count_not_positive": (
        dict(params={"mean_count": U(0.0, 5.0)}, kind="poisson"),
        "mean_count",
    ),
    "mean_count_normal": (dict(params={"mean_count": N(5.0, 1.0)}, kind="poisson"), "mean_count"),
    "noise_not_used_gaussian": (dict(params={"mean_count": F(3.0), **LOGP}), "mean_count"),
    "noise_not_used_count": (
        dict(params={"log_mean_count": N(1, 1), **LOGP}, kind="gaussian_rate"),
        "log_mean_count",
    ),
    "dense_block_outside_model": (dict(params=LOGP, dense=("A", "b2")), "b2"),
}


@pytest.mark.parametrize("case", sorted(ERROR_CASES))
def test_build_param_set_error_names_the_parameter(case):
    kwargs, name = ERROR_CASES[case]
    cfg = make_cfg(kwargs.pop("params"), **kwargs)
    with pytest.raises(ConfigError, match=name):
        build_param_set(cfg)


def test_bias_order_zero_is_unsupported():
    with pytest.raises(UnsupportedError, match="bias_order"):
        build_param_set(make_cfg(LOGP, bias_order=0))


def test_log_Peded_is_unsupported():
    with pytest.raises(UnsupportedError, match="log_Peded"):
        build_param_set(make_cfg({"log_Peded": N(8.0, 1.0), **LOGP}, kind="gaussian_r"))


def test_count_noise_priority_and_fixed_or_tied_dense_names_are_tolerated():
    pset = build_param_set(
        make_cfg({"mean_count": U(1.0, 5.0)}, kind="poisson", dense=("A", "oc", "b1", "mean_count"))
    )
    assert pset.noise == "mean_count" and pset.names == ("mean_count",)
    pset = build_param_set(make_cfg({"sigma8": U(0.6, 1.0), "Sigma2": N(0, 1), **LOGP}))
    assert pset.amplitude == "sigma8" and not amplitude_is_primary(pset)
    assert "A" not in pset.names and "A" not in dict(pset.fixed)
    assert pset.damping == ("Sigma2",) and pset.growth_f == "from_om"
