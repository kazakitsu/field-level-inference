"""Independent "same target" check of the canonical density (design 9.1, row 「同じ目標」).

The reference below is built from the mathematical definition of the K-lin target, not from
`fli`: its own map from theta_u to parameter values (logit / identity), its own white-noise ->
Fourier-mode convention (numpy rfftn), its own operator coefficients from integer wave numbers,
a direct sum over the grid points for the data modes of the likelihood (no FFT on that side), and
scipy.stats for every normal / uniform log density.  PT_field (the forward-model library, not
under test) is called directly for the linear field and the painted operator rows.

From fli only the config dataclasses, `build_posterior`, `prepare_data`, `log_density_parts` and
`logp_canonical` are used; `fli_testing` only builds the configurations.  The mock data are made
here (real-space array: reference model at the truth plus white noise of power Perr).

Definition (n = ng = ng_E, V = L^3, k_f = 2 pi / L):
    g        = sqrt(2 n^3) rfftn(w, norm="forward"), zero on the Nyquist planes
    delta_L  = A sqrt(P(k) / (2 V)) g on the cube |m_i| <= n/2 - 1, m != 0
    m_k      = one_k + (b1 + (c0 + c2 mu^2 + c4 mu^4) k^2) delta_k,   b1 = Ab1 / A, m_0 = 0
    ln L     = sum over pairs {m, -m}, |m_i| <= n/2 - 1, 0 < k < kmax, of
               logN(Re r_m; 0, Perr / 2V) + logN(Im r_m; 0, Perr / 2V),   r = d - m
    chi2     = sum over the same pairs of 2 |r_m|^2 V / Perr
"""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import math
from dataclasses import dataclass
from itertools import product
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import PT_field
import pytest
from fli_testing import TRUTH, small_config
from scipy import special, stats

from fli.config import Fixed, Normal, Uniform
from fli.posterior import build_posterior, log_density_parts, logp_canonical, prepare_data

# The four terms of the canonical density plus the gaussian_k chi2 (brief, "The target").
PART_KEYS = ("log_like", "log_prior", "log_jacobian", "log_prior_ic", "chi2")
DENSITY_KEYS = PART_KEYS[:4]
# Tolerances of the brief (tests 1-3, 5, 6).
RTOL_PARTS = 1e-9
ATOL_DIFFERENCE = 1e-8
RTOL_DERIVATIVE = 1e-5
RTOL_FIXED_LIKE = 1e-12
# Relative step of the w finite differences (brief, test 3): h = 1e-6 |w|.
W_STEP_FRACTION = 1e-6
# theta_u finite-difference steps scanned, in units of the prior scale of the variable.
THETA_STEPS = tuple(10.0**-e for e in (2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6))
# Width of the chi2 / d_obs check in units of its standard deviation sqrt(2 / d_obs) (test 7).
CHI2_SIGMAS = 5.0
# Seeds of the mock (initial condition, noise) and of the test points.
SEED_IC, SEED_NOISE, SEED_POINTS = 11, 12, 13
# Fixed cosmology of test 6 (brief): ob, ns, ln1010As.
COSMO_FIXED = {"ob": 0.02242, "ns": 0.9665, "ln1010As": 3.047}

logp_value_jit = jax.jit(
    lambda post, data, t, w: logp_canonical(post, data, t, w)[0], static_argnums=0
)
parts_jit = jax.jit(log_density_parts, static_argnums=0)
grad_jit = jax.jit(
    jax.grad(lambda post, data, t, w: logp_canonical(post, data, t, w)[0], argnums=(2, 3)),
    static_argnums=0,
)


# ---------------------------------------------------------------------------------------------
# Reference: parameters
# ---------------------------------------------------------------------------------------------


def prior_scale(prior: Any) -> float:
    """Scale of one unit of theta_u in the variable's natural units (for step sizes / moves)."""
    return prior.sd if isinstance(prior, Normal) else 1.0


def ref_unconstrain(priors: dict, names: tuple[str, ...], values: dict) -> np.ndarray:
    """theta_u of constrained values: logit for Uniform(lo, hi), identity for Normal."""
    theta = []
    for name in names:
        prior, v = priors[name], values[name]
        if isinstance(prior, Uniform):
            theta.append(special.logit((v - prior.lo) / (prior.hi - prior.lo)))
        else:
            theta.append(float(v))
    return np.asarray(theta, dtype=np.float64)


def ref_constrain(priors: dict, names: tuple[str, ...], theta: np.ndarray):
    """(values, log_prior, log_jacobian) of theta_u by the definition (brief items 1 and 5)."""
    values = {n: p.value for n, p in priors.items() if isinstance(p, Fixed)}
    log_prior = 0.0
    log_jac = 0.0
    for name, t in zip(names, np.asarray(theta, dtype=np.float64), strict=True):
        prior = priors[name]
        if isinstance(prior, Uniform):
            width = prior.hi - prior.lo
            value = prior.lo + width * special.expit(t)
            log_jac += math.log(width) + special.log_expit(t) + special.log_expit(-t)
            log_prior += stats.uniform(loc=prior.lo, scale=width).logpdf(value)
        elif isinstance(prior, Normal):
            value = t
            log_prior += stats.norm(loc=prior.mean, scale=prior.sd).logpdf(value)
        else:
            raise AssertionError(f"{name}: sampled with prior {prior}")
        values[name] = float(value)
    values["b1"] = values["Ab1"] / values["A"]
    return values, float(log_prior), float(log_jac)


# ---------------------------------------------------------------------------------------------
# Reference: forward model and likelihood
# ---------------------------------------------------------------------------------------------


def integer_wave_numbers(n: int):
    """(mx, my, mz) integer wave numbers of the rfftn layout (n, n, n//2 + 1)."""
    m1 = np.concatenate([np.arange(0, n // 2), np.arange(-n // 2, 0)])
    mz = np.arange(n // 2 + 1)
    return np.meshgrid(m1, m1, mz, indexing="ij")


def pair_representatives(n: int, box: float, kmax: float) -> tuple[np.ndarray, int]:
    """One integer vector of every pair {m, -m} with |m_i| <= n/2 - 1, 0 < k_f |m| < kmax
    (brute force over the cube), and the number of real degrees of freedom d_obs."""
    kf = 2.0 * math.pi / box
    half = n // 2 - 1
    members, reps = [], []
    for m in product(range(-half, half + 1), repeat=3):
        k = kf * math.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2)
        if not 0.0 < k < kmax:
            continue
        members.append(m)
        # Representative: first nonzero component counted from z is positive.
        if m[2] > 0 or (m[2] == 0 and (m[1] > 0 or (m[1] == 0 and m[0] > 0))):
            reps.append(m)
    assert 2 * len(reps) == len(members)
    # Every pair has two real numbers (Re, Im): d_obs = number of member vectors.
    return np.asarray(reps, dtype=np.int64), len(members)


def direct_modes(field_x: np.ndarray, reps: np.ndarray) -> np.ndarray:
    """F[field]_m = n^-3 sum_x field(x) exp(-2 pi i m.j / n), by a direct sum (no FFT)."""
    n = field_x.shape[0]
    j = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    phase = np.exp(-2j * math.pi * (reps @ j.T) / n)
    return phase @ field_x.reshape(-1) / n**3


@dataclass(frozen=True, eq=False)
class Reference:
    """Everything the reference density needs (built independently of fli)."""

    n: int
    box: float
    kmax: float
    rsd: bool
    priors: dict
    names: tuple[str, ...]  # sampler order (post.pset.names)
    model: Any  # PT_field.LPTForward
    rows_fn: Any  # jitted (delta_L, growth_f) -> (2, n, n, n//2+1) rows
    row_index: dict
    table_fn: Any  # values -> (N, 2) P(k) table
    reps: np.ndarray
    d_obs: int
    observed: np.ndarray | None = None
    d_modes: np.ndarray | None = None

    @property
    def volume(self) -> float:
        return self.box**3


def build_reference(cfg, names: tuple[str, ...], provider: Any = None) -> Reference:
    """The reference of a RunConfig (only its description is read)."""
    n, box = cfg.grid.ng, cfg.data.box
    lpt_cfg = PT_field.LPTConfig(
        boxsize=box,
        ng=n,
        ng_L=cfg.grid.ng_L,
        ng_E=n,
        lpt_order=1,
        bias_order=1,
        rsd=cfg.model.rsd,
        window=2,
        interlace=True,
        operators=("one", "delta"),
        cutoff_shape="cube",
        shift_terms="none",
    )
    model = PT_field.LPTForward(lpt_cfg)
    if cfg.model.rsd:
        rows_fn = jax.jit(lambda lin, f: model.fields(lin, f).data)
    else:
        rows_fn = jax.jit(lambda lin, f: model.fields(lin).data)
    layout = (
        model.fields(jnp.zeros((n, n, n // 2 + 1), jnp.complex128), 0.0).layout
        if cfg.model.rsd
        else model.fields(jnp.zeros((n, n, n // 2 + 1), jnp.complex128)).layout
    )
    row_index = {row.name: i for i, row in enumerate(layout)}
    assert set(row_index) == {"one", "delta"}
    table = np.load(cfg.model.pk_file) if cfg.model.pk == "file" else None
    z = cfg.data.redshift

    def table_fn(v: dict) -> np.ndarray:
        # pk "file": the table as stored; pk "cosmo": the emulator at the cosmology of v.
        if table is not None:
            return table
        cosmo = [v["ob"], v["oc"], v["hubble"], v["ns"], v["ln1010As"], z]
        return np.asarray(provider.pk_lin_table(cosmo))

    reps, d_obs = pair_representatives(n, box, cfg.likelihood.kmax)
    return Reference(
        n=n,
        box=box,
        kmax=cfg.likelihood.kmax,
        rsd=cfg.model.rsd,
        priors={p.name: p.prior for p in cfg.params},
        names=tuple(names),
        model=model,
        rows_fn=rows_fn,
        row_index=row_index,
        table_fn=table_fn,
        reps=reps,
        d_obs=d_obs,
    )


def ref_model_k(ref: Reference, values: dict, w: np.ndarray) -> np.ndarray:
    """The model field m_k, (n, n, n//2 + 1) complex, forward-normalized (brief items 2, 3)."""
    n = ref.n
    g = math.sqrt(2.0 * n**3) * np.fft.rfftn(np.asarray(w, dtype=np.float64), norm="forward")
    g[n // 2, :, :] = 0.0
    g[:, n // 2, :] = 0.0
    g[:, :, n // 2] = 0.0
    table = ref.table_fn(values)
    lin = values["A"] * PT_field.linear_field(ref.model.linear_band, table, jnp.asarray(g)).data
    growth = values["growth_f"] if ref.rsd else None
    rows = np.asarray(ref.rows_fn(lin, growth))
    mx, my, mz = integer_wave_numbers(n)
    m2 = (mx**2 + my**2 + mz**2).astype(np.float64)
    k2 = (2.0 * math.pi / ref.box) ** 2 * m2
    mu2 = np.divide(mz**2, m2, out=np.zeros_like(m2), where=m2 > 0)
    coeff = values["b1"] + (values["c0"] + values["c2"] * mu2 + values["c4"] * mu2**2) * k2
    model_k = rows[ref.row_index["one"]] + coeff * rows[ref.row_index["delta"]]
    model_k[0, 0, 0] = 0.0
    return model_k


def ref_loglike(ref: Reference, model_k: np.ndarray, log_perr: float) -> tuple[float, float]:
    """(ln L, chi2) by the definition (brief item 4); data modes from the direct sum."""
    n = ref.n
    mx, my, mz = ref.reps.T
    r = ref.d_modes - model_k[mx % n, my % n, mz]
    perr = math.exp(log_perr)
    sd = math.sqrt(perr / (2.0 * ref.volume))
    loglike = stats.norm.logpdf(r.real, scale=sd).sum() + stats.norm.logpdf(r.imag, scale=sd).sum()
    chi2 = np.sum(2.0 * np.abs(r) ** 2 * ref.volume / perr)
    return float(loglike), float(chi2)


def ref_parts(ref: Reference, theta: np.ndarray, w: np.ndarray) -> dict:
    """The four parts and chi2 of the reference density at (theta_u, w)."""
    values, log_prior, log_jac = ref_constrain(ref.priors, ref.names, theta)
    model_k = ref_model_k(ref, values, w)
    log_like, chi2 = ref_loglike(ref, model_k, values["log_Perr"])
    log_prior_ic = float(stats.norm.logpdf(np.asarray(w, dtype=np.float64)).sum())
    return {
        "log_like": log_like,
        "log_prior": log_prior,
        "log_jacobian": log_jac,
        "log_prior_ic": log_prior_ic,
        "chi2": chi2,
    }


def ref_total(ref: Reference, theta: np.ndarray, w: np.ndarray) -> float:
    parts = ref_parts(ref, theta, w)
    return sum(parts[k] for k in DENSITY_KEYS)


def with_mock(ref: Reference, truth: dict, w_true: np.ndarray, seed_noise: int) -> Reference:
    """The reference with its data: real-space d(x) = m_true(x) + eps(x), eps ~ N(0, n^3 Perr/V)
    (so that the noise modes have <|eps_m|^2> = Perr / V), and the data modes by direct sum."""
    n = ref.n
    signal = np.fft.irfftn(
        ref_model_k(ref, truth, w_true), s=(n, n, n), axes=(0, 1, 2), norm="forward"
    )
    sigma = math.sqrt(n**3 * math.exp(truth["log_Perr"]) / ref.volume)
    noise = sigma * np.random.default_rng(seed_noise).standard_normal((n, n, n))
    observed = signal + noise
    return Reference(
        **{**ref.__dict__, "observed": observed, "d_modes": direct_modes(observed, ref.reps)}
    )


# ---------------------------------------------------------------------------------------------
# Fixtures and points
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Case:
    post: Any
    data: Any
    ref: Reference
    truth: dict
    w_true: np.ndarray


def truth_values(cfg) -> dict:
    """Truth (TRUTH of fli_testing) with the fixed values of cfg and b1 = Ab1 / A."""
    values = dict(TRUTH)
    values.update({p.name: p.prior.value for p in cfg.params if isinstance(p.prior, Fixed)})
    values["b1"] = values["Ab1"] / values["A"]
    return values


def make_case(cfg, provider: Any = None, *, observed: np.ndarray | None = None) -> Case:
    """Posterior from fli and reference with a mock made here (or given `observed`)."""
    post, arrays = build_posterior(cfg)
    names = tuple(post.pset.names)
    assert len(names) == post.n_theta
    assert set(names) == {p.name for p in cfg.params if not isinstance(p.prior, Fixed)}
    ref = build_reference(cfg, names, provider)
    truth = truth_values(cfg)
    w_true = np.random.default_rng(SEED_IC).standard_normal((ref.n,) * 3)
    if observed is None:
        ref = with_mock(ref, truth, w_true, SEED_NOISE)
    else:
        ref = Reference(
            **{**ref.__dict__, "observed": observed, "d_modes": direct_modes(observed, ref.reps)}
        )
    data = prepare_data(post, arrays, ref.observed)
    return Case(post=post, data=data, ref=ref, truth=truth, w_true=w_true)


@pytest.fixture(scope="module")
def rsd_case() -> Case:
    return make_case(small_config())


@pytest.fixture(scope="module")
def real_case() -> Case:
    return make_case(small_config(rsd=False))


def code_parts(case: Case, theta: np.ndarray, w: np.ndarray) -> dict:
    parts = parts_jit(case.post, case.data, jnp.asarray(theta), jnp.asarray(w))
    return {k: float(parts[k]) for k in PART_KEYS}


def code_total(case: Case, theta: np.ndarray, w: np.ndarray) -> float:
    return float(logp_value_jit(case.post, case.data, jnp.asarray(theta), jnp.asarray(w)))


def moved(case: Case, **changes) -> np.ndarray:
    """theta_u of the truth with some constrained values replaced."""
    return ref_unconstrain(case.ref.priors, case.ref.names, case.truth | changes)


def move_points(case: Case) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The base point and the moves of test 1 (only names the case samples are moved)."""
    names = case.ref.names
    base = moved(case)
    w0 = case.w_true
    single = {
        "log_Perr+1": {"log_Perr": case.truth["log_Perr"] + 1.0},
        "log_Perr-1": {"log_Perr": case.truth["log_Perr"] - 1.0},
        "A": {"A": 1.35},
        "growth_f": {"growth_f": 1.25},
        "Ab1": {"Ab1": 1.9},
        "c0": {"c0": 12.0},
        "c2": {"c2": -14.0},
        "c4": {"c4": 16.0},
    }
    points = [("base", base, w0)]
    for label, change in single.items():
        if all(name in names for name in change):
            points.append((label, moved(case, **change), w0))
    rng = np.random.default_rng(SEED_POINTS)
    for i in range(2):
        points.append((f"w_dir{i}", base, w0 + 0.5 * rng.standard_normal(w0.shape)))
    scales = np.asarray([prior_scale(case.ref.priors[name]) for name in names])
    for i in range(3):
        theta = base + 0.8 * scales * rng.standard_normal(base.shape)
        points.append((f"all{i}", theta, w0 + 0.4 * rng.standard_normal(w0.shape)))
    return points


def assert_parts_match(case: Case, label: str, theta: np.ndarray, w: np.ndarray) -> None:
    got, want = code_parts(case, theta, w), ref_parts(case.ref, theta, w)
    for key in PART_KEYS:
        assert got[key] == pytest.approx(want[key], rel=RTOL_PARTS, abs=0.0), (
            f"{label}: {key} code {got[key]!r} reference {want[key]!r} "
            f"(diff {got[key] - want[key]:.3e})"
        )


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------


def test_each_part_matches_the_reference_at_several_points(rsd_case):
    points = move_points(rsd_case)
    assert len(points) >= 1 + 8 + 3
    for label, theta, w in points:
        assert_parts_match(rsd_case, label, theta, w)


def test_density_differences_match(rsd_case):
    points = move_points(rsd_case)
    _, theta0, w0 = points[0]
    new0, ref0 = code_total(rsd_case, theta0, w0), ref_total(rsd_case.ref, theta0, w0)
    for label, theta, w in points[1:]:
        diff = (code_total(rsd_case, theta, w) - new0) - (ref_total(rsd_case.ref, theta, w) - ref0)
        assert abs(diff) < ATOL_DIFFERENCE, f"{label}: D = {diff:.3e}"


def _fd_theta(ref: Reference, theta, w, i: int, h: float) -> float:
    e = np.zeros_like(theta)
    e[i] = h
    return (ref_total(ref, theta + e, w) - ref_total(ref, theta - e, w)) / (2.0 * h)


def test_directional_derivatives_match_the_reference(rsd_case):
    case = rsd_case
    names = case.ref.names
    points = move_points(case)
    rng = np.random.default_rng(SEED_POINTS + 1)
    for label, theta, w in (points[0], points[-1]):
        g_theta, g_w = grad_jit(case.post, case.data, jnp.asarray(theta), jnp.asarray(w))
        g_theta, g_w = np.asarray(g_theta), np.asarray(g_w)
        for i, name in enumerate(names):
            scale = prior_scale(case.ref.priors[name])
            errors = [
                abs(_fd_theta(case.ref, theta, w, i, h * scale) - g_theta[i]) / abs(g_theta[i])
                for h in THETA_STEPS
            ]
            assert min(errors) < RTOL_DERIVATIVE, (
                f"{label}, theta_u[{name}]: grad {g_theta[i]!r}, best FD rel. error "
                f"{min(errors):.2e}"
            )
        for j in range(2):
            u = rng.standard_normal(w.shape)
            u /= np.linalg.norm(u)
            h = W_STEP_FRACTION * np.linalg.norm(w)
            fd = (ref_total(case.ref, theta, w + h * u) - ref_total(case.ref, theta, w - h * u)) / (
                2.0 * h
            )
            directional = float(np.sum(g_w * u))
            rel = abs(fd - directional) / abs(directional)
            assert rel < RTOL_DERIVATIVE, (
                f"{label}, w direction {j}: grad.u {directional!r}, FD {fd!r}, rel {rel:.2e}"
            )


def test_real_space_model(real_case):
    points = move_points(real_case)
    chosen = [p for p in points if p[0] in ("base", "log_Perr+1", "c2", "all0")]
    assert len(chosen) == 4
    for label, theta, w in chosen:
        assert_parts_match(real_case, label, theta, w)


@pytest.mark.parametrize("name, value", [("log_Perr", 8.37), ("c0", 9.5)])
def test_fixed_and_sampled_parameters_give_the_same_likelihood(rsd_case, name, value):
    sampled_case = rsd_case
    names_all = sampled_case.ref.names
    fixed_cfg = small_config(
        sampled=tuple(n for n in names_all if n != name), params={name: Fixed(value)}
    )
    fixed_case = make_case(fixed_cfg, observed=sampled_case.ref.observed)
    point = sampled_case.truth | {name: value, "Ab1": 1.2, "growth_f": 0.8}
    theta_s = ref_unconstrain(sampled_case.ref.priors, names_all, point)
    theta_f = ref_unconstrain(fixed_case.ref.priors, fixed_case.ref.names, point)
    w = sampled_case.w_true
    got_s = code_parts(sampled_case, theta_s, w)
    got_f = code_parts(fixed_case, theta_f, w)
    assert got_f["log_like"] == pytest.approx(got_s["log_like"], rel=RTOL_FIXED_LIKE, abs=0.0)
    # The reference: the sampled variable carries a normal prior and no Jacobian term.
    prior = sampled_case.ref.priors[name]
    removed_prior = stats.norm(loc=prior.mean, scale=prior.sd).logpdf(value)
    assert got_s["log_prior"] - got_f["log_prior"] == pytest.approx(
        removed_prior, rel=RTOL_FIXED_LIKE, abs=1e-12
    )
    assert got_s["log_jacobian"] - got_f["log_jacobian"] == pytest.approx(0.0, abs=1e-12)
    assert_parts_match(fixed_case, f"fixed {name}", theta_f, w)


@pytest.fixture(scope="module")
def cosmo_case() -> Case:
    from field_level.cosmo_util import Pk_Provider

    provider = Pk_Provider()
    cfg = small_config(pk="cosmo", params={k: Fixed(v) for k, v in COSMO_FIXED.items()})
    return make_case(cfg, provider)


def test_emulator_cosmology(cosmo_case):
    case = cosmo_case
    priors = case.ref.priors
    assert priors["oc"] == Uniform(0.05, 0.255) and priors["hubble"] == Uniform(0.64, 0.82)
    w = case.w_true
    for label, change in (
        ("truth", {}),
        ("oc_hi_h_lo", {"oc": 0.15, "hubble": 0.67}),
        ("oc_lo_h_hi", {"oc": 0.09, "hubble": 0.79, "A": 1.1}),
    ):
        assert_parts_match(case, label, moved(case, **change), w)


def test_likelihood_mode_count(rsd_case):
    case = rsd_case
    # Brute-force count over every FFT index of the output grid.
    n, kf = case.ref.n, 2.0 * math.pi / case.ref.box
    d_obs = 0
    for idx in product(range(n), repeat=3):
        m = [i if i < n // 2 else i - n for i in idx]
        if any(abs(mi) == n // 2 for mi in m):
            continue
        if 0.0 < kf * math.sqrt(sum(mi * mi for mi in m)) < case.ref.kmax:
            d_obs += 1
    assert d_obs == case.ref.d_obs
    theta, w = moved(case), case.w_true
    got = code_parts(case, theta, w)
    assert abs(got["chi2"] / d_obs - 1.0) < CHI2_SIGMAS * math.sqrt(2.0 / d_obs), got["chi2"]
    perr = math.exp(case.truth["log_Perr"])
    norm_term = -(d_obs / 2.0) * math.log(math.pi * perr / case.ref.volume)
    assert got["log_like"] + got["chi2"] / 2.0 == pytest.approx(norm_term, rel=RTOL_PARTS)
