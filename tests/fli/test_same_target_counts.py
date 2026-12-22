"""Independent "same target" check of the real-space likelihoods (gaussian_r, poisson,
gaussian_rate) of the canonical density (design 9.1, row 「同じ目標」).

The reference is built from the definition, not from `fli`: its own theta_u -> value map
(logit / identity), its own white noise -> Fourier mode convention (numpy rfftn), the counterterm
factor from integer wave numbers applied with numpy FFTs on every mode of the n^3 grid (Nyquist
planes included), and scipy.stats for every log density / pmf.  PT_field (not under test) gives
the linear field and the painted real-space operator rows (one CIC pass, no deconvolution, no
interlacing).  From fli only the config dataclasses, `build_posterior`, `prepare_data`,
`log_density_parts` and `logp_canonical` are used; `fli_testing` only builds configurations
(`count_config`, which calls `small_config`).  The mock data are drawn here.

Definition (n = ng = ng_E, V = box^3, k_f = 2 pi / box):
    g        = sqrt(2 n^3) rfftn(w, norm="forward"), zero on the Nyquist planes
    delta_L  = A sqrt(P(k) / (2 V)) g on the cube |m_i| <= n/2 - 1, m != 0
    rho(x)   = one(x) + b1 delta_row(x) + C(x),   b1 = Ab1 / A,
    C        = IFFT[(c0 + c2 mu^2 + c4 mu^4) k^2 FFT[delta_row]] on all modes
    N        = (V / n^3) exp(-log_Perr) | exp(log_mean_count) | mean_count,
    rate     = max(N rho, floor)
    poisson        ln L = sum_x log Poisson(d(x); rate(x))
    gaussian_rate  ln L = sum_x logN(d(x); rate(x), rate(x))
    gaussian_r     ln L = sum_x logN(d(x) - mean(d); rho(x) - 1, Perr n^3 / V)
"""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import math
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import PT_field
import pytest
from fli_testing import count_config
from scipy import special, stats

from fli.config import Fixed, Normal, Uniform
from fli.posterior import build_posterior, log_density_parts, logp_canonical, prepare_data

DENSITY_KEYS = ("log_like", "log_prior", "log_jacobian", "log_prior_ic")
# Tolerances of the brief.
RTOL_PARTS = 1e-9
ATOL_DIFFERENCE = 1e-8
RTOL_DERIVATIVE = 1e-5
# Relative step of the w finite differences (brief, test 6): h = 1e-6 |w|.
W_STEP_FRACTION = 1e-6
# theta_u finite-difference steps scanned, in units of the prior scale of the variable.
THETA_STEPS = tuple(10.0**-e for e in (2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6))
# Seeds: initial condition, data noise / Poisson draw, test points.
SEED_IC, SEED_DATA, SEED_POINTS = 21, 22, 23
# Target mean counts per cell of the two count mocks (brief, test 1).
MEAN_COUNT_HIGH, MEAN_COUNT_LOW = 100.0, 3.0
# Constant offset added to the gaussian_r data so that its mean subtraction matters (brief).
GAUSSIAN_R_OFFSET = 0.3
# Percentile of the base-point rate at which test 4 puts the floor (brief: 20th-40th).
FLOOR_PERCENTILE = 30.0
# Truth of the sampled variables (the count corpus values: A = 1, Ab1 = 0.5, counterterms 0).
TRUTH = {"A": 1.0, "Ab1": 0.5, "c0": 0.0, "c2": 0.0, "c4": 0.0, "growth_f": 0.7175181128407132}
# Counterterm value of test 8 (a point with c0 != 0).
C0_NYQUIST_TEST = 10.0
# Priors of the noise parametrizations of test 5.
LOG_MEAN_COUNT_PRIOR = Normal(math.log(MEAN_COUNT_HIGH), 1.0)
MEAN_COUNT_PRIOR = Uniform(20.0, 300.0)
# Priors of the redshift-space case (test 7), those of the production K-lin file.
RSD_PRIORS = {"growth_f": Uniform(0.0, 2.0), "c2": Normal(0.0, 20.0), "c4": Normal(0.0, 20.0)}

_logp = lambda post, data, t, w: logp_canonical(post, data, t, w)[0]  # noqa: E731
logp_jit = jax.jit(_logp, static_argnums=0)
parts_jit = jax.jit(log_density_parts, static_argnums=0)
grad_jit = jax.jit(jax.grad(_logp, argnums=(2, 3)), static_argnums=0)


# ---------------------------------------------------------------------------------------------
# Reference: parameters (brief item 1)
# ---------------------------------------------------------------------------------------------


def prior_scale(prior: Any) -> float:
    """Scale of one unit of theta_u in the variable's natural units (step sizes, moves)."""
    return prior.sd if isinstance(prior, Normal) else 1.0


def ref_unconstrain(priors: dict, names: tuple[str, ...], values: dict) -> np.ndarray:
    """theta_u of constrained values: logit for Uniform(lo, hi), identity for Normal."""
    out = []
    for name in names:
        prior, v = priors[name], values[name]
        if isinstance(prior, Uniform):
            out.append(special.logit((v - prior.lo) / (prior.hi - prior.lo)))
        else:
            out.append(float(v))
    return np.asarray(out, dtype=np.float64)


def ref_constrain(priors: dict, names: tuple[str, ...], theta: np.ndarray):
    """(values, log_prior, log_jacobian) of theta_u by the definition."""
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
# Reference: model density and likelihoods (brief items 2, 3)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Reference:
    """Everything the reference density needs (built independently of fli)."""

    n: int
    box: float
    kind: str
    rsd: bool
    floor: float
    priors: dict
    names: tuple[str, ...]  # sampler order (post.pset.names)
    model: Any  # PT_field.LPTForward
    rows_fn: Any  # jitted (delta_L, growth_f) -> (2, n, n, n) real rows
    row_index: dict
    table: np.ndarray
    observed: np.ndarray | None = None

    @property
    def volume(self) -> float:
        return self.box**3

    @property
    def cell_volume(self) -> float:
        return self.volume / self.n**3


def build_reference(cfg, names: tuple[str, ...]) -> Reference:
    """The reference of a RunConfig (only its description is read)."""
    n, box = cfg.grid.ng, cfg.data.box
    rsd = cfg.model.rsd
    lpt_cfg = PT_field.LPTConfig(
        boxsize=box,
        ng=n,
        ng_L=cfg.grid.ng_L,
        ng_E=n,
        lpt_order=1,
        bias_order=1,
        rsd=rsd,
        window=2,
        interlace=False,
        operators=("one", "delta"),
        cutoff_shape="cube",
        shift_terms="none",
    )
    model = PT_field.LPTForward(lpt_cfg)

    def rows(lin, growth_f):
        state = model.prepare(lin, growth_f if rsd else None)
        return PT_field.fields(state, output="r")

    zero = jnp.zeros((n, n, n // 2 + 1), jnp.complex128)
    layout = rows(zero, 0.0).layout
    row_index = {row.name: i for i, row in enumerate(layout)}
    assert set(row_index) == {"one", "delta"}
    return Reference(
        n=n,
        box=box,
        kind=cfg.likelihood.kind,
        rsd=rsd,
        floor=cfg.likelihood.rate_floor,
        priors={p.name: p.prior for p in cfg.params},
        names=tuple(names),
        model=model,
        rows_fn=jax.jit(lambda lin, f: rows(lin, f).data),
        row_index=row_index,
        table=np.load(cfg.model.pk_file),
    )


def counterterm_factor(n: int, box: float, values: dict, *, nyquist: bool = True) -> np.ndarray:
    """(c0 + c2 mu^2 + c4 mu^4) k^2 on the rfftn layout (n, n, n//2 + 1), m in the fftfreq
    convention; nyquist=False zeroes the Nyquist planes (only for the negative check of test 8)."""
    m1 = np.fft.fftfreq(n) * n
    mz1 = np.fft.rfftfreq(n) * n
    mx, my, mz = np.meshgrid(m1, m1, mz1, indexing="ij")
    m2 = mx**2 + my**2 + mz**2
    k2 = (2.0 * math.pi / box) ** 2 * m2
    mu2 = np.divide(mz**2, m2, out=np.zeros_like(m2), where=m2 > 0)
    c = values.get
    factor = (c("c0", 0.0) + c("c2", 0.0) * mu2 + c("c4", 0.0) * mu2**2) * k2
    if not nyquist:
        half = n // 2
        factor[(np.abs(mx) == half) | (np.abs(my) == half) | (mz == half)] = 0.0
    return factor


def ref_rho(ref: Reference, values: dict, w: np.ndarray, *, nyquist: bool = True) -> np.ndarray:
    """rho(x), (n, n, n) real, mean 1 (brief item 2)."""
    n = ref.n
    g = math.sqrt(2.0 * n**3) * np.fft.rfftn(np.asarray(w, dtype=np.float64), norm="forward")
    g[n // 2, :, :] = 0.0
    g[:, n // 2, :] = 0.0
    g[:, :, n // 2] = 0.0
    lin = values["A"] * PT_field.linear_field(ref.model.linear_band, ref.table, jnp.asarray(g)).data
    rows = np.asarray(ref.rows_fn(lin, values["growth_f"] if ref.rsd else 0.0))
    one, delta = rows[ref.row_index["one"]], rows[ref.row_index["delta"]]
    factor = counterterm_factor(n, ref.box, values, nyquist=nyquist)
    axes = (0, 1, 2)
    counter = np.fft.irfftn(np.fft.rfftn(delta, axes=axes) * factor, s=(n, n, n), axes=axes)
    return one + values["b1"] * delta + counter


def mean_count(ref: Reference, values: dict) -> float:
    """N, counts per cell, of the noise parameter the configuration has."""
    if "log_mean_count" in ref.priors:
        return math.exp(values["log_mean_count"])
    if "mean_count" in ref.priors:
        return values["mean_count"]
    return ref.cell_volume * math.exp(-values["log_Perr"])


def ref_loglike(ref: Reference, values: dict, rho: np.ndarray, d: np.ndarray) -> dict:
    """ln L and the aux entries of the likelihood kind (brief item 3)."""
    if ref.kind == "gaussian_r":
        var = math.exp(values["log_Perr"]) * ref.n**3 / ref.volume
        res = (d - d.mean()) - (rho - 1.0)
        return {
            "log_like": float(stats.norm.logpdf(res, scale=math.sqrt(var)).sum()),
            "chi2": float(np.sum(res**2) / var),
        }
    n_rho = mean_count(ref, values) * rho
    rate = np.maximum(n_rho, ref.floor)
    if ref.kind == "poisson":
        log_like = stats.poisson.logpmf(d, rate).sum()
    elif ref.kind == "gaussian_rate":
        log_like = stats.norm.logpdf(d, loc=rate, scale=np.sqrt(rate)).sum()
    else:
        raise AssertionError(ref.kind)
    return {"log_like": float(log_like), "rate_floor_fraction": float(np.mean(rate <= ref.floor))}


def ref_parts(ref: Reference, theta: np.ndarray, w: np.ndarray, *, nyquist: bool = True) -> dict:
    """The four parts and the aux entries of the reference density at (theta_u, w)."""
    values, log_prior, log_jac = ref_constrain(ref.priors, ref.names, theta)
    rho = ref_rho(ref, values, w, nyquist=nyquist)
    out = ref_loglike(ref, values, rho, ref.observed)
    out |= {
        "log_prior": log_prior,
        "log_jacobian": log_jac,
        "log_prior_ic": float(stats.norm.logpdf(np.asarray(w, dtype=np.float64)).sum()),
    }
    return out


def ref_total(ref: Reference, theta: np.ndarray, w: np.ndarray) -> float:
    parts = ref_parts(ref, theta, w)
    return sum(parts[k] for k in DENSITY_KEYS)


def ref_rate(ref: Reference, truth: dict, w: np.ndarray) -> np.ndarray:
    return np.maximum(mean_count(ref, truth) * ref_rho(ref, truth, w), ref.floor)


def make_observed(ref: Reference, truth: dict, w_true: np.ndarray, seed: int) -> np.ndarray:
    """Mock data drawn here: Poisson counts of the reference rate (count kinds), or the
    reference delta_model plus N(0, Perr n^3 / V) noise plus GAUSSIAN_R_OFFSET (gaussian_r)."""
    rng = np.random.default_rng(seed)
    if ref.kind == "gaussian_r":
        sd = math.sqrt(math.exp(truth["log_Perr"]) * ref.n**3 / ref.volume)
        delta = ref_rho(ref, truth, w_true) - 1.0
        return delta + sd * rng.standard_normal(delta.shape) + GAUSSIAN_R_OFFSET
    return rng.poisson(ref_rate(ref, truth, w_true)).astype(np.float64)


# ---------------------------------------------------------------------------------------------
# Cases and points
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Case:
    post: Any
    data: Any
    ref: Reference
    truth: dict
    w_true: np.ndarray


def log_perr_of_count(box: float, n: int, count: float) -> float:
    """log_Perr with (V / n^3) exp(-log_Perr) = count."""
    return math.log(box**3 / n**3 / count)


def make_case(cfg, truth: dict, observed: np.ndarray | None = None) -> Case:
    """Posterior from fli and the reference with a mock drawn here (or the given data)."""
    post, arrays = build_posterior(cfg)
    names = tuple(post.pset.names)
    assert len(names) == post.n_theta
    assert set(names) == {p.name for p in cfg.params if not isinstance(p.prior, Fixed)}
    ref = build_reference(cfg, names)
    fixed = {p.name: p.prior.value for p in cfg.params if isinstance(p.prior, Fixed)}
    truth = dict(truth) | fixed
    truth["b1"] = truth["Ab1"] / truth["A"]
    w_true = np.random.default_rng(SEED_IC).standard_normal((ref.n,) * 3)
    if observed is None:
        observed = make_observed(ref, truth, w_true, SEED_DATA)
    ref = replace(ref, observed=observed)
    data = prepare_data(post, arrays, observed)
    return Case(post=post, data=data, ref=ref, truth=truth, w_true=w_true)


def count_case(kind: str, count: float, **kw) -> Case:
    """A count_config case with the log_Perr prior centred on the target mean count."""
    cfg0 = count_config(kind=kind)
    lp = log_perr_of_count(cfg0.data.box, cfg0.grid.ng, count)
    params = {"log_Perr": Normal(lp, 1.0)} | kw.pop("params", {})
    cfg = count_config(kind=kind, params=params, **kw)
    return make_case(
        cfg, TRUTH | {"log_Perr": lp, "log_mean_count": math.log(count)} | {"mean_count": count}
    )


@pytest.fixture(scope="module")
def cases() -> dict:
    """Lazily built cases, shared by the tests of the module."""
    store: dict = {}

    def get(key: str) -> Case:
        if key not in store:
            store[key] = _BUILDERS[key]()
        return store[key]

    return get


_BUILDERS = {
    "poisson100": lambda: count_case("poisson", MEAN_COUNT_HIGH),
    "poisson3": lambda: count_case("poisson", MEAN_COUNT_LOW),
    "gaussian_rate100": lambda: count_case("gaussian_rate", MEAN_COUNT_HIGH),
    "gaussian_rate3": lambda: count_case("gaussian_rate", MEAN_COUNT_LOW),
    "gaussian_r": lambda: make_case(
        count_config(kind="gaussian_r"),
        TRUTH | {"log_Perr": {p.name: p.prior for p in count_config().params}["log_Perr"].mean},
    ),
    "log_mean_count": lambda: count_case(
        "poisson",
        MEAN_COUNT_HIGH,
        params={"log_Perr": None, "log_mean_count": LOG_MEAN_COUNT_PRIOR},
    ),
    "mean_count": lambda: count_case(
        "poisson", MEAN_COUNT_HIGH, params={"log_Perr": None, "mean_count": MEAN_COUNT_PRIOR}
    ),
    "poisson_rsd": lambda: count_case(
        "poisson", MEAN_COUNT_HIGH, params=RSD_PRIORS, model={"rsd": True}
    ),
}


def code_parts(case: Case, theta: np.ndarray, w: np.ndarray) -> dict:
    parts = parts_jit(case.post, case.data, jnp.asarray(theta), jnp.asarray(w))
    return {k: float(v) for k, v in parts.items()}


def code_total(case: Case, theta: np.ndarray, w: np.ndarray) -> float:
    return float(logp_jit(case.post, case.data, jnp.asarray(theta), jnp.asarray(w)))


def moved(case: Case, **changes) -> np.ndarray:
    return ref_unconstrain(case.ref.priors, case.ref.names, case.truth | changes)


# Single moves (constrained values) of the points; only names a case samples are used.
SINGLE_MOVES = {
    "A": {"A": 1.3},
    "Ab1": {"Ab1": 1.2},
    "c0": {"c0": 8.0},
    "c2": {"c2": -8.0},
    "c4": {"c4": 8.0},
    "growth_f": {"growth_f": 1.1},
}


def move_points(case: Case) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Base point, every sampled parameter moved alone, w along two random directions, and 3
    points moving everything (brief, test 1)."""
    names, truth = case.ref.names, case.truth
    base, w0 = moved(case), case.w_true
    points = [("base", base, w0)]
    for name in names:
        if name in SINGLE_MOVES:
            change = SINGLE_MOVES[name]
        elif name == "mean_count":
            change = {name: 1.5 * truth[name]}
        else:  # log_Perr, log_mean_count: N changes by a factor e
            change = {name: truth[name] + 1.0}
        points.append((name, moved(case, **change), w0))
    rng = np.random.default_rng(SEED_POINTS)
    for i in range(2):
        points.append((f"w_dir{i}", base, w0 + 0.5 * rng.standard_normal(w0.shape)))
    scales = np.asarray([prior_scale(case.ref.priors[name]) for name in names])
    for i in range(3):
        theta = base + 0.4 * scales * rng.standard_normal(base.shape)
        points.append((f"all{i}", theta, w0 + 0.3 * rng.standard_normal(w0.shape)))
    return points


def assert_parts_match(case: Case, label: str, theta: np.ndarray, w: np.ndarray) -> None:
    got, want = code_parts(case, theta, w), ref_parts(case.ref, theta, w)
    assert set(want) <= set(got), (sorted(got), sorted(want))
    for key, value in want.items():
        assert got[key] == pytest.approx(value, rel=RTOL_PARTS, abs=0.0), (
            f"{case.ref.kind} {label}: {key} code {got[key]!r} reference {value!r} "
            f"(diff {got[key] - value:.3e})"
        )


# ---------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["poisson100", "poisson3", "gaussian_rate100", "gaussian_rate3"])
def test_count_density_parts_match_the_reference(cases, key):
    case = cases(key)
    if key.endswith("3"):
        assert np.any(case.ref.observed == 0.0), "the low-count mock must have empty cells"
    points = move_points(case)
    assert len(points) >= 1 + 8
    for label, theta, w in points:
        assert_parts_match(case, label, theta, w)


def test_gaussian_r_parts_match_the_reference(cases):
    case = cases("gaussian_r")
    for label, theta, w in move_points(case):
        assert_parts_match(case, label, theta, w)


@pytest.mark.parametrize("key", ["poisson3", "gaussian_rate100", "gaussian_r"])
def test_density_differences_match(cases, key):
    case = cases(key)
    points = move_points(case)
    _, theta0, w0 = points[0]
    new0, ref0 = code_total(case, theta0, w0), ref_total(case.ref, theta0, w0)
    for label, theta, w in points[1:]:
        # A cell at the floor makes gaussian_rate's ln L ~ -d^2 / (2 floor) ~ -1e10, where an
        # absolute 1e-8 is below float64 resolution (eps |l| ~ 6e-6); such points are checked
        # relative to 1e-9 by the parts tests and are skipped here.
        if ref_parts(case.ref, theta, w).get("rate_floor_fraction", 0.0) > 0.0:
            continue
        diff = (code_total(case, theta, w) - new0) - (ref_total(case.ref, theta, w) - ref0)
        assert abs(diff) < ATOL_DIFFERENCE, f"{key} {label}: D = {diff:.3e}"


@pytest.mark.parametrize("kind", ["poisson", "gaussian_rate"])
def test_rate_floor_binds_as_in_the_definition(cases, kind):
    base_case = cases(f"{kind}3")
    theta, w = moved(base_case), base_case.w_true
    assert code_parts(base_case, theta, w)["rate_floor_fraction"] == 0.0
    values, _, _ = ref_constrain(base_case.ref.priors, base_case.ref.names, theta)
    n_rho = mean_count(base_case.ref, values) * ref_rho(base_case.ref, values, w)
    floor = float(np.percentile(n_rho, FLOOR_PERCENTILE))
    lp = base_case.truth["log_Perr"]
    cfg = count_config(kind=kind, rate_floor=floor, params={"log_Perr": Normal(lp, 1.0)})
    case = make_case(cfg, base_case.truth, observed=base_case.ref.observed)
    got, want = code_parts(case, theta, w), ref_parts(case.ref, theta, w)
    assert 0.2 <= want["rate_floor_fraction"] <= 0.4
    for key in ("log_like", "rate_floor_fraction"):
        assert got[key] == pytest.approx(want[key], rel=RTOL_PARTS, abs=0.0), (key, got, want)


@pytest.mark.parametrize("key", ["log_mean_count", "mean_count"])
def test_mean_count_parametrizations(cases, key):
    case = cases(key)
    assert key in case.ref.names and "log_Perr" not in case.ref.priors
    for label, theta, w in move_points(case):
        assert_parts_match(case, label, theta, w)


def _fd_theta(ref: Reference, theta, w, i: int, h: float) -> float:
    e = np.zeros_like(theta)
    e[i] = h
    return (ref_total(ref, theta + e, w) - ref_total(ref, theta - e, w)) / (2.0 * h)


def test_directional_derivatives_match_the_reference(cases):
    case = cases("poisson100")
    names = case.ref.names
    points = move_points(case)
    rng = np.random.default_rng(SEED_POINTS + 1)
    for label, theta, w in (points[0], points[-1]):
        assert ref_parts(case.ref, theta, w)["rate_floor_fraction"] == 0.0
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


def test_redshift_space_count_model(cases):
    case = cases("poisson_rsd")
    assert {"growth_f", "c0", "c2", "c4"} <= set(case.ref.names)
    points = move_points(case)
    chosen = [p for p in points if p[0] in ("base", "growth_f", "c2", "all0")]
    assert len(chosen) == 4
    for label, theta, w in chosen:
        assert_parts_match(case, label, theta, w)


def test_real_space_counterterm_includes_the_nyquist_planes(cases):
    case = cases("poisson100")
    theta, w = moved(case, c0=C0_NYQUIST_TEST), case.w_true
    got = code_parts(case, theta, w)["log_like"]
    full = ref_parts(case.ref, theta, w)["log_like"]
    masked = ref_parts(case.ref, theta, w, nyquist=False)["log_like"]
    assert got == pytest.approx(full, rel=RTOL_PARTS, abs=0.0)
    assert abs(masked - got) > 1e3 * RTOL_PARTS * abs(got), (got, masked)
