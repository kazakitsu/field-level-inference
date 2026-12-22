"""Shared helpers of the fli tests: a small K-lin configuration and its mock data.

The configuration is built from the dataclasses (not from a file).  Its priors are those of the
production K-lin params file (scripts/slurm/gaussian_mocks/params_1lpt_matter_rsd_lin_d512_s1995_
ng128_k0.1_k_space_b1_0_0_logPerr_free_chain0_restart0.dat); the grid is small.

Default small configuration: ng = ng_E = 8, ng_L = 12, box = 1000 Mpc/h (k_f = 6.28e-3 h/Mpc,
output Nyquist 2.51e-2 h/Mpc), kmax = 0.03 h/Mpc.  kmax lies above the largest |k| of the cube
|m_i| <= 3 except its 8 corners (|m|^2 = 27), so the gaussian_k mode set holds every non-DC,
non-Nyquist mode but those: d_obs = 7^3 - 1 - 8 = 334 real degrees of freedom.
"""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import dataclasses
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from fli import forward, params
from fli.config import (
    DataConfig,
    Fixed,
    GridConfig,
    LikelihoodConfig,
    ModelConfig,
    Normal,
    OutputConfig,
    ParamConfig,
    RunConfig,
    Uniform,
)
from fli.ic import hermitize_kz0
from fli.posterior import PosteriorData, parameter_values

DATA_DIR = Path(__file__).resolve().parent / "data"
# Emulator table (Pk_Provider) at the fiducial cosmology (fli.params.COSMO_DEFAULTS), z = 0.5.
PK_FILE = DATA_DIR / "pk_fiducial_z0.5.npy"
REDSHIFT = 0.5

# Priors of the production K-lin file, in its order.
PRODUCTION_PRIORS = {
    "A": Uniform(0.5, 1.5),
    "oc": Uniform(0.05, 0.255),
    "hubble": Uniform(0.64, 0.82),
    "growth_f": Uniform(0.0, 2.0),
    "Ab1": Uniform(0.0, 4.0),
    "c0": Normal(0.0, 20.0),
    "c2": Normal(0.0, 20.0),
    "c4": Normal(0.0, 20.0),
    "log_Perr": Normal(8.0, 1.0),
}
# Truth of the production mocks (its init values); growth_f = growth_f_fitting(0.5, Omega_m).
TRUTH = {
    "A": 1.0,
    "oc": 0.11933,
    "hubble": 0.73,
    "growth_f": 0.7175181128407132,
    "Ab1": 1.0,
    "c0": 0.0,
    "c2": 0.0,
    "c4": 0.0,
    "log_Perr": 8.0,
    # K-quad (kquad_config): scaled second-order bias of the K-quad mocks (slice 4a brief)
    "A2b2": -0.5,
    "A2bG2": -0.5,
}
# Priors of the second-order scaled bias pairs of K-quad (slice 4a brief).
KQUAD_PRIORS = {"A2b2": Normal(0.0, 2.0), "A2bG2": Normal(0.0, 2.0)}
_COSMO_ONLY = ("oc", "hubble")
_BLOCKS = ("data", "grid", "model", "likelihood", "ic", "init", "sampler", "output", "numerics")


def klin_names(*, rsd: bool = True, pk: str = "file") -> tuple[str, ...]:
    """Names of the K-lin parameters that apply to the model (production order)."""
    return tuple(
        name
        for name in PRODUCTION_PRIORS
        if (pk == "cosmo" or name not in _COSMO_ONLY) and (rsd or name != "growth_f")
    )


def small_config(
    *,
    ng: int = 8,
    box: float = 1000.0,
    kmax: float = 0.03,
    rsd: bool = True,
    pk: str = "file",
    sampled: tuple[str, ...] | None = None,
    **overrides,
) -> RunConfig:
    """A K-lin RunConfig built from dataclasses (not from a file): ng_L = 3 ng / 2, ng_E = ng,
    pk_file = tests/fli/data/pk_fiducial_z0.5.npy, priors of the production K-lin file.

    sampled: names that get their production prior (default: every K-lin name of the model,
    i.e. 7 with pk "file", 9 with pk "cosmo"); the other K-lin names are fixed at TRUTH.
    overrides: a block name ("model", "likelihood", "ic", "numerics", ...) -> dict of fields
    replaced in that block (dataclasses.replace), or "params" -> {name: Prior or None}
    (replace or add a parameter; None removes it).
    """
    names = klin_names(rsd=rsd, pk=pk)
    sampled = names if sampled is None else tuple(sampled)
    param_map = {
        name: PRODUCTION_PRIORS[name] if name in sampled else Fixed(TRUTH[name]) for name in names
    }
    for name, prior in overrides.pop("params", {}).items():
        if prior is None:
            param_map.pop(name, None)
        else:
            param_map[name] = prior
    blocks = {
        "data": DataConfig(file="unused_mock.npy", box=box, redshift=REDSHIFT),
        "grid": GridConfig(ng=ng, ng_L=3 * ng // 2, ng_E=ng),
        "model": ModelConfig(
            pk=pk,
            pk_file=str(PK_FILE) if pk == "file" else None,
            rsd=rsd,
            bias_order=1,
            name="1lpt_matter_rsd_lin_c0_c2_c4" if rsd else "1lpt_matter_lin_c0_c2_c4",
        ),
        "likelihood": LikelihoodConfig("gaussian_k", kmax=kmax),
        "output": OutputConfig(run_dir="unused_run_dir"),
    }
    for block, fields in overrides.items():
        if block not in _BLOCKS:
            raise TypeError(f"small_config: unknown override {block!r}")
        if isinstance(fields, Mapping):
            base = blocks.get(block) or RunConfig.__dataclass_fields__[block].default_factory()
            fields = dataclasses.replace(base, **fields)
        blocks[block] = fields
    params_t = tuple(ParamConfig(name, prior=prior) for name, prior in param_map.items())
    return RunConfig(params=params_t, **blocks)


def kquad_config(*, sampled: tuple[str, ...] | None = None, **overrides) -> RunConfig:
    """A K-quad RunConfig: `small_config` with model.bias_order = 2 and the pairs A2b2, A2bG2
    (KQUAD_PRIORS when sampled, else fixed at TRUTH).

    sampled: names with their prior (default: every K-lin name of the model plus A2b2, A2bG2).
    overrides: as in `small_config`; a "model" override must be a dict (merged into the K-quad
    model fields), "params" entries take precedence over the K-quad defaults.
    """
    quad = tuple(KQUAD_PRIORS)
    params_q = {
        name: KQUAD_PRIORS[name] if sampled is None or name in sampled else Fixed(TRUTH[name])
        for name in quad
    }
    params_q.update(overrides.pop("params", {}))
    rsd = overrides.get("rsd", True)
    label = "1lpt_matter_rsd_quad_c0_c2_c4" if rsd else "1lpt_matter_quad_c0_c2_c4"
    model = {"bias_order": 2, "name": label} | dict(overrides.pop("model", {}))
    lin_sampled = None if sampled is None else tuple(n for n in sampled if n not in quad)
    return small_config(sampled=lin_sampled, model=model, params=params_q, **overrides)


# Count configuration (count_config): the legacy Poisson file of mean count 1000,
# scripts/slurm/poisson_mocks/params_1lpt_matter_lin_poisson_mean1000_s1995_ng128_k64_r_space_
# b0.5_0_0_logPerr_free_chain0_restart0.dat (model 1lpt_matter_lin_c0, poisson_rate_floor 1e-8,
# lpt_assigned_field 1): A U(0.5, 1.5), Ab1 U(0, 4) (truth 0.5), c0 N(0, 20),
# log_Perr N(3.4183028495650944, 1) with N = cell_volume exp(-log_Perr) = 1000 at its cell of
# (2000 / 64)^3 (Mpc/h)^3.  COUNT_BOX keeps that cell at ng_E = 8.
COUNT_LOG_PERR = 3.4183028495650944
COUNT_PRIORS = {
    "A": Uniform(0.5, 1.5),
    "Ab1": Uniform(0.0, 4.0),
    "c0": Normal(0.0, 20.0),
    "log_Perr": Normal(COUNT_LOG_PERR, 1.0),
}
COUNT_TRUTH = TRUTH | {"Ab1": 0.5, "log_Perr": COUNT_LOG_PERR}
COUNT_RATE_FLOOR = 1.0e-8
COUNT_BOX = 250.0


def count_config(
    *,
    kind: str = "poisson",
    ng: int = 8,
    box: float = COUNT_BOX,
    rate_floor: float = COUNT_RATE_FLOOR,
    sampled: tuple[str, ...] | None = None,
    **overrides,
) -> RunConfig:
    """A K-lin real-space configuration on the assigned field (rsd false, ng_E = ng_max = ng):
    likelihood `kind` (poisson, gaussian_rate or gaussian_r), the priors of the corpus count
    file above (COUNT_PRIORS; sampled by default, else fixed at COUNT_TRUTH), c2 = c4 absent.
    overrides: as in `small_config` ("params" entries take precedence)."""
    sampled = tuple(COUNT_PRIORS) if sampled is None else tuple(sampled)
    params_c = {
        name: prior if name in sampled else Fixed(COUNT_TRUTH[name])
        for name, prior in COUNT_PRIORS.items()
    }
    params_c |= {"c2": None, "c4": None}
    params_c.update(overrides.pop("params", {}))
    lik = LikelihoodConfig(kind, ng_max=ng, rate_floor=rate_floor, assigned_field=True)
    return small_config(
        ng=ng,
        box=box,
        rsd=False,
        sampled=(),
        params=params_c,
        likelihood=overrides.pop("likelihood", lik),
        **overrides,
    )


def make_mock(
    post, cosmo_arrays, truth: Mapping[str, float], *, seed_ic: int, seed_noise: int
) -> dict:
    """Mock data of a posterior: the model at the truth plus Gaussian noise of power Perr.

    Returns w_true (ng, ng, ng) float64; theta_u_true (n_theta,); model_true_k and noise_k,
    complex (ng_E, ng_E, ng_E // 2 + 1); data_k = model_true_k + noise_k with an exactly
    Hermitian m_z = 0 plane.  The noise has <|noise_k|^2> = Perr / V, Perr = exp(log_Perr).
    """
    n, n_e = post.ng, post.cfg.grid.ng_E
    w_true = np.random.default_rng(seed_ic).standard_normal((n, n, n))
    theta_u_true = params.unconstrain(post.pset, {name: truth[name] for name in post.pset.names})
    data = PosteriorData(like=None, cosmo=cosmo_arrays)
    values, pk_table, _, _ = parameter_values(post, data, theta_u_true)
    model_true_k = np.asarray(
        forward.model_field_k(
            post.model, post.cfg.model, post.pset.damping, pk_table, values, w_true
        )
    )
    perr = math.exp(float(values["log_Perr"]))
    white = np.random.default_rng(seed_noise).standard_normal((n_e, n_e, n_e))
    noise_k = np.fft.rfftn(white, norm="forward") * math.sqrt(n_e**3 * perr / post.table.volume)
    return {
        "w_true": w_true,
        "theta_u_true": theta_u_true,
        "model_true_k": model_true_k,
        "noise_k": noise_k,
        "data_k": hermitize_kz0(model_true_k + noise_k),
    }
