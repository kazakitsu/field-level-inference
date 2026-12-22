"""Run configuration of fli: typed, frozen settings of a run.

Design: notes/refactor_design_ja.md 4.1 (blocks), 6.2 (model_hash / run_hash).  Every dataclass
validates itself at construction and raises `ConfigError` naming the key, the value and the fix.
Which parameters a model actually uses is decided by `fli.params`, not here.

The configuration file is TOML: `fli.config_toml.from_toml` and `to_toml`.  This module offers
`load(path)` on top, and the hashes.

Hashes of a RunConfig (design 6.2): model_hash and run_hash.

model_hash covers what defines the posterior (no file paths, init, sampler, output or numerics);
run_hash adds what defines the sampler coordinates, the numerics and the thinning.  File contents
and library versions enter through the caller's `fingerprints`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from fli.errors import ConfigError, UnsupportedError

# fmt: off
__all__ = ["ConfigError", "UnsupportedError", "Uniform", "Normal", "Fixed", "Prior", "ParamConfig",
    "DataConfig", "GridConfig", "ModelConfig", "LikelihoodConfig", "ICConfig", "InitConfig",
    "SamplerConfig", "OutputConfig", "NumericsConfig", "RunConfig", "UNIFORM_FAMILY",
    "NORMAL_FAMILY", "FIXED_ONLY", "KNOWN_PARAMS", "PLAIN_BIAS_NAMES", "load",
    "RUN_HASH_SAMPLER_FIELDS", "model_payload", "run_payload", "model_hash", "run_hash",
    "file_sha256"]
# fmt: on

# Parameter names grouped by the prior family of the legacy model (field_level/inference.py:
# draw_uniform_or_fix, sample_uniform_deterministic_or_fix, draw_positive_or_fix -> uniform;
# draw_normal_or_fix and the noise sites -> normal); together they make KNOWN_PARAMS.
UNIFORM_FAMILY = ("A", "sigma8", "oc", "hubble", "ob", "ns", "growth_f", "Ab1", "b1", "mean_count")
# fmt: off
NORMAL_FAMILY = ("A2b2", "b2", "A2bG2", "bG2", "A3b3", "b3", "A3bdG2", "bdG2", "A3bG3", "bG3",
    "A3bGamma3", "bGamma3", "c0", "c2", "c4", "Sigma2", "Sigma2_mu2", "Sigma2_mu4", "log_Perr",
    "log_Peded", "log_mean_count")
# fmt: on
FIXED_ONLY = ("ln1010As",)
KNOWN_PARAMS = UNIFORM_FAMILY + NORMAL_FAMILY + FIXED_ONLY

# Plain bias coefficients, the only legal tie targets (legacy _resolve_with_tie).  Must equal the
# plain members of fli.params.BIAS_PAIRS (checked by the tests; config may not import params).
PLAIN_BIAS_NAMES = ("b1", "b2", "bG2", "bGamma3", "b3", "bdG2", "bG3")


# Smallest ng and ng_E (stage-1 spec: even and >= 4).
MIN_GRID_SIZE = 4
# Smallest integer cut ng_max (an even grid of two cells).
MIN_NG_MAX = 2
# Legacy poisson_rate_floor default (field_level/inference.py, err_params.get(..., 1.0e-12)).
DEFAULT_RATE_FLOOR = 1.0e-12
# Allowed NUTS doublings; must equal fli.kernels.MIN_DOUBLINGS / MAX_DOUBLINGS (config may
# not import kernels; the stage-2 runner brief fixes the range 1..12).
MIN_DOUBLINGS, MAX_DOUBLINGS = 1, 12

# Sampler fields that change the sampler coordinates and therefore enter run_hash (design 6.2).
RUN_HASH_SAMPLER_FIELDS = (
    "bias_coords",
    "dense_block",
    "target_accept",
    "kernel",
    "max_doublings",
)

# Read size of file_sha256: 1 MiB keeps memory flat for multi-GB mock files.
_HASH_CHUNK_BYTES = 1 << 20


# ---------------------------------------------------------------------------------------------
# Validation helpers.  `key` is the dotted name used in the messages (e.g. "grid.ng").
# ---------------------------------------------------------------------------------------------


def _fail(key: str, value: Any, fix: str) -> None:
    raise ConfigError(f"{key} = {value!r}: {fix}")


def _set(obj: Any, name: str, value: Any) -> None:
    # Normalizing a field of a frozen dataclass inside __post_init__.
    object.__setattr__(obj, name, value)


def _check_str(
    obj: Any, name: str, key: str, *, optional: bool = False, choices: tuple[str, ...] | None = None
) -> None:
    value = getattr(obj, name)
    if value is None and optional:
        return
    if not isinstance(value, str) or not value:
        _fail(key, value, "give a non-empty string")
    if choices is not None and value not in choices:
        _fail(key, value, f"use one of {choices}")


def _check_int(
    obj: Any, name: str, key: str, *, lo: int | None = None, optional: bool = False
) -> None:
    value = getattr(obj, name)
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(key, value, "give an integer")
    if lo is not None and value < lo:
        _fail(key, value, f"give an integer >= {lo}")


def _check_float(obj: Any, name: str, key: str, *, optional: bool = False) -> None:
    """Finite real number; ints are coerced to float so that equal configs hash equally."""
    value = getattr(obj, name)
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(key, value, "give a real number")
    if not math.isfinite(value):
        _fail(key, value, "give a finite number")
    _set(obj, name, float(value))


def _check_bool(obj: Any, name: str, key: str, *, optional: bool = False) -> None:
    value = getattr(obj, name)
    if value is None and optional:
        return
    if not isinstance(value, bool):
        _fail(key, value, "give true or false")


# ---------------------------------------------------------------------------------------------
# Priors and parameters
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Uniform:
    """Uniform prior on [lo, hi]; lo < hi, both finite."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        _check_float(self, "lo", "Uniform.lo")
        _check_float(self, "hi", "Uniform.hi")
        if not self.lo < self.hi:
            _fail("Uniform", (self.lo, self.hi), "the lower bound must be below the upper one")


@dataclass(frozen=True)
class Normal:
    """Normal prior N(mean, sd^2); sd > 0, both finite."""

    mean: float
    sd: float

    def __post_init__(self) -> None:
        _check_float(self, "mean", "Normal.mean")
        _check_float(self, "sd", "Normal.sd")
        if not self.sd > 0.0:
            _fail("Normal.sd", self.sd, "the standard deviation must be positive")


@dataclass(frozen=True)
class Fixed:
    """Parameter held at a finite value."""

    value: float

    def __post_init__(self) -> None:
        _check_float(self, "value", "Fixed.value")


Prior = Uniform | Normal | Fixed


@dataclass(frozen=True)
class ParamConfig:
    """One parameter of the config: a prior, or a tie to a plain bias coefficient."""

    name: str
    prior: Prior | None = None
    tied_to: str | None = None

    def __post_init__(self) -> None:
        _check_str(self, "name", "params.<name>")
        key = f"params.{self.name}"
        _check_str(self, "tied_to", f"{key}.tied_to", optional=True)
        if (self.prior is None) == (self.tied_to is None):
            _fail(key, (self.prior, self.tied_to), "give exactly one of a prior or tied_to")
        if self.prior is not None and not isinstance(self.prior, (Uniform, Normal, Fixed)):
            _fail(f"{key}.prior", self.prior, "give a Uniform, Normal or Fixed prior")
        if self.name in FIXED_ONLY and not isinstance(self.prior, Fixed):
            _fail(key, self.prior or self.tied_to, f"{self.name} can only be fixed (one number)")


# ---------------------------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataConfig:
    """Data block.  box in Mpc/h; data = file (+ noise_file)."""

    file: str
    box: float
    redshift: float
    noise_file: str | None = None

    def __post_init__(self) -> None:
        _check_str(self, "file", "data.file")
        _check_float(self, "box", "data.box")
        if not self.box > 0.0:
            _fail("data.box", self.box, "the box size (Mpc/h) must be positive")
        _check_float(self, "redshift", "data.redshift")
        _check_str(self, "noise_file", "data.noise_file", optional=True)


@dataclass(frozen=True)
class GridConfig:
    """Grid sizes: ng (IC), ng_L (LPT), ng_E (Eulerian).  ng, ng_E even >= 4; ng_L >= ng."""

    ng: int
    ng_L: int
    ng_E: int

    def __post_init__(self) -> None:
        for name in ("ng", "ng_E"):
            _check_int(self, name, f"grid.{name}", lo=MIN_GRID_SIZE)
            if getattr(self, name) % 2:
                _fail(f"grid.{name}", getattr(self, name), "give an even grid size")
        _check_int(self, "ng_L", "grid.ng_L", lo=self.ng)


@dataclass(frozen=True)
class ModelConfig:
    """Forward model.  `name` is a free label (never interpreted)."""

    pk: str = "cosmo"
    pk_file: str | None = None
    forward: str = "lpt"
    lpt_order: int = 1
    pt_order: int = 0
    matter: bool = True
    rsd: bool = True
    bias_order: int = 1
    window: int = 2
    interlace: bool = True
    linear_band: str = "cube"
    include_G2_zz: bool = False
    name: str | None = None

    def __post_init__(self) -> None:
        _check_str(self, "pk", "model.pk", choices=("cosmo", "file"))
        _check_str(self, "pk_file", "model.pk_file", optional=True)
        if (self.pk == "file") != (self.pk_file is not None):
            _fail("model.pk_file", self.pk_file, "give pk_file if and only if pk = 'file'")
        _check_str(self, "forward", "model.forward", choices=("lpt", "ept", "gauss"))
        _check_int(self, "lpt_order", "model.lpt_order")
        _check_int(self, "pt_order", "model.pt_order")
        is_lpt = self.forward == "lpt"
        if self.lpt_order not in ((1, 2) if is_lpt else (0,)):
            _fail("model.lpt_order", self.lpt_order, "use 1 or 2 for lpt, 0 otherwise")
        if self.pt_order not in ((0,) if is_lpt else (1, 2)):
            _fail("model.pt_order", self.pt_order, "use 1 or 2 for ept / gauss, 0 for lpt")
        for name in ("matter", "rsd", "interlace", "include_G2_zz"):
            _check_bool(self, name, f"model.{name}")
        _check_int(self, "bias_order", "model.bias_order", lo=0)
        if self.bias_order > 3:
            _fail("model.bias_order", self.bias_order, "use 0, 1, 2 or 3")
        _check_int(self, "window", "model.window", lo=1)
        if self.window > 3:
            _fail("model.window", self.window, "use 1 (NGP), 2 (CIC) or 3 (TSC)")
        _check_str(self, "linear_band", "model.linear_band", choices=("cube", "sphere"))
        _check_str(self, "name", "model.name", optional=True)


@dataclass(frozen=True)
class LikelihoodConfig:
    """Likelihood.  Exactly one of kmax (h/Mpc, gaussian_k only) and ng_max (even, >= 2).

    assigned_field compares the real-space assigned field; its combination with gaussian_k is
    rejected when the posterior is built, as in the legacy model.
    """

    kind: str
    kmax: float | None = None
    ng_max: int | None = None
    rate_floor: float = DEFAULT_RATE_FLOOR
    assigned_field: bool = False

    def __post_init__(self) -> None:
        kinds = ("gaussian_k", "gaussian_r", "poisson", "gaussian_rate")
        _check_str(self, "kind", "likelihood.kind", choices=kinds)
        _check_float(self, "kmax", "likelihood.kmax", optional=True)
        _check_int(self, "ng_max", "likelihood.ng_max", lo=MIN_NG_MAX, optional=True)
        if (self.kmax is None) == (self.ng_max is None):
            _fail("likelihood", (self.kmax, self.ng_max), "give exactly one of kmax and ng_max")
        if self.kmax is not None and self.kind != "gaussian_k":
            _fail(
                "likelihood.kmax", self.kmax, f"kmax is for gaussian_k; use ng_max for {self.kind}"
            )
        if self.kmax is not None and not self.kmax > 0.0:
            _fail("likelihood.kmax", self.kmax, "the cut (h/Mpc) must be positive")
        if self.ng_max is not None and self.ng_max % 2:
            _fail("likelihood.ng_max", self.ng_max, "give an even integer cut")
        _check_float(self, "rate_floor", "likelihood.rate_floor")
        if not self.rate_floor > 0.0:
            _fail("likelihood.rate_floor", self.rate_floor, "the floor must be positive")
        _check_bool(self, "assigned_field", "likelihood.assigned_field")


@dataclass(frozen=True)
class ICConfig:
    """Initial conditions: sampled, or fixed to the white noise in fixed_file."""

    mode: str = "sampled"
    fixed_file: str | None = None

    def __post_init__(self) -> None:
        _check_str(self, "mode", "ic.mode", choices=("sampled", "fixed"))
        _check_str(self, "fixed_file", "ic.fixed_file", optional=True)
        if (self.mode == "fixed") != (self.fixed_file is not None):
            _fail("ic.fixed_file", self.fixed_file, "give fixed_file if and only if mode = 'fixed'")


@dataclass(frozen=True)
class InitConfig:
    """Initial point.  values: constrained-space values (name, value), normalized to name order.
    ic_file: a legacy gauss_3d array, complex (ng, ng, ng // 2 + 1), or white noise w, real
    (ng, ng, ng) (e.g. PREFIX_w_true.npy of `fli mock`)."""

    values: tuple[tuple[str, float], ...] = ()
    to_truth: bool = False
    growth_f_from_om0: bool = False
    ic_file: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.values, tuple):
            _fail("init.values", self.values, "give a tuple of (name, value) pairs")
        items = []
        for item in self.values:
            if not (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str)):
                _fail("init.values", item, "each entry is a (name, value) pair")
            value = item[1]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                _fail(f"init.values.{item[0]}", value, "give a real number")
            if not math.isfinite(value):
                _fail(f"init.values.{item[0]}", value, "give a finite number")
            items.append((item[0], float(value)))
        names = [name for name, _ in items]
        if len(set(names)) != len(names):
            _fail("init.values", names, "give each name once")
        _set(self, "values", tuple(sorted(items)))
        _check_bool(self, "to_truth", "init.to_truth")
        _check_bool(self, "growth_f_from_om0", "init.growth_f_from_om0")
        if self.growth_f_from_om0 and "growth_f" in names:
            _fail(
                "init.values.growth_f",
                dict(items)["growth_f"],
                "give either a value or growth_f_from_om0, not both",
            )
        _check_str(self, "ic_file", "init.ic_file", optional=True)


@dataclass(frozen=True)
class SamplerConfig:
    """Sampler settings.  draws: target number of saved draws in total.

    kernel: registered kernel name (fli.kernels); max_doublings: NUTS tree doublings (1..12);
    initial_step_size: start of the dual averaging of a fresh warmup (> 0); follower_warmup:
    step-size-only iterations of a chain that borrows a tuning (design 6.7, >= 0).
    """

    warmup: int = 1000
    draws: int = 1000
    target_accept: float = 0.8
    seed: int = 0
    dense_block: tuple[str, ...] | None = None
    chain: int = 0
    n_chains: int = 1
    bias_coords: str = "as_prior"
    tuning_from: str | None = None
    tuning_chain: int | None = None
    kernel: str = "nuts"
    max_doublings: int = 10
    initial_step_size: float = 0.05
    follower_warmup: int = 100

    def __post_init__(self) -> None:
        _check_str(self, "kernel", "sampler.kernel")
        _check_int(self, "max_doublings", "sampler.max_doublings", lo=MIN_DOUBLINGS)
        if self.max_doublings > MAX_DOUBLINGS:
            _fail(
                "sampler.max_doublings",
                self.max_doublings,
                f"give an integer in {MIN_DOUBLINGS}..{MAX_DOUBLINGS}",
            )
        _check_float(self, "initial_step_size", "sampler.initial_step_size")
        if not self.initial_step_size > 0.0:
            _fail("sampler.initial_step_size", self.initial_step_size, "give a positive number")
        _check_int(self, "follower_warmup", "sampler.follower_warmup", lo=0)
        _check_int(self, "warmup", "sampler.warmup", lo=0)
        _check_int(self, "draws", "sampler.draws", lo=0)
        _check_float(self, "target_accept", "sampler.target_accept")
        if not 0.0 < self.target_accept < 1.0:
            _fail("sampler.target_accept", self.target_accept, "give a value in (0, 1)")
        _check_int(self, "seed", "sampler.seed")
        block = self.dense_block
        if block is not None:
            if not isinstance(block, tuple) or not block:
                _fail("sampler.dense_block", block, "give a non-empty tuple of names, or None")
            if not all(isinstance(name, str) and name for name in block):
                _fail("sampler.dense_block", block, "give parameter names")
            if len(set(block)) != len(block):
                _fail("sampler.dense_block", block, "give each name once")
        _check_int(self, "chain", "sampler.chain", lo=0)
        _check_int(self, "n_chains", "sampler.n_chains", lo=1)
        _check_str(
            self, "bias_coords", "sampler.bias_coords", choices=("as_prior", "scaled", "plain")
        )
        _check_str(self, "tuning_from", "sampler.tuning_from", optional=True)
        _check_int(self, "tuning_chain", "sampler.tuning_chain", lo=0, optional=True)


@dataclass(frozen=True)
class OutputConfig:
    """Output.  ic_pk = (nbin, kmin, kmax) of the IC power spectrum summary, h/Mpc.
    batch_seconds: target wall time of one sampling batch (design 6.6, > 0)."""

    run_dir: str
    thin: int = 1
    ic_snapshots: bool = False
    ic_pk: tuple[int, float, float] | None = None
    batch_seconds: float = 300.0

    def __post_init__(self) -> None:
        _check_str(self, "run_dir", "output.run_dir")
        _check_int(self, "thin", "output.thin", lo=1)
        _check_float(self, "batch_seconds", "output.batch_seconds")
        if not self.batch_seconds > 0.0:
            _fail("output.batch_seconds", self.batch_seconds, "give a positive number of seconds")
        _check_bool(self, "ic_snapshots", "output.ic_snapshots")
        if self.ic_pk is not None:
            _set(self, "ic_pk", _validated_ic_pk(self.ic_pk))


def _validated_ic_pk(ic_pk: Any) -> tuple[int, float, float]:
    if not isinstance(ic_pk, tuple) or len(ic_pk) != 3:
        _fail("output.ic_pk", ic_pk, "give (nbin, kmin, kmax)")
    nbin, kmin, kmax = ic_pk
    if isinstance(nbin, bool) or not isinstance(nbin, int) or nbin < 1:
        _fail("output.ic_pk.nbin", nbin, "give an integer >= 1")
    for key, value in (("kmin", kmin), ("kmax", kmax)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _fail(f"output.ic_pk.{key}", value, "give a real number")
        if not math.isfinite(value):
            _fail(f"output.ic_pk.{key}", value, "give a finite number")
    if not 0.0 <= kmin < kmax:
        _fail("output.ic_pk", ic_pk, "need 0 <= kmin < kmax")
    return (nbin, float(kmin), float(kmax))


@dataclass(frozen=True)
class NumericsConfig:
    """Numerical precision policy (design 4.5)."""

    dtype: str = "f64"

    def __post_init__(self) -> None:
        _check_str(self, "dtype", "numerics.dtype", choices=("f64", "f32mixed"))


_BLOCK_TYPES = {
    "data": DataConfig,
    "grid": GridConfig,
    "model": ModelConfig,
    "likelihood": LikelihoodConfig,
    "ic": ICConfig,
    "init": InitConfig,
    "sampler": SamplerConfig,
    "output": OutputConfig,
    "numerics": NumericsConfig,
}


@dataclass(frozen=True)
class RunConfig:
    """The whole run.  params: unique names, all in KNOWN_PARAMS, in the order given."""

    data: DataConfig
    grid: GridConfig
    model: ModelConfig
    likelihood: LikelihoodConfig
    params: tuple[ParamConfig, ...]
    output: OutputConfig
    ic: ICConfig = field(default_factory=ICConfig)
    init: InitConfig = field(default_factory=InitConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    numerics: NumericsConfig = field(default_factory=NumericsConfig)

    def __post_init__(self) -> None:
        for name, cls in _BLOCK_TYPES.items():
            if not isinstance(getattr(self, name), cls):
                _fail(name, getattr(self, name), f"give a {cls.__name__}")
        if not isinstance(self.params, tuple) or not all(
            isinstance(p, ParamConfig) for p in self.params
        ):
            _fail("params", self.params, "give a tuple of ParamConfig")
        names = [p.name for p in self.params]
        for name in names:
            if name not in KNOWN_PARAMS:
                _fail("params", name, f"unknown parameter; known names are {KNOWN_PARAMS}")
        if len(set(names)) != len(names):
            _fail("params", names, "give each parameter once")
        for p in self.params:
            if p.tied_to is not None and p.tied_to not in PLAIN_BIAS_NAMES:
                _fail(
                    f"params.{p.name}.tied_to",
                    p.tied_to,
                    f"tie to a plain bias coefficient {PLAIN_BIAS_NAMES}",
                )
        for name in self.sampler.dense_block or ():
            if name not in KNOWN_PARAMS:
                _fail("sampler.dense_block", name, "not a parameter name; remove it")
        for name, _ in self.init.values:
            if name not in KNOWN_PARAMS:
                _fail("init.values", name, "not a parameter name; remove it")


# ---------------------------------------------------------------------------------------------
# Reader entry point
# ---------------------------------------------------------------------------------------------


def load(path: str) -> RunConfig:
    """Read the configuration file at `path` (whatever its name) as TOML with
    fli.config_toml.from_toml.  Text that is not valid TOML is a ConfigError that names the path
    and keeps the message of the TOML parser."""
    # Imported here: fli.config_toml imports this module.
    import tomllib

    from fli.config_toml import from_toml

    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return from_toml(text)
    except ConfigError as exc:
        if not isinstance(exc.__cause__, tomllib.TOMLDecodeError):
            raise
        raise ConfigError(
            f"{path}: {exc}; fli reads TOML configuration files only, legacy `key value` "
            "params files are not supported"
        ) from exc


# ---------------------------------------------------------------------------------------------
# Hashes (design 6.2)
# ---------------------------------------------------------------------------------------------


def _prior_payload(p: ParamConfig) -> dict[str, Any]:
    if p.tied_to is not None:
        return {"tied_to": p.tied_to}
    prior = p.prior
    if isinstance(prior, Uniform):
        return {"prior": "uniform", "lo": prior.lo, "hi": prior.hi}
    if isinstance(prior, Normal):
        return {"prior": "normal", "mean": prior.mean, "sd": prior.sd}
    return {"prior": "fixed", "value": prior.value}


def model_payload(cfg: RunConfig) -> dict[str, Any]:
    """The part of `cfg` that defines the posterior (JSON-serializable, no file paths)."""
    grid = cfg.grid
    model = {
        name: getattr(cfg.model, name)
        for name in cfg.model.__dataclass_fields__
        if name not in ("name", "pk_file")
    }
    lik = cfg.likelihood
    return {
        "data": {"box": cfg.data.box, "redshift": cfg.data.redshift},
        "grid": {"ng": grid.ng, "ng_L": grid.ng_L, "ng_E": grid.ng_E},
        "model": model,
        "likelihood": {
            "kind": lik.kind,
            "kmax": lik.kmax,
            "ng_max": lik.ng_max,
            "rate_floor": lik.rate_floor,
            "assigned_field": lik.assigned_field,
        },
        "params": {p.name: _prior_payload(p) for p in sorted(cfg.params, key=lambda p: p.name)},
        "ic": {"mode": cfg.ic.mode},
    }


def run_payload(cfg: RunConfig) -> dict[str, Any]:
    """model_payload plus what defines the sampler coordinates, the numerics and the thinning
    (output.thin, key "thin")."""
    sampler = {}
    for name in RUN_HASH_SAMPLER_FIELDS:
        value = getattr(cfg.sampler, name)
        sampler[name] = list(value) if isinstance(value, tuple) else value
    return {
        **model_payload(cfg),
        "numerics": {"dtype": cfg.numerics.dtype},
        "sampler": sampler,
        # Thinning fixes which transitions are draws: a chain must never change it on resume.
        "thin": cfg.output.thin,
    }


def _digest(payload: dict[str, Any], fingerprints: Mapping[str, str]) -> str:
    text = json.dumps(
        {"payload": payload, "fingerprints": dict(sorted(fingerprints.items()))},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def model_hash(cfg: RunConfig, fingerprints: Mapping[str, str]) -> str:
    """sha256 hex digest of model_payload(cfg) and the caller's content fingerprints."""
    return _digest(model_payload(cfg), fingerprints)


def run_hash(cfg: RunConfig, fingerprints: Mapping[str, str]) -> str:
    """sha256 hex digest of run_payload(cfg) and the caller's content fingerprints."""
    return _digest(run_payload(cfg), fingerprints)


def file_sha256(path: str) -> str:
    """sha256 hex digest of the content of the file at `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()
