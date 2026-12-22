"""Reader of the legacy `key value ...` params files (scripts/slurm/**/params_*.dat).

Reproduces field_level/read_params.py (tokenization, legacy defaults, "a later line overrides an
earlier one") and maps the result to `fli.config.RunConfig` (design Appendix A).  Deliberate
differences from the legacy reader: unknown keys are errors, nothing is printed, and the keys
that the legacy model never used are rejected (see `load_legacy`).
"""

from __future__ import annotations

import math
import shlex
import warnings
from typing import Any

from fli.config import (
    FIXED_ONLY,
    UNIFORM_FAMILY,
    ConfigError,
    DataConfig,
    Fixed,
    GridConfig,
    ICConfig,
    InitConfig,
    LikelihoodConfig,
    ModelConfig,
    Normal,
    OutputConfig,
    ParamConfig,
    RunConfig,
    SamplerConfig,
    Uniform,
)

__all__ = ["load_legacy", "parse_model_name"]

# Parameter keys whose non-numeric value is a tie "NAME target" (legacy read_params bias group).
# fmt: off
_TIE_CAPABLE = ("Ab1", "b1", "A2b2", "b2", "A3bdG2", "bdG2", "A2bG2", "bG2", "A3b3", "b3", "A3bG3",
    "bG3", "A3bGamma3", "bGamma3", "c0", "c2", "c4", "Sigma2", "Sigma2_mu2", "Sigma2_mu4")
# fmt: on
# Parameter keys of the legacy reader (cosmo, bias and err groups that are parameters).
_PARAM_KEYS = (
    ("A", "sigma8", "oc", "hubble", "ob", "ns", "ln1010As", "growth_f")
    + _TIE_CAPABLE
    + ("log_Perr", "log_Peded", "mean_count", "log_mean_count")
)
# Read by the legacy reader but used by no legacy model.
_DEAD_KEYS = ("Perr_k2", "log_Perr_k2mu2")
# fmt: off
_STR_KEYS = ("data_path", "save_path", "true_gauss_3d", "template_state_file", "which_pk",
    "likelihood", "which_space", "model_name", "template_mode", "bias_coords", "linear_band",
    "kernel")
_FLOAT_KEYS = ("boxsize", "redshift", "kmax", "accept_rate", "pk_kmin", "pk_kmax",
    "poisson_rate_floor", "initial_step_size", "batch_seconds")
_INT_KEYS = ("ng", "ng_L", "ng_E", "window_order", "i_chain", "thin", "n_samples", "n_warmup",
    "i_contd", "template_chain", "template_iter", "n_chains", "mcmc_seed", "pk_nbin",
    "max_doublings", "follower_warmup")
_FLAG_KEYS = ("interlace", "collect_ics", "save_warmup_template", "include_G2_zz",
    "lpt_assigned_field")
# fmt: on
_LIST_KEYS = ("dense_mass", "noise_path")
# fmt: off
_REQUIRED = ("data_path", "save_path", "boxsize", "redshift", "ng", "ng_L", "ng_E", "model_name",
    "kmax", "which_pk", "which_ics")
# fmt: on
# Legacy defaults of read_params for keys that are absent.
# fmt: off
_DEFAULTS: dict[str, Any] = {"likelihood": "gaussian", "which_space": "k_space", "window_order": 2,
    "interlace": True, "i_chain": 0, "thin": 1, "n_samples": 1000, "n_warmup": 1000, "accept_rate":
    0.8, "mcmc_seed": 0, "n_chains": 1, "i_contd": 0}
# fmt: on
# Values of noise_path meaning "no noise" (scripts/run_inference_with_noise.py).
_NO_NOISE = ("none", "null", "false", "-")
# fli-only optional keys (not read by the legacy code; same names as the config fields): absent
# means the dataclass default.
_SAMPLER_EXTRA_KEYS = ("kernel", "max_doublings", "initial_step_size", "follower_warmup")
_OUTPUT_EXTRA_KEYS = ("batch_seconds",)
# Truthy strings of the legacy _init_flag; values of init_growth_f meaning "from OM0".
_TRUE_WORDS = ("1", "true", "yes", "on")
_FROM_OM0_WORDS = ("true", "from_om0", "om0")
# kmax above this value is an integer grid cut in k space (field_inference: `if kmax > 1.0`).
_KMAX_INTEGER_CUT = 1.0


def _err(lineno: int, key: str, value: Any, fix: str) -> ConfigError:
    return ConfigError(f"line {lineno}: {key} = {value!r}: {fix}")


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _one_token(lineno: int, key: str, toks: list[str]) -> str:
    if len(toks) != 1:
        raise _err(lineno, key, " ".join(toks), "give exactly one value")
    return toks[0]


def _number(lineno: int, key: str, token: str) -> float:
    if not _is_number(token) or not math.isfinite(float(token)):
        raise _err(lineno, key, token, "give a finite number")
    return float(token)


def _integer(lineno: int, key: str, token: str) -> int:
    value = _number(lineno, key, token)
    if not value.is_integer():
        raise _err(lineno, key, token, "give an integer value")
    return int(value)


def _read_lines(path: str) -> list[tuple[int, str, list[str]]]:
    """Tokenize as read_params: cut at the first '#', then shlex.split."""
    out = []
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                toks = shlex.split(line, comments=False, posix=True)
            except ValueError as exc:
                raise _err(lineno, "<line>", line, f"cannot tokenize ({exc})") from exc
            if toks:
                out.append((lineno, toks[0], toks[1:]))
    return out


def _param_entry(lineno: int, name: str, toks: list[str], init: dict) -> ParamConfig:
    """`NAME a [b] [init]` or the tie `NAME target`, as read_params parses them."""
    if not toks:
        raise _err(lineno, name, "", "give a value, a 'lo hi' / 'mean sd' pair, or a tie")
    if name in _TIE_CAPABLE and not all(_is_number(t) for t in toks):
        if len(toks) != 1:
            raise _err(lineno, name, " ".join(toks), "a tie line is 'NAME target' (one name)")
        return ParamConfig(name, tied_to=toks[0])
    if len(toks) > 3:
        raise _err(lineno, name, " ".join(toks), "at most three numbers (prior pair and init)")
    first = [_number(lineno, name, t) for t in toks[:2]]
    if len(toks) == 3:
        init[name] = (lineno, toks[2:])
    if len(first) == 1:
        return ParamConfig(name, prior=Fixed(first[0]))
    if name in FIXED_ONLY:
        raise _err(lineno, name, " ".join(toks), f"{name} accepts one number only")
    family = Uniform if name in UNIFORM_FAMILY else Normal
    try:
        return ParamConfig(name, prior=family(*first))
    except ConfigError as exc:
        raise _err(lineno, name, " ".join(toks), str(exc)) from exc


def _store_param(params: dict[str, ParamConfig], entry: ParamConfig, lineno: int) -> None:
    """A repeated prior line replaces the earlier one (legacy dict); prior + tie is ambiguous."""
    earlier = params.get(entry.name)
    if earlier is not None and (earlier.tied_to is None) != (entry.tied_to is None):
        raise _err(
            lineno,
            entry.name,
            entry.prior or entry.tied_to,
            f"{entry.name} is given both a prior and a tie; keep one",
        )
    params[entry.name] = entry


def _scan(path: str) -> tuple[dict, dict, dict]:
    """File order pass: (scalar keys, params, init entries), later lines override."""
    scalars: dict[str, tuple[int, Any]] = {}
    params: dict[str, ParamConfig] = {}
    init: dict[str, tuple[int, list[str]]] = {}
    for lineno, key, toks in _read_lines(path):
        if key in _PARAM_KEYS:
            _store_param(params, _param_entry(lineno, key, toks, init), lineno)
        elif key in _DEAD_KEYS:
            raise _err(
                lineno,
                key,
                " ".join(toks),
                "read by the legacy reader but used by no legacy model; remove the line",
            )
        elif key.startswith("init_"):
            init[key[len("init_") :]] = (lineno, toks)
        elif key == "which_ics":
            if not 1 <= len(toks) <= 2 or (len(toks) == 2 and toks[0] != "varied_ics"):
                raise _err(lineno, key, " ".join(toks), "use 'varied_ics [init_path]' or a path")
            if len(toks) == 2:
                init["gauss_3d"] = (lineno, toks[1:])
            scalars[key] = (lineno, toks[0])
        elif key in _LIST_KEYS:
            scalars[key] = (lineno, toks)
        elif key in _STR_KEYS:
            if not toks:
                raise _err(lineno, key, "", "give a value")
            scalars[key] = (lineno, " ".join(toks))
        elif key in _FLOAT_KEYS:
            scalars[key] = (lineno, _number(lineno, key, _one_token(lineno, key, toks)))
        elif key in _INT_KEYS:
            scalars[key] = (lineno, _integer(lineno, key, _one_token(lineno, key, toks)))
        elif key in _FLAG_KEYS:
            value = _integer(lineno, key, _one_token(lineno, key, toks))
            if value not in (0, 1):
                raise _err(lineno, key, value, "use 0 or 1")
            scalars[key] = (lineno, bool(value))
        else:
            raise _err(lineno, key, " ".join(toks), "unknown key; remove it or fix the spelling")
    return scalars, params, init


def parse_model_name(name: str) -> dict[str, Any]:
    """ModelConfig fields from a legacy model_name (field_level/inference.parse_model_name)."""
    low = name.lower()
    if "cubic" in low:
        bias_order = 3
    elif "quad" in low:
        bias_order = 2
    elif "lin" in low:
        bias_order = 1
    else:
        bias_order = 0
    if "lpt" in low:
        forward, pt_order = "lpt", 0
        lpt_order = 1 if "1lpt" in low else (2 if "2lpt" in low else 1)
    elif "ept" in low or "gauss" in low:
        forward = "ept" if "ept" in low else "gauss"
        pt_order = 1 if ("1ept" in low or "gauss" in low) else (2 if "2ept" in low else 1)
        lpt_order = 0
    else:
        raise ConfigError(
            f"model_name = {name!r}: unknown model; it must contain 'lpt', 'ept' or 'gauss'"
        )
    return {
        "forward": forward,
        "lpt_order": lpt_order,
        "pt_order": pt_order,
        "bias_order": bias_order,
        "rsd": "rsd" in low,
        "matter": "matter" in low,
        "name": name,
    }


def _likelihood(get) -> LikelihoodConfig:
    kind_legacy, space, kmax = get("likelihood").lower(), get("which_space"), get("kmax")
    lik = {"rate_floor": get("poisson_rate_floor"), "assigned_field": get("lpt_assigned_field")}
    lik = {k: v for k, v in lik.items() if v is not None}
    if space not in ("k_space", "r_space"):
        raise ConfigError(f"which_space = {space!r}: use k_space or r_space")
    if kind_legacy not in ("gaussian", "poisson", "gaussian_rate"):
        raise ConfigError(f"likelihood = {kind_legacy!r}: use gaussian, poisson or gaussian_rate")
    if kind_legacy == "gaussian" and space == "k_space":
        if kmax <= _KMAX_INTEGER_CUT:
            return LikelihoodConfig("gaussian_k", kmax=kmax, **lik)
        if not kmax.is_integer():
            raise ConfigError(
                f"kmax = {kmax!r}: above 1 it is the integer cut ng_max; give an "
                "integer, or a physical cut <= 1 h/Mpc"
            )
        return LikelihoodConfig("gaussian_k", ng_max=int(kmax), **lik)
    if space == "k_space":
        raise ConfigError(
            f"likelihood = {kind_legacy!r}: implemented only with which_space r_space"
        )
    if kmax < 1.0 or not kmax.is_integer():
        raise ConfigError(
            f"kmax = {kmax!r}: with r_space kmax is the integer grid size "
            "ng_max; give an integer such as ng_E"
        )
    kind = "gaussian_r" if kind_legacy == "gaussian" else kind_legacy
    return LikelihoodConfig(kind, ng_max=int(kmax), **lik)


def _init_block(init: dict) -> dict[str, Any]:
    """InitConfig fields from the init entries (legacy init_params dict, file order)."""
    values, out = {}, {"to_truth": False, "growth_f_from_om0": False, "ic_file": None}
    for name, (lineno, toks) in init.items():
        if name == "to_truth":
            if len(toks) > 1:
                raise _err(lineno, "init_to_truth", " ".join(toks), "give one flag value")
            tok = toks[0] if toks else ""
            # Legacy _init_flag: numbers by truth value, strings by the true-word list.
            out["to_truth"] = (
                float(tok) != 0.0 if _is_number(tok) else tok.strip().lower() in _TRUE_WORDS
            )
        elif name == "gauss_3d":
            out["ic_file"] = _one_token(lineno, "init_gauss_3d", toks)
        else:
            tok = _one_token(lineno, f"init_{name}", toks)
            if _is_number(tok):
                values[name] = _number(lineno, f"init_{name}", tok)
            elif name == "growth_f" and tok.lower() in _FROM_OM0_WORDS:
                out["growth_f_from_om0"] = True
            else:
                raise _err(lineno, f"init_{name}", tok, "give a number")
    # One dict entry per name, so a later init line (or third token) replaces an earlier one.
    out["values"] = tuple(sorted(values.items()))
    return out


def _noise_file(entry: tuple[int, list[str]] | None) -> str | None:
    """run_inference_with_noise.read_optional_noise_path: none / null / false / - / empty."""
    if entry is None or not entry[1]:
        return None
    token = _one_token(entry[0], "noise_path", entry[1])
    return None if token.lower() in _NO_NOISE else token


def _ic_pk(get) -> tuple[int, float, float] | None:
    parts = (get("pk_nbin"), get("pk_kmin"), get("pk_kmax"))
    if all(p is None for p in parts):
        return None
    if any(p is None for p in parts):
        raise ConfigError(f"pk_nbin, pk_kmin, pk_kmax = {parts!r}: give all three or none")
    return parts


def _model(get) -> ModelConfig:
    model = parse_model_name(get("model_name"))
    model.update(window=get("window_order"), interlace=get("interlace"))
    for key in ("include_G2_zz", "linear_band"):
        if get(key) is not None:
            model[key] = get(key)
    return ModelConfig(**model)


def _given(get, keys: tuple[str, ...]) -> dict[str, Any]:
    """{key: value} of the optional keys that are present (absent ones keep their default)."""
    return {key: get(key) for key in keys if get(key) is not None}


def _sampler(get) -> SamplerConfig:
    dense, template_mode = get("dense_mass"), get("template_mode")
    return SamplerConfig(
        warmup=get("n_warmup"),
        draws=get("n_samples"),
        target_accept=get("accept_rate"),
        seed=get("mcmc_seed"),
        chain=get("i_chain"),
        n_chains=get("n_chains"),
        # Legacy de-duplicates the dense_mass names in order (_normalize_dense_mass_groups).
        dense_block=tuple(dict.fromkeys(dense)) if dense else None,
        bias_coords=get("bias_coords") or "as_prior",
        tuning_from=get("template_state_file"),
        tuning_chain=get("template_chain"),
        tuning_iter=get("template_iter"),
        tuning_mode=template_mode.lower() if template_mode is not None else None,
        save_tuning=get("save_warmup_template"),
        **_given(get, _SAMPLER_EXTRA_KEYS),
    )


def _output(get) -> OutputConfig:
    save_path = get("save_path")
    return OutputConfig(
        run_dir=save_path + "_run",  # design 6.2
        legacy_save_path=save_path,
        thin=get("thin"),
        # field_inference drops gauss_1d only when collect_ics == 0: absent (None) collects.
        ic_snapshots=get("collect_ics") is not False,
        ic_pk=_ic_pk(get),
        **_given(get, _OUTPUT_EXTRA_KEYS),
    )


def load_legacy(path: str) -> RunConfig:
    """Read a legacy params file into a RunConfig (design Appendix A).

    Differences from field_level/read_params.py: unknown keys, Perr_k2 and log_Perr_k2mu2 are
    ConfigErrors; noise_path, bias_coords and linear_band are known keys, and so are the fli-only
    optional keys kernel, max_doublings, initial_step_size, follower_warmup (sampler) and
    batch_seconds (output); a non-zero i_contd
    only warns (the resume position comes from the checkpoint); nothing is printed.
    """
    scalars, params, init = _scan(path)
    for key in _REQUIRED:
        if key not in scalars:
            raise ConfigError(f"{key} is missing: add a '{key} <value>' line to {path}")

    def get(key: str) -> Any:
        entry = scalars.get(key)
        return entry[1] if entry is not None else _DEFAULTS.get(key)

    if get("i_contd") != 0:
        warnings.warn(
            f"i_contd = {get('i_contd')} in {path} is ignored: the resume position "
            "comes from the checkpoint",
            UserWarning,
            stacklevel=2,
        )
    if get("which_pk") != "cosmo":
        raise ConfigError(f"which_pk = {get('which_pk')!r}: only 'cosmo' is supported")
    which_ics = get("which_ics")
    ic = ICConfig() if which_ics == "varied_ics" else ICConfig("fixed", fixed_file=which_ics)
    data = DataConfig(
        get("data_path"),
        get("boxsize"),
        get("redshift"),
        noise_file=_noise_file(scalars.get("noise_path")),
        true_ic=get("true_gauss_3d"),
    )
    return RunConfig(
        data=data,
        grid=GridConfig(get("ng"), get("ng_L"), get("ng_E")),
        model=_model(get),
        likelihood=_likelihood(get),
        params=tuple(params.values()),
        ic=ic,
        init=InitConfig(**_init_block(init)),
        sampler=_sampler(get),
        output=_output(get),
    )
