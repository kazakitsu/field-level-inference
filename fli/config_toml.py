"""TOML reader and writer of `fli.config.RunConfig` (design 4.1).

Tables: [data] [grid] [model] [likelihood] [params.<name>] [ic] [init] [init.values] [sampler]
[output] [output.ic_pk] [numerics].  A prior is `prior = "uniform"`, `lo`, `hi` /
`prior = "normal"`, `mean`, `sd` / `prior = "fixed"`, `value`; a tie is `tied_to = "b1"`.  None
fields are omitted.  Floats are written with repr and strings with JSON escaping, so that
from_toml(to_toml(cfg)) == cfg exactly.
"""

from __future__ import annotations

import dataclasses
import json
import tomllib
from typing import Any

from fli.config import (
    ConfigError,
    DataConfig,
    Fixed,
    GridConfig,
    ICConfig,
    InitConfig,
    LikelihoodConfig,
    ModelConfig,
    Normal,
    NumericsConfig,
    OutputConfig,
    ParamConfig,
    RunConfig,
    SamplerConfig,
    Uniform,
)

__all__ = ["from_toml", "to_toml"]

# Plain tables mapped one to one onto a block dataclass (sub-tables handled separately).
_BLOCKS: dict[str, type] = {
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
_REQUIRED_TABLES = ("data", "grid", "model", "likelihood", "output")
# Fields written as sub-tables or arrays rather than plain values.
_SUBTABLE_FIELDS = {("init", "values"), ("output", "ic_pk")}
_IC_PK_KEYS = ("nbin", "kmin", "kmax")
_PRIOR_KEYS = {
    "uniform": (Uniform, ("lo", "hi")),
    "normal": (Normal, ("mean", "sd")),
    "fixed": (Fixed, ("value",)),
}


# ---------------------------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------------------------


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        # TOML basic strings share JSON's escapes; DEL must be escaped in TOML but not in JSON.
        return json.dumps(v, ensure_ascii=False).replace("\x7f", "\\u007f")
    if isinstance(v, tuple):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    raise ConfigError(f"cannot write {v!r} ({type(v).__name__}) to TOML")


def _table(lines: list[str], header: str, items: list[tuple[str, Any]]) -> None:
    lines.append(f"[{header}]")
    lines.extend(f"{k} = {_value(v)}" for k, v in items if v is not None)
    lines.append("")


def _block_items(block: Any, table: str) -> list[tuple[str, Any]]:
    return [
        (f.name, getattr(block, f.name))
        for f in dataclasses.fields(block)
        if (table, f.name) not in _SUBTABLE_FIELDS
    ]


def _param_items(p: ParamConfig) -> list[tuple[str, Any]]:
    if p.tied_to is not None:
        return [("tied_to", p.tied_to)]
    for kind, (cls, keys) in _PRIOR_KEYS.items():
        if isinstance(p.prior, cls):
            return [("prior", kind)] + [(k, getattr(p.prior, k)) for k in keys]
    raise ConfigError(f"params.{p.name}.prior = {p.prior!r}: not a Uniform, Normal or Fixed")


def to_toml(cfg: RunConfig) -> str:
    """Write `cfg` as a TOML document; from_toml(to_toml(cfg)) == cfg."""
    lines: list[str] = []
    for table in ("data", "grid", "model", "likelihood"):
        _table(lines, table, _block_items(getattr(cfg, table), table))
    for p in cfg.params:
        _table(lines, f"params.{p.name}", _param_items(p))
    _table(lines, "ic", _block_items(cfg.ic, "ic"))
    _table(lines, "init", _block_items(cfg.init, "init"))
    if cfg.init.values:
        _table(lines, "init.values", list(cfg.init.values))
    _table(lines, "sampler", _block_items(cfg.sampler, "sampler"))
    _table(lines, "output", _block_items(cfg.output, "output"))
    if cfg.output.ic_pk is not None:
        _table(lines, "output.ic_pk", list(zip(_IC_PK_KEYS, cfg.output.ic_pk, strict=True)))
    _table(lines, "numerics", _block_items(cfg.numerics, "numerics"))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------------------------


def _expect_table(value: Any, key: str) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{key} = {value!r}: expected a table [{key}]")
    return value


def _check_keys(table: dict, key: str, allowed: tuple[str, ...] | set[str]) -> None:
    for name in table:
        if name not in allowed:
            raise ConfigError(
                f"{key}.{name} = {table[name]!r}: unknown key; allowed keys are {sorted(allowed)}"
            )


def _block(cls: type, table: dict, key: str) -> Any:
    names = [f.name for f in dataclasses.fields(cls)]
    _check_keys(table, key, set(names))
    for f in dataclasses.fields(cls):
        no_default = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        if no_default and f.name not in table:
            raise ConfigError(f"{key}.{f.name} is missing: add it to the [{key}] table")
    return cls(**table)


def _sampler(table: dict) -> SamplerConfig:
    table = dict(table)
    block = table.get("dense_block")
    if block is not None:
        if not isinstance(block, list):
            raise ConfigError(f"sampler.dense_block = {block!r}: give an array of names")
        table["dense_block"] = tuple(block)
    return _block(SamplerConfig, table, "sampler")


def _init(table: dict) -> InitConfig:
    table = dict(table)
    values = table.pop("values", {})
    values = _expect_table(values, "init.values")
    table["values"] = tuple(values.items())
    return _block(InitConfig, table, "init")


def _output(table: dict) -> OutputConfig:
    table = dict(table)
    if "ic_pk" in table:
        ic_pk = _expect_table(table["ic_pk"], "output.ic_pk")
        _check_keys(ic_pk, "output.ic_pk", _IC_PK_KEYS)
        missing = [k for k in _IC_PK_KEYS if k not in ic_pk]
        if missing:
            raise ConfigError(f"output.ic_pk = {ic_pk!r}: missing {missing}")
        table["ic_pk"] = tuple(ic_pk[k] for k in _IC_PK_KEYS)
    return _block(OutputConfig, table, "output")


def _param(name: str, table: dict) -> ParamConfig:
    key = f"params.{name}"
    if "tied_to" in table:
        _check_keys(table, key, ("tied_to",))
        return ParamConfig(name, tied_to=table["tied_to"])
    kind = table.get("prior")
    if kind not in _PRIOR_KEYS:
        raise ConfigError(
            f"{key}.prior = {kind!r}: use 'uniform', 'normal' or 'fixed', or give tied_to"
        )
    cls, keys = _PRIOR_KEYS[kind]
    _check_keys(table, key, ("prior",) + keys)
    missing = [k for k in keys if k not in table]
    if missing:
        raise ConfigError(f"{key} = {table!r}: a {kind} prior needs {keys}; missing {missing}")
    return ParamConfig(name, prior=cls(*(table[k] for k in keys)))


def from_toml(text: str) -> RunConfig:
    """Parse a TOML document into a RunConfig.  Unknown tables or keys are ConfigErrors."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"TOML document: {exc}") from exc
    _check_keys(doc, "<top level>", set(_BLOCKS) | {"params"})
    for table in _REQUIRED_TABLES:
        if table not in doc:
            raise ConfigError(f"[{table}] is missing: add the table")
    readers = {"sampler": _sampler, "init": _init, "output": _output}
    blocks = {}
    for table, cls in _BLOCKS.items():
        if table in doc:
            content = _expect_table(doc[table], table)
            reader = readers.get(table)
            blocks[table] = reader(content) if reader else _block(cls, content, table)
    params = _expect_table(doc.get("params", {}), "params")
    blocks["params"] = tuple(
        _param(name, _expect_table(t, f"params.{name}")) for name, t in params.items()
    )
    return RunConfig(**blocks)
