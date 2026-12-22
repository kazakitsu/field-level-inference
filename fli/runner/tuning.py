"""The product of a warmup: the tuning file of one chain (design 6.7).

``<run_dir>/tuning/tuning_c<ccc>.npz`` holds "transform.<key>" (`fli.transforms.to_arrays`),
"tuned.<name>" (the kernel's tuned arrays, e.g. the step size), "warmup.<trace name>" (the warmup
trace) and "__meta__", the JSON text of the metadata as a 0-d unicode array (no pickle).  A
tuning file may be borrowed by another chain or run only if its model_hash matches.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Mapping
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from fli import io, transforms
from fli.config import ConfigError

__all__ = ["TUNING_DIR", "tuning_path", "kernel_settings", "write_tuning", "read_tuning"]

TUNING_DIR = "tuning"
META_KEY = "__meta__"
# Prefixes of the array groups (stage-2 runner brief, section 6).
TRANSFORM_PREFIX, TUNED_PREFIX, WARMUP_PREFIX = "transform.", "tuned.", "warmup."
# Digits of the chain number in the file name (design 6.2, as chain<ccc>).
CHAIN_DIGITS = 3
# Metadata keys that write_tuning sets itself.
_RESERVED_META = (
    "schema",
    "model_hash",
    "kernel",
    "transform_kinds",
    "chain",
    "created",
    "checksum",
)


def tuning_path(run_dir: Path, chain: int) -> Path:
    """<run_dir>/tuning/tuning_c<ccc>.npz."""
    return Path(run_dir) / TUNING_DIR / f"tuning_c{chain:0{CHAIN_DIGITS}d}.npz"


def kernel_settings(kernel) -> dict:
    """{"name", **settings} of a kernel (its dataclass fields), JSON-serializable."""
    if dataclasses.is_dataclass(kernel):
        return {f.name: getattr(kernel, f.name) for f in dataclasses.fields(kernel)}
    return {"name": kernel.name}


def _host(value) -> np.ndarray:
    return np.asarray(value)


def write_tuning(ctx, chain: int, tuned: dict, tparams: tuple, trace: dict, summary: dict) -> Path:
    """<run_dir>/tuning/tuning_c<ccc>.npz (atomic): "transform.<key>" (fli.transforms.to_arrays),
    "tuned.<name>", "warmup.<trace name>", and "__meta__" (JSON: schema, model_hash, kernel name
    and settings, transform kinds, chain, creation time, checksum of the arrays, and the
    `summary` entries: the schedule, per-window summaries, n_grad of the warmup, ...).  Returns
    the path."""
    bad = sorted(set(summary) & set(_RESERVED_META))
    if bad:
        raise ConfigError(f"tuning summary keys {bad} are set by write_tuning; remove them")
    arrays = {
        TRANSFORM_PREFIX + k: v for k, v in transforms.to_arrays(ctx.transform, tparams).items()
    }
    arrays.update({TUNED_PREFIX + k: _host(v) for k, v in tuned.items()})
    arrays.update({WARMUP_PREFIX + k: _host(v) for k, v in trace.items()})
    meta = {
        "schema": io.SCHEMA_VERSION,
        "model_hash": ctx.model_hash,
        "kernel": kernel_settings(ctx.kernel),
        "transform_kinds": list(ctx.transform.kinds),
        "chain": chain,
        "created": time.time(),
        "checksum": io.array_checksum(arrays),
        **summary,
    }
    path = tuning_path(ctx.run_dir, chain)
    path.parent.mkdir(parents=True, exist_ok=True)
    io.write_npz_atomic(path, {**arrays, META_KEY: np.array(json.dumps(meta, sort_keys=True))})
    return path


def _group(arrays: Mapping[str, np.ndarray], prefix: str) -> dict[str, np.ndarray]:
    return {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}


def read_tuning(path, *, model_hash: str) -> tuple[dict, tuple, dict]:
    """(tuned {name: 0-d jax array}, tparams (tuple of dicts of jax arrays), meta) of a tuning
    file.  ConfigError if it is unreadable, if its model_hash differs (a tuning of another
    posterior must not be used) or if the checksum of its arrays fails."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
        meta = json.loads(str(arrays.pop(META_KEY)[()]))
    except Exception as exc:  # zip, npy, JSON and I/O errors all mean "unreadable"
        raise ConfigError(
            f"tuning file {path}: unreadable ({type(exc).__name__}: {exc}); give a file written "
            "by write_tuning"
        ) from exc
    if not isinstance(meta, dict) or meta.get("model_hash") != model_hash:
        found = meta.get("model_hash") if isinstance(meta, dict) else None
        raise ConfigError(
            f"tuning file {path} has model_hash={found!r} but this run has "
            f"model_hash={model_hash!r}: a tuning of another posterior must not be used"
        )
    if io.array_checksum(arrays) != meta.get("checksum"):
        raise ConfigError(f"tuning file {path}: the checksum of its arrays does not match")
    _, tparams = transforms.from_arrays(_group(arrays, TRANSFORM_PREFIX))
    tuned = {k: jnp.asarray(v) for k, v in _group(arrays, TUNED_PREFIX).items()}
    return tuned, tparams, meta
