"""Hashes of a RunConfig (design 6.2): model_hash and run_hash.

model_hash covers what defines the posterior (no file paths, init, sampler, output or numerics);
run_hash adds what defines the sampler coordinates, the numerics and the thinning.  File contents
and library versions enter through the caller's `fingerprints`.  Re-exported by `fli.config`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from fli.config import Normal, ParamConfig, RunConfig, Uniform

__all__ = [
    "RUN_HASH_SAMPLER_FIELDS",
    "model_payload",
    "run_payload",
    "model_hash",
    "run_hash",
    "file_sha256",
]

# Sampler fields that change the sampler coordinates and therefore enter run_hash (design 6.2).
RUN_HASH_SAMPLER_FIELDS = (
    "bias_coords",
    "dense_block",
    "target_accept",
    "kernel",
    "max_doublings",
)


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


# Read size of file_sha256: 1 MiB keeps memory flat for multi-GB mock files.
_HASH_CHUNK_BYTES = 1 << 20


def file_sha256(path: str) -> str:
    """sha256 hex digest of the content of the file at `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()
