"""Export the newest committed state of a chain in canonical coordinates (`fli export-state`;
design 6.3: the hand-over format to a run with another configuration).

The sampler coordinates q of the checkpoint are mapped to the canonical (theta_u, w) with the
transform arrays of the checkpoint (warmup) or of the chain's tuning file (afterwards; its
checksum must be the recorded one).  The constrained values need the parameter structure, which
comes from the configuration recorded in env/<job>.json by `fli warmup` / `fli sample` (the
newest record whose configuration reproduces the run_hash of run.json), or from `cfg`.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from fli import io, params, transforms
from fli.config import ConfigError, RunConfig
from fli.config_hash import run_hash
from fli.config_toml import from_toml
from fli.ic import mode_table
from fli.kernels import make_kernel
from fli.runner.tuning import read_tuning, tuning_path

__all__ = ["recorded_config", "canonical_state", "export_state"]

META_KEY = "__meta__"
# Header counters copied into the exported metadata.
_COUNTERS = ("t_warmup", "t_sampling", "n_draws", "n_grad_warmup", "n_grad_sampling", "seq")


def _group(arrays: dict, prefix: str) -> dict:
    return {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}


def recorded_config(run_dir: Path, run: dict) -> RunConfig:
    """The configuration of the newest env/<job>.json whose run_hash (with the fingerprints of
    run.json) equals run.json's; ConfigError if there is none."""
    env_dir = Path(run_dir) / io.rundir.ENV_DIR
    records = sorted(env_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in records:
        text = json.loads(path.read_text()).get("config")
        if text is None:
            continue
        cfg = from_toml(text)
        if run_hash(cfg, run.get("fingerprints", {})) == run.get("run_hash"):
            return cfg
    raise ConfigError(
        f"{env_dir}: no job record holds the configuration of this run (run_hash "
        f"{run.get('run_hash')!r}); run fli warmup / sample once, or pass the config"
    )


def _kernel(header: dict):
    settings = dict(header["kernel"])
    return make_kernel(settings.pop("name"), **settings)


def _transform(run_dir: Path, chain: int, run: dict, header: dict, arrays: dict):
    """(transform, tparams) of the checkpoint (warmup) or of the tuning file."""
    if header["phase"] == "warmup":
        return transforms.from_arrays(_group(arrays, "transform."))
    path = tuning_path(run_dir, chain)
    _, tparams, meta = read_tuning(path, model_hash=run["model_hash"])
    if meta["checksum"] != header.get("tuning_checksum"):
        raise ConfigError(f"{path} is not the tuning chain {chain} was sampled with")
    return transforms.make_transform(meta["transform_kinds"]), tparams


def canonical_state(run_dir: Path, chain: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """(checkpoint header, theta_u (n_theta,), w (ng, ng, ng)) of the newest valid checkpoint;
    ConfigError if the chain has none or belongs to another run."""
    run = io.read_run(run_dir)
    state = io.load_latest(io.chain_dir(run_dir, chain))
    if state is None:
        raise ConfigError(f"chain {chain} of {run_dir} has no checkpoint; run fli warmup first")
    header, arrays, _ = state
    if header.get("model_hash") != run["model_hash"]:
        raise ConfigError(f"chain {chain} has another model_hash than {run_dir}/run.json")
    kernel = _kernel(header)
    q = kernel.position(kernel.from_arrays(_group(arrays, "kernel.")))
    transform, tparams = _transform(run_dir, chain, run, header, arrays)
    grid = run["payload"]["grid"]
    aux = transforms.make_aux(mode_table(grid["ng"], run["payload"]["data"]["box"]))
    theta_u, w, _ = transform.forward(tparams, q, aux)
    return header, np.asarray(theta_u, np.float64), np.asarray(w, np.float64)


def export_state(run_dir: Path, chain: int, out: Path, *, cfg: RunConfig | None = None) -> dict:
    """Write one npz (atomic): "theta_u" (n_theta,), "w" (ng, ng, ng), "names" (sampled names),
    "values.<name>" (constrained values, 0-d) and "__meta__" (JSON: run_dir, chain, phase,
    counters, model_hash, run_hash).  Returns the metadata."""
    run_dir = Path(run_dir)
    run = io.read_run(run_dir)
    cfg = recorded_config(run_dir, run) if cfg is None else cfg
    header, theta_u, w = canonical_state(run_dir, chain)
    pset = params.build_param_set(cfg)
    values, _ = params.constrain(pset, jnp.asarray(theta_u))
    meta = {
        "run_dir": str(run_dir),
        "chain": chain,
        "phase": header["phase"],
        "model_hash": run["model_hash"],
        "run_hash": run["run_hash"],
        **{k: header.get(k) for k in _COUNTERS},
    }
    arrays = {
        "theta_u": theta_u,
        "w": w,
        "names": np.array(pset.names, dtype=np.str_),
        **{f"values.{k}": np.asarray(v, np.float64) for k, v in values.items()},
        META_KEY: np.array(json.dumps(meta, sort_keys=True)),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    io.write_npz_atomic(Path(out), arrays)
    return meta
