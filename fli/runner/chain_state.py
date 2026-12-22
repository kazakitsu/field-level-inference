"""What a chain carries between transitions, and its checkpoint form (design 6.3).

`ChainState` is the in-memory state of one chain.  `fresh_state` builds it before the first
transition, `checkpoint_header` / `checkpoint_arrays` / `checkpoint_sidecars` pack it for
`fli.io.commit`, and `restore_state` rebuilds it from a committed checkpoint after the resume
checks (`check_run_record`, `check_header`).  Packing and restoring are exact: a restored state
continues bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from fli import adapt, io, transforms
from fli.config import ConfigError
from fli.runner import batches
from fli.runner.context import RunContext
from fli.runner.datafiles import load_initial_ic
from fli.runner.init import initial_canonical
from fli.runner.tuning import kernel_settings, read_tuning, tuning_path

__all__ = [
    "ChainState",
    "schedule_list",
    "empty_trace",
    "fresh_state",
    "check_run_record",
    "check_header",
    "restore_state",
    "checkpoint_header",
    "checkpoint_arrays",
    "checkpoint_sidecars",
]

# Header counters restored as int and as float.
_INT_COUNTERS = ("t_warmup", "t_sampling", "n_grad_warmup", "n_grad_sampling")
_FLOAT_COUNTERS = ("seconds_warmup", "seconds_sampling")
# Sidecars of a sampling checkpoint (design 6.4: IC sums and the best state).
_SIDECAR_KEYS = {"icsums": ("count", "sum_g", "sum_g2"), "icmap": ("map_logp", "map_w")}


@dataclass
class ChainState:
    """In-memory state of one chain; what a checkpoint stores (design 6.3).

    In the warmup: da (dual averaging), acc (window sums), window_theta (n_rows, n_theta), trace
    (the warmup so far).  While sampling: ic (IC reductions, `batches.zero_ic` layout)."""

    phase: str
    schedule: tuple
    follower: str | None
    kstate: Any
    tparams: tuple
    tuned: dict
    da: Any = None
    acc: dict | None = None
    window_theta: np.ndarray | None = None
    trace: dict = field(default_factory=dict)
    windows: list = field(default_factory=list)
    ic: dict | None = None
    t_warmup: int = 0
    t_sampling: int = 0
    n_grad_warmup: int = 0
    n_grad_sampling: int = 0
    seconds_warmup: float = 0.0
    seconds_sampling: float = 0.0
    seconds_per_transition: float | None = None
    seconds_per_gradient: float | None = None
    tuning_checksum: str | None = None
    seq: int = -1
    n_parts: int = 0
    n_draws: int = 0


def _group(arrays: dict, prefix: str) -> dict[str, np.ndarray]:
    return {k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)}


def _prefixed(prefix: str, arrays: dict) -> dict[str, np.ndarray]:
    return {prefix + k: np.asarray(v) for k, v in arrays.items()}


def empty_trace(n_theta: int) -> dict[str, np.ndarray]:
    """Zero-row warmup trace with the dtypes of `batches.make_warmup_piece` rows."""
    return {
        "theta_u": np.zeros((0, n_theta), np.float64),
        "step_size": np.zeros(0, np.float64),
        "accept_prob": np.zeros(0, np.float64),
        "n_grad": np.zeros(0, np.int32),
        "diverged": np.zeros(0, bool),
    }


def schedule_list(schedule) -> list[list]:
    """The schedule as JSON: [[kind, start, length], ...]."""
    return [[s.kind, s.start, s.length] for s in schedule]


def _schedule(ctx: RunContext, follower: str | None) -> tuple:
    """Fresh warmup (Stan windows) or, borrowing a tuning, one step-size buffer (design 6.7)."""
    s = ctx.cfg.sampler
    if follower is None:
        return adapt.warmup_schedule(s.warmup)
    return adapt.step_only_schedule(s.follower_warmup)


# ---------------------------------------------------------------------------------------------
# Fresh start
# ---------------------------------------------------------------------------------------------


def _borrowed(ctx: RunContext, path: Path) -> tuple[dict, tuple]:
    tuned, tparams, meta = read_tuning(path, model_hash=ctx.model_hash)
    if meta.get("transform_kinds") != list(ctx.transform.kinds):
        raise ConfigError(
            f"tuning file {path} has transform kinds {meta.get('transform_kinds')}; this run "
            f"uses {list(ctx.transform.kinds)}"
        )
    return tuned, tparams


def fresh_state(ctx: RunContext, chain: int, tuning_from: Path | None) -> tuple[ChainState, Any]:
    """The state before the first transition and the step size the warmup starts from
    (cfg.sampler.initial_step_size, or the borrowed one with `tuning_from`)."""
    cfg = ctx.cfg
    theta_u, w = initial_canonical(ctx, chain, load_initial_ic(cfg))
    follower = None if tuning_from is None else str(Path(tuning_from))
    if follower is None:
        tuned, tparams = {}, ctx.transform.identity(ctx.post.n_theta, cfg.grid.ng)
        eps = jnp.asarray(cfg.sampler.initial_step_size, jnp.float64)
    else:
        tuned, tparams = _borrowed(ctx, Path(follower))
        eps = jnp.asarray(tuned["step_size"], jnp.float64)
    ctx.transform.validate(tparams, ctx.taux)
    q = batches.inverse_fn(ctx)(tparams, jnp.asarray(theta_u), jnp.asarray(w))
    state = ChainState(
        phase="warmup",
        schedule=_schedule(ctx, follower),
        follower=follower,
        kstate=batches.init_state_fn(ctx)(tparams, ctx.data, q),
        tparams=tparams,
        tuned=tuned,
        da=adapt.da_init(eps, cfg.sampler.target_accept),
        acc=batches.zero_window(ctx),
        window_theta=np.zeros((0, ctx.post.n_theta), np.float64),
        trace=empty_trace(ctx.post.n_theta),
    )
    return state, eps


# ---------------------------------------------------------------------------------------------
# Resume checks and restore
# ---------------------------------------------------------------------------------------------


def check_run_record(ctx: RunContext) -> None:
    """ConfigError if <run_dir>/run.json exists with another model_hash or run_hash."""
    if not (ctx.run_dir / io.rundir.RUN_FILE).is_file():
        return
    record = io.read_run(ctx.run_dir)
    for name in ("model_hash", "run_hash"):
        if record.get(name) != getattr(ctx, name):
            raise ConfigError(
                f"{ctx.run_dir / io.rundir.RUN_FILE} has {name}={record.get(name)!r} but this run "
                f"has {name}={getattr(ctx, name)!r}: a different posterior or sampler must not "
                "continue in this directory; use a new run_dir"
            )


def check_header(ctx: RunContext, chain: int, header: dict, tuning_from: Path | None) -> None:
    """ConfigError unless the checkpoint belongs to this posterior, sampler, chain and seed, and
    `tuning_from` (if given) is the one the chain was started with."""
    if header.get("model_hash") != ctx.model_hash:
        raise ConfigError(
            f"checkpoint of chain {chain} has model_hash={header.get('model_hash')!r} but this "
            f"run has {ctx.model_hash!r}: a different posterior must not continue this chain"
        )
    if header.get("run_hash") != ctx.run_hash:
        raise ConfigError(
            f"checkpoint of chain {chain} has run_hash={header.get('run_hash')!r} but this run "
            f"has {ctx.run_hash!r}: the sampler settings changed; restore them or use a new run"
        )
    if header.get("chain") != chain or header.get("seed") != ctx.cfg.sampler.seed:
        raise ConfigError(
            f"checkpoint (chain {header.get('chain')}, seed {header.get('seed')}) does not belong "
            f"to chain {chain} with sampler.seed = {ctx.cfg.sampler.seed}; restore the seed"
        )
    if tuning_from is not None and str(Path(tuning_from)) != header.get("follower"):
        raise ConfigError(
            f"tuning_from = {str(tuning_from)!r}: chain {chain} was started with tuning_from = "
            f"{header.get('follower')!r}; a started chain keeps its tuning"
        )


def _restore_warmup(ctx: RunContext, chain: int, st: ChainState, header: dict, arrays: dict):
    if schedule_list(st.schedule) != header.get("schedule"):
        raise ConfigError(
            f"the warmup settings changed: the config gives the schedule "
            f"{schedule_list(st.schedule)}, the checkpoint of chain {chain} was made with "
            f"{header.get('schedule')}; restore sampler.warmup / follower_warmup"
        )
    transform, st.tparams = transforms.from_arrays(_group(arrays, "transform."))
    if transform.kinds != ctx.transform.kinds:
        raise ConfigError(
            f"checkpoint of chain {chain} has transform kinds {list(transform.kinds)}; this "
            f"run uses {list(ctx.transform.kinds)}"
        )
    st.da = adapt.da_from_arrays(_group(arrays, "da."))
    st.acc = {k: jnp.asarray(v) for k, v in _group(arrays, "acc.").items()}
    st.window_theta = arrays["window.theta_u"]
    st.trace = _group(arrays, "trace.")


def _restore_after_warmup(ctx: RunContext, chain: int, cdir: Path, st: ChainState, header):
    """Transform arrays from the chain's tuning file (checksum as recorded); IC sidecars."""
    path = tuning_path(ctx.run_dir, chain)
    _, st.tparams, meta = read_tuning(path, model_hash=ctx.model_hash)
    if meta["checksum"] != st.tuning_checksum:
        raise ConfigError(
            f"{path} is not the tuning chain {chain} was sampled with (checksum differs); "
            "restore the original file"
        )
    if st.phase == "sampling":
        loaded = {}
        for name in _SIDECAR_KEYS:
            loaded.update(io.load_sidecar(cdir, name, header))
        st.ic = {k: jnp.asarray(v) for k, v in loaded.items()}


def restore_state(
    ctx: RunContext, chain: int, cdir: Path, header: dict, arrays: dict
) -> ChainState:
    """The state of a committed checkpoint (header already checked by `check_header`)."""
    follower = header.get("follower")
    st = ChainState(
        phase=header["phase"],
        schedule=_schedule(ctx, follower),
        follower=follower,
        kstate=ctx.kernel.from_arrays(_group(arrays, "kernel.")),
        tparams=(),
        tuned={k: jnp.asarray(v) for k, v in _group(arrays, "tuned.").items()},
        windows=list(header.get("windows", [])),
        tuning_checksum=header.get("tuning_checksum"),
        seconds_per_transition=header.get("seconds_per_transition"),
        # Absent from the checkpoints written before the budget fix: None (unknown).
        seconds_per_gradient=header.get("seconds_per_gradient"),
        seq=int(header["seq"]),
        n_parts=int(header.get("n_parts", 0)),
        n_draws=int(header.get("n_draws", 0)),
    )
    for name in _INT_COUNTERS:
        setattr(st, name, int(header[name]))
    for name in _FLOAT_COUNTERS:
        setattr(st, name, float(header[name]))
    if st.phase == "warmup":
        _restore_warmup(ctx, chain, st, header, arrays)
    else:
        _restore_after_warmup(ctx, chain, cdir, st, header)
    return st


# ---------------------------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------------------------


def checkpoint_header(ctx: RunContext, chain: int, st: ChainState) -> dict:
    """The header of a checkpoint (JSON); n_parts / n_draws are set by `fli.io.commit`."""
    in_warmup = st.phase == "warmup"
    return {
        "phase": st.phase,
        "chain": chain,
        "seed": ctx.cfg.sampler.seed,
        "model_hash": ctx.model_hash,
        "run_hash": ctx.run_hash,
        "segment": adapt.locate(st.schedule, st.t_warmup)[0] if in_warmup else len(st.schedule),
        "t_warmup": st.t_warmup,
        "t_sampling": st.t_sampling,
        "n_grad_warmup": st.n_grad_warmup,
        "n_grad_sampling": st.n_grad_sampling,
        "seconds_warmup": st.seconds_warmup,
        "seconds_sampling": st.seconds_sampling,
        "seconds_per_transition": st.seconds_per_transition,
        "seconds_per_gradient": st.seconds_per_gradient,
        "kernel": kernel_settings(ctx.kernel),
        "transform_kinds": list(ctx.transform.kinds),
        "schedule": schedule_list(st.schedule),
        "follower": st.follower,
        "windows": st.windows,
        "tuning_checksum": st.tuning_checksum,
    }


def checkpoint_arrays(ctx: RunContext, st: ChainState) -> dict[str, np.ndarray]:
    """ "kernel.*", "tuned.*"; in the warmup also "transform.*", "da.*", "acc.*",
    "window.theta_u" and "trace.*" (afterwards the transform is in the tuning file)."""
    out = _prefixed("kernel.", ctx.kernel.to_arrays(st.kstate))
    out.update(_prefixed("tuned.", st.tuned))
    if st.phase == "warmup":
        out.update(_prefixed("transform.", transforms.to_arrays(ctx.transform, st.tparams)))
        out.update(_prefixed("da.", adapt.da_to_arrays(st.da)))
        out.update(_prefixed("acc.", st.acc))
        out["window.theta_u"] = np.asarray(st.window_theta)
        out.update(_prefixed("trace.", st.trace))
    return out


def checkpoint_sidecars(st: ChainState) -> dict | None:
    """While sampling: "icsums" (count, sum_g, sum_g2) and "icmap" (map_logp, map_w)."""
    if st.phase != "sampling":
        return None
    ic = {k: np.asarray(v) for k, v in st.ic.items()}
    return {name: {k: ic[k] for k in keys} for name, keys in _SIDECAR_KEYS.items()}
