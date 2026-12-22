"""The commands `fli bench`, `fli mock`, `fli status` and `fli export-state`.

The cost of one gradient of a configuration (`fli bench`; design 6.8, acceptance criteria).

Builds the context as `fli sample` does (or, with `mock=True`, with the observed field replaced by
a mock drawn at the truth values as in `fli mock`, so that no data file is needed), then times
(i) the canonical log density (forward model and likelihood only) and (ii) value_and_grad of the
sampler-coordinate log density at the identity transform, both at the initial state of the
configured chain: compile seconds, and the minimum and median seconds per call over `repeat`
calls after the first.  Memory: the device's peak bytes in use when the backend reports it, else
the process's maximum resident set size.

Mock data of a configured model (`fli mock`): the model at given parameter values plus noise.

The posterior is built with `fli.posterior.build_posterior` alone, which never reads data.file
(only `runner.context.build_context` does), so the command needs no data file.  Only the
gaussian_k likelihood (its noise power is exp(log_Perr)).  Fourier conventions: `fli.ic`.

Status of a run directory (`fli status`; design 5.4, 6.8): read-only.

`chain_status` reads the newest valid checkpoint (header and step size) and the events of one
chain; `run_status` adds the run record and, once a chain has MIN_SUMMARY_DRAWS draws, a summary
of the draws: per parameter mean, sd, the four ESS estimators and their minimum, R-hat; the
efficiency per 1000 gradients of all chains; divergences, acceptance, gradients per draw; and the
energy diagnostics.  The status functions (`chain_status`, `run_status`, `format_status`) write
nothing to the run directory.

Export the newest committed state of a chain in canonical coordinates (`fli export-state`;
design 6.3: the hand-over format to a run with another configuration).

The sampler coordinates q of the checkpoint are mapped to the canonical (theta_u, w) with the
transform arrays of the checkpoint (warmup) or of the chain's tuning file (afterwards; its
checksum must be the recorded one).  The constrained values need the parameter structure, which
comes from the configuration recorded in env/<job>.json by `fli warmup` / `fli sample` (the
newest record whose configuration reproduces the run_hash of run.json), or from `cfg`.
"""

from __future__ import annotations

import io as _bytes_io
import json
import math
import resource
import statistics
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fli import diagnostics, forward, io, params, transforms
from fli.config import ConfigError, RunConfig, UnsupportedError, file_sha256, run_hash
from fli.config_toml import from_toml
from fli.ic import hermitize_kz0, mode_table
from fli.kernels import make_kernel
from fli.posterior import (
    PART_NAMES,
    Posterior,
    PosteriorData,
    build_posterior,
    logp_canonical,
    parameter_values,
)
from fli.runner.batches import STAT_NAMES
from fli.runner.context import build_context
from fli.runner.datafiles import environment_record, fingerprints, load_initial_ic
from fli.runner.init import initial_canonical
from fli.runner.target import logdensity_fn
from fli.runner.tuning import read_tuning, tuning_path

__all__ = [
    "DEFAULT_REPEAT",
    "bench",
    "flatten",
    "peak_memory",
    "truth_theta_u",
    "make_mock",
    "write_mock",
    "MIN_SUMMARY_DRAWS",
    "chain_status",
    "run_status",
    "format_status",
    "recorded_config",
    "canonical_state",
    "export_state",
]


# Calls timed after the first one (stage-2 CLI addendum C).
DEFAULT_REPEAT = 5
# Seeds of the mock of `bench(mock=True)` (those of `fli mock`).
MOCK_SEED_IC, MOCK_SEED_NOISE = 1, 2
# ru_maxrss is in KiB on Linux (getrusage(2)).
_MAXRSS_UNIT_BYTES = 1024

# The only likelihood whose noise model `make_mock` / `fli mock` draws (stage-2 CLI brief).
SUPPORTED_LIKELIHOOD = "gaussian_k"
# Relative tolerance between a given truth value of a fixed parameter and its configured value.
_FIXED_RTOL = 1.0e-12

# Fewest draws of a chain before the summary is computed (stage-2 CLI brief).
MIN_SUMMARY_DRAWS = 20
# Saved per-draw scalars that are not parameters (densities, statistics, bookkeeping).
NON_PARAMETERS = frozenset(
    PART_NAMES + STAT_NAMES + ("chi2", "logp", "potential_energy", "logdensity_q", "transition")
)
# Events that end an `advance` call.
_END_EVENTS = ("complete", "paused")
_COUNTERS = (
    "t_warmup",
    "t_sampling",
    "n_draws",
    "n_grad_warmup",
    "n_grad_sampling",
    "seconds_warmup",
    "seconds_sampling",
)

META_KEY = "__meta__"
# Header counters copied into the exported metadata.
_EXPORT_COUNTERS = ("t_warmup", "t_sampling", "n_draws", "n_grad_warmup", "n_grad_sampling", "seq")


# --- fli bench ---


def peak_memory() -> dict:
    """{"bytes", "source"}: device memory_stats()["peak_bytes_in_use"] if the backend provides
    it ("device_peak_bytes_in_use"), else the process's maximum resident set size ("max_rss")."""
    try:
        stats = jax.devices()[0].memory_stats()
    except Exception:  # backends without memory statistics raise or return None
        stats = None
    if stats and "peak_bytes_in_use" in stats:
        return {"bytes": int(stats["peak_bytes_in_use"]), "source": "device_peak_bytes_in_use"}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * _MAXRSS_UNIT_BYTES
    return {"bytes": int(rss), "source": "max_rss"}


def _time_calls(fn: Callable, args: tuple, repeat: int) -> dict:
    """Compile seconds (lower + compile), and min / median seconds of `repeat` calls after the
    first call of the compiled function."""
    t0 = time.perf_counter()
    compiled = fn.lower(*args).compile()
    compile_seconds = time.perf_counter() - t0
    jax.block_until_ready(compiled(*args))
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(compiled(*args))
        times.append(time.perf_counter() - t0)
    return {
        "compile_seconds": compile_seconds,
        "seconds_min": min(times),
        "seconds_median": statistics.median(times),
    }


def _context(cfg: RunConfig, mock: bool):
    if not mock:
        return build_context(cfg)
    post, cosmo_arrays = build_posterior(cfg)
    truth = dict(cfg.init.values)
    data = make_mock(post, cosmo_arrays, truth, seed_ic=MOCK_SEED_IC, seed_noise=MOCK_SEED_NOISE)
    return build_context(cfg, observed=data["data_k"])


def bench(cfg: RunConfig, *, repeat: int = DEFAULT_REPEAT, mock: bool = False) -> dict:
    """The measurements of `fli bench` (seconds, bytes) and the description of the problem."""
    if repeat < 1:
        raise ConfigError(f"--repeat {repeat}: give at least 1 timed call")
    t0 = time.perf_counter()
    ctx = _context(cfg, mock)
    context_seconds = time.perf_counter() - t0
    theta_u, w = initial_canonical(ctx, cfg.sampler.chain, load_initial_ic(cfg))
    theta_u, w = jnp.asarray(theta_u), jnp.asarray(w)
    tparams = ctx.transform.identity(ctx.post.n_theta, cfg.grid.ng)
    q = ctx.transform.inverse(tparams, theta_u, w, ctx.taux)

    def density(theta_u, w, data):
        return logp_canonical(ctx.post, data, theta_u, w)[0]

    def gradient(tparams, data, q):
        return jax.value_and_grad(logdensity_fn(ctx, tparams, data))(q)

    env = environment_record(cfg)
    device = jax.devices()[0]
    return {
        "context_seconds": context_seconds,
        "logdensity": _time_calls(jax.jit(density), (theta_u, w, ctx.data), repeat),
        "value_and_grad": _time_calls(jax.jit(gradient), (tparams, ctx.data, q), repeat),
        "memory": peak_memory(),
        "repeat": repeat,
        "mock": mock,
        "ng": cfg.grid.ng,
        "ng_L": cfg.grid.ng_L,
        "ng_E": cfg.grid.ng_E,
        "n_theta": ctx.post.n_theta,
        "likelihood": cfg.likelihood.kind,
        "d_obs": float(ctx.data.like.d_obs),
        "backend": jax.default_backend(),
        "device": str(device),
        "versions": env["versions"],
    }


def flatten(result: dict, prefix: str = "") -> list[tuple[str, object]]:
    """(dotted key, value) pairs of a nested result, for one line per number."""
    out = []
    for key, value in result.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out += flatten(value, name + ".")
        else:
            out.append((name, value))
    return out


# --- fli mock ---


def _amplitude(pset, truth: Mapping[str, float]) -> float | None:
    """The truth of A (given, or fixed), used to convert a pair member given on the other side."""
    if "A" in truth:
        return float(truth["A"])
    return dict(pset.fixed).get("A")


def _sampled_value(spec, pset, truth: Mapping[str, float]) -> float | None:
    """Truth of a sampled variable, directly or from the other member of its bias pair."""
    if spec.name in truth:
        return float(truth[spec.name])
    pair = spec.pair
    if pair is None:
        return None
    other = pair.plain if spec.name == pair.scaled else pair.scaled
    a = _amplitude(pset, truth)
    if other not in truth or a is None:
        return None
    factor = a**pair.power
    return factor * truth[other] if spec.name == pair.scaled else truth[other] / factor


def truth_theta_u(post: Posterior, truth: Mapping[str, float]) -> tuple[np.ndarray, dict]:
    """(theta_u (n_theta,) float64, {sampled name: value}) of the truth values.

    Every sampled variable needs a value (pair members may be given on either side, converted
    with the truth of A); a fixed parameter keeps its configured value, and a truth value given
    for it must equal that value.  ConfigError naming the missing or inconsistent names."""
    pset = post.pset
    values, missing = {}, []
    for spec in pset.sampled:
        value = _sampled_value(spec, pset, truth)
        if value is None:
            missing.append(spec.name)
        else:
            values[spec.name] = value
    if missing:
        raise ConfigError(
            f"truth values missing for {missing}: give them as init values of the config or "
            "with --set NAME=VALUE"
        )
    for name, fixed in pset.fixed:
        if name in truth and not math.isclose(truth[name], fixed, rel_tol=_FIXED_RTOL):
            raise ConfigError(
                f"truth {name} = {truth[name]!r} differs from its fixed value {fixed!r} in the "
                "config; the model can only produce the fixed value"
            )
    return params.unconstrain(pset, values), values


def make_mock(
    post: Posterior, cosmo_arrays, truth: Mapping[str, float], *, seed_ic: int, seed_noise: int
) -> dict:
    """Mock data of a posterior at the truth values.

    w_true: (ng, ng, ng) float64 ~ N(0, 1) (numpy default_rng(seed_ic)); model_true_k: the model
    field at the truth, complex (ng_E, ng_E, ng_E // 2 + 1); noise_k: rfftn(norm="forward") of
    white noise of variance Perr ng_E^3 / V per cell (default_rng(seed_noise)), Perr =
    exp(log_Perr), so <|noise_k|^2> = Perr / V; data_k = model_true_k + noise_k with an exactly
    Hermitian m_z = 0 plane (complex128).  Also theta_u_true and the sampled truth values."""
    if post.cfg.likelihood.kind != SUPPORTED_LIKELIHOOD:
        raise UnsupportedError(
            f"likelihood.kind = {post.cfg.likelihood.kind!r}: fli mock draws only the "
            f"{SUPPORTED_LIKELIHOOD} noise"
        )
    theta_u, values_true = truth_theta_u(post, truth)
    n, n_e = post.ng, post.cfg.grid.ng_E
    w_true = np.random.default_rng(seed_ic).standard_normal((n, n, n))
    data = PosteriorData(like=None, cosmo=cosmo_arrays)  # the model never reads the data
    values, pk_table, _, _ = parameter_values(post, data, theta_u)
    model_true_k = np.asarray(
        forward.model_field_k(
            post.model, post.cfg.model, post.pset.damping, pk_table, values, w_true
        )
    )
    perr = math.exp(float(values["log_Perr"]))
    white = np.random.default_rng(seed_noise).standard_normal((n_e, n_e, n_e))
    sigma = math.sqrt(perr * n_e**3 / post.table.volume)
    noise_k = np.fft.rfftn(white * sigma, norm="forward")
    return {
        "w_true": w_true,
        "theta_u_true": theta_u,
        "values": values_true,
        "model_true_k": model_true_k,
        "noise_k": noise_k,
        "data_k": hermitize_kz0(model_true_k + noise_k),
    }


def _npy_bytes(array: np.ndarray) -> bytes:
    buf = _bytes_io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def write_mock(
    cfg: RunConfig, prefix: str, truth: Mapping[str, float], *, seed_ic: int, seed_noise: int
) -> dict[str, Path]:
    """`make_mock` of the posterior of cfg, written atomically: PREFIX_data.npy (data_k,
    complex128 rfftn layout of the output grid), PREFIX_w_true.npy (float64) and
    PREFIX_truth.json (truth values, seeds, sha256 of the two files, versions).  Returns the
    three paths.  Reads no data file."""
    post, cosmo_arrays = build_posterior(cfg)
    mock = make_mock(post, cosmo_arrays, truth, seed_ic=seed_ic, seed_noise=seed_noise)
    paths = {
        "data": Path(f"{prefix}_data.npy"),
        "w_true": Path(f"{prefix}_w_true.npy"),
        "truth": Path(f"{prefix}_truth.json"),
    }
    paths["data"].parent.mkdir(parents=True, exist_ok=True)
    io.write_bytes_atomic(paths["data"], _npy_bytes(np.asarray(mock["data_k"], np.complex128)))
    io.write_bytes_atomic(paths["w_true"], _npy_bytes(np.asarray(mock["w_true"], np.float64)))
    versions = fingerprints(cfg, observed=mock["data_k"])
    versions.pop("data.file")
    record = {
        "values": mock["values"],
        "given": dict(truth),
        "seed_ic": seed_ic,
        "seed_noise": seed_noise,
        "sha256": {k: file_sha256(str(paths[k])) for k in ("data", "w_true")},
        "versions": versions,
    }
    io.write_json_atomic(paths["truth"], json.loads(json.dumps(record)))
    return paths


# --- fli status ---


def _step_size(arrays: dict) -> float | None:
    """The tuned step size, or in the warmup the current one of the dual averaging."""
    if "tuned.step_size" in arrays:
        return float(arrays["tuned.step_size"])
    if "da.log_step_size" in arrays:
        return float(math.exp(float(arrays["da.log_step_size"])))
    return None


def _env_process_starts(run_dir: Path, job: str) -> list[float]:
    """process_start_time of the job records env/<job>.json and env/<job>_<i>.json."""
    starts = []
    for path in (Path(run_dir) / io.rundir.ENV_DIR).glob(f"{job}*.json"):
        if path.stem != job and not path.stem.startswith(f"{job}_"):
            continue
        try:
            start = json.loads(path.read_text()).get("process_start_time")
        except (OSError, ValueError):
            continue
        if isinstance(start, (int, float)):
            starts.append(float(start))
    return starts


def first_draw_seconds(run_dir: Path, events: list[dict]) -> float | None:
    """Wall seconds from the start of the process that committed the first draw of a chain to
    that commit: the first "sampling_batch" event (logged after its commit), the job of the
    "start" / "resume" event before it, and the latest process_start_time of that job's
    records in env/ that is not later than the commit.  None if any of these is missing."""
    batch = next((i for i, e in enumerate(events) if e.get("kind") == "sampling_batch"), None)
    if batch is None:
        return None
    opened = [e for e in events[:batch] if e.get("kind") in ("start", "resume")]
    job = opened[-1].get("job") if opened else None
    if not job:
        return None
    t_commit = float(events[batch]["t"])
    starts = [s for s in _env_process_starts(run_dir, job) if s <= t_commit]
    return t_commit - max(starts) if starts else None


def chain_status(run_dir: Path, chain: int) -> dict:
    """{"chain", "phase" ("not started" without a checkpoint), t_warmup, t_sampling, n_draws,
    n_grad_warmup, n_grad_sampling, seconds_warmup, seconds_sampling, "step_size",
    "last_commit" (unix time of the checkpoint file), "last_status" ("complete" / "paused" of
    the last advance, None if none ended), "locked" (LOCK present), "first_draw_seconds"
    (`first_draw_seconds`)}."""
    cdir = io.chain_dir(run_dir, chain)
    events = io.read_events(cdir)
    ends = [e for e in events if e.get("kind") in _END_EVENTS]
    out = {
        "chain": chain,
        "last_status": ends[-1]["kind"] if ends else None,
        "locked": (cdir / "LOCK").exists(),
        "first_draw_seconds": first_draw_seconds(run_dir, events),
    }
    state = io.load_latest(cdir)
    if state is None:
        return {**out, "phase": "not started", **dict.fromkeys(_COUNTERS, 0), "step_size": None,
                "last_commit": None}  # fmt: skip
    header, arrays, path = state
    out.update({key: header.get(key, 0) for key in _COUNTERS})
    out.update(
        phase=header["phase"],
        step_size=_step_size(arrays),
        last_commit=Path(path).stat().st_mtime,
    )
    return out


def _parameter_names(draws: dict) -> list[str]:
    return sorted(k for k, v in draws.items() if v.ndim == 2 and k not in NON_PARAMETERS)


def _parameters(draws: dict) -> dict:
    out = {}
    for name in _parameter_names(draws):
        x = np.asarray(draws[name], dtype=float)
        out[name] = {
            "mean": float(np.mean(x)),
            "sd": float(np.std(x, ddof=1)),
            "ess": diagnostics.ess_min(x),
            "rhat": diagnostics.rank_normalized_split_rhat(x),
        }
    return out


def _summary(draws: dict, run: dict) -> dict:
    """Summary of the stacked draws (chains, draws, ...)."""
    per_param = _parameters(draws)
    finite = {k: v["ess"]["min"] for k, v in per_param.items() if np.isfinite(v["ess"]["min"])}
    worst = min(finite, key=finite.get) if finite else None
    min_ess = finite[worst] if worst else float("nan")
    n_grad = float(np.sum(draws["n_grad"]))
    summary = {
        "n_chains": int(draws["n_grad"].shape[0]),
        "n_draws": int(draws["n_grad"].shape[1]),
        "parameters": per_param,
        "min_ess": {"value": min_ess, "parameter": worst},
        "efficiency": diagnostics.efficiency(min_ess, n_grad),
        "divergences": int(np.sum(draws["diverged"])),
        "mean_accept_prob": float(np.mean(draws["accept_prob"])),
        "mean_grads_per_draw": float(np.mean(draws["n_grad"])),
    }
    if {"dim", "d_obs", "names"} <= set(run):
        summary["energy"] = diagnostics.energy_diagnostics(
            np.asarray(draws["theta_u"], dtype=float),
            -np.asarray(draws["logdensity_q"], dtype=float),
            run["dim"],
            run["d_obs"],
            run["names"],
            energy=np.asarray(draws["energy"], dtype=float),
        )
    return summary


def run_status(run_dir: Path) -> dict:
    """{"run": the run record (without the payload), "chains": {c: chain_status}, "summary":
    `_summary` of the chains with >= MIN_SUMMARY_DRAWS draws, cut to their common number of
    draws (absent if no chain has that many)}."""
    run_dir = Path(run_dir)
    run_file = run_dir / io.rundir.RUN_FILE
    run = io.read_run(run_dir) if run_file.is_file() else {}
    run = {k: v for k, v in run.items() if k != "payload"}
    chains = {c: chain_status(run_dir, c) for c in io.chain_numbers(run_dir)}
    out = {"run_dir": str(run_dir), "run": run, "chains": chains}
    ready = [c for c, s in chains.items() if s["n_draws"] >= MIN_SUMMARY_DRAWS]
    if ready:
        out["summary"] = _summary(io.load_chains(run_dir, chains=ready), run)
    return out


def _fmt(value, spec: str) -> str:
    if value is None:
        return "-"
    return format(value, spec)


def _chain_rows(status: dict) -> list[str]:
    head = (
        f"{'chain':>5} {'phase':<11} {'t_warmup':>8} {'n_draws':>7} {'t_sampl':>7} "
        f"{'step':>9} {'grad_w':>8} {'grad_s':>8} {'last':<8} {'1st_draw_s':>10}"
    )
    rows = [head]
    for c, s in status["chains"].items():
        rows.append(
            f"{c:>5} {s['phase']:<11} {s['t_warmup']:>8} {s['n_draws']:>7} {s['t_sampling']:>7} "
            f"{_fmt(s['step_size'], '9.4g')} {s['n_grad_warmup']:>8} {s['n_grad_sampling']:>8} "
            f"{s['last_status'] or '-':<8} {_fmt(s['first_draw_seconds'], '10.1f')}"
        )
    return rows


def _summary_rows(summary: dict) -> list[str]:
    rows = [
        f"summary over {summary['n_chains']} chains x {summary['n_draws']} draws",
        f"{'parameter':<12} {'mean':>11} {'sd':>10} {'ess_min':>8} {'rhat':>6}",
    ]
    for name, p in summary["parameters"].items():
        rows.append(
            f"{name:<12} {p['mean']:>11.5g} {p['sd']:>10.4g} {p['ess']['min']:>8.1f} "
            f"{p['rhat']:>6.3f}"
        )
    m, eff = summary["min_ess"], summary["efficiency"]["ess_per_1000_grad"]
    rows.append(f"min ESS {m['value']:.1f} ({m['parameter']}); ESS per 1000 gradients {eff:.3g}")
    rows.append(
        f"divergences {summary['divergences']}; mean accept_prob "
        f"{summary['mean_accept_prob']:.3f}; gradients per draw "
        f"{summary['mean_grads_per_draw']:.1f}"
    )
    energy = summary.get("energy")
    if energy is not None:
        rows.append(
            f"Var(U)/(d/2) {energy['var_U_over_half_dim']:.3g}; E-BFMI "
            f"{energy.get('ebfmi', float('nan')):.3g}; predicted tau_E "
            f"{energy['tau_energy_pred']:.3g}"
        )
    return rows


def format_status(status: dict) -> str:
    """The compact table of `run_status` printed by `fli status`."""
    run = status["run"]
    lines = [
        f"run {status['run_dir']}",
        f"model_hash {run.get('model_hash', '-')}  run_hash {run.get('run_hash', '-')}",
        *_chain_rows(status),
    ]
    if "summary" in status:
        lines += _summary_rows(status["summary"])
    return "\n".join(lines)


# --- fli export-state ---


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
        **{k: header.get(k) for k in _EXPORT_COUNTERS},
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
