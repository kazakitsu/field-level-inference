"""Status of a run directory (`fli status`; design 5.4, 6.8): read-only.

`chain_status` reads the newest valid checkpoint (header and step size) and the events of one
chain; `run_status` adds the run record and, once a chain has MIN_SUMMARY_DRAWS draws, a summary
of the draws: per parameter mean, sd, the four ESS estimators and their minimum, R-hat; the
efficiency per 1000 gradients of all chains; divergences, acceptance, gradients per draw; and the
energy diagnostics.  Nothing here writes to the run directory.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from fli import diagnostics, io
from fli.posterior import PART_NAMES
from fli.runner.batches import STAT_NAMES

__all__ = ["MIN_SUMMARY_DRAWS", "chain_status", "run_status", "format_status"]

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
