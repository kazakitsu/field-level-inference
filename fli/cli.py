"""Command line of fli: `python -m fli <command> ...` (design 6.6, 6.8).

    fli init    CONFIG
    fli warmup  CONFIG [--chains SPEC] [--time-limit T] [--margin S] [--tuning-from PATH]
                       [--hard-exit | --no-hard-exit]
    fli sample  CONFIG [--chains SPEC] [--n-draws N] [... as warmup]
    fli status  RUN_DIR [--json]
    fli export-state RUN_DIR --chain C --out FILE.npz
    fli mock    CONFIG --out PREFIX [--seed-ic S] [--seed-noise S] [--set NAME=VALUE ...]
    fli bench   CONFIG [--repeat N] [--mock] [--json]

CONFIG is a TOML configuration file (fli.config_toml).

Every command prints one line per chain on stdout and details on stderr.  Exit codes: 0 when
the work is complete and also when a chain paused (time limit or signal: run the same command
again), 2 for a configuration error (message on stderr, no traceback), 3 when a chain was busy
(held by another process; the other chains were served).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from fli.config import ConfigError, RunConfig, load, run_hash
from fli.io import ChainBusyError, write_env
from fli.runner import budget as budget_mod
from fli.runner import commands as bench_mod
from fli.runner.chain import advance
from fli.runner.commands import export_state, format_status, run_status, write_mock
from fli.runner.context import RunContext, build_context, init_run_dir
from fli.runner.datafiles import environment_record, fingerprints
from fli.runner.tuning import tuning_path

__all__ = ["EXIT_OK", "EXIT_CONFIG", "EXIT_BUSY", "parse_chains", "parse_time_limit", "main"]

EXIT_OK, EXIT_CONFIG, EXIT_BUSY = 0, 2, 3
# Default --margin (design 6.6: 10 minutes).
DEFAULT_MARGIN = budget_mod.DEFAULT_MARGIN_SECONDS
# Metavar and help of the positional configuration argument.
CONFIG_METAVAR, CONFIG_HELP = "CONFIG", "TOML configuration file"
# Default seeds of `fli mock`.
DEFAULT_SEED_IC, DEFAULT_SEED_NOISE = 1, 2
_HMS = re.compile(r"^(\d+):([0-5]?\d):([0-5]?\d(?:\.\d*)?)$")
_NO_LIMIT = ("none", "inf", "unlimited")
# Contexts built in this process, by run_hash: commands run one after the other in one process
# (tests, notebooks) share the posterior and its compiled loops.  A run_hash fixes the posterior,
# the data content, the sampler coordinates and the numerics; only per-job settings differ.
_CONTEXTS: dict[str, RunContext] = {}


def parse_chains(spec: str | None, default: int) -> list[int]:
    """'0-3' -> [0, 1, 2, 3]; '0,2,5'; '4'; '0-1,5' (sorted, unique); None -> [default]."""
    if spec is None:
        return [default]
    chains: set[int] = set()
    for item in spec.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", item)
        if m is None or (m[2] is not None and int(m[2]) < int(m[1])):
            raise ConfigError(f"--chains {spec!r}: use e.g. 0-3, 0,2,5 or 4")
        chains.update(range(int(m[1]), int(m[2] or m[1]) + 1))
    return sorted(chains)


def parse_time_limit(text: str | None) -> float | None:
    """Seconds ('3600', '90.5') or HH:MM:SS -> seconds; 'none' -> None (no limit); None ->
    the SLURM job's remaining time (None outside SLURM)."""
    if text is None:
        return budget_mod.slurm_seconds_left()
    if text.strip().lower() in _NO_LIMIT:
        return None
    m = _HMS.match(text.strip())
    try:
        seconds = int(m[1]) * 3600.0 + int(m[2]) * 60.0 + float(m[3]) if m else float(text)
    except ValueError:
        seconds = -1.0
    if not seconds >= 0.0:
        raise ConfigError(f"--time-limit {text!r}: give seconds, HH:MM:SS or 'none'")
    return seconds


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _context(cfg: RunConfig) -> RunContext:
    """build_context, reusing in this process the posterior of an equal run_hash."""
    key = run_hash(cfg, fingerprints(cfg))
    base = _CONTEXTS.get(key)
    if base is None:
        base = _CONTEXTS[key] = build_context(cfg)
        return base
    return dataclasses.replace(base, cfg=cfg, run_dir=Path(cfg.output.run_dir))


def _tuning_from(arg: str | None, cfg: RunConfig) -> Path | None:
    """A tuning file, or a run directory plus cfg.sampler.tuning_chain (default 0)."""
    path = arg if arg is not None else cfg.sampler.tuning_from
    if path is None:
        return None
    path = Path(path)
    if path.is_dir():
        return tuning_path(path, cfg.sampler.tuning_chain or 0)
    return path


def _job() -> str:
    return os.environ.get("SLURM_JOB_ID") or f"local-{os.getpid()}"


def _chain_line(chain: int, result: dict) -> str:
    return (
        f"chain {chain}: {result['status']} phase={result['phase']} "
        f"t_warmup={result['t_warmup']} n_draws={result['n_draws']} "
        f"t_sampling={result['t_sampling']}"
    )


def _run_chains(args, goal: str) -> int:
    budget = budget_mod.TimeBudget(parse_time_limit(args.time_limit), args.margin)
    cfg = load(args.params)
    ctx = _context(cfg)
    _log(f"run {ctx.run_dir}: {init_run_dir(ctx)}; model_hash {ctx.model_hash}")
    job = _job()
    _log(f"job record {write_env(ctx.run_dir, job, environment_record(cfg))}")
    budget_mod.install_signal_handlers(budget)
    n_draws = args.n_draws if goal == "draws" else None
    tuning_from, code = _tuning_from(args.tuning_from, cfg), EXIT_OK
    for chain in parse_chains(args.chains, cfg.sampler.chain):
        try:
            result = advance(
                ctx, chain, goal=goal, n_draws=n_draws, budget=budget,
                tuning_from=tuning_from, job=job,
            )  # fmt: skip
        except ChainBusyError as exc:
            print(f"chain {chain}: busy", flush=True)
            _log(str(exc))
            code = EXIT_BUSY
            continue
        print(_chain_line(chain, result), flush=True)
    return code


def _cmd_init(args) -> int:
    ctx = _context(load(args.params))
    result = init_run_dir(ctx)
    print(f"{ctx.run_dir} model_hash={ctx.model_hash} run_hash={ctx.run_hash} {result}")
    return EXIT_OK


def _cmd_status(args) -> int:
    status = run_status(Path(args.run_dir))
    print(json.dumps(status, indent=1, default=str) if args.json else format_status(status))
    return EXIT_OK


def _cmd_export(args) -> int:
    meta = export_state(Path(args.run_dir), args.chain, Path(args.out))
    print(f"chain {args.chain}: exported {meta['phase']} state seq {meta['seq']} to {args.out}")
    return EXIT_OK


def _parse_set(items: Sequence[str]) -> dict[str, float]:
    out = {}
    for item in items:
        name, sep, value = item.partition("=")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            sep = ""
        if not sep or not name.strip():
            raise ConfigError(f"--set {item!r}: give NAME=VALUE with a number")
    return out


def _cmd_mock(args) -> int:
    cfg = load(args.params)
    truth = {**dict(cfg.init.values), **_parse_set(args.set)}
    paths = write_mock(cfg, args.out, truth, seed_ic=args.seed_ic, seed_noise=args.seed_noise)
    print(f"mock: {paths['data']} {paths['w_true']} {paths['truth']}")
    return EXIT_OK


def _cmd_bench(args) -> int:
    result = bench_mod.bench(load(args.params), repeat=args.repeat, mock=args.mock)
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        for key, value in bench_mod.flatten(result):
            print(f"{key} {value}")
    return EXIT_OK


def _add_run_options(p: argparse.ArgumentParser, *, draws: bool) -> None:
    p.add_argument("params", metavar=CONFIG_METAVAR, help=CONFIG_HELP)
    p.add_argument("--chains", help="chains to advance: 0-3, 0,2,5 or 4 (default sampler.chain)")
    if draws:
        p.add_argument("--n-draws", type=int, help="total draws per chain (default sampler.draws)")
    p.add_argument("--time-limit", help="seconds, HH:MM:SS or none (default: SLURM job end)")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN, help="seconds kept free")
    p.add_argument("--tuning-from", help="tuning file, or run directory (+ sampler.tuning_chain)")
    p.add_argument(
        "--hard-exit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="leave with os._exit after flushing (default: on unless on CPU)",
    )


def build_parser() -> argparse.ArgumentParser:
    """The argparse parser of every command."""
    parser = argparse.ArgumentParser(prog="fli", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="resolve the config and create the run directory").add_argument(
        "params", metavar=CONFIG_METAVAR, help=CONFIG_HELP
    )
    _add_run_options(sub.add_parser("warmup", help="run the warmup of chains"), draws=False)
    _add_run_options(sub.add_parser("sample", help="advance chains to their draws"), draws=True)
    p = sub.add_parser("status", help="phase, counts and diagnostics of a run")
    p.add_argument("run_dir")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("export-state", help="newest state of a chain in canonical coordinates")
    p.add_argument("run_dir")
    p.add_argument("--chain", type=int, required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("mock", help="mock data of the configured model")
    p.add_argument("params", metavar=CONFIG_METAVAR, help=CONFIG_HELP)
    p.add_argument("--out", required=True, help="prefix of the written files")
    p.add_argument("--seed-ic", type=int, default=DEFAULT_SEED_IC)
    p.add_argument("--seed-noise", type=int, default=DEFAULT_SEED_NOISE)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    p = sub.add_parser("bench", help="time and memory of one gradient of a configuration")
    p.add_argument("params", metavar=CONFIG_METAVAR, help=CONFIG_HELP)
    p.add_argument("--repeat", type=int, default=bench_mod.DEFAULT_REPEAT)
    p.add_argument("--mock", action="store_true", help="replace the data by a mock at the truth")
    p.add_argument("--json", action="store_true")
    return parser


_COMMANDS = {
    "init": _cmd_init,
    "warmup": lambda args: _run_chains(args, "tuned"),
    "sample": lambda args: _run_chains(args, "draws"),
    "status": _cmd_status,
    "export-state": _cmd_export,
    "mock": _cmd_mock,
    "bench": _cmd_bench,
}


def _hard_exit_wanted(args) -> bool:
    flag = getattr(args, "hard_exit", None)
    if flag is not None:
        return flag
    if not hasattr(args, "hard_exit"):
        return False
    import jax

    return jax.default_backend() != "cpu"  # design 6.6: teardown has hung on GPUs


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; returns the exit code (see the module docstring).  The signal handlers
    of the run commands are restored on return (in-process calls)."""
    args = build_parser().parse_args(argv)
    saved = {sig: signal.getsignal(sig) for sig in budget_mod.STOP_SIGNALS}
    try:
        code = _COMMANDS[args.command](args)
    except ConfigError as exc:  # UnsupportedError included
        _log(f"fli {args.command}: error: {exc}")
        code = EXIT_CONFIG
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)
    sys.stdout.flush()
    sys.stderr.flush()
    if _hard_exit_wanted(args):
        os._exit(code)
    return code
