"""The cost of one gradient of a configuration (`fli bench`; design 6.8, acceptance criteria).

Builds the context as `fli sample` does (or, with `mock=True`, with the observed field replaced by
a mock drawn at the truth values as in `fli mock`, so that no data file is needed), then times
(i) the canonical log density (forward model and likelihood only) and (ii) value_and_grad of the
sampler-coordinate log density at the identity transform, both at the initial state of the
configured chain: compile seconds, and the minimum and median seconds per call over `repeat`
calls after the first.  Memory: the device's peak bytes in use when the backend reports it, else
the process's maximum resident set size.
"""

from __future__ import annotations

import resource
import statistics
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp

from fli.config import ConfigError, RunConfig
from fli.posterior import build_posterior, logp_canonical
from fli.runner.context import build_context
from fli.runner.datafiles import environment_record, load_initial_ic
from fli.runner.init import initial_canonical
from fli.runner.mock import make_mock
from fli.runner.target import logdensity_fn

__all__ = ["DEFAULT_REPEAT", "bench", "flatten", "peak_memory"]

# Calls timed after the first one (stage-2 CLI addendum C).
DEFAULT_REPEAT = 5
# Seeds of the mock of `bench(mock=True)` (those of `fli mock`).
MOCK_SEED_IC, MOCK_SEED_NOISE = 1, 2
# ru_maxrss is in KiB on Linux (getrusage(2)).
_MAXRSS_UNIT_BYTES = 1024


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
