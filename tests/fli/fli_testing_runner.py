"""Shared helpers of the runner tests: the tiny K-lin problem, its mock data file, and contexts.

Tiny problem (stage-2 runner brief, Tests): ng = ng_E = 6 and ng_L = 6 (the smallest linear grid
PT_field accepts for ng = 6: `PT_field.Grid` needs an even n >= 4 and fli.config ng_L >= ng), box
1000 Mpc/h, kmax 0.03 h/Mpc (every non-DC, non-Nyquist mode of the 6^3 grid), pk = "file",
sampled A, growth_f, Ab1, c0, log_Perr (c2, c4 fixed at 0), max_doublings 4, warmup 30.

Compilation dominates the test time.  `relocate` gives a context of the same posterior in
another run directory (and with other output settings), so that the compiled loops of the runner
(memoized on the posterior object, not on the run directory) are shared between tests.
"""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import dataclasses
from pathlib import Path

import numpy as np

from fli.config import GridConfig, RunConfig
from fli.config_hash import model_hash, run_hash
from fli.posterior import build_posterior
from fli.runner.context import RunContext, build_context
from fli_testing import TRUTH, make_mock, small_config

TINY_NG = 6
TINY_NG_L = 6
TINY_SAMPLED = ("A", "growth_f", "Ab1", "c0", "log_Perr")
TINY_WARMUP = 30
TINY_DOUBLINGS = 4
TINY_SEED = 20261221
# Seeds of the mock IC and noise.
SEED_IC, SEED_NOISE = 11, 12


def tiny_config(run_dir: Path, data_file: Path, **overrides) -> RunConfig:
    """The tiny K-lin RunConfig; overrides: block -> dict of fields (merged with the tiny
    sampler / output / data settings) or "params" -> {name: Prior or None}."""
    blocks = {
        "data": {"file": str(data_file)},
        "sampler": {
            "warmup": TINY_WARMUP,
            "draws": 12,
            "max_doublings": TINY_DOUBLINGS,
            "seed": TINY_SEED,
        },
        "output": {"run_dir": str(run_dir)},
    }
    for block, fields in overrides.items():
        if block in blocks and isinstance(fields, dict):
            blocks[block] = {**blocks[block], **fields}
        else:
            blocks[block] = fields
    return small_config(
        ng=TINY_NG,
        grid=GridConfig(TINY_NG, TINY_NG_L, TINY_NG),
        sampled=TINY_SAMPLED,
        **blocks,
    )


def write_mock(cfg: RunConfig, path: Path, *, seed_noise: int = SEED_NOISE) -> dict:
    """Mock data of `cfg` at TRUTH (rfftn layout of the output grid, complex128) saved to
    `path` (.npy); returns the mock dict of `fli_testing.make_mock`."""
    post, cosmo_arrays = build_posterior(cfg)
    mock = make_mock(post, cosmo_arrays, TRUTH, seed_ic=SEED_IC, seed_noise=seed_noise)
    np.save(path, mock["data_k"])
    return mock


def with_settings(ctx: RunContext, **blocks) -> RunContext:
    """The context with fields of config blocks replaced (block -> dict of fields), hashes
    recomputed; the posterior object is kept.  Only for settings that do not change the
    posterior (sampler, output, init)."""
    cfg = ctx.cfg
    for block, fields in blocks.items():
        cfg = dataclasses.replace(
            cfg, **{block: dataclasses.replace(getattr(cfg, block), **fields)}
        )
    return dataclasses.replace(
        ctx,
        cfg=cfg,
        run_dir=Path(cfg.output.run_dir),
        model_hash=model_hash(cfg, ctx.fingerprints),
        run_hash=run_hash(cfg, ctx.fingerprints),
    )


def relocate(ctx: RunContext, run_dir: Path, **output_fields) -> RunContext:
    """The same posterior, kernel and transform in another run directory, with other output
    settings (thin, ic_pk, batch_seconds).  Shares the compiled runner loops with `ctx`."""
    return with_settings(ctx, output={"run_dir": str(run_dir), **output_fields})


def fresh_context(run_dir: Path, data_file: Path, **overrides) -> RunContext:
    """A newly built context of the tiny config (new posterior object: compiles anew)."""
    return build_context(tiny_config(run_dir, data_file, **overrides))


class CountingBudget:
    """A budget that allows `n` pieces / batches, then refuses (records the calls)."""

    def __init__(self, n: int) -> None:
        self.left = n
        self.calls = 0

    def allows(self, expected_seconds: float) -> bool:
        self.calls += 1
        if self.left <= 0:
            return False
        self.left -= 1
        return True

    def fit(self, expected_each: float, worst_each: float | None, n_max: int) -> int:
        """All of n_max if `allows` grants the piece, else 0 (one counted call per piece)."""
        return n_max if self.allows(n_max * expected_each) else 0

    def request_stop(self) -> None:
        self.left = 0
