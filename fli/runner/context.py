"""The static context of a run: everything built once from the config (design 3.4, 6.2).

A RunContext holds the host-side description of the posterior and its device data, the Core
coordinate transform of the sampler ("global_affine", "fourier_diag") with its static arrays, the
kernel, and the two hashes.  Nothing in it changes while a chain runs; the arrays that do change
(transform params, kernel state, ...) travel explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fli import io
from fli.config import RunConfig
from fli.config_hash import model_hash, run_hash, run_payload
from fli.ic import mode_table
from fli.kernels import Kernel, make_kernel
from fli.posterior import Posterior, PosteriorData, build_posterior, prepare_data
from fli.runner.datafiles import fingerprints, load_observed
from fli.transforms import CORE_KINDS, Transform, make_aux, make_transform

__all__ = ["RunContext", "build_context", "run_record", "init_run_dir"]


@dataclass(frozen=True, eq=False)
class RunContext:
    """Static description of one run (hashes by identity).

    cfg           the run configuration
    run_dir       the run directory (cfg.output.run_dir)
    post, data    the posterior (fli.posterior) and its device data
    transform     the Core transform chain ("global_affine", "fourier_diag")
    taux          fli.transforms.make_aux of the LINEAR grid (ng, box): "band", "mult"
    kernel        make_kernel(cfg.sampler.kernel, max_num_doublings=cfg.sampler.max_doublings)
    model_hash, run_hash, fingerprints   design 6.2
    """

    cfg: RunConfig
    run_dir: Path
    post: Posterior
    data: PosteriorData
    transform: Transform
    taux: dict
    kernel: Kernel
    model_hash: str
    run_hash: str
    fingerprints: dict


def build_context(cfg: RunConfig, *, observed: np.ndarray | None = None) -> RunContext:
    """Builds everything static.  `observed` replaces the reading of data.file (tests); its
    fingerprint is then the hash of the array (`datafiles.fingerprints(..., observed=...)`) under
    the key "data.file", and no data file is read."""
    post, cosmo_arrays = build_posterior(cfg)
    prints = fingerprints(cfg, observed=observed)
    if observed is None:
        observed = load_observed(cfg)
    data = prepare_data(post, cosmo_arrays, observed)
    kernel = make_kernel(cfg.sampler.kernel, max_num_doublings=cfg.sampler.max_doublings)
    return RunContext(
        cfg=cfg,
        run_dir=Path(cfg.output.run_dir),
        post=post,
        data=data,
        transform=make_transform(CORE_KINDS),
        taux=make_aux(mode_table(cfg.grid.ng, cfg.data.box)),
        kernel=kernel,
        model_hash=model_hash(cfg, prints),
        run_hash=run_hash(cfg, prints),
        fingerprints=prints,
    )


def run_record(ctx: RunContext) -> dict:
    """The run-level facts recorded in run.json, identical for every chain and job of a run:
    model_hash, run_hash, fingerprints, payload (`config_hash.run_payload`), n_theta, names (the
    sampled variables in theta_u order), ng, dim (n_theta + ng^3) and d_obs (observed real
    degrees of freedom of the likelihood).  The per-job configuration goes to env/<job>.json
    (`datafiles.environment_record`)."""
    return {
        "model_hash": ctx.model_hash,
        "run_hash": ctx.run_hash,
        "fingerprints": dict(ctx.fingerprints),
        "payload": run_payload(ctx.cfg),
        "n_theta": ctx.post.n_theta,
        "names": list(ctx.post.pset.names),
        "ng": ctx.cfg.grid.ng,
        "dim": ctx.post.dim,
        "d_obs": float(ctx.data.like.d_obs),
    }


def init_run_dir(ctx: RunContext) -> str:
    """fli.io.init_run(run_dir, `run_record(ctx)`); returns "created" | "unchanged".
    ConfigError if run.json holds another model_hash or other run-level facts."""
    return io.init_run(ctx.run_dir, run_record(ctx))
