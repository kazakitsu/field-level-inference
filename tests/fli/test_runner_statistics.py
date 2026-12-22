"""Statistical check of the whole runner (slow): without data the chain returns the prior."""

import pytest

pytestmark = pytest.mark.slow

import fli  # noqa: E402, F401, I001  (enables x64 before anything else)

import dataclasses  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from fli.config import Normal, Uniform  # noqa: E402
from fli.diagnostics import ess_min  # noqa: E402
from fli.io import load_chain  # noqa: E402
from fli.likelihoods import GaussianKData  # noqa: E402
from fli.posterior import PosteriorData  # noqa: E402
from fli.runner.chain import advance  # noqa: E402
from fli.runner.context import build_context  # noqa: E402
from fli_testing_runner import tiny_config, write_mock  # noqa: E402

WARMUP = 150
DRAWS = 600
# Agreement within this many standard errors (stage-2 runner brief, test 16).
N_SIGMA = 5.0


def _prior_moments(prior) -> tuple[float, float]:
    if isinstance(prior, Uniform):
        return 0.5 * (prior.lo + prior.hi), (prior.hi - prior.lo) ** 2 / 12.0
    assert isinstance(prior, Normal)
    return prior.mean, prior.sd**2


def _standard_error(x: np.ndarray) -> float:
    """sd / sqrt(ESS), ESS = the smallest of the four estimators of fli.diagnostics.ess_min."""
    ess = ess_min(x[None, :])["min"]
    return float(np.std(x, ddof=1) / np.sqrt(ess))


def test_without_data_the_chain_returns_the_prior(tmp_path):
    data_file = tmp_path / "mock.npy"
    cfg = tiny_config(tmp_path / "run", data_file, sampler={"warmup": WARMUP})
    write_mock(cfg, data_file)
    ctx = build_context(cfg)
    like = ctx.data.like
    empty = GaussianKData(
        data_k=jnp.zeros_like(like.data_k),
        weight=jnp.zeros_like(like.weight),
        d_obs=jnp.zeros_like(like.d_obs),
        volume=like.volume,
    )
    ctx = dataclasses.replace(ctx, data=PosteriorData(like=empty, cosmo=ctx.data.cosmo))
    result = advance(ctx, 0, goal="draws", n_draws=DRAWS, batch_draws=100)
    assert result["status"] == "complete" and result["n_draws"] == DRAWS
    draws = load_chain(ctx.run_dir, 0)
    assert np.all(draws["log_like"] == 0.0)
    for spec in ctx.post.pset.sampled:
        x = draws[spec.name]
        mean, var = _prior_moments(spec.prior)
        dev2 = (x - mean) ** 2
        z_mean = (np.mean(x) - mean) / _standard_error(x)
        z_var = (np.mean(dev2) - var) / _standard_error(dev2)
        assert abs(z_mean) < N_SIGMA, (spec.name, z_mean)
        assert abs(z_var) < N_SIGMA, (spec.name, z_var)
