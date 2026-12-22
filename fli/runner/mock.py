"""Mock data of a configured model (`fli mock`): the model at given parameter values plus noise.

The posterior is built with `fli.posterior.build_posterior` alone, which never reads data.file
(only `runner.context.build_context` does), so the command needs no data file.  Only the
gaussian_k likelihood (its noise power is exp(log_Perr)).  Fourier conventions: `fli.ic`.
"""

from __future__ import annotations

import io as _bytes_io
import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from fli import forward, io, params
from fli.config import ConfigError, RunConfig, UnsupportedError
from fli.config_hash import file_sha256
from fli.ic import hermitize_kz0
from fli.posterior import Posterior, PosteriorData, build_posterior, parameter_values
from fli.runner.datafiles import fingerprints

__all__ = ["truth_theta_u", "make_mock", "write_mock"]

# The only likelihood whose noise model this module draws (stage-2 CLI brief).
SUPPORTED_LIKELIHOOD = "gaussian_k"
# Relative tolerance between a given truth value of a fixed parameter and its configured value.
_FIXED_RTOL = 1.0e-12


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
