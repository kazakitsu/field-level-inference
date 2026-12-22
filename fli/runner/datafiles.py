"""The data files of a run and the records that identify them (design 6.2).

The only module of the runner that reads data files: the observed field (data.file plus the
optional data.noise_file), the initial IC (init.ic_file), the content fingerprints that enter
model_hash / run_hash, and the environment record of a job (env/<job>.json).
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import os
import platform
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

import fli
from fli.config import ConfigError, RunConfig
from fli.config_hash import file_sha256
from fli.config_toml import to_toml
from fli.ic import legacy_ic_to_w
from fli.io import array_checksum

__all__ = [
    "load_observed",
    "load_initial_ic",
    "fingerprints",
    "observed_fingerprint",
    "environment_record",
    "process_start_time",
]

# Seconds a git query may take before it is given up (the record must never block a job).
GIT_TIMEOUT_SECONDS = 20.0
# Prefix of the fingerprint of an observed array passed in memory instead of data.file.
ARRAY_FINGERPRINT_PREFIX = "array:"
# Distribution name of the emulator (its version enters the hashes only for model.pk == "cosmo").
COSMOPOWER_DIST = "cosmopower-jax"
# Version recorded when a package cannot tell its own version.
UNKNOWN_VERSION = "unknown"


def _load(path: str, key: str) -> np.ndarray:
    try:
        return np.load(path, allow_pickle=False)
    except FileNotFoundError:
        raise ConfigError(f"{key} = {path!r}: file not found; give an existing .npy file") from None
    except ValueError as exc:
        raise ConfigError(f"{key} = {path!r}: not a readable .npy array ({exc})") from exc


def _file_sha256(path: str, key: str) -> str:
    try:
        return file_sha256(path)
    except FileNotFoundError:
        raise ConfigError(f"{key} = {path!r}: file not found; give an existing file") from None


def _widened(a: np.ndarray) -> np.ndarray:
    # float32 / complex64 mock files are summed in double precision (no extra rounding).
    return np.asarray(a, dtype=np.result_type(a.dtype, np.float64))


def load_observed(cfg: RunConfig) -> np.ndarray:
    """The observed field: np.load(data.file), plus np.load(data.noise_file) if set.

    Returns the array as stored (real (m, m, m) or its rfftn layout (m, m, m // 2 + 1), see
    `fli.likelihoods.to_output_grid_k`), in float64 / complex128 when a noise file is added.
    ConfigError if a file is missing or the two shapes differ."""
    data = _load(cfg.data.file, "data.file")
    if cfg.data.noise_file is None:
        return data
    noise = _load(cfg.data.noise_file, "data.noise_file")
    if noise.shape != data.shape:
        raise ConfigError(
            f"data.noise_file = {cfg.data.noise_file!r} has shape {noise.shape} but data.file "
            f"has {data.shape}; give a noise field on the same grid"
        )
    return _widened(data) + _widened(noise)


def load_initial_ic(cfg: RunConfig) -> np.ndarray | None:
    """init.ic_file as white noise w, float64 (ng, ng, ng); None if init.ic_file is not set.

    The file holds either a legacy gauss_3d array, complex (ng, ng, ng // 2 + 1), converted with
    `fli.ic.legacy_ic_to_w`, or the white noise w itself, real (ng, ng, ng) (as `fli mock` writes
    PREFIX_w_true.npy), used as it is in float64.  Anything else (another grid, a complex
    (ng, ng, ng) array, non-finite values) is a ConfigError."""
    if cfg.init.ic_file is None:
        return None
    path, ng = cfg.init.ic_file, cfg.grid.ng
    a = _load(path, "init.ic_file")
    legacy_shape, w_shape = (ng, ng, ng // 2 + 1), (ng, ng, ng)
    is_legacy = a.dtype.kind == "c" and a.shape == legacy_shape
    is_w = a.dtype.kind in "iuf" and a.shape == w_shape
    finite = a.dtype.kind in "iufc" and bool(np.all(np.isfinite(a)))
    if not (is_legacy or is_w) or not finite:
        raise ConfigError(
            f"init.ic_file = {path!r} holds a {a.dtype} array of shape {a.shape}"
            f"{'' if finite else ' with non-finite values'}; give a legacy "
            f"gauss_3d array, complex {legacy_shape}, or white noise w, real {w_shape}, finite"
        )
    return legacy_ic_to_w(a) if is_legacy else np.asarray(a, dtype=np.float64)


def _module_version(module) -> str:
    # The imported module's own __version__ is the code actually run; distribution metadata of
    # an editable install can lag behind it (lss_utils: metadata 0.3.0, __version__ 0.5.0).
    version = getattr(module, "__version__", None)
    return str(version) if version is not None else UNKNOWN_VERSION


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return UNKNOWN_VERSION


def _library_versions() -> dict[str, str]:
    import lss_utils
    import PT_field

    return {
        "fli": _module_version(fli),
        "PT_field": _module_version(PT_field),
        "lss_utils": _module_version(lss_utils),
    }


def fingerprints(cfg: RunConfig, *, observed: np.ndarray | None = None) -> dict[str, str]:
    """Content hashes and versions that enter the hashes (design 6.2).

    "data.file", "data.noise_file", "model.pk_file": sha256 of the files that are set; the
    versions "fli", "PT_field", "lss_utils" (the imported modules' __version__) and
    "cosmopower_jax" (distribution version, only for model.pk == "cosmo").  With `observed`
    (an array given in memory instead of the data files), "data.file" is
    `observed_fingerprint(observed)` and neither data file is read."""
    if observed is not None:
        out = {"data.file": observed_fingerprint(observed)}
    else:
        out = {"data.file": _file_sha256(cfg.data.file, "data.file")}
        if cfg.data.noise_file is not None:
            out["data.noise_file"] = _file_sha256(cfg.data.noise_file, "data.noise_file")
    if cfg.model.pk_file is not None:
        out["model.pk_file"] = _file_sha256(cfg.model.pk_file, "model.pk_file")
    out.update(_library_versions())
    if cfg.model.pk == "cosmo":
        out["cosmopower_jax"] = _dist_version(COSMOPOWER_DIST)
    return out


def observed_fingerprint(observed: np.ndarray) -> str:
    """Fingerprint of an observed array given in memory: "array:" + the sha256 of its dtype,
    shape and bytes (`fli.io.array_checksum`).  Used under the key "data.file" in place of the
    file hash, so that different arrays never share a model_hash."""
    return ARRAY_FINGERPRINT_PREFIX + array_checksum({"observed": np.asarray(observed)})


def _git(directory: Path, *args: str) -> bytes | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), *args],
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _git_state(directory: Path) -> dict | None:
    """{"commit", "diff_sha256"} of the checkout holding `directory`; None if it is not one.
    The diff is `git diff HEAD` (staged and unstaged changes of tracked files)."""
    commit = _git(directory, "rev-parse", "HEAD")
    if commit is None:
        return None
    diff = _git(directory, "diff", "HEAD")
    return {
        "commit": commit.decode(errors="replace").strip(),
        "diff_sha256": hashlib.sha256(diff).hexdigest() if diff is not None else None,
    }


# Index of `starttime` among the fields of /proc/<pid>/stat after the ")" of the command name
# (proc(5): field 22, counted from 1; the fields after ")" start at field 3).
_STAT_STARTTIME_INDEX = 22 - 3


def process_start_time() -> float | None:
    """Unix time at which this process started (Linux /proc: boot time + starttime ticks);
    None where /proc is not available."""
    try:
        stat = Path("/proc/self/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[_STAT_STARTTIME_INDEX])
        boot = next(
            float(line.split()[1])
            for line in Path("/proc/stat").read_text().splitlines()
            if line.startswith("btime")
        )
        return boot + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return None


def _devices() -> tuple[str | None, list[str]]:
    try:
        import jax

        return jax.default_backend(), [str(d) for d in jax.devices()]
    except Exception:  # the record must never fail; a broken backend is recorded as None
        return None, []


def environment_record(cfg: RunConfig) -> dict:
    """The job record for env/<job>.json: the configuration of the job ("config", TOML text),
    versions (python, jax, blackjax, numpy, PT_field, lss_utils, fli), git state {"commit",
    "diff_sha256"} of the fli, PT_field and lss_utils checkouts (None if not a git checkout),
    host name, jax default backend and devices, SLURM_JOB_ID (if set), the start time of the
    record and of the process ("process_start_time", None without /proc).  Never raises for a
    missing git or device."""
    import lss_utils
    import PT_field

    versions = {
        "python": platform.python_version(),
        "jax": _dist_version("jax"),
        "blackjax": _dist_version("blackjax"),
        "numpy": np.__version__,
        **_library_versions(),
    }
    roots = {"fli": fli, "PT_field": PT_field, "lss_utils": lss_utils}
    git = {
        name: _git_state(Path(module.__file__).resolve().parent) for name, module in roots.items()
    }
    backend, devices = _devices()
    now = time.time()
    return {
        "config": to_toml(cfg),
        "versions": versions,
        "git": git,
        "host": socket.gethostname(),
        "jax_backend": backend,
        "jax_devices": devices,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "start_time": now,
        "process_start_time": process_start_time(),
        "start_time_utc": datetime.datetime.fromtimestamp(now, datetime.UTC).isoformat(),
    }
