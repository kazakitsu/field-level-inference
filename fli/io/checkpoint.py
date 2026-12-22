"""Checkpoints of one chain: write, verify, fall back, prune (design 6.3).

A checkpoint is `ckpt_<seq>.npz` holding the arrays (sampler coordinates, small adaptation sums,
...) and one entry "__header__", the JSON text of the header as a 0-d unicode array, so no pickle
is ever needed.  `LATEST` names the committed checkpoint; a checkpoint file newer than the one
LATEST names belongs to a step that did not finish and is never used.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from fli.errors import ConfigError
from fli.io.atomic import (
    SAVEZ_PARAMETERS,
    SCHEMA_VERSION,
    array_checksum,
    npz_bytes,
    write_bytes_atomic,
)

# Number of newest checkpoints (and their sidecars) kept on disk (design 6.3).
KEEP_CHECKPOINTS = 2

# Zero padding of the checkpoint number in file names (design 6.2).
SEQ_DIGITS = 8

LATEST_FILE = "LATEST"
FIELDS_DIR = "fields"
HEADER_KEY = "__header__"

_CKPT_PATTERN = re.compile(rf"^ckpt_(?P<seq>\d{{{SEQ_DIGITS},}})\.npz$")
# Sidecar names may contain underscores: the seq is the last "_<8+ digits>" before ".npz".
_SIDECAR_PATTERN = re.compile(rf"^(?P<name>.+)_(?P<seq>\d{{{SEQ_DIGITS},}})\.npz$")
_SIDECAR_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

# Header keys that save_checkpoint sets itself (or load_latest adds); a caller must not pass them.
RESERVED_HEADER_KEYS = ("schema", "seq", "checksum", "sidecars", "_recovered_from")


class CheckpointError(RuntimeError):
    """A checkpoint (or sidecar, or part) is unreadable or fails its checksum."""


def ckpt_name(seq: int) -> str:
    """File name of checkpoint `seq` (8-digit zero padding)."""
    return f"ckpt_{seq:0{SEQ_DIGITS}d}.npz"


def sidecar_path(chain_dir: Path, name: str, seq: int) -> Path:
    """`<chain_dir>/fields/<name>_<seq>.npz`."""
    return Path(chain_dir) / FIELDS_DIR / f"{name}_{seq:0{SEQ_DIGITS}d}.npz"


def checkpoint_files(chain_dir: Path) -> dict[int, Path]:
    """{seq: path} of every `ckpt_<seq>.npz` in the chain directory (valid or not)."""
    chain_dir = Path(chain_dir)
    if not chain_dir.is_dir():
        return {}
    found = {}
    for entry in chain_dir.iterdir():
        match = _CKPT_PATTERN.match(entry.name)
        if match is not None:
            found[int(match["seq"])] = entry
    return found


def sidecar_files(chain_dir: Path) -> dict[tuple[str, int], Path]:
    """{(name, seq): path} of every sidecar file in `<chain_dir>/fields`."""
    fields = Path(chain_dir) / FIELDS_DIR
    if not fields.is_dir():
        return {}
    found = {}
    for entry in fields.iterdir():
        match = _SIDECAR_PATTERN.match(entry.name)
        if match is not None:
            found[(match["name"], int(match["seq"]))] = entry
    return found


def read_latest(chain_dir: Path) -> tuple[bool, int | None]:
    """(LATEST exists, seq it names or None if it is unreadable / not a checkpoint name)."""
    path = Path(chain_dir) / LATEST_FILE
    try:
        text = path.read_text().strip()
    except FileNotFoundError:
        return False, None
    except (OSError, UnicodeDecodeError):
        return True, None
    match = _CKPT_PATTERN.match(text)
    return True, (int(match["seq"]) if match else None)


def _check_seq(seq) -> None:
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ConfigError(f"seq={seq!r} is not a valid checkpoint number; pass an int >= 0")


def validate_arrays(arrays: Mapping[str, np.ndarray], reserved: str, what: str) -> None:
    """ConfigError if `arrays` uses the reserved entry name or holds an object array."""
    for key, value in arrays.items():
        if key == reserved or key in SAVEZ_PARAMETERS:
            raise ConfigError(f"{what}: the array name {key!r} is reserved; rename it")
        if np.asarray(value).dtype.hasobject:
            raise ConfigError(f"{what}: array {key!r} has object dtype (needs pickle); convert it")


def validate_checkpoint_inputs(
    seq: int,
    header: Mapping,
    arrays: Mapping[str, np.ndarray],
    sidecars: Mapping[str, Mapping[str, np.ndarray]] | None,
) -> None:
    """Every check of save_checkpoint that does not need the disk (so that `commit` can run them
    before it writes a part)."""
    _check_seq(seq)
    bad = sorted(set(header) & set(RESERVED_HEADER_KEYS))
    if bad:
        raise ConfigError(f"checkpoint header keys {bad} are set by save_checkpoint; remove them")
    validate_arrays(arrays, HEADER_KEY, "checkpoint")
    for name, side in (sidecars or {}).items():
        if not _SIDECAR_NAME.match(name):
            raise ConfigError(f"sidecar name {name!r} is not a plain file stem; use [A-Za-z0-9_.-]")
        validate_arrays(side, "", f"sidecar {name!r}")
    try:
        json.dumps(dict(header))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"checkpoint header is not JSON-serializable ({exc})") from exc


def committed_seq_bound(chain_dir: Path) -> int | None:
    """The seq a new checkpoint must exceed: the seq LATEST names, or without a readable LATEST
    the largest seq of any checkpoint file (that may be the committed one); None if neither."""
    _, latest = read_latest(chain_dir)
    if latest is not None:
        return latest
    seqs = checkpoint_files(chain_dir)
    return max(seqs) if seqs else None


def save_checkpoint(
    chain_dir: Path,
    seq: int,
    header: Mapping,
    arrays: Mapping[str, np.ndarray],
    sidecars: Mapping[str, Mapping[str, np.ndarray]] | None = None,
) -> Path:
    """Order of operations: (1) every sidecar to fields/<name>_<seq>.npz (atomic); (2)
    ckpt_<seq>.npz holding the arrays and one extra entry "__header__" = the JSON text of
    {"schema", "seq", **header, "checksum": array_checksum(arrays),
     "sidecars": {name: checksum}} as a 0-d unicode array; (3) LATEST (atomic); (4) delete
    checkpoints and sidecars older than the newest KEEP_CHECKPOINTS.  seq must be larger than the
    seq of LATEST (ConfigError otherwise).  Arrays of any shape (0-d included) and any non-object
    dtype; returns the checkpoint path."""
    chain_dir = Path(chain_dir)
    validate_checkpoint_inputs(seq, header, arrays, sidecars)
    bound = committed_seq_bound(chain_dir)
    if bound is not None and seq <= bound:
        raise ConfigError(f"seq={seq} must be larger than the committed seq {bound} of {chain_dir}")
    chain_dir.mkdir(parents=True, exist_ok=True)
    side_sums = {}
    for name, side in (sidecars or {}).items():
        path = sidecar_path(chain_dir, name, seq)
        path.parent.mkdir(exist_ok=True)
        side_sums[name] = array_checksum(side)
        write_bytes_atomic(path, npz_bytes(side))
    full = {
        "schema": SCHEMA_VERSION,
        "seq": seq,
        **header,
        "checksum": array_checksum(arrays),
        "sidecars": side_sums,
    }
    text = np.array(json.dumps(full, sort_keys=True))
    path = chain_dir / ckpt_name(seq)
    write_bytes_atomic(path, npz_bytes({**arrays, HEADER_KEY: text}))
    write_bytes_atomic(chain_dir / LATEST_FILE, (path.name + "\n").encode())
    _prune(chain_dir, seq)
    return path


def _prune(chain_dir: Path, seq: int) -> None:
    """Delete checkpoints and sidecars older than the newest KEEP_CHECKPOINTS up to `seq`."""
    seqs = sorted(s for s in checkpoint_files(chain_dir) if s <= seq)
    cutoff = seqs[-KEEP_CHECKPOINTS:][0]
    for s, path in checkpoint_files(chain_dir).items():
        if s < cutoff:
            path.unlink(missing_ok=True)
    for (_, s), path in sidecar_files(chain_dir).items():
        if s < cutoff:
            path.unlink(missing_ok=True)


def _check_header(path: Path, header) -> dict:
    if not isinstance(header, dict) or header.get("schema") != SCHEMA_VERSION:
        raise CheckpointError(f"{path}: header is not a schema-{SCHEMA_VERSION} fli header")
    match = _CKPT_PATTERN.match(path.name)
    if match is not None and header.get("seq") != int(match["seq"]):
        raise CheckpointError(f"{path}: header seq {header.get('seq')} does not match the name")
    return header


def read_checkpoint_header(path: Path) -> dict:
    """The header of one checkpoint, without reading or verifying its arrays (cheap)."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as npz:
            header = json.loads(str(npz[HEADER_KEY][()]))
    except Exception as exc:  # zip, npy, JSON and I/O errors all mean "unreadable"
        raise CheckpointError(f"{path}: header unreadable ({type(exc).__name__}: {exc})") from exc
    return _check_header(path, header)


def load_checkpoint(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Read and verify one checkpoint (allow_pickle=False).  CheckpointError (subclass of
    RuntimeError) if unreadable or if the checksum does not match.  Returns (header, arrays)
    with the arrays bit-identical (dtype, shape, bytes) to those saved."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
        header = json.loads(str(arrays.pop(HEADER_KEY)[()]))
    except Exception as exc:  # zip, npy, JSON and I/O errors all mean "unreadable"
        raise CheckpointError(f"{path}: unreadable ({type(exc).__name__}: {exc})") from exc
    header = _check_header(path, header)
    if array_checksum(arrays) != header.get("checksum"):
        raise CheckpointError(f"{path}: array checksum does not match the header")
    return header, arrays


def load_latest(chain_dir: Path) -> tuple[dict, dict[str, np.ndarray], Path] | None:
    """The committed state of the chain.  LATEST is the truth: the file it names, if valid.  A
    checkpoint file newer than the one LATEST names is NOT used (the step that wrote it did not
    finish).  If the named file is missing or corrupt, or LATEST itself is missing or unreadable:
    the valid checkpoint with the largest seq below it (or, without a readable LATEST, the largest
    seq of all).  Falling back is reported in the returned header under "_recovered_from" (the
    name of the bad or missing file).  None if the chain has no checkpoint file at all;
    CheckpointError if checkpoint files exist but none is valid."""
    chain_dir = Path(chain_dir)
    files = checkpoint_files(chain_dir)
    if not files:
        return None
    _, latest = read_latest(chain_dir)
    if latest is not None:
        bad = ckpt_name(latest)
        if latest in files:
            try:
                header, arrays = load_checkpoint(files[latest])
                return header, arrays, files[latest]
            except CheckpointError:
                pass
        candidates = sorted((s for s in files if s < latest), reverse=True)
    else:
        bad = LATEST_FILE
        candidates = sorted(files, reverse=True)
    for s in candidates:
        try:
            header, arrays = load_checkpoint(files[s])
        except CheckpointError:
            continue
        header["_recovered_from"] = bad
        return header, arrays, files[s]
    raise CheckpointError(
        f"{chain_dir}: no valid checkpoint among {sorted(p.name for p in files.values())} "
        f"(LATEST -> {bad}); inspect the directory by hand"
    )


def load_sidecar(chain_dir: Path, name: str, header: Mapping) -> dict[str, np.ndarray]:
    """Arrays of sidecar `name` of the checkpoint with this header, verified against
    header["sidecars"][name] (CheckpointError if unreadable or modified)."""
    sums = header.get("sidecars") or {}
    if name not in sums:
        raise ConfigError(
            f"checkpoint seq {header.get('seq')} has no sidecar {name!r}: {sorted(sums)}"
        )
    path = sidecar_path(chain_dir, name, int(header["seq"]))
    try:
        with np.load(path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
    except Exception as exc:  # zip, npy and I/O errors all mean "unreadable"
        raise CheckpointError(f"{path}: unreadable ({type(exc).__name__}: {exc})") from exc
    if array_checksum(arrays) != sums[name]:
        raise CheckpointError(f"{path}: checksum does not match checkpoint seq {header['seq']}")
    return arrays
