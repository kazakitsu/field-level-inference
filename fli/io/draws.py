"""Append-only draw parts and the commit / recover protocol of one chain (design 6.4).

A step of a chain is committed in the order (1) draws/part_<k>.npz, (2) ckpt_<seq>.npz whose
header carries "n_parts" and "n_draws", (3) LATEST.  The committed state is the checkpoint LATEST
names (falling back as in `load_latest`); parts with index >= its "n_parts" are orphans of an
interrupted step, which `recover` deletes so that the step is recomputed exactly once.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from fli.errors import ConfigError
from fli.io.atomic import (
    SCHEMA_VERSION,
    array_checksum,
    npz_bytes,
    remove_stale_tmp,
    write_bytes_atomic,
    write_bytes_new,
)
from fli.io.checkpoint import (
    FIELDS_DIR,
    LATEST_FILE,
    CheckpointError,
    checkpoint_files,
    load_latest,
    read_checkpoint_header,
    read_latest,
    save_checkpoint,
    sidecar_files,
    validate_arrays,
    validate_checkpoint_inputs,
)
from fli.io.rundir import chain_dir as _chain_dir

# Zero padding of the part number in file names (design 6.2).
PART_DIGITS = 6

DRAWS_DIR = "draws"
META_KEY = "__meta__"

_PART_PATTERN = re.compile(rf"^part_(?P<k>\d{{{PART_DIGITS},}})\.npz$")

# Meta keys that write_part sets itself.
_RESERVED_META_KEYS = ("schema", "part", "n", "checksum")
# Header keys that commit sets itself.
_COUNT_KEYS = ("n_parts", "n_draws")


def part_path(chain_dir: Path, k: int) -> Path:
    """`<chain_dir>/draws/part_<k>.npz` (6-digit zero padding)."""
    return Path(chain_dir) / DRAWS_DIR / f"part_{k:0{PART_DIGITS}d}.npz"


def part_files(chain_dir: Path) -> dict[int, Path]:
    """{k: path} of every part file of the chain (committed or not)."""
    draws = Path(chain_dir) / DRAWS_DIR
    if not draws.is_dir():
        return {}
    found = {}
    for entry in draws.iterdir():
        match = _PART_PATTERN.match(entry.name)
        if match is not None:
            found[int(match["k"])] = entry
    return found


def _part_length(arrays: Mapping[str, np.ndarray]) -> int:
    if not arrays:
        raise ConfigError("a part needs at least one array; pass the draws of the batch")
    validate_arrays(arrays, META_KEY, "part")
    lengths = {}
    for key, value in arrays.items():
        shape = np.shape(value)
        if len(shape) == 0:
            raise ConfigError(f"part array {key!r} is 0-d; draws need a leading axis of length n")
        lengths[key] = shape[0]
    if len(set(lengths.values())) != 1 or min(lengths.values()) < 1:
        raise ConfigError(f"part arrays need one common leading length n >= 1, got {lengths}")
    return next(iter(lengths.values()))


def write_part(chain_dir: Path, k: int, arrays: Mapping[str, np.ndarray], meta: Mapping) -> Path:
    """draws/part_<k>.npz: the arrays (all with the same leading length n >= 1) plus "__meta__" =
    JSON of {"schema", "part": k, "n": n, "checksum", **meta}.  Atomic.  ConfigError if the part
    exists already or the leading lengths differ."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ConfigError(f"part index k={k!r} is invalid; pass an int >= 0")
    n = _part_length(arrays)
    bad = sorted(set(meta) & set(_RESERVED_META_KEYS))
    if bad:
        raise ConfigError(f"part meta keys {bad} are set by write_part; remove them")
    full = {
        "schema": SCHEMA_VERSION,
        "part": k,
        "n": n,
        "checksum": array_checksum(arrays),
        **meta,
    }
    try:
        text = np.array(json.dumps(full, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"part meta is not JSON-serializable ({exc})") from exc
    path = part_path(chain_dir, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Hard link: never replaces, even if another writer raced us to the same name.
        write_bytes_new(path, npz_bytes({**arrays, META_KEY: text}))
    except FileExistsError:
        raise ConfigError(f"{path} exists already: parts are append-only (run recover)") from None
    return path


def read_part(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """(meta, arrays) of one part, verified (CheckpointError if unreadable or modified)."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
        meta = json.loads(str(arrays.pop(META_KEY)[()]))
    except Exception as exc:  # zip, npy, JSON and I/O errors all mean "unreadable"
        raise CheckpointError(f"{path}: unreadable ({type(exc).__name__}: {exc})") from exc
    match = _PART_PATTERN.match(path.name)
    if not isinstance(meta, dict) or (match and meta.get("part") != int(match["k"])):
        raise CheckpointError(f"{path}: meta does not belong to this part")
    if array_checksum(arrays) != meta.get("checksum"):
        raise CheckpointError(f"{path}: checksum does not match (the part was modified)")
    if any(np.shape(a)[:1] != (meta.get("n"),) for a in arrays.values()):
        raise CheckpointError(f"{path}: leading lengths differ from n={meta.get('n')}")
    return meta, arrays


def _counts(header: Mapping, chain_dir: Path) -> tuple[int, int]:
    """(n_parts, n_draws) of a checkpoint header.  A header without them is accepted only while
    the chain has no part file (e.g. checkpoints saved before sampling); otherwise treating it as
    zero would turn committed parts into orphans."""
    if all(isinstance(header.get(key), int) for key in _COUNT_KEYS):
        return int(header["n_parts"]), int(header["n_draws"])
    if not part_files(chain_dir):
        return 0, 0
    raise CheckpointError(
        f"{chain_dir}: checkpoint seq {header.get('seq')} has no n_parts/n_draws but part files "
        "exist; inspect the directory by hand"
    )


def _previous_counts(chain_dir: Path) -> tuple[int | None, int, int]:
    """(seq LATEST names, n_parts, n_draws) of the committed state, read from the header only.
    CheckpointError unless the directory is clean (LATEST readable and naming a readable
    checkpoint, or no checkpoint and no LATEST at all): run `recover` first."""
    files = checkpoint_files(chain_dir)
    exists, latest = read_latest(chain_dir)
    if not files and not exists:
        return None, *_counts({"n_parts": 0, "n_draws": 0}, chain_dir)
    if latest is None or latest not in files:
        raise CheckpointError(f"{chain_dir}: LATEST is missing or dangling; run recover first")
    header = read_checkpoint_header(files[latest])
    return latest, *_counts(header, chain_dir)


def commit(
    chain_dir: Path,
    *,
    part: tuple[int, Mapping[str, np.ndarray], Mapping] | None,
    seq: int,
    header: Mapping,
    arrays: Mapping[str, np.ndarray],
    sidecars: Mapping[str, Mapping[str, np.ndarray]] | None = None,
) -> Path:
    """One durable step of a chain (design 6.4): (1) write the part (if any), (2) save the
    checkpoint whose header carries "n_parts" (number of committed parts after this step) and
    "n_draws" (committed draws), (3) LATEST.  `commit` sets these two header fields itself from the
    previous valid checkpoint and the part; the caller must not pass them.  The part index must be
    the previous n_parts; every check runs before anything is written.  Returns the checkpoint."""
    chain_dir = Path(chain_dir)
    bad = sorted(set(header) & set(_COUNT_KEYS))
    if bad:
        raise ConfigError(f"header keys {bad} are set by commit; remove them")
    validate_checkpoint_inputs(seq, header, arrays, sidecars)
    latest, n_parts, n_draws = _previous_counts(chain_dir)
    if latest is not None and seq <= latest:
        raise ConfigError(f"seq={seq} must be larger than the committed seq {latest}")
    if part is not None:
        k, part_arrays, meta = part
        if k != n_parts:
            raise ConfigError(
                f"part index {k} != committed n_parts {n_parts}; parts are contiguous"
            )
        n = _part_length(part_arrays)
        write_part(chain_dir, k, part_arrays, meta)
        n_parts, n_draws = n_parts + 1, n_draws + n
    full = {**header, "n_parts": n_parts, "n_draws": n_draws}
    return save_checkpoint(chain_dir, seq, full, arrays, sidecars)


def recover(chain_dir: Path) -> dict:
    """Bring a chain directory to the state of its newest valid checkpoint: delete part files with
    index >= header["n_parts"] (orphans of an interrupted step), delete stale temporary files and
    checkpoint / sidecar files newer than the valid one.  Returns {"orphan_parts": [...],
    "removed": [...], "recovered_from": name or None}.  Never deletes a committed part.

    Call it under the chain lock.  After a fall-back LATEST is rewritten to the valid checkpoint.
    Nothing but stale temporary files is deleted if no valid checkpoint can be established."""
    chain_dir = Path(chain_dir)
    removed = []
    for directory in (chain_dir, chain_dir / DRAWS_DIR, chain_dir / FIELDS_DIR):
        removed += [p.relative_to(chain_dir).as_posix() for p in remove_stale_tmp(directory)]
    state = load_latest(chain_dir)  # raises before any deletion if nothing is valid
    exists, _ = read_latest(chain_dir)
    if state is None:
        if exists:
            raise CheckpointError(f"{chain_dir}: LATEST exists but no checkpoint file; inspect it")
        valid, n_parts, recovered_from = -1, 0, None
    else:
        header, _, path = state
        valid, (n_parts, _) = header["seq"], _counts(header, chain_dir)
        recovered_from = header.get("_recovered_from")
        if recovered_from is not None:
            write_bytes_atomic(chain_dir / LATEST_FILE, (path.name + "\n").encode())
    for s, path in checkpoint_files(chain_dir).items():
        if s > valid:
            path.unlink()
            removed.append(path.name)
    for (_, s), path in sidecar_files(chain_dir).items():
        if s > valid:
            path.unlink()
            removed.append(path.relative_to(chain_dir).as_posix())
    orphans = sorted(k for k in part_files(chain_dir) if k >= n_parts)
    for k in orphans:
        part_path(chain_dir, k).unlink()
    return {"orphan_parts": orphans, "removed": sorted(removed), "recovered_from": recovered_from}


def load_chain(
    run_dir: Path, chain: int, names: Sequence[str] | None = None
) -> dict[str, np.ndarray]:
    """Concatenate the committed parts (0 .. n_parts - 1 of the newest valid checkpoint) along the
    leading axis; verifies each checksum and that the total equals "n_draws".  `names` selects
    arrays (default: all).  Returns {} if the chain has no committed draw."""
    cdir = _chain_dir(run_dir, chain)
    state = load_latest(cdir)
    if state is None:
        return {}
    n_parts, n_draws = _counts(state[0], cdir)
    pieces: dict[str, list[np.ndarray]] = {}
    total = 0
    for k in range(n_parts):
        meta, arrays = read_part(part_path(cdir, k))
        if names is None and pieces and set(pieces) != set(arrays):
            raise CheckpointError(f"{part_path(cdir, k)}: array names differ from part 0")
        keys = list(arrays) if names is None else list(names)
        missing = sorted(set(keys) - set(arrays))
        if missing:
            raise ConfigError(f"names {missing} are not stored in the parts: {sorted(arrays)}")
        for key in keys:
            pieces.setdefault(key, []).append(arrays[key])
        total += int(meta["n"])
    if total != n_draws:
        raise CheckpointError(f"{cdir}: parts hold {total} draws but the checkpoint says {n_draws}")
    return {key: np.concatenate(parts, axis=0) for key, parts in pieces.items()}


# `chain<ccc>` directories of a run (fli.io.rundir.chain_dir, 3 or more digits).
_CHAIN_DIR_PATTERN = re.compile(r"^chain(?P<c>\d{3,})$")


def chain_numbers(run_dir: Path) -> list[int]:
    """Sorted numbers of the `chain<ccc>` directories of a run ([] if there are none)."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return []
    found = (_CHAIN_DIR_PATTERN.match(p.name) for p in run_dir.iterdir() if p.is_dir())
    return sorted(int(m["c"]) for m in found if m is not None)


def load_chains(
    run_dir: Path, chains: Sequence[int] | None = None, names: Sequence[str] | None = None
) -> dict[str, np.ndarray]:
    """Stack `load_chain` of several chains (default: every chain directory with committed draws)
    along a new leading axis, cut to the common number of draws: (chains, draws, ...), chains in
    the given (default: ascending) order.

    {} if no chain is selected or a listed chain has no committed draw (common length 0);
    ConfigError if the chains store different arrays (select common `names`)."""
    if chains is None:
        loaded = {c: load_chain(run_dir, c, names) for c in chain_numbers(run_dir)}
        loaded = {c: d for c, d in loaded.items() if d}
    else:
        loaded = {c: load_chain(run_dir, c, names) for c in chains}
    if not loaded or not all(loaded.values()):
        return {}
    keys = [set(d) for d in loaded.values()]
    if any(k != keys[0] for k in keys):
        raise ConfigError(f"chains {list(loaded)} store different arrays; select common names")
    n = min(len(next(iter(d.values()))) for d in loaded.values())
    return {key: np.stack([d[key][:n] for d in loaded.values()]) for key in sorted(keys[0])}
