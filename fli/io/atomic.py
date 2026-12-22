"""Crash-safe file primitives of the run directory (design 6.2-6.4).

Every file of a run is written through a temporary file in the same directory that is fsync'ed and
then moved onto its name, so that a reader sees either the old or the new content, never a partial
one.  Files read back never need pickle.  This module is plain Python + numpy (no jax).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from fli.errors import ConfigError

# Schema version of every file written by fli.io (design 6.2); bump on incompatible changes.
SCHEMA_VERSION = 1

# Temporary files are named ".<name>.tmp.<pid>" (STAGE2 brief, section A).
_TMP_PATTERN = re.compile(r"^\.(?P<name>.+)\.tmp\.(?P<pid>\d+)$")

# Keyword names of np.savez itself, which cannot be used as array names.
SAVEZ_PARAMETERS = ("file", "allow_pickle")

# Permission bits of every file written (owner rw, group/other r).
FILE_MODE = 0o644


def tmp_path_for(path: Path) -> Path:
    """Temporary file of this process for `path`: `<dir>/.<name>.tmp.<pid>`."""
    path = Path(path)
    return path.parent / f".{path.name}.tmp.{os.getpid()}"


def fsync_dir(directory: Path) -> None:
    """fsync a directory so that a rename / create / unlink inside it is durable."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


@contextmanager
def _durable_tmp(path: Path, data: bytes) -> Iterator[Path]:
    """Write `data` to the temporary file of `path` and fsync it; always remove it at the end."""
    tmp = tmp_path_for(path)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
    try:
        try:
            _write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        yield tmp
    finally:
        # After os.replace the tmp name is gone; after os.link (or a failure) it must be removed.
        if tmp.exists():
            tmp.unlink()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write to a temporary file in the same directory, flush + os.fsync, os.replace onto `path`,
    then fsync the directory.  The target is never seen half-written; an existing target is
    replaced."""
    path = Path(path)
    with _durable_tmp(path, data) as tmp:
        os.replace(tmp, path)
    fsync_dir(path.parent)


def write_bytes_new(path: Path, data: bytes) -> None:
    """Like `write_bytes_atomic`, but never replaces an existing file: the durable temporary file
    is hard-linked onto `path`, which fails atomically with FileExistsError if `path` exists."""
    path = Path(path)
    with _durable_tmp(path, data) as tmp:
        os.link(tmp, path)
    fsync_dir(path.parent)


def npz_bytes(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Serialize `arrays` as an uncompressed npz (np.savez) without pickle.

    Raises ConfigError for object arrays, which could only be stored with pickle."""
    clean = {}
    for key, value in arrays.items():
        if key in SAVEZ_PARAMETERS:
            raise ConfigError(f"array name {key!r} collides with an np.savez argument; rename it")
        arr = np.asarray(value)
        if arr.dtype.hasobject:
            raise ConfigError(
                f"array {key!r} has dtype {arr.dtype}, which needs pickle; "
                "store a numeric, bool or fixed-width string array instead"
            )
        clean[str(key)] = arr
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, **clean)
    return buf.getvalue()


def write_npz_atomic(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """np.savez (not compressed) of `arrays`, written through `write_bytes_atomic`."""
    write_bytes_atomic(path, npz_bytes(arrays))


def json_text(obj) -> str:
    """Canonical JSON text of `obj` (sort_keys, indent 1, trailing newline)."""
    return json.dumps(obj, sort_keys=True, indent=1) + "\n"


def write_json_atomic(path: Path, obj) -> None:
    """JSON of `obj` (sort_keys, indent 1), written through `write_bytes_atomic`."""
    write_bytes_atomic(path, json_text(obj).encode())


def append_jsonl(path: Path, obj) -> None:
    """Append `obj` as one JSON line with O_APPEND, then flush + fsync.

    If a previous append was cut short (the file does not end in a newline), a newline is written
    first so that the new record is not glued onto the fragment.  Single writer assumed (the chain
    lock), so the check and the append do not race."""
    path = Path(path)
    line = json.dumps(obj, sort_keys=True).encode() + b"\n"
    created = not path.exists()
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, FILE_MODE)
    try:
        size = os.fstat(fd).st_size
        if size > 0 and os.pread(fd, 1, size - 1) != b"\n":
            line = b"\n" + line
        _write_all(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)
    if created:
        fsync_dir(path.parent)


def array_checksum(arrays: Mapping[str, np.ndarray]) -> str:
    """sha256 hex over, for each key in sorted order: the key, dtype.str, the shape and the raw
    bytes (C order).  Independent of the npz container; 0-d arrays keep their shape ()."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        arr = np.asarray(arrays[key])
        raw = arr.tobytes(order="C")
        fields = (str(key).encode(), arr.dtype.str.encode(), repr(arr.shape).encode(), raw)
        for field in fields:
            # Length prefix: no two different records can produce the same byte stream.
            digest.update(len(field).to_bytes(8, "little"))
            digest.update(field)
    return digest.hexdigest()


def pid_alive(pid: int) -> bool:
    """True if a process with this pid exists on this host (permission denied counts as alive)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remove_stale_tmp(directory: Path) -> list[Path]:
    """Delete the temporary files `.<name>.tmp.<pid>` in `directory` (not recursive) whose pid is
    not alive on this host.  Call it under the chain lock.  Returns the removed paths."""
    directory = Path(directory)
    removed: list[Path] = []
    if not directory.is_dir():
        return removed
    for entry in sorted(directory.iterdir()):
        match = _TMP_PATTERN.match(entry.name)
        if match is None or not entry.is_file() or pid_alive(int(match["pid"])):
            continue
        entry.unlink(missing_ok=True)
        removed.append(entry)
    return removed
