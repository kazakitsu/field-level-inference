"""Run directory, run record, job records, event log and the per-chain lock (design 6.2).

Layout (design 6.2):
    <run_dir>/run.json, env/<job>.json, tuning/, chain<ccc>/{LOCK, LATEST, ckpt_*, draws/,
    fields/, events.jsonl}
"""

from __future__ import annotations

import contextlib
import itertools
import json
import os
import socket
import time
from collections.abc import Mapping
from pathlib import Path

from fli.errors import ConfigError
from fli.io.atomic import (
    FILE_MODE,
    SCHEMA_VERSION,
    append_jsonl,
    fsync_dir,
    json_text,
    pid_alive,
    write_bytes_new,
)

# Zero padding of the chain number in `chain<ccc>` (design 6.2).
CHAIN_DIGITS = 3

RUN_FILE = "run.json"
ENV_DIR = "env"
EVENTS_FILE = "events.jsonl"
LOCK_FILE = "LOCK"

# A lock whose file was not touched for this long is considered abandoned (STAGE2 brief, B).
DEFAULT_STALE_SECONDS = 1800.0

# Attempts to create LOCK after evicting a dead owner; more means another process keeps racing.
_LOCK_ATTEMPTS = 4

# Keys init_run requires in the run record (design 6.2: model_hash and run_hash).
_REQUIRED_RUN_KEYS = ("model_hash", "run_hash")


def chain_dir(run_dir: Path, chain: int) -> Path:
    """Directory of chain `chain`: `<run_dir>/chain<ccc>` (3-digit zero padding; not created)."""
    if isinstance(chain, bool) or not isinstance(chain, int) or chain < 0:
        raise ConfigError(f"chain={chain!r} is not a valid chain number; pass an int >= 0")
    return Path(run_dir) / f"chain{chain:0{CHAIN_DIGITS}d}"


def _canonical(obj, what: str) -> str:
    try:
        return json_text(obj)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"{what} is not JSON-serializable ({exc}); pass plain Python types"
        ) from exc


def _differs(old: Mapping, new: Mapping, key: str) -> bool:
    if (key in old) != (key in new):
        return True
    return json.dumps(old[key], sort_keys=True) != json.dumps(new[key], sort_keys=True)


def read_run(run_dir: Path) -> dict:
    """Content of `<run_dir>/run.json` (ConfigError if absent: call init_run first)."""
    path = Path(run_dir) / RUN_FILE
    if not path.is_file():
        raise ConfigError(f"run record {path} does not exist; call init_run(run_dir, ...) first")
    return json.loads(path.read_text())


def init_run(run_dir: Path, run_record: Mapping) -> str:
    """Create run_dir and write run.json = {"schema": SCHEMA_VERSION, **run_record} if absent
    ("created").  If run.json exists: equal content -> "unchanged"; different "model_hash" ->
    ConfigError (a different posterior must not continue in this directory; the message shows
    both hashes); same model_hash but other differences -> ConfigError listing the differing
    top-level keys.  `run_record` must contain "model_hash" and "run_hash"."""
    for key in _REQUIRED_RUN_KEYS:
        if key not in run_record:
            raise ConfigError(f"run_record lacks {key!r}; add the hash computed from the config")
    if "schema" in run_record:
        raise ConfigError("run_record must not contain 'schema'; init_run sets it itself")
    text = _canonical({"schema": SCHEMA_VERSION, **run_record}, "run_record")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Never replaces: two processes initializing at once end up comparing, not overwriting.
        write_bytes_new(run_dir / RUN_FILE, text.encode())
        return "created"
    except FileExistsError:
        pass
    old, new = read_run(run_dir), json.loads(text)
    if json_text(old) == json_text(new):
        return "unchanged"
    if old.get("model_hash") != new["model_hash"]:
        raise ConfigError(
            f"{run_dir / RUN_FILE} has model_hash={old.get('model_hash')!r} but this run has "
            f"model_hash={new['model_hash']!r}: a different posterior must not continue in "
            "this directory; use a new run_dir"
        )
    differing = sorted(key for key in old.keys() | new.keys() if _differs(old, new, key))
    raise ConfigError(
        f"{run_dir / RUN_FILE} has the same model_hash but differs in the keys {differing}; "
        "restore the original settings or use a new run_dir"
    )


def write_env(run_dir: Path, job: str, record: Mapping) -> Path:
    """Write `env/<job>.json` (job record: versions, git state, devices, times).  Never
    overwrites: if the name is taken, `<job>_1.json`, `<job>_2.json`, ... is used.  Returns the
    path written."""
    if not job or "/" in job or job.startswith("."):
        raise ConfigError(f"job={job!r} is not a valid file stem; use e.g. the SLURM job id")
    data = _canonical(dict(record), "env record").encode()
    env_dir = Path(run_dir) / ENV_DIR
    env_dir.mkdir(parents=True, exist_ok=True)
    for i in itertools.count():
        path = env_dir / (f"{job}.json" if i == 0 else f"{job}_{i}.json")
        try:
            write_bytes_new(path, data)
            return path
        except FileExistsError:
            continue
    raise AssertionError("unreachable")  # pragma: no cover


def log_event(chain_dir: Path, kind: str, **fields) -> None:
    """Append {"t": <unix time>, "kind": kind, **fields} to `<chain_dir>/events.jsonl`."""
    if "t" in fields:
        raise ConfigError("log_event field 't' is reserved for the time stamp; rename the field")
    chain_dir = Path(chain_dir)
    chain_dir.mkdir(parents=True, exist_ok=True)
    append_jsonl(chain_dir / EVENTS_FILE, {"t": time.time(), "kind": kind, **fields})


def read_events(chain_dir: Path) -> list[dict]:
    """Events of a chain in order.  A truncated last line (crash during an append) is ignored, and
    so is any other line that is not a JSON object (a fragment left by such a crash)."""
    path = Path(chain_dir) / EVENTS_FILE
    if not path.is_file():
        return []
    lines = path.read_bytes().split(b"\n")
    events = []
    # The element after the last newline is either empty or an unterminated fragment.
    for line in lines[:-1]:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


class ChainBusyError(RuntimeError):
    """The chain directory is owned by another live process."""


class ChainLock:
    """Exclusive ownership of one chain directory (context manager).

    acquire: create LOCK with O_CREAT | O_EXCL containing {"host", "pid", "job", "t_start"}.
    If LOCK exists: same host and that pid is not alive -> take over; mtime older than
    `stale_seconds` -> take over; otherwise raise ChainBusyError naming the owner.  After a
    take-over `took_over` is {"owner": <previous record or None>, "reason": str}, else None.
    heartbeat(): os.utime(LOCK) (ChainBusyError if the lock is no longer ours).  release: remove
    LOCK if still ours."""

    def __init__(
        self, chain_dir: Path, job: str = "", stale_seconds: float = DEFAULT_STALE_SECONDS
    ) -> None:
        self.chain_dir = Path(chain_dir)
        self.path = self.chain_dir / LOCK_FILE
        self.job = job
        self.stale_seconds = float(stale_seconds)
        self.took_over: dict | None = None
        self._content: bytes | None = None
        self._ident: tuple[int, int] | None = None

    def __enter__(self) -> ChainLock:
        return self.acquire()

    def __exit__(self, *exc_info) -> None:
        self.release()

    def acquire(self) -> ChainLock:
        """Take the lock (see the class docstring); returns self."""
        self.chain_dir.mkdir(parents=True, exist_ok=True)
        for _ in range(_LOCK_ATTEMPTS):
            if self._try_create():
                return self
            owner, fingerprint, mtime = self._read_existing()
            if fingerprint is None:
                continue  # the owner released between our two calls
            reason = self._takeover_reason(owner, mtime)
            if reason is None:
                raise ChainBusyError(
                    f"{self.path} is held by {owner if owner else 'an unreadable record'}; "
                    "wait for that process, or remove LOCK after making sure it is gone"
                )
            if self._evict(fingerprint):
                self.took_over = {"owner": owner, "reason": reason}
        if self._try_create():
            return self
        raise ChainBusyError(f"{self.path}: other processes keep taking the lock; retry later")

    def heartbeat(self) -> None:
        """Refresh the mtime of LOCK so that it does not look stale."""
        if not self._is_ours():
            raise ChainBusyError(f"{self.path} is no longer owned by this process")
        os.utime(self.path)

    def release(self) -> None:
        """Remove LOCK if it is still ours (idempotent)."""
        if self._ident is not None and self._is_ours():
            self.path.unlink(missing_ok=True)
            fsync_dir(self.chain_dir)
        self._ident = None
        self._content = None

    def _try_create(self) -> bool:
        record = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "job": self.job,
            "t_start": time.time(),
        }
        content = json.dumps(record, sort_keys=True).encode()
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, FILE_MODE)
        except FileExistsError:
            return False
        try:
            os.write(fd, content)
            os.fsync(fd)
            st = os.fstat(fd)
        finally:
            os.close(fd)
        fsync_dir(self.chain_dir)
        self._content, self._ident = content, (st.st_dev, st.st_ino)
        return True

    def _read_existing(self) -> tuple[dict | None, tuple | None, float]:
        """(owner record or None, fingerprint or None if LOCK is gone, mtime).  The fingerprint
        (device, inode, mtime_ns, bytes) identifies this very file even if its inode is reused."""
        try:
            with open(self.path, "rb") as fh:
                st = os.fstat(fh.fileno())
                raw = fh.read()
        except FileNotFoundError:
            return None, None, 0.0
        fingerprint = (st.st_dev, st.st_ino, st.st_mtime_ns, raw)
        try:
            owner = json.loads(raw)
        except ValueError:
            owner = None  # being written right now (O_EXCL creates it empty) or damaged
        if not isinstance(owner, dict):
            owner = None
        return owner, fingerprint, st.st_mtime

    def _takeover_reason(self, owner: dict | None, mtime: float) -> str | None:
        pid = owner.get("pid") if owner else None
        if (
            owner is not None
            and owner.get("host") == socket.gethostname()
            and isinstance(pid, int)
            and not pid_alive(pid)
        ):
            return f"owner pid {pid} on this host is not alive"
        age = time.time() - mtime
        if age > self.stale_seconds:
            return f"LOCK not refreshed for {age:.0f} s > stale_seconds={self.stale_seconds:g}"
        return None

    def _evict(self, fingerprint: tuple) -> bool:
        """Move the judged LOCK aside; if a different LOCK was moved (a race), put it back."""
        aside = self.path.with_name(f"{LOCK_FILE}.evict.{os.getpid()}")
        try:
            os.rename(self.path, aside)
        except FileNotFoundError:
            return False
        try:
            st = os.stat(aside)
            moved = (st.st_dev, st.st_ino, st.st_mtime_ns, aside.read_bytes())
            if moved == fingerprint:
                return True
            with contextlib.suppress(FileExistsError):
                os.link(aside, self.path)  # restore the newer owner's lock
            return False
        finally:
            aside.unlink(missing_ok=True)

    def _is_ours(self) -> bool:
        try:
            with open(self.path, "rb") as fh:
                st = os.fstat(fh.fileno())
                raw = fh.read()
        except FileNotFoundError:
            return False
        return (st.st_dev, st.st_ino) == self._ident and raw == self._content
