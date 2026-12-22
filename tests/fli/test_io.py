"""Tests of fli.io: atomic files, checkpoints, draw parts, commit / recover, run record, lock."""

import fli  # noqa: F401  (first: enables x64 for every fli test)

# isort: split

import ast
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from fli.errors import ConfigError
from fli.io import (
    KEEP_CHECKPOINTS,
    ChainBusyError,
    ChainLock,
    CheckpointError,
    chain_dir,
    commit,
    init_run,
    load_chain,
    load_checkpoint,
    load_latest,
    load_sidecar,
    log_event,
    read_events,
    read_run,
    recover,
    remove_stale_tmp,
    save_checkpoint,
    write_env,
    write_part,
)
from fli.io.checkpoint import ckpt_name, sidecar_path
from fli.io.draws import part_files, part_path

IO_DIR = Path(fli.__file__).parent / "io"


def _state(seed: int, big: int = 0) -> dict[str, np.ndarray]:
    """One array of every dtype the runner stores, 0-d and 3-d included."""
    rng = np.random.default_rng(seed)
    x3 = rng.normal(size=(4, 4, 4))
    x3[0, 0, 0], x3[0, 0, 1] = np.nan, -0.0
    state = {
        "x3": x3,
        "f32": rng.normal(size=(3,)).astype(np.float32),
        "c128": rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3)),
        "i64": np.array(rng.integers(-(2**62), 2**62), dtype=np.int64),
        "i32": rng.integers(-1000, 1000, size=5).astype(np.int32),
        "b": rng.random((2, 2)) > 0.5,
        "key": rng.integers(0, 2**32, size=2, dtype=np.uint64).astype(np.uint32),
        "s0": np.array(0.1 + 0.2),
    }
    if big:
        state["big"] = rng.normal(size=big)
    return state


def _draws(seed: int, n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1000 + seed)
    return {
        "A": rng.normal(size=n),
        "log_Perr": rng.normal(size=n).astype(np.float32),
        "ic_pk": rng.normal(size=(n, 3)),
        "diverged": rng.random(n) > 0.9,
    }


def _assert_bit_equal(got: dict, want: dict) -> None:
    assert sorted(got) == sorted(want)
    for key in want:
        a, b = np.asarray(got[key]), np.asarray(want[key])
        assert a.dtype == b.dtype, key
        assert a.shape == b.shape, key
        assert a.tobytes() == b.tobytes(), key


def _run_steps(cdir: Path, lengths: list, start: int = 0) -> None:
    """Commit one step per entry of `lengths` (None: a step without a part)."""
    for i, n in enumerate(lengths, start=start):
        n_parts = len(part_files(cdir))
        part = None if n is None else (n_parts, _draws(i, n), {"batch": i})
        commit(
            cdir,
            part=part,
            seq=i + 1,
            header={"phase": "sampling", "step": i},
            arrays=_state(i),
            sidecars={"ic_sums": {"sum_g": np.full(3, float(i))}},
        )


def _expected_draws(lengths: list, start: int = 0) -> dict[str, np.ndarray]:
    parts = [_draws(i, n) for i, n in enumerate(lengths, start=start) if n is not None]
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def test_checkpoint_round_trip_is_bit_exact(tmp_path):
    cdir = tmp_path / "chain000"
    header = {
        "phase": "warmup",
        "nested": {"tuned": {"step_size": 0.1 + 0.2, "list": [1, None, 2.5e-300]}},
        "none": None,
        "tiny": 5e-324,
        "third": 1.0 / 3.0,
        "big_int": 2**62 + 1,
        "text": "theta_u",
    }
    arrays = _state(0)
    side = {"snap": _state(1)}
    path = save_checkpoint(cdir, 0, header, arrays, sidecars=side)
    for loaded_header, loaded in [load_checkpoint(path), load_latest(cdir)[:2]]:
        _assert_bit_equal(loaded, arrays)
        for key, value in header.items():
            assert loaded_header[key] == value
        assert loaded_header["seq"] == 0 and "_recovered_from" not in loaded_header
    _assert_bit_equal(load_sidecar(cdir, "snap", loaded_header), side["snap"])


@pytest.mark.parametrize("damage", ["flip", "truncate", "delete"])
def test_corrupt_latest_falls_back_to_the_previous_checkpoint(tmp_path, damage):
    cdir = tmp_path / "chain000"
    save_checkpoint(cdir, 1, {"step": 1}, _state(1, big=20000))
    newest = save_checkpoint(cdir, 2, {"step": 2}, _state(2, big=20000))
    data = bytearray(newest.read_bytes())
    if damage == "flip":
        # The middle of the file lies inside the payload of "big" (not in a zip header field).
        for i in range(len(data) // 2, len(data) // 2 + 8):
            data[i] ^= 0xFF
        newest.write_bytes(bytes(data))
    elif damage == "truncate":
        newest.write_bytes(bytes(data[: len(data) // 2]))
    else:
        newest.unlink()
    if damage != "delete":
        with pytest.raises(CheckpointError):
            load_checkpoint(newest)
    header, arrays, path = load_latest(cdir)
    assert header["step"] == 1 and path.name == ckpt_name(1)
    assert header["_recovered_from"] == ckpt_name(2)
    _assert_bit_equal(arrays, _state(1, big=20000))


def test_unreadable_latest_uses_the_largest_valid_checkpoint(tmp_path):
    cdir = tmp_path / "chain000"
    save_checkpoint(cdir, 1, {"step": 1}, _state(1))
    save_checkpoint(cdir, 2, {"step": 2}, _state(2))
    (cdir / "LATEST").write_text("garbage\n")
    header, _, _ = load_latest(cdir)
    assert header["step"] == 2 and header["_recovered_from"] == "LATEST"


def test_all_checkpoints_corrupt_is_an_error(tmp_path):
    cdir = tmp_path / "chain000"
    _run_steps(cdir, [3, 2])
    for path in cdir.glob("ckpt_*.npz"):
        path.write_bytes(path.read_bytes()[:100])
    before = sorted(p.name for p in cdir.rglob("*"))
    with pytest.raises(CheckpointError):
        load_latest(cdir)
    with pytest.raises(CheckpointError):
        recover(cdir)
    assert sorted(p.name for p in cdir.rglob("*")) == before  # nothing deleted
    assert load_latest(tmp_path / "chain001") is None  # no checkpoint at all


def test_only_two_checkpoints_and_their_sidecars_are_kept(tmp_path):
    cdir = tmp_path / "chain000"
    for seq in range(1, 6):
        sides = {"ic_sums": {"n": np.array(seq)}, "ic_snap_x": {"z": np.zeros(2) + seq}}
        save_checkpoint(cdir, seq, {"seq_hint": seq}, _state(seq), sidecars=sides)
    kept = list(range(6 - KEEP_CHECKPOINTS, 6))
    assert sorted(p.name for p in cdir.glob("ckpt_*.npz")) == [ckpt_name(s) for s in kept]
    want = sorted(sidecar_path(cdir, n, s).name for n in ("ic_sums", "ic_snap_x") for s in kept)
    assert sorted(p.name for p in (cdir / "fields").iterdir()) == want
    for seq in kept:
        header, _ = load_checkpoint(cdir / ckpt_name(seq))
        assert int(load_sidecar(cdir, "ic_sums", header)["n"]) == seq


def test_commit_then_load_chain_returns_every_draw_once(tmp_path):
    lengths = [3, None, 5, 1, None, None, 2]
    run_dir = tmp_path / "run"
    cdir = chain_dir(run_dir, 0)
    _run_steps(cdir, lengths)
    header, _, _ = load_latest(cdir)
    assert header["n_parts"] == 4 and header["n_draws"] == 11
    _assert_bit_equal(load_chain(run_dir, 0), _expected_draws(lengths))
    sub = load_chain(run_dir, 0, names=["A"])
    _assert_bit_equal(sub, {"A": _expected_draws(lengths)["A"]})
    assert load_chain(run_dir, 1) == {}


def test_interrupted_between_part_and_checkpoint_recovers_without_loss_or_duplicate(tmp_path):
    lengths = [4, 2, 3]
    reference = tmp_path / "ref"
    _run_steps(chain_dir(reference, 0), lengths)

    run_dir = tmp_path / "run"
    cdir = chain_dir(run_dir, 0)
    _run_steps(cdir, lengths[:2])
    before = load_chain(run_dir, 0)
    write_part(cdir, 2, _draws(2, 3), {"batch": 2})  # the crash: no checkpoint, no LATEST
    _assert_bit_equal(load_chain(run_dir, 0), before)  # the orphan is not read
    with pytest.raises(ConfigError):
        _run_steps(cdir, lengths[2:], start=2)  # recover must come first
    assert recover(cdir) == {"orphan_parts": [2], "removed": [], "recovered_from": None}
    assert not part_path(cdir, 2).exists()
    _assert_bit_equal(load_chain(run_dir, 0), before)
    _run_steps(cdir, lengths[2:], start=2)
    _assert_bit_equal(load_chain(run_dir, 0), load_chain(reference, 0))
    got, ref = load_latest(cdir), load_latest(chain_dir(reference, 0))
    assert got[0] == ref[0]
    _assert_bit_equal(got[1], ref[1])


def test_interrupted_between_checkpoint_and_latest(tmp_path):
    run_dir = tmp_path / "run"
    cdir = chain_dir(run_dir, 0)
    _run_steps(cdir, [2, 3])
    committed = load_chain(run_dir, 0)
    latest_text = (cdir / "LATEST").read_bytes()
    # Step 3 writes its part, sidecar and checkpoint, then dies before LATEST: restore LATEST.
    _run_steps(cdir, [4], start=2)
    (cdir / "LATEST").write_bytes(latest_text)
    header, _, _ = load_latest(cdir)
    assert header["seq"] == 2 and "_recovered_from" not in header
    _assert_bit_equal(load_chain(run_dir, 0), committed)
    report = recover(cdir)
    assert report["orphan_parts"] == [2] and report["recovered_from"] is None
    assert report["removed"] == sorted([ckpt_name(3), "fields/ic_sums_00000003.npz"])
    assert not (cdir / ckpt_name(3)).exists() and (cdir / ckpt_name(2)).exists()
    _assert_bit_equal(load_chain(run_dir, 0), committed)


def test_recover_after_a_fallback_points_latest_at_the_valid_checkpoint(tmp_path):
    run_dir = tmp_path / "run"
    cdir = chain_dir(run_dir, 0)
    _run_steps(cdir, [2, 3])
    newest = cdir / ckpt_name(2)
    newest.write_bytes(newest.read_bytes()[:200])
    report = recover(cdir)
    assert report["recovered_from"] == ckpt_name(2) and report["orphan_parts"] == [1]
    assert (cdir / "LATEST").read_text().strip() == ckpt_name(1)
    _run_steps(cdir, [3], start=1)  # the lost step is recomputed exactly once
    _assert_bit_equal(load_chain(run_dir, 0), _expected_draws([2, 3]))


def test_stale_temporary_files_are_removed(tmp_path):
    child = subprocess.Popen(["true"])
    child.wait()
    dead, alive = child.pid, os.getpid()
    cdir = tmp_path / "chain000"
    _run_steps(cdir, [2])
    stale = [
        cdir / f".ckpt_00000009.npz.tmp.{dead}",
        cdir / "draws" / f".part_000001.npz.tmp.{dead}",
    ]
    live = cdir / f".LATEST.tmp.{alive}"
    for path in [*stale, live, cdir / "notes.txt"]:
        path.write_bytes(b"x")
    assert remove_stale_tmp(cdir) == [stale[0]]
    stale[0].write_bytes(b"x")
    report = recover(cdir)
    assert report["removed"] == sorted(p.relative_to(cdir).as_posix() for p in stale)
    assert live.exists() and (cdir / "notes.txt").exists()
    assert not any(p.exists() for p in stale)


def test_truncated_last_event_line_is_ignored(tmp_path):
    cdir = tmp_path / "chain000"
    log_event(cdir, "start", job="j1")
    log_event(cdir, "phase", phase="warmup", stage=0)
    with open(cdir / "events.jsonl", "ab") as fh:
        fh.write(b'{"kind": "pau')  # a crash in the middle of an append
    events = read_events(cdir)
    assert [e["kind"] for e in events] == ["start", "phase"]
    assert events[1]["stage"] == 0 and isinstance(events[0]["t"], float)
    log_event(cdir, "resume")  # the next append is not glued onto the fragment
    assert [e["kind"] for e in read_events(cdir)] == ["start", "phase", "resume"]
    assert read_events(tmp_path / "chain001") == []


def test_run_json_is_immutable(tmp_path):
    run_dir = tmp_path / "run"
    record = {"model_hash": "m1", "run_hash": "r1", "kmax": 0.1, "grid": (64, 64, 64)}
    assert init_run(run_dir, record) == "created"
    assert init_run(run_dir, record) == "unchanged"
    assert read_run(run_dir) == {"schema": 1, **record, "grid": [64, 64, 64]}
    with pytest.raises(ConfigError, match="m1.*m2"):
        init_run(run_dir, {**record, "model_hash": "m2"})
    with pytest.raises(ConfigError, match="kmax"):
        init_run(run_dir, {**record, "kmax": 0.2})
    with pytest.raises(ConfigError, match="run_hash"):
        init_run(tmp_path / "other", {"model_hash": "m1"})
    assert read_run(run_dir)["model_hash"] == "m1"
    first = write_env(run_dir, "123", {"jax": "0.12.0"})
    second = write_env(run_dir, "123", {"jax": "0.12.1"})
    assert (first.name, second.name) == ("123.json", "123_1.json")
    assert json.loads(first.read_text()) == {"jax": "0.12.0"}


def _write_lock(cdir: Path, host: str, pid: int) -> Path:
    cdir.mkdir(parents=True, exist_ok=True)
    path = cdir / "LOCK"
    record = {"host": host, "pid": pid, "job": "other", "t_start": time.time()}
    path.write_text(json.dumps(record))
    return path


def test_second_process_cannot_take_a_live_chain(tmp_path):
    cdir = tmp_path / "chain000"
    with ChainLock(cdir, job="first") as lock:
        assert lock.took_over is None
        with pytest.raises(ChainBusyError, match="first"):
            ChainLock(cdir, job="second").acquire()
        lock.heartbeat()
    assert not (cdir / "LOCK").exists()
    child = subprocess.Popen(["sleep", "60"])
    try:
        _write_lock(cdir, socket.gethostname(), child.pid)
        with pytest.raises(ChainBusyError):
            ChainLock(cdir, job="second").acquire()
    finally:
        child.kill()
        child.wait()


def test_dead_owner_lock_is_taken_over(tmp_path):
    child = subprocess.Popen(["true"])
    child.wait()
    cdir = tmp_path / "chain000"
    path = _write_lock(cdir, socket.gethostname(), child.pid)
    lock = ChainLock(cdir, job="mine").acquire()
    assert lock.took_over["owner"]["pid"] == child.pid
    assert "not alive" in lock.took_over["reason"]
    assert json.loads(path.read_text())["pid"] == os.getpid()
    path.write_text(json.dumps({"host": "elsewhere", "pid": 1}))  # someone else's now
    lock.release()
    assert path.exists()  # release never removes a lock that is not ours


def test_stale_lock_is_taken_over(tmp_path):
    cdir = tmp_path / "chain000"
    path = _write_lock(cdir, "another-host", 1)
    with pytest.raises(ChainBusyError):
        ChainLock(cdir).acquire()  # fresh lock of another host: busy
    old = time.time() - 4000.0
    os.utime(path, (old, old))
    with ChainLock(cdir, job="mine", stale_seconds=1800) as lock:
        assert lock.took_over["owner"]["host"] == "another-host"
        os.utime(path, (old, old))
        lock.heartbeat()
        assert time.time() - path.stat().st_mtime < 60
    assert not path.exists()


def test_load_chain_detects_a_modified_part(tmp_path):
    run_dir = tmp_path / "run"
    cdir = chain_dir(run_dir, 0)
    _run_steps(cdir, [3, 2])
    path = part_path(cdir, 1)
    with np.load(path, allow_pickle=False) as npz:
        content = {key: npz[key] for key in npz.files}
    content["A"] = content["A"].copy()
    content["A"][0] += 1.0  # a valid npz with the original __meta__ but other data
    with open(path, "wb") as fh:
        np.savez(fh, **content)
    with pytest.raises(CheckpointError, match="checksum"):
        load_chain(run_dir, 0)


def test_part_with_unequal_lengths_is_rejected(tmp_path):
    cdir = tmp_path / "chain000"
    with pytest.raises(ConfigError, match="leading length"):
        write_part(cdir, 0, {"A": np.zeros(3), "B": np.zeros((2, 2))}, {})
    with pytest.raises(ConfigError, match="0-d"):
        write_part(cdir, 0, {"A": np.array(1.0)}, {})
    write_part(cdir, 0, {"A": np.zeros(3)}, {})
    with pytest.raises(ConfigError, match="exists"):
        write_part(cdir, 0, {"A": np.ones(3)}, {})


def test_seq_must_increase(tmp_path):
    cdir = tmp_path / "chain000"
    _run_steps(cdir, [2, 3])
    with pytest.raises(ConfigError, match="seq"):
        save_checkpoint(cdir, 2, {}, _state(0))
    with pytest.raises(ConfigError, match="seq"):
        commit(cdir, part=(2, _draws(9, 2), {}), seq=1, header={}, arrays=_state(0))
    assert not part_path(cdir, 2).exists()  # a rejected commit writes nothing
    with pytest.raises(ConfigError, match="n_parts"):
        commit(cdir, part=None, seq=5, header={"n_parts": 7}, arrays=_state(0))
    with pytest.raises(ConfigError, match="contiguous"):
        commit(cdir, part=(5, _draws(9, 2), {}), seq=5, header={}, arrays=_state(0))


def test_no_pickle_is_needed_to_read_any_file(tmp_path):
    run_dir = tmp_path / "run"
    init_run(run_dir, {"model_hash": "m", "run_hash": "r"})
    write_env(run_dir, "1", {"host": "h"})
    cdir = chain_dir(run_dir, 0)
    _run_steps(cdir, [2, None, 3])
    log_event(cdir, "complete")
    npz_files = sorted(run_dir.rglob("*.npz"))
    assert len(npz_files) == 2 + 2 + 2  # checkpoints, sidecars, parts
    for path in npz_files:
        with np.load(path, allow_pickle=False) as npz:
            for key in npz.files:
                assert npz[key].dtype != object
    for path in [run_dir / "run.json", *run_dir.glob("env/*.json")]:
        json.loads(path.read_text())


def test_io_modules_do_not_import_jax_or_other_fli_modules():
    allowed_fli = {"fli.errors"} | {f"fli.io.{p.stem}" for p in IO_DIR.glob("*.py")}
    for path in IO_DIR.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert not name.startswith(("jax", "PT_field")), (path.name, name)
                if name.startswith("fli"):
                    assert name in allowed_fli, (path.name, name)


def test_take_over_never_evicts_a_lock_created_after_the_judgement(tmp_path):
    cdir = tmp_path / "chain000"
    path = _write_lock(cdir, "another-host", 1)
    lock = ChainLock(cdir)
    _, judged, _ = lock._read_existing()
    path.unlink()
    _write_lock(cdir, "another-host", 2)  # a new owner took the lock in between
    assert lock._evict(judged) is False
    assert json.loads(path.read_text())["pid"] == 2  # restored, not removed
    assert sorted(p.name for p in cdir.iterdir()) == ["LOCK"]


def test_load_chains_stacks_and_cuts_to_the_common_length(tmp_path):
    from fli.io import chain_numbers, load_chains

    run_dir = tmp_path / "run"
    _run_steps(chain_dir(run_dir, 0), [3, 4])  # 7 draws
    _run_steps(chain_dir(run_dir, 2), [5])  # 5 draws
    chain_dir(run_dir, 3).mkdir(parents=True)  # no draws: skipped by default
    assert chain_numbers(run_dir) == [0, 2, 3]
    stacked = load_chains(run_dir)
    assert stacked["A"].shape == (2, 5) and stacked["ic_pk"].shape == (2, 5, 3)
    _assert_bit_equal(
        {k: v[0] for k, v in stacked.items()},
        {k: v[:5] for k, v in _expected_draws([3, 4]).items()},
    )
    _assert_bit_equal({k: v[1] for k, v in stacked.items()}, _expected_draws([5]))
    reverse = load_chains(run_dir, chains=[2, 0], names=["A"])
    assert list(reverse) == ["A"] and np.array_equal(reverse["A"][0], stacked["A"][1])
    assert load_chains(run_dir, chains=[0, 3]) == {}
    assert load_chains(tmp_path / "empty") == {}
