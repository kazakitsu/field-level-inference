"""Specification of the command line (`python -m fli ...`; design 6.6, 6.8) on the tiny K-lin
problem of fli_testing_runner, written as TOML configuration files under tmp_path, with data made
by `fli mock`.  Most tests call `fli.cli.main` in-process (compiled loops are shared through the
context cache of fli.cli); the two `slow` tests run real subprocesses."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from fli import io
from fli.cli import EXIT_BUSY, EXIT_CONFIG, main, parse_chains, parse_time_limit
from fli.config import (
    ConfigError,
    DataConfig,
    GridConfig,
    InitConfig,
    LikelihoodConfig,
    ModelConfig,
    Normal,
    OutputConfig,
    ParamConfig,
    RunConfig,
    SamplerConfig,
    Uniform,
    load,
)
from fli.config_toml import to_toml
from fli.posterior import log_density_parts, logp_canonical
from fli.runner import budget as budget_mod
from fli.runner.context import build_context
from fli.runner.tuning import read_tuning, tuning_path
from fli_testing_runner import TINY_SEED

REPO = Path(__file__).resolve().parents[2]
PT_FIELD = "/home/akitsukz/PT-field-modeling"
# name -> (prior, initial value or None), in the order of the configuration.
TRUTH_PARAMS = {
    "A": (Uniform(0.5, 1.5), 1.0),
    "growth_f": (Uniform(0.0, 2.0), 0.7175181128407132),
    "Ab1": (Uniform(0.0, 4.0), 1.0),
    "c0": (Normal(0.0, 20.0), 0.0),
    "log_Perr": (Normal(8.0, 1.0), 8.0),
}


def write_config(path: Path, run_dir: Path, data: Path, params=None) -> str:
    """The tiny K-lin problem as a TOML configuration file (pk from the emulator, static
    cosmology; warmup 30, max_doublings 4, one-draw batches, follower warmup 1).
    params: {name: (prior, initial value or None)}, default TRUTH_PARAMS."""
    params = TRUTH_PARAMS if params is None else params
    cfg = RunConfig(
        data=DataConfig(file=str(data), box=1000.0, redshift=0.5),
        grid=GridConfig(ng=6, ng_L=6, ng_E=6),
        model=ModelConfig(
            pk="cosmo",
            forward="lpt",
            lpt_order=1,
            matter=True,
            rsd=True,
            bias_order=1,
            name="1lpt_matter_rsd_lin_c0",
        ),
        likelihood=LikelihoodConfig("gaussian_k", kmax=0.03),
        params=tuple(ParamConfig(name, prior=prior) for name, (prior, _) in params.items()),
        init=InitConfig(
            values=tuple((name, v) for name, (_, v) in params.items() if v is not None)
        ),
        sampler=SamplerConfig(
            warmup=30, draws=12, seed=TINY_SEED, max_doublings=4, follower_warmup=1
        ),
        output=OutputConfig(run_dir=str(run_dir), ic_snapshots=True, batch_seconds=1e-9),
    )
    path.write_text(to_toml(cfg))
    return str(path)


def run_dir_of(params: str) -> Path:
    return Path(load(params).output.run_dir)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """{"dir", "data", "params"(name) -> path}: mock data written by `fli mock`."""
    root = tmp_path_factory.mktemp("cli")
    data = root / "mock_data.npy"
    mock_params = write_config(root / "mock.toml", root / "unused_run", data)
    assert main(["mock", mock_params, "--out", str(root / "mock"), "--seed-ic", "11"]) == 0

    def params(name: str, **kwargs) -> str:
        return write_config(root / f"{name}.toml", root / f"{name}_run", data, **kwargs)

    return {"dir": root, "data": data, "params": params}


def chains_status(run_dir: Path) -> dict:
    out = subprocess_free_status(run_dir)
    return {int(c): s for c, s in out["chains"].items()}


def subprocess_free_status(run_dir: Path) -> dict:
    from fli.runner.commands import run_status

    return run_status(run_dir)


# ---------------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------------


def test_chain_spec_parsing():
    assert parse_chains(None, 2) == [2]
    assert parse_chains("0-3", 0) == [0, 1, 2, 3]
    assert parse_chains("0,2,5", 0) == [0, 2, 5]
    assert parse_chains("4", 0) == [4]
    assert parse_chains("5,0-1,1", 0) == [0, 1, 5]
    for bad in ("", "a", "3-1", "1-", "-2"):
        with pytest.raises(ConfigError, match="--chains"):
            parse_chains(bad, 0)


def test_time_limit_parsing(monkeypatch):
    assert parse_time_limit("3600") == 3600.0
    assert parse_time_limit("90.5") == 90.5
    assert parse_time_limit("01:02:03") == 3723.0
    assert parse_time_limit("none") is None
    monkeypatch.delenv(budget_mod.SLURM_END_TIME_VAR, raising=False)
    assert parse_time_limit(None) is None
    monkeypatch.setenv(budget_mod.SLURM_END_TIME_VAR, str(time.time() + 1000.0))
    assert 990.0 < parse_time_limit(None) <= 1000.0
    for bad in ("x", "-5", "1:2"):
        with pytest.raises(ConfigError, match="--time-limit"):
            parse_time_limit(bad)


# ---------------------------------------------------------------------------------------------
# mock, init
# ---------------------------------------------------------------------------------------------


def test_mock_writes_data_that_the_same_config_can_read(base, capsys):
    root = base["dir"]
    data = np.load(base["data"])
    assert data.shape == (6, 6, 4) and data.dtype == np.complex128
    w_true = np.load(root / "mock_w_true.npy")
    assert w_true.shape == (6, 6, 6)
    truth = json.loads((root / "mock_truth.json").read_text())
    assert truth["values"]["A"] == 1.0 and truth["seed_ic"] == 11 and truth["seed_noise"] == 2
    assert len(truth["sha256"]["data"]) == 64 and "PT_field" in truth["versions"]
    cfg = load(base["params"]("mockread"))
    ctx = build_context(cfg)
    assert ctx.fingerprints["data.file"] == truth["sha256"]["data"]
    from fli import params as params_mod

    theta_u = params_mod.unconstrain(ctx.post.pset, truth["values"])
    parts = log_density_parts(ctx.post, ctx.data, jnp.asarray(theta_u), jnp.asarray(w_true))
    d_obs = float(ctx.data.like.d_obs)
    assert abs(float(parts["chi2"]) / d_obs - 1.0) < 5.0 * np.sqrt(2.0 / d_obs)
    # A truth value that is missing is an error naming it (exit code 2, no traceback).
    no_c0 = dict(TRUTH_PARAMS, c0=(Normal(0.0, 20.0), None))
    missing = write_config(root / "missing.toml", root / "x_run", root / "x.npy", params=no_c0)
    capsys.readouterr()
    assert main(["mock", missing, "--out", str(root / "x")]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert "['c0']" in err and "Traceback" not in err
    assert main(["mock", missing, "--out", str(root / "x2"), "--set", "c0=0.5"]) == 0


def test_init_is_idempotent_and_refuses_another_posterior(base, capsys):
    params = base["params"]("init")
    assert main(["init", params]) == 0
    assert "created" in capsys.readouterr().out
    assert main(["init", params]) == 0
    assert "unchanged" in capsys.readouterr().out
    other = write_config(
        base["dir"] / "init_other.toml",
        base["dir"] / "init_run",
        base["data"],
        params=dict(TRUTH_PARAMS, log_Perr=(Normal(8.0, 2.0), 8.0)),
    )
    assert main(["init", other]) == EXIT_CONFIG
    err = capsys.readouterr().err
    assert "model_hash" in err and "Traceback" not in err


# ---------------------------------------------------------------------------------------------
# The three required features (design 6.8)
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def features(base):
    """Run A: warmup, sample 6, sample 12, sample 12 again; run B: sample 12 at once."""
    a, b = base["params"]("runA"), base["params"]("runB")
    codes = {
        "warmup": main(["warmup", a, "--chains", "0-1"]),
        "tuned": chains_status(run_dir_of(a)),
        "draws_after_warmup": io.load_chain(run_dir_of(a), 0),
        "sample6": main(["sample", a, "--chains", "0-1", "--n-draws", "6"]),
        "n6": chains_status(run_dir_of(a)),
        "sample12": main(["sample", a, "--chains", "0-1", "--n-draws", "12"]),
        "seq12": chains_status(run_dir_of(a)),
        "again": main(["sample", a, "--chains", "0-1", "--n-draws", "12"]),
        "seq_again": chains_status(run_dir_of(a)),
        "b": main(["sample", b, "--chains", "0-1", "--n-draws", "12"]),
    }
    return a, b, codes


def test_the_three_required_features(features):
    a, b, r = features
    assert r["warmup"] == 0 and r["draws_after_warmup"] == {}
    for c in (0, 1):
        assert r["tuned"][c]["phase"] == "tuned" and r["tuned"][c]["n_draws"] == 0
        assert tuning_path(run_dir_of(a), c).is_file()
        assert r["n6"][c]["n_draws"] == 6 and r["n6"][c]["t_warmup"] == 30
        assert r["seq12"][c]["n_draws"] == 12 and r["seq12"][c]["phase"] == "sampling"
    assert r["sample6"] == r["sample12"] == r["again"] == r["b"] == 0
    # A repeated command does nothing: no new checkpoint.
    for c in (0, 1):
        assert r["seq_again"][c]["last_commit"] == r["seq12"][c]["last_commit"]
    events = io.read_events(io.chain_dir(run_dir_of(a), 0))
    assert [e["kind"] for e in events].count("sampling_batch") == 12  # one-draw batches
    for c in (0, 1):
        got, want = io.load_chain(run_dir_of(a), c), io.load_chain(run_dir_of(b), c)
        assert set(got) == set(want)
        for key in want:
            assert got[key].dtype == want[key].dtype and np.array_equal(got[key], want[key]), key
    assert not np.array_equal(
        io.load_chain(run_dir_of(a), 0)["theta_u"], io.load_chain(run_dir_of(a), 1)["theta_u"]
    )
    env = list((run_dir_of(a) / "env").glob("*.json"))
    assert len(env) == 4 and all("config" in json.loads(p.read_text()) for p in env)


def test_time_limit_pauses_with_exit_code_zero_and_the_same_command_continues(
    base, monkeypatch, capsys
):
    params = base["params"]("timed")
    command = ["warmup", params]
    monkeypatch.setenv(budget_mod.SLURM_END_TIME_VAR, str(time.time()))  # the job ends now
    capsys.readouterr()
    assert main(command) == 0
    assert "chain 0: paused phase=warmup t_warmup=0" in capsys.readouterr().out
    assert chains_status(run_dir_of(params))[0]["last_status"] == "paused"
    monkeypatch.delenv(budget_mod.SLURM_END_TIME_VAR)  # the next job
    assert main(command) == 0
    assert "chain 0: complete phase=tuned t_warmup=30" in capsys.readouterr().out
    assert main(["warmup", params, "--time-limit", "0", "--margin", "0"]) == 0  # done already


def test_busy_chain_gives_exit_code_three(base, capsys):
    params = base["params"]("busy")
    cdir = io.chain_dir(run_dir_of(params), 0)
    with io.ChainLock(cdir, job="other"):
        assert main(["warmup", params, "--chains", "0"]) == EXIT_BUSY
    assert "chain 0: busy" in capsys.readouterr().out


def test_status_reports_phase_and_counts(base, features, capsys):
    params = base["params"]("status")
    assert main(["init", params]) == 0
    capsys.readouterr()
    assert main(["status", str(run_dir_of(params))]) == 0
    assert "chain" in capsys.readouterr().out
    assert main(["status", str(run_dir_of(params)), "--json"]) == 0
    before = json.loads(capsys.readouterr().out)
    assert before["chains"] == {} and "summary" not in before
    a = features[0]
    assert main(["status", str(run_dir_of(a)), "--json"]) == 0
    after = json.loads(capsys.readouterr().out)
    assert after["chains"]["0"]["phase"] == "sampling" and "summary" not in after
    first = after["chains"]["0"]["first_draw_seconds"]
    assert isinstance(first, float) and 0.0 < first < 24 * 3600.0
    assert main(["sample", a, "--chains", "0-1", "--n-draws", "30"]) == 0
    capsys.readouterr()
    assert main(["status", str(run_dir_of(a)), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    summary = status["summary"]
    assert summary["n_chains"] == 2 and summary["n_draws"] == 30
    for name in ("A", "Ab1", "b1", "growth_f", "c0", "log_Perr", "sigma8"):
        entry = summary["parameters"][name]
        assert set(entry["ess"]) == {"sum", "equal_weight", "pooled_mean", "batch_means", "min"}
        assert np.isfinite(entry["rhat"]) and entry["sd"] > 0.0
    assert "theta_u" not in summary["parameters"] and "logp" not in summary["parameters"]
    assert summary["min_ess"]["parameter"] in summary["parameters"]
    assert summary["efficiency"]["ess_per_1000_grad"] > 0.0
    assert summary["energy"]["dim"] == 5 + 6**3 and "ebfmi" in summary["energy"]
    assert main(["status", str(run_dir_of(a))]) == 0
    table = capsys.readouterr().out
    assert "summary over 2 chains x 30 draws" in table and "min ESS" in table


def test_export_state_round_trip(base, features, tmp_path):
    a = features[0]
    out = tmp_path / "state.npz"
    assert main(["export-state", str(run_dir_of(a)), "--chain", "0", "--out", str(out)]) == 0
    with np.load(out) as npz:
        state = {k: npz[k] for k in npz.files}
    meta = json.loads(str(state["__meta__"][()]))
    draws = io.load_chain(run_dir_of(a), 0)
    assert meta["phase"] == "sampling" and meta["n_draws"] == len(draws["logp"])
    assert list(state["names"]) == ["A", "growth_f", "Ab1", "c0", "log_Perr"]
    assert np.array_equal(state["theta_u"], draws["theta_u"][-1])
    assert float(state["values.A"]) == pytest.approx(draws["A"][-1], rel=1e-14)
    ctx = build_context(load(a))
    logp, _ = logp_canonical(
        ctx.post, ctx.data, jnp.asarray(state["theta_u"]), jnp.asarray(state["w"])
    )
    np.testing.assert_allclose(float(logp), draws["logp"][-1], rtol=1e-12)
    assert main(["export-state", str(run_dir_of(a)), "--chain", "7", "--out", str(out)]) == 2


def test_tuning_from_another_run(base, features, capsys):
    a = features[0]
    b = base["params"]("follower")
    assert main(["warmup", b, "--tuning-from", str(run_dir_of(a))]) == 0
    _, _, meta = read_tuning(tuning_path(run_dir_of(b), 0), model_hash=load_hash(b))
    assert meta["schedule"] == [["buffer", 0, 1]] and meta["windows"][0]["segment_kind"] == "buffer"
    mine, theirs = _arrays(tuning_path(run_dir_of(b), 0)), _arrays(tuning_path(run_dir_of(a), 0))
    for key in theirs:
        if key.startswith("transform."):
            assert np.array_equal(mine[key], theirs[key]), key
    other = write_config(
        base["dir"] / "follower_other.toml",
        base["dir"] / "follower_other_run",
        base["data"],
        params=dict(TRUTH_PARAMS, log_Perr=(Normal(8.0, 2.0), 8.0)),
    )
    capsys.readouterr()
    assert main(["warmup", other, "--tuning-from", str(run_dir_of(a))]) == EXIT_CONFIG
    assert "model_hash" in capsys.readouterr().err


def test_bench_reports_timings_memory_and_the_problem(base, capsys):
    from fli.runner.commands import flatten

    params = base["params"]("bench")
    capsys.readouterr()
    assert main(["bench", params, "--mock", "--repeat", "2", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    for part in ("logdensity", "value_and_grad"):
        for key in ("compile_seconds", "seconds_min", "seconds_median"):
            value = result[part][key]
            assert np.isfinite(value) and value > 0.0, (part, key)
        assert result[part]["seconds_min"] <= result[part]["seconds_median"]
    assert result["context_seconds"] > 0.0 and result["memory"]["bytes"] > 0
    assert result["memory"]["source"] in ("device_peak_bytes_in_use", "max_rss")
    assert (result["ng"], result["ng_L"], result["ng_E"], result["n_theta"]) == (6, 6, 6, 5)
    assert result["likelihood"] == "gaussian_k" and result["d_obs"] == 124.0
    assert result["backend"] == "cpu" and "PT_field" in result["versions"]
    assert result["mock"] is True and result["repeat"] == 2
    lines = dict(flatten(result))
    assert lines["value_and_grad.seconds_min"] == result["value_and_grad"]["seconds_min"]
    assert main(["bench", params, "--repeat", "0"]) == EXIT_CONFIG


def load_hash(params: str) -> str:
    return build_context(load(params)).model_hash


def _arrays(path: Path) -> dict:
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files if k != "__meta__"}


# ---------------------------------------------------------------------------------------------
# Real processes (slow)
# ---------------------------------------------------------------------------------------------


def _env() -> dict:
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join([PT_FIELD, str(REPO)]),
        JAX_PLATFORMS="cpu",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop(budget_mod.SLURM_END_TIME_VAR, None)
    return env


def _fli(*args: str) -> list[str]:
    return [sys.executable, "-B", "-m", "fli", *args]


def _run(*args: str, timeout: float = 900.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        _fli(*args), env=_env(), cwd=str(REPO), capture_output=True, text=True, timeout=timeout
    )


@pytest.mark.slow
def test_subprocess_warmup_then_sample(base):
    params = base["params"]("proc")
    warm = _run("warmup", params)
    assert warm.returncode == 0, warm.stderr
    assert "chain 0: complete phase=tuned" in warm.stdout
    sample = _run("sample", params, "--n-draws", "5")
    assert sample.returncode == 0, sample.stderr
    assert "chain 0: complete phase=sampling" in sample.stdout and "n_draws=5" in sample.stdout
    status = _run("status", str(run_dir_of(params)))
    assert status.returncode == 0 and "sampling" in status.stdout


@pytest.mark.slow
def test_subprocess_sigterm_pauses_cleanly(base):
    params = base["params"]("sigterm")
    cdir = io.chain_dir(run_dir_of(params), 0)
    proc = subprocess.Popen(
        _fli("sample", params, "--n-draws", "400"),
        env=_env(),
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 600.0
        while not any(e["kind"] == "sampling_batch" for e in io.read_events(cdir)):
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline
            time.sleep(0.2)
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=300)
        assert proc.returncode == 0, err
        assert "chain 0: paused phase=sampling" in out
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    n_paused = chains_status(run_dir_of(params))[0]["n_draws"]
    assert 1 <= n_paused < 400
    again = _run("sample", params, "--n-draws", "400")
    assert again.returncode == 0, again.stderr
    assert "chain 0: complete phase=sampling" in again.stdout
    assert len(io.load_chain(run_dir_of(params), 0)["logp"]) == 400
