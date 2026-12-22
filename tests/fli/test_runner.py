"""Specification of fli.runner: one chain from its initial state to committed draws, resumable at
every step (design 3.4, 5.3, 6; 9.1 row `runner`).  Tiny K-lin problem: fli_testing_runner."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import dataclasses
import math
import os
import signal
import time

import jax.numpy as jnp
import numpy as np
import pytest

from fli import params
from fli.config import ConfigError, InitConfig, Normal
from fli.posterior import PART_NAMES, log_density_parts
from fli.runner import batches
from fli.runner import chain_state
from fli.runner import chain as chain_mod
from fli.runner.chain import advance
from fli.config_hash import model_hash, run_payload
from fli.config_toml import to_toml
from fli.cosmology import growth_f_fitting
from fli.ic import legacy_ic_to_w
from fli.params import COSMO_DEFAULTS
from fli.runner import budget as budget_mod
from fli.runner.budget import (
    HARD_RESERVE_SECONDS,
    TimeBudget,
    heartbeat_cap,
    install_signal_handlers,
    slurm_seconds_left,
    worst_seconds,
)
from fli.runner.context import build_context, init_run_dir
from fli.runner.datafiles import environment_record, fingerprints, load_initial_ic
from fli.runner.init import initial_canonical
from fli.runner.tuning import read_tuning, tuning_path, write_tuning
from fli.runner.target import draw_outputs
from fli.runner.warmup_phase import piece_cap
from fli_testing import REDSHIFT, TRUTH, small_config
from fli_testing_runner import CountingBudget, relocate, tiny_config, with_settings, write_mock


# ---------------------------------------------------------------------------------------------
# Shared tiny problem (one posterior per module: compilation dominates the test time)
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """{"dir", "data_file", "mock", "ctx"} of the tiny problem."""
    root = tmp_path_factory.mktemp("runner")
    data_file = root / "mock.npy"
    mock = write_mock(tiny_config(root / "unused", data_file), data_file)
    ctx = build_context(tiny_config(root / "run", data_file))
    return {"dir": root, "data_file": data_file, "mock": mock, "ctx": ctx}


def with_init(ctx, **init_fields):
    """The context with another [init] block (the posterior is unchanged)."""
    cfg = dataclasses.replace(ctx.cfg, init=InitConfig(**init_fields))
    return dataclasses.replace(ctx, cfg=cfg)


def constrained(ctx, theta_u):
    values, _ = params.constrain(ctx.post.pset, jnp.asarray(theta_u))
    return {name: float(v) for name, v in values.items()}


# ---------------------------------------------------------------------------------------------
# Initial state, fingerprints, environment
# ---------------------------------------------------------------------------------------------


def test_initial_state_rules(tiny, tmp_path):
    ctx = tiny["ctx"]
    given = {"A": 1.1, "growth_f": 0.6, "Ab1": 2.0, "c0": 1.5, "log_Perr": 7.5}
    theta_u, w = initial_canonical(with_init(ctx, values=tuple(given.items())), 0, None)
    np.testing.assert_allclose(
        [constrained(ctx, theta_u)[k] for k in given], list(given.values()), rtol=1e-12
    )
    assert theta_u.dtype == np.float64 and w.shape == (6, 6, 6) and w.dtype == np.float64

    # Rule 2: the scaled member from the plain partner, with A_init ** power (power 1 for b1).
    theta_u, _ = initial_canonical(with_init(ctx, values=(("A", 1.2), ("b1", 1.5))), 0, None)
    v = constrained(ctx, theta_u)
    assert v["A"] == pytest.approx(1.2, rel=1e-12)
    assert v["Ab1"] == pytest.approx(1.2 * 1.5, rel=1e-12)

    # Rule 3: to_truth; log_Perr (noise) has no truth value and comes from its prior.
    theta_u, _ = initial_canonical(with_init(ctx, to_truth=True), 0, None)
    v = constrained(ctx, theta_u)
    om0 = (COSMO_DEFAULTS["ob"] + COSMO_DEFAULTS["oc"]) / COSMO_DEFAULTS["hubble"] ** 2
    assert v["A"] == pytest.approx(1.0, rel=1e-12)
    assert v["growth_f"] == pytest.approx(growth_f_fitting(REDSHIFT, om0), rel=1e-12)
    assert v["Ab1"] == pytest.approx(1.0, rel=1e-12) and v["c0"] == 0.0
    theta_u2, _ = initial_canonical(with_init(ctx, growth_f_from_om0=True), 0, None)
    assert constrained(ctx, theta_u2)["growth_f"] == pytest.approx(v["growth_f"], rel=1e-12)

    # Rule 4: prior draws, reproducible per (seed, chain) and different between chains.
    a0, w0 = initial_canonical(ctx, 0, None)
    a0_again, w0_again = initial_canonical(ctx, 0, None)
    a1, w1 = initial_canonical(ctx, 1, None)
    assert np.array_equal(a0, a0_again) and np.array_equal(w0, w0_again)
    assert not np.any(a0 == a1) and not np.any(w0 == w1)
    prior = constrained(ctx, a0)
    assert 0.5 < prior["A"] < 1.5 and 0.0 < prior["Ab1"] < 4.0
    assert abs(np.mean(w0)) < 0.5 and 0.5 < np.std(w0) < 1.5

    # A value outside the prior support is a ConfigError naming the variable.
    with pytest.raises(ConfigError, match="A = 2.0"):
        initial_canonical(with_init(ctx, values=(("A", 2.0),)), 0, None)

    # The IC from a legacy gauss_3d file, and a file of another grid.
    gauss = np.fft.rfftn(np.random.default_rng(3).standard_normal((6, 6, 6))) / 6**1.5
    ic_file = tmp_path / "gauss_3d.npy"
    np.save(ic_file, gauss.astype(np.complex64))
    ctx_ic = with_init(ctx, ic_file=str(ic_file))
    ic = load_initial_ic(ctx_ic.cfg)
    _, w_file = initial_canonical(ctx_ic, 0, ic)
    assert np.array_equal(w_file, legacy_ic_to_w(np.load(ic_file)))
    with pytest.raises(ConfigError, match="init.ic_file"):
        initial_canonical(ctx_ic, 0, np.zeros((8, 8, 8)))


def test_fingerprints_and_environment_record(tiny, tmp_path):
    cfg = tiny["ctx"].cfg
    prints = fingerprints(cfg)
    assert set(prints) == {"data.file", "model.pk_file", "fli", "PT_field", "lss_utils"}
    assert len(prints["data.file"]) == 64 and prints["fli"] == fli.__version__
    record = environment_record(cfg)
    assert record["config"] == to_toml(cfg)
    assert set(record["versions"]) >= {"python", "jax", "blackjax", "numpy", "PT_field"}
    assert set(record) >= {"git", "host", "jax_backend", "jax_devices", "start_time"}
    assert set(record["git"]) == {"fli", "PT_field", "lss_utils"}

    # The same content elsewhere keeps model_hash; other data change it.
    copy = tmp_path / "copy.npy"
    copy.write_bytes(tiny["data_file"].read_bytes())
    other = tmp_path / "other.npy"
    write_mock(cfg, other, seed_noise=99)
    h = model_hash(cfg, prints)
    cfg_copy = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, file=str(copy)))
    cfg_other = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, file=str(other)))
    assert model_hash(cfg_copy, fingerprints(cfg_copy)) == h
    assert model_hash(cfg_other, fingerprints(cfg_other)) != h
    in_memory = fingerprints(cfg, observed=np.load(tiny["data_file"]))
    assert (
        in_memory["data.file"].startswith("array:")
        and in_memory["data.file"] != prints["data.file"]
    )


def test_init_run_dir_is_idempotent_and_records_the_hashes(tiny, tmp_path):
    ctx = relocate(tiny["ctx"], tmp_path / "run")
    assert init_run_dir(ctx) == "created"
    assert init_run_dir(ctx) == "unchanged"
    record = fli.io.read_run(ctx.run_dir)
    assert record["model_hash"] == ctx.model_hash and record["run_hash"] == ctx.run_hash
    assert record["payload"] == run_payload(ctx.cfg) and "config" not in record
    assert record["names"] == ["A", "growth_f", "Ab1", "c0", "log_Perr"]
    assert (record["n_theta"], record["ng"], record["dim"]) == (5, 6, 5 + 6**3)
    assert record["d_obs"] == float(ctx.data.like.d_obs) > 0.0


# ---------------------------------------------------------------------------------------------
# Tuning file and time budget
# ---------------------------------------------------------------------------------------------


def test_tuning_file_round_trip_and_refusals(tiny, tmp_path):
    ctx = relocate(tiny["ctx"], tmp_path / "run")
    tparams = ctx.transform.identity(ctx.post.n_theta, 6)
    tparams = ({"m": tparams[0]["m"] + 0.25, "L": 2.0 * tparams[0]["L"]}, tparams[1])
    tuned = {"step_size": jnp.asarray(0.125)}
    trace = {"step_size": np.full(3, 0.125), "n_grad": np.arange(3, dtype=np.int32)}
    path = write_tuning(ctx, 2, tuned, tparams, trace, {"schedule": [["buffer", 0, 3]]})
    assert path.name == "tuning_c002.npz"
    got_tuned, got_tparams, meta = read_tuning(path, model_hash=ctx.model_hash)
    assert float(got_tuned["step_size"]) == 0.125
    for got, want in zip(got_tparams, tparams, strict=True):
        for key in want:
            assert np.array_equal(np.asarray(got[key]), np.asarray(want[key]))
    assert meta["chain"] == 2 and meta["kernel"]["max_num_doublings"] == 4
    assert meta["schedule"] == [["buffer", 0, 3]]
    with pytest.raises(ConfigError, match="model_hash"):
        read_tuning(path, model_hash="0" * 64)
    with np.load(path) as npz:
        arrays = dict(npz)
    arrays["tuned.step_size"] = np.asarray(0.5)
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ConfigError, match="checksum"):
        read_tuning(tmp_path / "bad.npz", model_hash=ctx.model_hash)


def test_time_budget_rules_and_stop_signals(monkeypatch):
    now = [100.0]
    b = TimeBudget(limit_seconds=1000.0, margin_seconds=100.0, clock=lambda: now[0])
    now[0] = 500.0  # elapsed 400: 400 + 1.2 * 400 = 880 > 900? no
    assert b.allows(400.0)
    assert not b.allows(420.0)  # 400 + 504 = 904 > 900
    assert TimeBudget().allows(1e12)
    b.request_stop()
    assert not b.allows(0.0)

    b2 = TimeBudget()
    old = {sig: signal.getsignal(sig) for sig in budget_mod.STOP_SIGNALS}
    try:
        install_signal_handlers(b2)
        assert b2.allows(0.0)
        os.kill(os.getpid(), signal.SIGUSR1)
        assert not b2.allows(0.0)
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)

    monkeypatch.delenv(budget_mod.SLURM_END_TIME_VAR, raising=False)
    assert slurm_seconds_left() is None
    monkeypatch.setenv(budget_mod.SLURM_END_TIME_VAR, str(int(math.floor(1e10))))
    assert slurm_seconds_left() > 1e9


# ---------------------------------------------------------------------------------------------
# The chain state machine
# ---------------------------------------------------------------------------------------------

BATCH = 4  # default batch length of the tests: 12 = 4 + 4 + 4, 5 = 4 + 1 (a short last batch)
N_DRAWS = 12


def chain_dir(ctx, chain=0):
    return fli.io.chain_dir(ctx.run_dir, chain)


def latest_arrays(ctx, chain=0):
    header, arrays, _ = fli.io.load_latest(chain_dir(ctx, chain))
    sidecars = {}
    for name in header.get("sidecars") or {}:
        side = fli.io.load_sidecar(chain_dir(ctx, chain), name, header)
        sidecars.update({f"{name}.{k}": v for k, v in side.items()})
    return header, {**arrays, **sidecars}


def tuning_arrays(ctx, chain=0):
    with np.load(tuning_path(ctx.run_dir, chain)) as npz:
        return {k: npz[k] for k in npz.files if k != "__meta__"}


def assert_same_arrays(got: dict, want: dict) -> None:
    assert set(got) == set(want)
    for key in want:
        assert got[key].dtype == want[key].dtype, key
        assert np.array_equal(got[key], want[key]), key


def event_kinds(ctx, chain=0):
    return [e["kind"] for e in fli.io.read_events(chain_dir(ctx, chain))]


@pytest.fixture(scope="module")
def tuned_run(tiny):
    """A fresh chain run to the end of its warmup (goal "tuned")."""
    ctx = relocate(tiny["ctx"], tiny["dir"] / "tuned")
    result = advance(ctx, 0, goal="tuned")
    return ctx, result


@pytest.fixture(scope="module")
def reference(tiny):
    """A fresh chain run to N_DRAWS draws in one call (batches of BATCH)."""
    ctx = relocate(tiny["ctx"], tiny["dir"] / "reference")
    assert init_run_dir(ctx) == "created"  # as the command line does before advancing chains
    result = advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    return ctx, result, fli.io.load_chain(ctx.run_dir, 0)


def test_fresh_chain_reaches_tuned_and_writes_a_tuning_file(tuned_run):
    ctx, result = tuned_run
    assert result["status"] == "complete" and result["phase"] == "tuned"
    assert result["t_warmup"] == 30 and result["n_draws"] == 0 and result["n_grad_warmup"] > 0
    tuned, tparams, meta = read_tuning(tuning_path(ctx.run_dir, 0), model_hash=ctx.model_hash)
    assert float(tuned["step_size"]) > 0.0
    assert meta["schedule"] == [["buffer", 0, 4], ["window", 4, 23], ["buffer", 27, 3]]
    assert meta["n_grad_warmup"] == result["n_grad_warmup"]
    S = np.asarray(tparams[ctx.transform.kinds.index("fourier_diag")]["S"])
    assert not np.all(S == 1.0)  # the window adapted the Fourier scale
    trace = tuning_arrays(ctx)
    assert trace["warmup.theta_u"].shape == (30, 5) and trace["warmup.n_grad"].dtype == np.int32
    kinds = event_kinds(ctx)
    assert kinds[0] == "start" and kinds.count("warmup_piece") == 30
    assert kinds.count("segment_end") == 3 and kinds[-2:] == ["tuned", "complete"]
    assert fli.io.load_chain(ctx.run_dir, 0) == {}
    header, _ = latest_arrays(ctx)
    assert header["phase"] == "tuned" and header["n_draws"] == 0
    again = advance(ctx, 0, goal="tuned")
    assert again["status"] == "complete" and again["seq"] == result["seq"]


def test_sampling_starts_from_the_tuned_state_and_commits_draws(reference):
    ctx, result, draws = reference
    assert result["status"] == "complete" and result["phase"] == "sampling"
    assert result["n_draws"] == N_DRAWS and result["t_sampling"] == N_DRAWS
    for key, value in draws.items():
        assert value.shape[0] == N_DRAWS, key
    for name in ("A", "growth_f", "Ab1", "b1", "c0", "log_Perr", "theta_u", "chi2", "energy"):
        assert name in draws
    parts = draws["log_like"] + draws["log_prior"] + draws["log_jacobian"] + draws["log_prior_ic"]
    np.testing.assert_allclose(draws["logp"], parts, rtol=1e-14)
    assert np.array_equal(draws["potential_energy"], -draws["logp"])
    assert np.all(draws["n_grad"] > 0) and np.all(draws["n_steps"] == draws["n_grad"])
    assert np.all((draws["accept_prob"] >= 0.0) & (draws["accept_prob"] <= 1.0))
    assert np.all(draws["tree_depth"] >= 1) and np.all(draws["tree_depth"] <= 4)
    assert np.array_equal(draws["transition"], np.arange(N_DRAWS))
    np.testing.assert_allclose(draws["b1"] * draws["A"], draws["Ab1"], rtol=1e-14)
    header, arrays = latest_arrays(ctx)
    assert header["n_parts"] == 3 and int(arrays["icsums.count"]) == N_DRAWS
    assert float(arrays["icmap.map_logp"]) == np.max(draws["logp"])
    assert event_kinds(ctx).count("sampling_batch") == 3
    # One compilation serves every batch, the short one included.
    assert batches.make_sampling_batch(ctx, 0, BATCH)._cache_size() == 1


def test_stop_and_resume_is_bit_identical_to_an_uninterrupted_run(tiny, reference):
    ctx_ref, _, draws_ref = reference
    run_dir = tiny["dir"] / "resumed"
    first = advance(relocate(tiny["ctx"], run_dir), 0, goal="draws", n_draws=5, batch_draws=BATCH)
    assert first["status"] == "complete" and first["n_draws"] == 5
    fresh = build_context(tiny_config(run_dir, tiny["data_file"]))  # a new process, in effect
    assert fresh.post is not tiny["ctx"].post and fresh.model_hash == ctx_ref.model_hash
    second = advance(fresh, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    assert second["n_draws"] == N_DRAWS and "resume" in event_kinds(fresh)
    assert_same_arrays(fli.io.load_chain(run_dir, 0), draws_ref)
    assert_same_arrays(latest_arrays(fresh)[1], latest_arrays(ctx_ref)[1])


@pytest.mark.parametrize("batch_draws", [1, 7])
def test_batch_length_does_not_change_the_chain(tiny, reference, batch_draws):
    ctx_ref, _, draws_ref = reference
    ctx = relocate(tiny["ctx"], tiny["dir"] / f"batch{batch_draws}")
    advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=batch_draws)
    assert_same_arrays(fli.io.load_chain(ctx.run_dir, 0), draws_ref)
    assert_same_arrays(latest_arrays(ctx)[1], latest_arrays(ctx_ref)[1])


def test_thinning_selects_transitions_of_the_same_chain(tiny, reference):
    _, _, draws_ref = reference
    ctx = relocate(tiny["ctx"], tiny["dir"] / "thin2", thin=2)
    result = advance(ctx, 0, goal="draws", n_draws=N_DRAWS // 2, batch_draws=BATCH)
    assert result["t_sampling"] == N_DRAWS
    draws = fli.io.load_chain(ctx.run_dir, 0)
    assert np.array_equal(draws["transition"], draws_ref["transition"][1::2])
    for name in ("theta_u", "logp", "A", "energy"):
        assert np.array_equal(draws[name], draws_ref[name][1::2]), name
    assert np.array_equal(draws["n_grad"], draws_ref["n_grad"].reshape(-1, 2).sum(axis=1))


def test_ic_power_output_does_not_change_the_chain(tiny, reference):
    ctx_ref, _, draws_ref = reference
    ctx = relocate(tiny["ctx"], tiny["dir"] / "icpk", ic_pk=(3, 0.0, 0.03))
    advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    draws = fli.io.load_chain(ctx.run_dir, 0)
    ic_pk = draws.pop("ic_pk")
    assert_same_arrays(draws, draws_ref)
    assert ic_pk.shape == (N_DRAWS, 3) and ic_pk.dtype == np.float64
    assert np.all(np.isfinite(ic_pk)) and np.all(ic_pk > 0.0)
    assert_same_arrays(latest_arrays(ctx)[1], latest_arrays(ctx_ref)[1])


def test_saved_outputs_belong_to_the_saved_position(reference):
    ctx, _, draws = reference
    header, arrays = latest_arrays(ctx)
    q = {"theta": jnp.asarray(arrays["kernel.position.theta"]),
         "z": jnp.asarray(arrays["kernel.position.z"])}  # fmt: skip
    _, tparams, _ = read_tuning(tuning_path(ctx.run_dir, 0), model_hash=ctx.model_hash)
    theta_u, w, _ = ctx.transform.forward(tparams, q, ctx.taux)
    assert np.array_equal(np.asarray(theta_u), draws["theta_u"][-1])
    parts = log_density_parts(ctx.post, ctx.data, theta_u, w)
    for name in (*PART_NAMES, "chi2"):
        np.testing.assert_allclose(draws[name][-1], float(parts[name]), rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        draws["logdensity_q"][-1], float(arrays["kernel.logdensity"]), rtol=1e-12
    )


def test_warmup_interrupted_between_pieces_gives_the_same_tuning(tiny, tuned_run, reference):
    ctx_tuned, _ = tuned_run
    _, _, draws_ref = reference
    ctx = relocate(tiny["ctx"], tiny["dir"] / "interrupted")
    statuses = []
    while not statuses or statuses[-1] == "paused":
        statuses.append(advance(ctx, 0, goal="tuned", budget=CountingBudget(1))["status"])
        assert len(statuses) <= 40
    # 30 pieces of one iteration: each call runs one; the call of the last piece completes.
    assert statuses.count("paused") == 29 and statuses[-1] == "complete"
    assert_same_arrays(tuning_arrays(ctx), tuning_arrays(ctx_tuned))
    advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    assert_same_arrays(fli.io.load_chain(ctx.run_dir, 0), draws_ref)


def test_time_budget_pauses_and_a_second_call_completes(tiny):
    ctx = relocate(tiny["ctx"], tiny["dir"] / "budget")
    now = iter([0.0, 0.0])  # construction, first check; then far beyond the limit
    budget = TimeBudget(limit_seconds=1e5, margin_seconds=0.0, clock=lambda: next(now, 1e9))
    first = advance(ctx, 0, goal="tuned", budget=budget)
    assert first["status"] == "paused" and first["phase"] == "warmup" and first["t_warmup"] == 1
    assert event_kinds(ctx)[-1] == "paused"
    stopped = TimeBudget()
    stopped.request_stop()
    assert advance(ctx, 0, goal="tuned", budget=stopped)["t_warmup"] == 1
    second = advance(ctx, 0, goal="tuned")
    assert second["status"] == "complete" and second["phase"] == "tuned"
    assert event_kinds(ctx)[-1] == "complete" and "resume" in event_kinds(ctx)
    assert advance(ctx, 0, goal="draws", n_draws=0)["status"] == "complete"


def test_crash_between_part_and_checkpoint_loses_and_duplicates_nothing(
    tiny, reference, monkeypatch
):
    _, _, draws_ref = reference
    ctx = relocate(tiny["ctx"], tiny["dir"] / "crash")
    # commit() calls the save_checkpoint name of fli.io.draws (imported there by name), so that
    # is the one to replace; patching fli.io.checkpoint.save_checkpoint would not reach it.
    real = fli.io.draws.save_checkpoint
    crashed = []

    def flaky(chain_dir, seq, header, arrays, sidecars=None):
        if header.get("phase") == "sampling" and header["n_parts"] == 2 and not crashed:
            crashed.append(seq)
            raise OSError("simulated crash after the part was written")
        return real(chain_dir, seq, header, arrays, sidecars)

    monkeypatch.setattr(fli.io.draws, "save_checkpoint", flaky)
    with pytest.raises(OSError, match="simulated crash"):
        advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    assert crashed
    cdir = chain_dir(ctx)
    assert (cdir / "draws" / "part_000001.npz").exists()  # the orphan of the interrupted step
    assert fli.io.load_latest(cdir)[0]["n_parts"] == 1
    assert not (cdir / "LOCK").exists()
    result = advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    assert result["n_draws"] == N_DRAWS
    assert [e for e in fli.io.read_events(cdir) if e["kind"] == "resume"][-1]["orphan_parts"] == [1]
    assert_same_arrays(fli.io.load_chain(ctx.run_dir, 0), draws_ref)


def test_second_process_is_refused_while_the_chain_is_locked(tiny):
    ctx = relocate(tiny["ctx"], tiny["dir"] / "locked")
    with fli.io.ChainLock(chain_dir(ctx), job="other"), pytest.raises(fli.io.ChainBusyError):
        advance(ctx, 0, goal="tuned")


@pytest.fixture(scope="module")
def other_model(tiny):
    """A context of another posterior (log_Perr prior N(8, 2)): another model_hash."""
    cfg = tiny_config(
        tiny["dir"] / "reference", tiny["data_file"], params={"log_Perr": Normal(8.0, 2.0)}
    )
    return build_context(cfg)


def test_other_model_hash_is_refused(reference, other_model):
    ctx_ref, _, _ = reference
    assert other_model.model_hash != ctx_ref.model_hash
    assert other_model.run_dir == ctx_ref.run_dir
    with pytest.raises(ConfigError, match="model_hash"):
        init_run_dir(other_model)
    with pytest.raises(ConfigError, match="model_hash"):
        advance(other_model, 0, goal="draws", n_draws=N_DRAWS)
    # The checkpoint check refuses it as well (e.g. without run.json).
    header, arrays, _ = fli.io.load_latest(chain_dir(ctx_ref))
    with pytest.raises(ConfigError, match="model_hash"):
        chain_state.check_header(other_model, 0, header, None)


def test_borrowed_tuning_skips_the_window_adaptation(tiny, tuned_run, other_model):
    ctx_tuned, _ = tuned_run
    source = tuning_path(ctx_tuned.run_dir, 0)
    base = relocate(tiny["ctx"], tiny["dir"] / "follower")
    sampler = dataclasses.replace(base.cfg.sampler, follower_warmup=1)
    ctx = dataclasses.replace(base, cfg=dataclasses.replace(base.cfg, sampler=sampler))
    result = advance(ctx, 1, goal="tuned", tuning_from=source)
    assert result["status"] == "complete" and result["t_warmup"] == 1
    _, _, meta = read_tuning(tuning_path(ctx.run_dir, 1), model_hash=ctx.model_hash)
    assert meta["schedule"] == [["buffer", 0, 1]] and meta["follower"] == str(source)
    mine, borrowed = tuning_arrays(ctx, 1), tuning_arrays(ctx_tuned, 0)
    for key in borrowed:
        if key.startswith("transform."):
            assert np.array_equal(mine[key], borrowed[key]), key
    # The chain started from its own initial state (chain 1), not from the borrowed one.
    assert not np.array_equal(mine["warmup.theta_u"][0], borrowed["warmup.theta_u"][0])
    # A started follower continues without tuning_from; another tuning file is refused.
    assert advance(ctx, 1, goal="tuned")["status"] == "complete"
    with pytest.raises(ConfigError, match="tuning_from"):
        advance(ctx, 1, goal="tuned", tuning_from=tiny["dir"] / "elsewhere.npz")
    other = relocate(other_model, tiny["dir"] / "other_follower")
    with pytest.raises(ConfigError, match="model_hash"):
        advance(other, 0, goal="tuned", tuning_from=source)


def test_empty_follower_schedule_goes_to_tuned_with_the_borrowed_step_size(tiny, tuned_run):
    ctx_tuned, _ = tuned_run
    source = tuning_path(ctx_tuned.run_dir, 0)
    base = relocate(tiny["ctx"], tiny["dir"] / "follower0")
    sampler = dataclasses.replace(base.cfg.sampler, follower_warmup=0)
    ctx = dataclasses.replace(base, cfg=dataclasses.replace(base.cfg, sampler=sampler))
    result = advance(ctx, 2, goal="tuned", tuning_from=source)
    assert result["status"] == "complete" and result["phase"] == "tuned"
    assert result["t_warmup"] == 0 and result["seq"] == 0
    mine, borrowed = tuning_arrays(ctx, 2), tuning_arrays(ctx_tuned, 0)
    assert np.array_equal(mine["tuned.step_size"], borrowed["tuned.step_size"])
    assert mine["warmup.theta_u"].shape == (0, 5)
    assert advance(ctx, 2, goal="tuned")["seq"] == 0


def test_chains_with_per_chain_settings_share_one_run_directory(tiny):
    run_dir = tiny["dir"] / "shared"
    ctx0 = with_settings(
        tiny["ctx"],
        sampler={"chain": 0, "draws": 12},
        output={"run_dir": str(run_dir), "batch_seconds": 300.0},
    )
    ctx1 = with_settings(
        tiny["ctx"],
        sampler={"chain": 1, "draws": 7},
        output={"run_dir": str(run_dir), "batch_seconds": 60.0},
    )
    assert ctx0.cfg != ctx1.cfg and ctx0.run_hash == ctx1.run_hash
    assert init_run_dir(ctx0) == "created" and init_run_dir(ctx1) == "unchanged"
    assert advance(ctx0, 0, goal="tuned")["status"] == "complete"
    assert advance(ctx1, 1, goal="tuned")["status"] == "complete"
    assert environment_record(ctx0.cfg)["config"] != environment_record(ctx1.cfg)["config"]


# ---------------------------------------------------------------------------------------------
# Saved outputs of one draw (no sampling)
# ---------------------------------------------------------------------------------------------


def _outputs_at(cfg, values):
    """draw_outputs of `cfg` at the constrained `values` (identity transform, zero data)."""
    n = cfg.grid.ng_E
    ctx = build_context(cfg, observed=np.zeros((n, n, n // 2 + 1), np.complex128))
    theta_u = params.unconstrain(ctx.post.pset, {k: values[k] for k in ctx.post.pset.names})
    q = {
        "theta": jnp.asarray(theta_u),
        "z": jnp.asarray(np.random.default_rng(5).normal(size=(cfg.grid.ng,) * 3)),
    }
    tparams = ctx.transform.identity(ctx.post.n_theta, cfg.grid.ng)
    out = {k: np.asarray(v) for k, v in draw_outputs(ctx, tparams, ctx.data, q).items()}
    return ctx, theta_u, out


def test_cosmology_outputs_sigma8_om_and_h0(tmp_path):
    from field_level.cosmo_util import Pk_Provider

    cfg = small_config(pk="cosmo", output={"run_dir": str(tmp_path / "run")})
    ctx, _, out = _outputs_at(cfg, {**TRUTH, "A": 1.1, "oc": 0.125, "hubble": 0.7})
    assert {"oc", "hubble"} <= set(ctx.post.pset.names)
    fixed = dict(ctx.post.pset.fixed)
    ob, oc, hubble = fixed["ob"], float(out["oc"]), float(out["hubble"])
    inputs = jnp.array([ob, oc, hubble, fixed["ns"], fixed["ln1010As"], 0.0])
    provider = Pk_Provider()
    sigma8_unit = float(provider.sigmaR(provider.pk_lin_table(inputs)))
    np.testing.assert_allclose(out["sigma8"], float(out["A"]) * sigma8_unit, rtol=1e-10)
    np.testing.assert_allclose(out["OM"], (ob + oc) / hubble**2, rtol=1e-14)
    np.testing.assert_allclose(out["H0"], 100.0 * hubble, rtol=1e-14)
    np.testing.assert_allclose([out["A"], oc, hubble], [1.1, 0.125, 0.7], rtol=1e-12)


def test_plain_bias_coordinates_save_both_members(tmp_path):
    cfg = small_config(sampler={"bias_coords": "plain"}, output={"run_dir": str(tmp_path / "run")})
    ctx, theta_u, out = _outputs_at(cfg, {**TRUTH, "A": 1.2, "b1": 1.5})
    names = ctx.post.pset.names
    assert "b1" in names and "Ab1" not in names
    assert out["theta_u"][names.index("b1")] == out["b1"] == 1.5
    np.testing.assert_allclose(out["Ab1"], out["A"] * out["b1"], rtol=1e-14)
    np.testing.assert_allclose(out["Ab1"], 1.2 * 1.5, rtol=1e-12)


def test_warmup_pieces_capped_by_time_give_the_same_chain(tiny, reference):
    # warmup 40: buffer 6, window 30, buffer 4 -> compiled piece length P = 2.  With a tiny
    # batch_seconds every piece is one iteration; with the default most pieces are P.
    _, _, draws_ref = reference
    runs = {}
    for name, seconds in (("short", 1e-9), ("default", 300.0)):
        ctx = with_settings(
            tiny["ctx"],
            sampler={"warmup": 40},
            output={"run_dir": str(tiny["dir"] / f"cap_{name}"), "batch_seconds": seconds},
        )
        assert advance(ctx, 0, goal="tuned")["t_warmup"] == 40
        runs[name] = ctx
    pieces = {k: event_kinds(c).count("warmup_piece") for k, c in runs.items()}
    assert pieces["short"] == 40 and pieces["default"] < 40
    assert_same_arrays(tuning_arrays(runs["short"]), tuning_arrays(runs["default"]))
    for ctx in runs.values():
        advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    assert_same_arrays(
        fli.io.load_chain(runs["short"].run_dir, 0), fli.io.load_chain(runs["default"].run_dir, 0)
    )
    assert set(fli.io.load_chain(runs["short"].run_dir, 0)) == set(draws_ref)


class AgingBudget:
    """Allows everything; before each piece / batch it records the age of LOCK, then ages it."""

    def __init__(self, lock: os.PathLike) -> None:
        self.lock = lock
        self.ages = []

    def allows(self, expected_seconds: float) -> bool:
        now = time.time()
        self.ages.append(now - os.stat(self.lock).st_mtime)
        os.utime(self.lock, (now - 1000.0, now - 1000.0))
        return True

    def fit(self, expected_each: float, worst_each: float | None, n_max: int) -> int:
        return n_max if self.allows(n_max * expected_each) else 0

    def request_stop(self) -> None:
        pass


def test_every_commit_refreshes_the_lock(tiny):
    ctx = relocate(tiny["ctx"], tiny["dir"] / "heartbeat")
    budget = AgingBudget(chain_dir(ctx) / "LOCK")
    advance(ctx, 0, goal="draws", n_draws=BATCH, batch_draws=BATCH, budget=budget)
    assert len(budget.ages) == 30 + 1  # 30 one-iteration warmup pieces, then one batch
    assert max(budget.ages) < 100.0  # aged by 1000 s before each step, fresh after its commit


def test_a_chain_starts_from_the_white_noise_written_by_fli_mock(tiny, tmp_path):
    from fli.runner.mock import write_mock as write_fli_mock

    truth = {name: TRUTH[name] for name in ("A", "growth_f", "Ab1", "c0", "log_Perr")}
    cfg0 = tiny_config(tmp_path / "run", tmp_path / "unused.npy")
    paths = write_fli_mock(cfg0, str(tmp_path / "mock"), truth, seed_ic=11, seed_noise=12)
    cfg = tiny_config(
        tmp_path / "run",
        paths["data"],
        init={"values": tuple(truth.items()), "ic_file": str(paths["w_true"])},
    )
    w_true = np.load(paths["w_true"])
    ic = load_initial_ic(cfg)
    assert ic.dtype == np.float64 and np.array_equal(ic, w_true)
    ctx = build_context(cfg)
    theta_u, w = initial_canonical(ctx, 0, ic)
    assert np.array_equal(w, w_true)
    parts = log_density_parts(ctx.post, ctx.data, jnp.asarray(theta_u), jnp.asarray(w))
    d_obs = float(ctx.data.like.d_obs)
    assert abs(float(parts["chi2"]) / d_obs - 1.0) < 5.0 * np.sqrt(2.0 / d_obs)
    # The committed state before the first transition holds exactly that IC (identity map).
    result = advance(ctx, 0, goal="tuned", budget=CountingBudget(0))
    assert result["status"] == "paused" and result["seq"] == 0
    _, arrays = latest_arrays(ctx)
    assert np.array_equal(arrays["kernel.position.z"], w_true)


@pytest.mark.parametrize(
    "array, why",
    [
        (np.zeros((6, 6, 6), np.complex128), "complex"),
        (np.zeros((8, 8, 8)), "other grid"),
        (np.zeros((8, 8, 5), np.complex128), "legacy of another grid"),
        (np.full((6, 6, 6), np.nan), "non-finite w"),
        (np.full((6, 6, 4), np.inf, np.complex128), "non-finite gauss_3d"),
        (np.zeros((6, 6, 6), bool), "boolean"),
    ],
)
def test_initial_ic_file_of_another_form_is_refused(tiny, tmp_path, array, why):
    path = tmp_path / "ic.npy"
    np.save(path, array)
    cfg = dataclasses.replace(tiny["ctx"].cfg, init=InitConfig(ic_file=str(path)))
    with pytest.raises(ConfigError, match=r"init\.ic_file.*shape.*gauss_3d.*white noise"):
        load_initial_ic(cfg)


# ---------------------------------------------------------------------------------------------
# Pieces and batches shrunk to the time left, worst case bounded (budget-fix brief)
# ---------------------------------------------------------------------------------------------


def test_budget_fit_shrinks_to_the_time_left_and_bounds_the_worst_case():
    now = [100.0]
    b = TimeBudget(limit_seconds=1000.0, margin_seconds=100.0, clock=lambda: now[0])
    b30 = TimeBudget(limit_seconds=1000.0, margin_seconds=30.0, clock=lambda: now[0])
    unlimited = TimeBudget(clock=lambda: now[0])
    now[0] = 500.0  # elapsed 400
    assert b.fit(10.0, None, 100) == 41  # floor(500 / 12)
    assert b.fit(0.0, None, 7) == 7  # unknown expected time: only elapsed <= limit - margin
    assert b.fit(10.0, 100.0, 100) == 5  # worst case: floor((1000 - 60 - 400) / 100)
    assert b30.fit(0.0, 100.0, 100) == 5  # floor((1000 - 30 - 400) / 100)
    assert unlimited.fit(10.0, 100.0, 100) == 100
    assert b.fit(10.0, None, 0) == 0 and unlimited.fit(10.0, None, 0) == 0
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="expected_each"):
            b.fit(bad, None, 10)
        with pytest.raises(ValueError, match="worst_each"):
            b.fit(1.0, bad, 10)
    now[0] = 1050.0  # elapsed 950
    assert b.fit(10.0, None, 100) == b.fit(0.0, None, 7) == b.fit(10.0, 100.0, 100) == 0
    assert b30.fit(0.0, 100.0, 100) == 0
    now[0] = 500.0
    b.request_stop()
    assert b.fit(0.0, None, 7) == 0

    # fit(e, None, 1) == 1 exactly when allows(e), the boundary of equality included
    # (elapsed 900 with e = 0 is elapsed == limit - margin).
    for start_elapsed in (0.0, 400.0, 600.0, 899.0, 900.0, 900.0 + 1e-9, 950.0):
        for e in (0.0, 1.0, 250.0, 400.0, 420.0, 500.0 / 1.2, 1e6):
            now[0] = 100.0
            budget = TimeBudget(limit_seconds=1000.0, margin_seconds=100.0, clock=lambda: now[0])
            now[0] = 100.0 + start_elapsed
            allowed = budget.allows(e)
            assert (budget.fit(e, None, 1) == 1) is allowed, (start_elapsed, e)
            assert (budget.fit(e, None, 5) >= 1) is allowed, (start_elapsed, e)


def test_worst_seconds_and_heartbeat_cap_propagate_unknown_values():
    assert worst_seconds(None, 16) is None and worst_seconds(0.5, None) is None
    assert worst_seconds(0.0, 16) is None and worst_seconds(0.5, 0) is None
    assert worst_seconds(0.5, 16) == 8.0
    assert heartbeat_cap(None) is None
    assert heartbeat_cap(45.0) == 13 and heartbeat_cap(5000.0) == 1 and heartbeat_cap(300.0) == 2


def test_nuts_bounds_the_gradients_of_every_transition(tuned_run, reference):
    ctx, _ = tuned_run
    bound = ctx.kernel.max_grad_per_transition
    assert bound == 2**ctx.kernel.max_num_doublings == 16
    _, _, draws = reference
    assert np.all(draws["n_grad"] <= bound)
    assert np.all(tuning_arrays(ctx)["warmup.n_grad"] <= bound)


class RecordingBudget(TimeBudget):
    """A TimeBudget that records (expected_each, worst_each, n_max, result) of every fit."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.calls = []

    def fit(self, expected_each, worst_each, n_max):
        n = super().fit(expected_each, worst_each, n_max)
        self.calls.append((expected_each, worst_each, n_max, n))
        return n


def one_check_budget(limit, margin):
    """Elapsed 0 at construction and at the first check, then far beyond the limit: a call
    runs at most one piece / batch, sized by the first `fit`."""
    now = iter([0.0, 0.0])
    return RecordingBudget(limit, margin, clock=lambda: next(now, 1e9))


def inject_rates(m, seconds_per_transition, seconds_per_gradient):
    """Make every restored state carry these measures (instead of the measured ones)."""
    real = chain_mod.restore_state

    def restore(*args, **kwargs):
        st = real(*args, **kwargs)
        st.seconds_per_transition = seconds_per_transition
        st.seconds_per_gradient = seconds_per_gradient
        return st

    m.setattr(chain_mod, "restore_state", restore)


def warmup40(tiny, name):
    """warmup 40: buffer 6, window 30, buffer 4 -> compiled piece length P = 2."""
    return with_settings(
        tiny["ctx"], sampler={"warmup": 40}, output={"run_dir": str(tiny["dir"] / name)}
    )


def warmup_pieces(ctx):
    events = fli.io.read_events(chain_dir(ctx))
    return [e["iteration"] for e in events if e["kind"] == "warmup_piece"]


def test_warmup_piece_shrinks_to_the_time_left_and_resumes_bit_identically(tiny, monkeypatch):
    ref = warmup40(tiny, "fit_ref")  # uninterrupted; also compiles the piece of length 2
    assert advance(ref, 0, goal="tuned")["status"] == "complete"
    ctx = warmup40(tiny, "fit_cut")
    assert advance(ctx, 0, goal="tuned", budget=CountingBudget(0))["seq"] == 0
    # 1 s per iteration and 2 s left: a full piece (1.2 * 2 s) does not fit, one iteration does.
    budget = one_check_budget(1.0e4, 1.0e4 - 2.0)
    with monkeypatch.context() as m:
        inject_rates(m, 1.0, None)
        first = advance(ctx, 0, goal="tuned", budget=budget)
    assert first["status"] == "paused" and first["t_warmup"] == 1
    assert budget.calls[0] == (1.0, None, 2, 1) and budget.calls[-1][3] == 0
    assert warmup_pieces(ctx) == [1]
    second = advance(ctx, 0, goal="tuned")
    assert second["status"] == "complete" and second["t_warmup"] == 40
    assert_same_arrays(tuning_arrays(ctx), tuning_arrays(ref))
    assert_same_arrays(latest_arrays(ctx)[1], latest_arrays(ref)[1])


def test_worst_case_rule_shrinks_a_warmup_piece(tiny, monkeypatch):
    ctx = warmup40(tiny, "fit_worst")
    assert advance(ctx, 0, goal="tuned", budget=CountingBudget(0))["seq"] == 0
    spi, spg, limit, margin = 1.0e-6, 10.0, 300.0, 100.0
    worst = spg * ctx.kernel.max_grad_per_transition  # 160 s
    n_max = min(2, 6, piece_cap(spi, ctx.cfg.output.batch_seconds), heartbeat_cap(worst))
    by_hand = math.floor((limit - min(margin, HARD_RESERVE_SECONDS)) / worst)  # 240 / 160
    assert (worst, n_max, by_hand) == (160.0, 2, 1)
    # The old rule asked allows(n_max * spi) for the whole piece and would have run all of it.
    assert TimeBudget(limit, margin, clock=lambda: 0.0).allows(n_max * spi)
    budget = one_check_budget(limit, margin)
    with monkeypatch.context() as m:
        inject_rates(m, spi, spg)
        result = advance(ctx, 0, goal="tuned", budget=budget)
    assert result["status"] == "paused" and result["t_warmup"] == by_hand
    assert budget.calls[0] == (spi, worst, n_max, by_hand)
    assert warmup_pieces(ctx) == [by_hand]


def test_sampling_batch_shrinks_to_the_time_left_and_resumes_bit_identically(
    tiny, reference, monkeypatch
):
    ctx_ref, _, draws_ref = reference  # also compiles the batch of length BATCH
    ctx = relocate(tiny["ctx"], tiny["dir"] / "fit_sampling")
    assert advance(ctx, 0, goal="tuned")["status"] == "complete"
    # 1 s per draw and 2.5 s left: 2 draws (1.2 * 2 s) of the batch of 4 fit.
    budget = one_check_budget(1.0e4, 1.0e4 - 2.5)
    with monkeypatch.context() as m:
        inject_rates(m, 1.0, None)
        first = advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH, budget=budget)
    assert first["status"] == "paused" and first["n_draws"] == 2
    assert budget.calls[0] == (1.0, None, BATCH, 2) and budget.calls[-1][3] == 0
    second = advance(ctx, 0, goal="draws", n_draws=N_DRAWS, batch_draws=BATCH)
    assert second["status"] == "complete" and second["n_draws"] == N_DRAWS
    assert_same_arrays(fli.io.load_chain(ctx.run_dir, 0), draws_ref)
    assert_same_arrays(latest_arrays(ctx)[1], latest_arrays(ctx_ref)[1])


def test_seconds_per_gradient_survives_a_checkpoint_and_old_headers_load(reference):
    ctx, _, _ = reference
    cdir = chain_dir(ctx)
    header, arrays, _ = fli.io.load_latest(cdir)
    spg = header["seconds_per_gradient"]
    assert isinstance(spg, float) and spg > 0.0
    st = chain_state.restore_state(ctx, 0, cdir, header, arrays)
    assert st.seconds_per_gradient == spg
    assert chain_state.checkpoint_header(ctx, 0, st)["seconds_per_gradient"] == spg
    old = {k: v for k, v in header.items() if k != "seconds_per_gradient"}
    assert chain_state.restore_state(ctx, 0, cdir, old, arrays).seconds_per_gradient is None
