"""Specification of fli.kernels: StepInfo, registry, transition keys, the NUTS kernel (design 5.2,
6.3, 6.5, 9.1 row `kernels`)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blackjax.mcmc import nuts as bj_nuts

from fli import kernels
from fli.errors import ConfigError
from fli.kernels import (
    NUTS,
    PHASE_SAMPLING,
    PHASE_WARMUP,
    PURPOSE_TRAJECTORY,
    Kernel,
    StepInfo,
    make_kernel,
    register,
    transition_key,
)

N_THETA = 5
NG = 4
STEP_SIZE = 0.3
SEED = 20261220
CHAIN = 3


def _scales() -> dict:
    """Per-coordinate standard deviations in [0.5, 2] from a seeded rng."""
    rng = np.random.default_rng(1234)
    return {
        "theta": jnp.asarray(rng.uniform(0.5, 2.0, N_THETA)),
        "z": jnp.asarray(rng.uniform(0.5, 2.0, (NG, NG, NG))),
    }


SCALES = _scales()


def gaussian_logdensity(q: dict) -> jax.Array:
    """Independent Gaussian with the standard deviations SCALES."""
    return -0.5 * jnp.sum(q["theta"] ** 2 / SCALES["theta"] ** 2) - 0.5 * jnp.sum(
        q["z"] ** 2 / SCALES["z"] ** 2
    )


def start_position(seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "theta": jnp.asarray(rng.normal(size=N_THETA)),
        "z": jnp.asarray(rng.normal(size=(NG, NG, NG))),
    }


def tuned(step_size: float = STEP_SIZE) -> dict:
    return {"step_size": jnp.asarray(step_size, dtype=jnp.float64)}


@functools.cache  # equal kernels share one compiled scan per length, which keeps the tests fast
def make_run(kernel, logdensity_fn, n: int, phase: int = PHASE_SAMPLING):
    """Jitted (state, t0, tuned) -> (state, positions, infos) over transitions t0 .. t0 + n - 1."""

    def run(state, t0, tnd):
        def body(s, t):
            key = transition_key(SEED, CHAIN, phase, t, PURPOSE_TRAJECTORY)
            s, info = kernel.step(key, s, logdensity_fn, tnd)
            return s, (kernel.position(s), info)

        state, (positions, infos) = jax.lax.scan(body, state, t0 + jnp.arange(n))
        return state, positions, infos

    return jax.jit(run)


def assert_trees_bit_equal(a, b) -> None:
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(la, lb, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(x, y), "not bit-identical"


def test_nuts_recovers_mean_and_variance_of_a_gaussian():
    kernel = NUTS()
    state = kernel.init(start_position(), gaussian_logdensity)
    n_burn, n_batch, n = 200, 10, 4000
    run_burn = make_run(kernel, gaussian_logdensity, n_batch, PHASE_WARMUP)
    for t0 in range(0, n_burn, n_batch):
        state, _, _ = run_burn(state, jnp.asarray(t0), tuned())
    _, positions, _ = make_run(kernel, gaussian_logdensity, n)(state, jnp.asarray(0), tuned())
    # Conservative allowance: effective sample size n / 2 for both the mean and the variance.
    ess = n / 2
    for name in ("theta", "z"):
        x = np.asarray(positions[name]).reshape(n, -1)
        s = np.asarray(SCALES[name]).ravel()
        mean_se = s / np.sqrt(ess)
        assert np.all(np.abs(x.mean(axis=0)) < 5 * mean_se), name
        var = np.mean(x**2, axis=0)  # the true mean is 0
        assert np.all(np.abs(var / s**2 - 1) < 0.15), name


def test_step_info_is_consistent():
    kernel = NUTS(max_num_doublings=6)
    state = kernel.init(start_position(), gaussian_logdensity)
    _, _, info = make_run(kernel, gaussian_logdensity, 50)(state, jnp.asarray(0), tuned())
    assert isinstance(info, StepInfo)
    assert info.n_steps.dtype == jnp.int32 and info.n_grad.dtype == jnp.int32
    assert info.tree_depth.dtype == jnp.int32
    assert info.path_length.dtype == jnp.float64 and info.accept_prob.dtype == jnp.float64
    assert info.energy.dtype == jnp.float64 and info.diverged.dtype == jnp.bool_
    n_steps, depth = np.asarray(info.n_steps), np.asarray(info.tree_depth)
    assert np.array_equal(np.asarray(info.n_grad), n_steps)
    assert np.array_equal(np.asarray(info.path_length), n_steps * np.float64(STEP_SIZE))
    assert np.all((depth >= 1) & (depth <= kernel.max_num_doublings))
    assert np.all(n_steps <= 2**depth - 1)
    assert np.all((np.asarray(info.accept_prob) >= 0) & (np.asarray(info.accept_prob) <= 1))
    assert np.all(np.isfinite(np.asarray(info.energy)))
    assert not np.any(np.asarray(info.diverged))


def test_same_key_same_result_and_different_key_differs():
    kernel = NUTS()
    state = kernel.init(start_position(), gaussian_logdensity)
    step = jax.jit(lambda k, s, tnd: kernel.step(k, s, gaussian_logdensity, tnd))
    k1 = transition_key(SEED, CHAIN, PHASE_SAMPLING, 0, PURPOSE_TRAJECTORY)
    k2 = transition_key(SEED, CHAIN, PHASE_SAMPLING, 1, PURPOSE_TRAJECTORY)
    a, _ = step(k1, state, tuned())
    b, _ = step(k1, state, tuned())
    c, _ = step(k2, state, tuned())
    assert_trees_bit_equal(a, b)
    assert not np.array_equal(np.asarray(a.position["z"]), np.asarray(c.position["z"]))


def test_step_size_is_a_runtime_argument():
    kernel = NUTS()
    traces = []

    def logdensity(q):
        traces.append(1)  # runs only while tracing
        return gaussian_logdensity(q)

    state = kernel.init(start_position(), gaussian_logdensity)
    step = jax.jit(lambda k, s, tnd: kernel.step(k, s, logdensity, tnd))
    key = transition_key(SEED, CHAIN, PHASE_SAMPLING, 0, PURPOSE_TRAJECTORY)
    _, info1 = step(key, state, tuned(0.3))
    n_traced = len(traces)
    assert n_traced > 0
    _, info2 = step(key, state, tuned(0.05))
    assert len(traces) == n_traced
    assert float(info1.path_length) == int(info1.n_steps) * 0.3
    assert float(info2.path_length) == int(info2.n_steps) * 0.05
    default = kernel.default_tuned()["step_size"]
    assert default.dtype == jnp.float64 and default.shape == ()


def test_state_round_trips_through_arrays_and_continues_bit_for_bit(tmp_path):
    kernel = NUTS()
    state0 = kernel.init(start_position(), gaussian_logdensity)
    run10 = make_run(kernel, gaussian_logdensity, 10)
    _, pos_all, _ = make_run(kernel, gaussian_logdensity, 20)(state0, jnp.asarray(0), tuned())
    state10, _, _ = run10(state0, jnp.asarray(0), tuned())

    arrays = kernel.to_arrays(state10)
    assert sorted(arrays) == ["grad.theta", "grad.z", "logdensity", "position.theta", "position.z"]
    assert arrays["position.z"].shape == (NG, NG, NG) and arrays["position.z"].dtype == np.float64
    assert arrays["logdensity"].shape == () and arrays["grad.theta"].shape == (N_THETA,)
    path = tmp_path / "state.npz"
    np.savez(path, **arrays)
    with np.load(path, allow_pickle=False) as f:
        loaded = {k: f[k] for k in f.files}
    restored = kernel.from_arrays(loaded)
    assert_trees_bit_equal(restored, state10)

    _, pos_rest, _ = run10(restored, jnp.asarray(10), tuned())
    assert_trees_bit_equal(pos_rest, jax.tree.map(lambda x: x[10:], pos_all))

    with pytest.raises(ConfigError, match="incomplete"):
        kernel.from_arrays({k: v for k, v in loaded.items() if k != "grad.z"})
    with pytest.raises(ConfigError, match="unknown"):
        kernel.from_arrays({**loaded, "momentum.z": loaded["grad.z"]})


def test_splitting_a_scan_does_not_change_the_chain():
    kernel = NUTS()
    state0 = kernel.init(start_position(), gaussian_logdensity)
    _, pos_one, _ = make_run(kernel, gaussian_logdensity, 30)(state0, jnp.asarray(0), tuned())
    run10 = make_run(kernel, gaussian_logdensity, 10)
    state, parts = state0, []
    for t0 in (0, 10, 20):
        state, pos, _ = run10(state, jnp.asarray(t0), tuned())
        parts.append(pos)
        state = kernel.from_arrays(kernel.to_arrays(state))
    pos_split = jax.tree.map(lambda *xs: jnp.concatenate(xs), *parts)
    assert_trees_bit_equal(pos_split, pos_one)


def test_divergence_is_flagged():
    stiff = jnp.ones(N_THETA).at[0].set(1e-3)

    def logdensity(q):
        return -0.5 * jnp.sum(q["theta"] ** 2 / stiff**2) - 0.5 * jnp.sum(q["z"] ** 2)

    kernel = NUTS()
    pos = {"theta": jnp.zeros(N_THETA), "z": jnp.zeros((NG, NG, NG))}
    state = kernel.init(pos, logdensity)
    _, _, info = make_run(kernel, logdensity, 5)(state, jnp.asarray(0), tuned(1.0))
    assert np.all(np.asarray(info.diverged))


def test_max_num_doublings_is_respected():
    kernel = NUTS(max_num_doublings=3)
    state = kernel.init(start_position(), gaussian_logdensity)
    _, _, info = make_run(kernel, gaussian_logdensity, 10)(state, jnp.asarray(0), tuned(1e-3))
    assert np.all(np.asarray(info.tree_depth) == 3)
    assert np.all(np.asarray(info.n_steps) == 7)


def test_transition_key_depends_on_every_argument_and_accepts_a_traced_t():
    args = (11, 2, PHASE_WARMUP, 5, PURPOSE_TRAJECTORY)
    ref = np.asarray(transition_key(*args))
    expected = jax.random.PRNGKey(args[0])
    for a in args[1:]:
        expected = jax.random.fold_in(expected, a)
    assert np.array_equal(ref, np.asarray(expected))
    for i in range(len(args)):
        changed = list(args)
        changed[i] += 1
        assert not np.array_equal(ref, np.asarray(transition_key(*changed))), i
    traced = jax.jit(lambda t: transition_key(11, 2, PHASE_WARMUP, t, PURPOSE_TRAJECTORY))
    assert np.array_equal(np.asarray(traced(jnp.asarray(5))), ref)

    def body(c, t):
        return c, transition_key(11, 2, PHASE_WARMUP, t, PURPOSE_TRAJECTORY)

    _, keys = jax.lax.scan(body, 0, jnp.arange(8))
    assert np.array_equal(np.asarray(keys[5]), ref)


def test_registry_lookup_duplicate_and_bad_settings(monkeypatch):
    kernel = make_kernel("nuts", max_num_doublings=9)
    assert isinstance(kernel, NUTS) and isinstance(kernel, Kernel)
    assert kernel.name == "nuts" and kernel.max_num_doublings == 9
    assert make_kernel("nuts") == NUTS()
    with pytest.raises(ConfigError, match="nuts"):
        make_kernel("no_such_kernel")
    # Work on a copy of the registry so that this test leaves the module state unchanged.
    monkeypatch.setattr(kernels, "_REGISTRY", dict(kernels._REGISTRY))
    with pytest.raises(ConfigError, match="already registered"):
        register("nuts", NUTS)
    register("nuts_copy", NUTS)
    assert isinstance(make_kernel("nuts_copy"), NUTS)
    for bad in (
        {"max_num_doublings": 0},
        {"max_num_doublings": 13},
        {"max_num_doublings": 2.0},
        {"divergence_threshold": 0.0},
        {"divergence_threshold": -1.0},
        {"divergence_threshold": float("inf")},
        {"no_such_setting": 1},
    ):
        with pytest.raises(ConfigError):
            make_kernel("nuts", **bad)
    with pytest.raises(ConfigError, match="name"):
        NUTS(name="hmc")
    with pytest.raises(ConfigError, match="step_size"):
        kernel.step(jax.random.PRNGKey(0), None, gaussian_logdensity, {})


def test_unit_metric_is_used():
    def logdensity(q):
        return -0.5 * (jnp.sum(q["theta"] ** 2) + jnp.sum(q["z"] ** 2))

    kernel = NUTS()
    state = kernel.init(start_position(), logdensity)
    dim = N_THETA + NG**3
    key = transition_key(SEED, CHAIN, PHASE_SAMPLING, 0, PURPOSE_TRAJECTORY)
    ours = jax.jit(lambda k, s, tnd: kernel.step(k, s, logdensity, tnd)[0])
    direct = jax.jit(
        lambda k, s, eps: bj_nuts.build_kernel()(
            k, s, logdensity, eps, jnp.ones(dim), max_num_doublings=10
        )[0]
    )
    a = ours(key, state, tuned())
    b = direct(key, state, tuned()["step_size"])
    assert_trees_bit_equal(a.position, b.position)
