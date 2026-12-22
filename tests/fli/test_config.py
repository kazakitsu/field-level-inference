"""Specification of fli.config: validation, `load`, TOML round trip, hashes (design 4.1, 6.2)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import dataclasses

import pytest

from fli.config import (
    KNOWN_PARAMS,
    ConfigError,
    DataConfig,
    Fixed,
    GridConfig,
    ICConfig,
    InitConfig,
    LikelihoodConfig,
    ModelConfig,
    Normal,
    NumericsConfig,
    OutputConfig,
    ParamConfig,
    RunConfig,
    SamplerConfig,
    Uniform,
    load,
)
from fli.config import model_hash, run_hash
from fli.config_toml import from_toml, to_toml

FINGERPRINTS = {"data": "abc", "PT_field": "0.8.0.dev0"}

# Parameters of the base configuration, in its order.
BASE_PARAMS = (
    ParamConfig("A", Uniform(0.5, 1.5)),
    ParamConfig("Ab1", Uniform(0.0, 4.0)),
    ParamConfig("log_Perr", Normal(8.0, 1.0)),
)


def base_config(**blocks) -> RunConfig:
    """A small K-lin RunConfig (ng 32, gaussian_k kmax 0.1, A, Ab1, log_Perr); `blocks` replace
    whole blocks (e.g. params=..., sampler=SamplerConfig(...))."""
    fields = {
        "data": DataConfig("/d/data.npy", 1000.0, 0.5),
        "grid": GridConfig(32, 48, 32),
        "model": ModelConfig(pk="cosmo", rsd=True, bias_order=1, name="1lpt_matter_rsd_lin_c0"),
        "likelihood": LikelihoodConfig("gaussian_k", kmax=0.1),
        "params": BASE_PARAMS,
        "output": OutputConfig(run_dir="/s/run_run", ic_snapshots=True),
    }
    fields.update(blocks)
    return RunConfig(**fields)


def with_params(cfg: RunConfig, *params: ParamConfig) -> RunConfig:
    """`cfg` with each given parameter replacing the one of the same name (or appended)."""
    given = {p.name: p for p in params}
    kept = tuple(given.pop(p.name, p) for p in cfg.params)
    return dataclasses.replace(cfg, params=kept + tuple(given.values()))


# ---------------------------------------------------------------------------------------------
# Validation of RunConfig
# ---------------------------------------------------------------------------------------------


def test_run_config_rejects_two_entries_with_one_name():
    cfg = base_config()
    twice = cfg.params + (ParamConfig("A", tied_to="b1"),)
    with pytest.raises(ConfigError, match="give each parameter once"):
        dataclasses.replace(cfg, params=twice)


def test_tie_to_a_non_bias_name_is_an_error():
    with pytest.raises(ConfigError, match="tied_to"):
        with_params(base_config(), ParamConfig("bG2", tied_to="oc"))


def test_dense_block_names_are_checked():
    cfg = base_config(sampler=SamplerConfig(dense_block=("A", "Ab1", "log_Perr")))
    assert cfg.sampler.dense_block == ("A", "Ab1", "log_Perr")
    with pytest.raises(ConfigError, match="log_PerrS"):
        base_config(sampler=SamplerConfig(dense_block=("A", "log_PerrS")))


def test_bias_coords_are_validated():
    assert base_config(sampler=SamplerConfig(bias_coords="plain")).sampler.bias_coords == "plain"
    with pytest.raises(ConfigError, match="bias_coords"):
        SamplerConfig(bias_coords="raw")


# ---------------------------------------------------------------------------------------------
# load: TOML only
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["run.cfg", "params_run.dat", "run"])
def test_load_reads_a_toml_file_whatever_its_name(tmp_path, name):
    cfg = base_config()
    path = tmp_path / name
    path.write_text(to_toml(cfg))
    assert load(str(path)) == cfg


def test_load_rejects_a_legacy_key_value_file(tmp_path):
    path = tmp_path / "params_run.dat"
    path.write_text("data_path /d/data.npy\nboxsize 1000.0\nng 32\n")
    with pytest.raises(ConfigError) as info:
        load(str(path))
    msg = str(info.value)
    assert str(path) in msg
    assert "fli reads TOML configuration files only" in msg
    assert "legacy `key value` params files are not supported" in msg


def test_toml_syntax_error_keeps_the_parser_message(tmp_path):
    text = to_toml(base_config()).replace("ng = 32", "ng = = 32")
    with pytest.raises(ConfigError) as direct:
        from_toml(text)
    assert str(direct.value).startswith("TOML document: ")
    path = tmp_path / "run.toml"
    path.write_text(text)
    with pytest.raises(ConfigError) as info:
        load(str(path))
    assert str(direct.value) in str(info.value) and str(path) in str(info.value)


@pytest.mark.parametrize(
    "table, line",
    [
        ("sampler", "tuning_iter = 3"),
        ("sampler", 'tuning_mode = "broadcast"'),
        ("sampler", "save_tuning = true"),
        ("output", 'legacy_save_path = "/s/run"'),
        ("data", 'true_ic = "/t.npy"'),
    ],
)
def test_removed_legacy_fields_are_unknown_toml_keys(table, line):
    text = to_toml(base_config()).replace(f"[{table}]\n", f"[{table}]\n{line}\n")
    key = line.split(" = ")[0]
    with pytest.raises(ConfigError, match=f"{table}.{key} = .*unknown key"):
        from_toml(text)


# ---------------------------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------------------------


def test_model_hash_ignores_sampler_and_paths_but_not_priors():
    cfg = base_config()
    h = model_hash(cfg, FINGERPRINTS)
    other = dataclasses.replace(
        cfg,
        data=dataclasses.replace(cfg.data, file="/elsewhere.npy", noise_file="/n.npy"),
        sampler=SamplerConfig(warmup=5, draws=7, seed=3, bias_coords="plain", target_accept=0.9),
        init=InitConfig(values=(("A", 1.0),)),
        output=OutputConfig(run_dir="/r", thin=4),
        numerics=NumericsConfig("f32mixed"),
        model=dataclasses.replace(cfg.model, name="x"),
    )
    assert model_hash(other, FINGERPRINTS) == h
    assert run_hash(other, FINGERPRINTS) != run_hash(cfg, FINGERPRINTS)
    wider = with_params(cfg, ParamConfig("A", Uniform(0.5, 1.6)))
    assert model_hash(wider, FINGERPRINTS) != h
    with_init = dataclasses.replace(cfg, init=InitConfig(values=(("Ab1", 1.0),)))
    assert model_hash(with_init, FINGERPRINTS) == h
    assert model_hash(cfg, {**FINGERPRINTS, "data": "abd"}) != h
    assert len(h) == 64 and int(h, 16) >= 0


def test_run_hash_changes_with_bias_coords():
    cfg = base_config()
    plain = base_config(sampler=SamplerConfig(bias_coords="plain"))
    assert model_hash(plain, FINGERPRINTS) == model_hash(cfg, FINGERPRINTS)
    assert run_hash(plain, FINGERPRINTS) != run_hash(cfg, FINGERPRINTS)
    assert run_hash(cfg, FINGERPRINTS) != model_hash(cfg, FINGERPRINTS)


def test_hash_is_independent_of_parameter_order():
    a = base_config()
    b = base_config(params=tuple(reversed(BASE_PARAMS)))
    assert [p.name for p in a.params] != [p.name for p in b.params]
    assert model_hash(a, FINGERPRINTS) == model_hash(b, FINGERPRINTS)
    assert run_hash(a, FINGERPRINTS) == run_hash(b, FINGERPRINTS)


# ---------------------------------------------------------------------------------------------
# TOML
# ---------------------------------------------------------------------------------------------


def test_toml_round_trip_of_every_optional_field(tmp_path):
    cfg = base_config(
        data=DataConfig("/d/data.npy", 1000.0, 0.5, noise_file='/n "q" é.npy'),
        model=ModelConfig(pk="cosmo", rsd=True, bias_order=2, name="1lpt_matter_rsd_quad"),
        likelihood=LikelihoodConfig("gaussian_k", ng_max=16),
        params=BASE_PARAMS
        + (
            ParamConfig("b2", Normal(0.0, 1.0)),
            ParamConfig("bG2", tied_to="b1"),
            ParamConfig("ln1010As", Fixed(3.0)),
        ),
        ic=ICConfig("fixed", fixed_file="/m/ic.npy"),
        init=InitConfig(values=(("oc", 0.12),), to_truth=True),
        sampler=SamplerConfig(dense_block=("A", "Ab1"), tuning_from="/s/tpl.pkl", tuning_chain=2),
        output=OutputConfig(run_dir="/s/run_run", ic_snapshots=True, ic_pk=(16, 0.0, 0.2)),
    )
    text = to_toml(cfg)
    assert from_toml(text) == cfg
    path = tmp_path / "run.toml"
    path.write_text(text)
    assert load(str(path)) == cfg


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda t: t + "\n[extra]\nx = 1\n", "extra"),
        (lambda t: t.replace("[grid]\n", "[grid]\nng_X = 3\n"), "ng_X"),
        (lambda t: t.replace("ng = 32", 'ng = "32"'), "grid.ng"),
        (lambda t: t.replace("ng = 32", "ng = 32.0"), "grid.ng"),
        (lambda t: t.replace("interlace = true", "interlace = 1"), "model.interlace"),
        (lambda t: t.replace('prior = "normal"', 'prior = "cauchy"'), "cauchy"),
        (lambda t: t.replace("box = 1000.0\n", ""), "data.box is missing"),
    ],
)
def test_toml_rejects_unknown_keys_and_wrong_types(edit, match):
    text = to_toml(base_config())
    with pytest.raises(ConfigError, match=match):
        from_toml(edit(text))


def test_toml_ln1010As_must_be_fixed():
    text = to_toml(base_config()) + '\n[params.ln1010As]\nprior = "normal"\nmean = 3.0\nsd = 0.1\n'
    with pytest.raises(ConfigError, match="ln1010As"):
        from_toml(text)


def test_known_params_are_unique_and_fixed_prior_is_finite():
    assert len(set(KNOWN_PARAMS)) == len(KNOWN_PARAMS)
    with pytest.raises(ConfigError):
        Fixed(float("inf"))
    with pytest.raises(ConfigError):
        Uniform(1.0, 1.0)
    with pytest.raises(ConfigError):
        Normal(0.0, 0.0)


# ---------------------------------------------------------------------------------------------
# Runner settings (stage 2: kernel, max_doublings, initial_step_size, follower_warmup,
# batch_seconds)
# ---------------------------------------------------------------------------------------------


def test_runner_settings_have_their_defaults():
    cfg = base_config()
    s = cfg.sampler
    assert (s.kernel, s.max_doublings, s.initial_step_size, s.follower_warmup) == (
        "nuts",
        10,
        0.05,
        100,
    )
    assert cfg.output.batch_seconds == 300.0


@pytest.mark.parametrize(
    "block, value, match",
    [
        ("sampler", {"max_doublings": 0}, "sampler.max_doublings"),
        ("sampler", {"max_doublings": 13}, "sampler.max_doublings"),
        ("sampler", {"initial_step_size": 0}, "sampler.initial_step_size"),
        ("sampler", {"follower_warmup": -1}, "sampler.follower_warmup"),
        ("output", {"batch_seconds": 0}, "output.batch_seconds"),
    ],
)
def test_runner_settings_are_validated(block, value, match):
    cfg = base_config()
    with pytest.raises(ConfigError, match=match):
        dataclasses.replace(getattr(cfg, block), **value)


def test_runner_settings_round_trip_through_toml():
    cfg = base_config(
        sampler=SamplerConfig(max_doublings=4, initial_step_size=0.2, follower_warmup=7),
        output=OutputConfig(run_dir="/s/run_run", ic_snapshots=True, batch_seconds=9),
    )
    text = to_toml(cfg)
    assert "max_doublings = 4" in text and "batch_seconds = 9.0" in text
    assert from_toml(text) == cfg


def test_run_hash_depends_on_kernel_and_doublings_only_among_runner_settings():
    cfg = base_config()
    h_model, h_run = model_hash(cfg, FINGERPRINTS), run_hash(cfg, FINGERPRINTS)
    for change in ({"max_doublings": 9}, {"kernel": "hmc"}):
        other = base_config(sampler=SamplerConfig(**change))
        assert model_hash(other, FINGERPRINTS) == h_model
        assert run_hash(other, FINGERPRINTS) != h_run, change
    for block, change in (
        ("sampler", {"initial_step_size": 0.1}),
        ("sampler", {"follower_warmup": 3}),
        ("output", {"batch_seconds": 10}),
    ):
        other = dataclasses.replace(
            cfg, **{block: dataclasses.replace(getattr(cfg, block), **change)}
        )
        assert run_hash(other, FINGERPRINTS) == h_run, change


def test_doubling_range_matches_the_nuts_kernel():
    from fli import kernels
    from fli.config import MAX_DOUBLINGS, MIN_DOUBLINGS

    assert (MIN_DOUBLINGS, MAX_DOUBLINGS) == (kernels.MIN_DOUBLINGS, kernels.MAX_DOUBLINGS)


def test_thinning_enters_run_hash_but_not_model_hash():
    cfg = base_config()
    thin = base_config(output=OutputConfig(run_dir="/s/run_run", ic_snapshots=True, thin=2))
    assert model_hash(thin, FINGERPRINTS) == model_hash(cfg, FINGERPRINTS)
    assert run_hash(thin, FINGERPRINTS) != run_hash(cfg, FINGERPRINTS)
