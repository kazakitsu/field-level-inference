"""Specification of fli.config: legacy reader, TOML round trip, hashes (design 4.1, 6.2, App. A)."""

import fli  # noqa: F401, I001  (first: enables x64 before anything else)

import collections
import dataclasses
import functools
import re
import warnings
from pathlib import Path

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
    SamplerConfig,
    Uniform,
    load,
)
from fli.config_hash import model_hash, run_hash
from fli.config_legacy import load_legacy
from fli.config_toml import from_toml, to_toml

REPO = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO / "scripts" / "slurm"
KLIN_FILE = (
    CORPUS_DIR
    / "gaussian_mocks"
    / "params_1lpt_matter_rsd_lin_d512_s1995_ng128_k0.1_k_space_b1_0_0_logPerr_free_"
    "chain0_restart0.dat"
)
FINGERPRINTS = {"data": "abc", "PT_field": "0.8.0.dev0"}

BASE_LINES = {
    "data_path": "/d/data.npy",
    "save_path": "/s/run",
    "boxsize": "1000.0",
    "redshift": "0.5",
    "which_pk": "cosmo",
    "which_ics": "varied_ics",
    "ng": "32",
    "ng_L": "48",
    "ng_E": "32",
    "model_name": "1lpt_matter_rsd_lin_c0",
    "kmax": "0.1",
    "A": "0.5 1.5",
    "Ab1": "0.0 4.0",
    "log_Perr": "8.0 1.0",
}


def write_legacy(tmp_path, extra=(), drop=(), base=None, name="params.dat"):
    """Legacy file = BASE_LINES (minus `drop`) followed by the `extra` lines (later wins)."""
    lines = [f"{k} {v}" for k, v in (base or BASE_LINES).items() if k not in drop]
    path = tmp_path / name
    path.write_text("\n".join(lines + list(extra)) + "\n")
    return str(path)


def load_tmp(tmp_path, extra=(), drop=()):
    return load_legacy(write_legacy(tmp_path, extra, drop))


@functools.lru_cache(maxsize=1)
def corpus():
    """(paths, {path: RunConfig}, {path: error message}) of the legacy corpus."""
    paths = sorted(str(p) for p in CORPUS_DIR.glob("**/params_*.dat"))
    configs, errors = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # most files have a non-zero i_contd
        for path in paths:
            try:
                configs[path] = load_legacy(path)
            except ConfigError as exc:
                errors[path] = str(exc)
    return paths, configs, errors


def require_corpus():
    if not CORPUS_DIR.is_dir():
        pytest.skip("scripts/slurm is absent")
    return corpus()


# ---------------------------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------------------------


def uncommented_tokens(path):
    """Token lists of the lines of a params file with '#' comments removed (plain text scan)."""
    lines = Path(path).read_text().splitlines()
    return [line.split("#", 1)[0].split() for line in lines if line.split("#", 1)[0].strip()]


def has_bad_dense_mass(path):
    """Known corpus defect: the token log_PerrS (a typo) on the dense_mass line."""
    return any(t[0] == "dense_mass" and "log_PerrS" in t[1:] for t in uncommented_tokens(path))


# Number of corpus files with the log_PerrS typo (a change of the corpus must be noticed).
N_BAD_DENSE_MASS = 8


def test_every_corpus_file_loads():
    paths, configs, errors = require_corpus()
    assert paths, "no params_*.dat found"
    bad = {path for path in paths if has_bad_dense_mass(path)}
    assert len(bad) == N_BAD_DENSE_MASS, sorted(bad)
    for path in bad:
        assert path in errors and "log_PerrS" in errors[path], path
    unexpected = {path: msg for path, msg in errors.items() if path not in bad}
    counts = collections.Counter(re.sub(r"line \d+", "line N", m) for m in unexpected.values())
    report = "\n".join(f"{n:5d} x {msg}" for msg, n in counts.most_common())
    assert not unexpected, f"{len(configs)}/{len(paths)} files load; failures:\n{report}"
    assert len(configs) == len(paths) - N_BAD_DENSE_MASS


def test_corpus_configs_round_trip_through_toml():
    _, configs, _ = require_corpus()
    assert configs
    for path, cfg in configs.items():
        assert from_toml(to_toml(cfg)) == cfg, path


# ---------------------------------------------------------------------------------------------
# Strictness of the legacy reader
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lines",
    [["bG2 0.0 1.0", "bG2 b1"], ["bG2 b1", "bG2 0.0 1.0"]],
    ids=["prior_then_tie", "tie_then_prior"],
)
def test_prior_and_tie_for_one_name_is_an_error(tmp_path, lines):
    with pytest.raises(ConfigError, match="bG2 is given both a prior and a tie; keep one"):
        load_tmp(tmp_path, ["model_name 1lpt_matter_quad", *lines])


def test_repeated_prior_line_replaces_the_earlier_one(tmp_path):
    cfg = load_tmp(tmp_path, ["Ab1 0.0 3.0"])
    assert {p.name: p for p in cfg.params}["Ab1"].prior == Uniform(0.0, 3.0)


def test_run_config_rejects_two_entries_with_one_name(tmp_path):
    cfg = load_tmp(tmp_path)
    twice = cfg.params + (ParamConfig("A", tied_to="b1"),)
    with pytest.raises(ConfigError, match="give each parameter once"):
        dataclasses.replace(cfg, params=twice)


def test_unknown_key_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="kmaxx"):
        load_tmp(tmp_path, ["kmaxx 0.1"])


@pytest.mark.parametrize("key", ["Perr_k2", "log_Perr_k2mu2"])
def test_dead_legacy_keys_are_rejected(tmp_path, key):
    with pytest.raises(ConfigError, match=f"{key}.*used by no legacy model"):
        load_tmp(tmp_path, [f"{key} 1.0 0.5"])


@pytest.mark.parametrize(
    "key",
    [
        "data_path",
        "save_path",
        "boxsize",
        "redshift",
        "ng",
        "ng_L",
        "ng_E",
        "model_name",
        "kmax",
        "which_pk",
        "which_ics",
    ],
)
def test_missing_required_key_names_the_key(tmp_path, key):
    with pytest.raises(ConfigError, match=f"^{key} is missing"):
        load_tmp(tmp_path, drop=[key])


def test_nonzero_i_contd_warns(tmp_path):
    with pytest.warns(UserWarning, match="resume position comes from the checkpoint"):
        load_tmp(tmp_path, ["i_contd 30"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_tmp(tmp_path, ["i_contd 0"])


def test_legacy_defaults_for_absent_keys(tmp_path):
    cfg = load_tmp(tmp_path)
    assert cfg.likelihood == LikelihoodConfig("gaussian_k", kmax=0.1)
    assert (cfg.model.window, cfg.model.interlace) == (2, True)
    assert cfg.sampler == SamplerConfig()
    assert cfg.output.thin == 1 and cfg.output.ic_pk is None
    # Legacy collects the IC samples unless collect_ics == 0 (absent means collect).
    assert cfg.output.ic_snapshots
    assert not load_tmp(tmp_path, ["collect_ics 0"]).output.ic_snapshots
    assert cfg.ic == ICConfig() and cfg.init == InitConfig()


def test_four_numbers_and_two_numbers_for_ln1010As_are_errors(tmp_path):
    with pytest.raises(ConfigError, match="at most three numbers"):
        load_tmp(tmp_path, ["A 0.5 1.5 1.0 2.0"])
    with pytest.raises(ConfigError, match="ln1010As accepts one number only"):
        load_tmp(tmp_path, ["ln1010As 3.0 0.1"])


def test_non_cosmo_which_pk_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="which_pk"):
        load_tmp(tmp_path, ["which_pk class"])


# ---------------------------------------------------------------------------------------------
# One hand-written file per feature the corpus does not use
# ---------------------------------------------------------------------------------------------


def test_tie_line_becomes_tied_to(tmp_path):
    cfg = load_tmp(tmp_path, ["model_name 1lpt_matter_quad", "b2 0.0 1.0", "bG2 b1"])
    params = {p.name: p for p in cfg.params}
    assert params["bG2"] == ParamConfig("bG2", tied_to="b1")
    assert params["b2"] == ParamConfig("b2", prior=Normal(0.0, 1.0))


def test_tie_to_a_non_bias_name_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="tied_to"):
        load_tmp(tmp_path, ["bG2 oc"])


def test_fixed_ic_path(tmp_path):
    cfg = load_tmp(tmp_path, ["which_ics /m/true_ic.npy"])
    assert cfg.ic == ICConfig("fixed", fixed_file="/m/true_ic.npy")
    assert cfg.init.ic_file is None


def test_varied_ics_with_initial_path(tmp_path):
    cfg = load_tmp(tmp_path, ["which_ics varied_ics /m/init.npy"])
    assert cfg.ic == ICConfig() and cfg.init.ic_file == "/m/init.npy"
    cfg = load_tmp(tmp_path, ["which_ics varied_ics /m/a.npy", "init_gauss_3d /m/b.npy"])
    assert cfg.init.ic_file == "/m/b.npy"


def test_sigma8_instead_of_A(tmp_path):
    cfg = load_tmp(tmp_path, ["sigma8 0.6 1.0"], drop=["A"])
    params = {p.name: p for p in cfg.params}
    assert "A" not in params and params["sigma8"].prior == Uniform(0.6, 1.0)


@pytest.mark.parametrize(
    "value, expected", [("1", True), ("yes", True), ("TRUE", True), ("0", False), ("no", False)]
)
def test_init_to_truth_follows_the_legacy_flag_rule(tmp_path, value, expected):
    assert load_tmp(tmp_path, [f"init_to_truth {value}"]).init.to_truth is expected


def test_init_growth_f_from_om0_and_override(tmp_path):
    cfg = load_tmp(tmp_path, ["growth_f 0.0 2.0", "init_growth_f from_om0"])
    assert cfg.init.growth_f_from_om0 and cfg.init.values == ()
    cfg = load_tmp(tmp_path, ["growth_f 0.0 2.0", "init_growth_f from_om0", "init_growth_f 0.7"])
    assert not cfg.init.growth_f_from_om0 and cfg.init.values == (("growth_f", 0.7),)
    with pytest.raises(ConfigError, match="init_A"):
        load_tmp(tmp_path, ["init_A from_om0"])


def test_init_values_from_third_token_and_init_lines(tmp_path):
    cfg = load_tmp(tmp_path, ["Ab1 0.0 4.0 1.5", "init_A 0.9", "A 0.5 1.5 1.1"])
    assert cfg.init.values == (("A", 1.1), ("Ab1", 1.5))
    params = {p.name: p for p in cfg.params}
    assert params["A"].prior == Uniform(0.5, 1.5)


def test_integer_k_space_cut(tmp_path):
    cfg = load_tmp(tmp_path, ["kmax 64"])
    assert cfg.likelihood == LikelihoodConfig("gaussian_k", ng_max=64)
    with pytest.raises(ConfigError, match="kmax"):
        load_tmp(tmp_path, ["kmax 64.5"])


def test_r_space_and_count_likelihoods(tmp_path):
    cfg = load_tmp(tmp_path, ["which_space r_space", "kmax 32"])
    assert cfg.likelihood == LikelihoodConfig("gaussian_r", ng_max=32)
    cfg = load_tmp(
        tmp_path,
        [
            "likelihood Poisson",
            "which_space r_space",
            "kmax 32",
            "poisson_rate_floor 1.0e-8",
            "lpt_assigned_field 1",
        ],
    )
    assert cfg.likelihood == LikelihoodConfig(
        "poisson", ng_max=32, rate_floor=1.0e-8, assigned_field=True
    )
    with pytest.raises(ConfigError, match="r_space"):
        load_tmp(tmp_path, ["likelihood gaussian_rate", "kmax 32"])
    with pytest.raises(ConfigError, match="kmax"):
        load_tmp(tmp_path, ["which_space r_space", "kmax 0.1"])


def test_gauss_rsd_model(tmp_path):
    model = load_tmp(tmp_path, ["model_name gauss_rsd_lin"]).model
    assert (model.forward, model.pt_order, model.lpt_order) == ("gauss", 1, 0)
    assert model.rsd and not model.matter and model.bias_order == 1
    assert model.name == "gauss_rsd_lin"


def test_template_keys(tmp_path):
    cfg = load_tmp(
        tmp_path,
        [
            "save_warmup_template 1",
            "template_state_file /s/tpl.pkl",
            "template_chain 2",
            "template_iter 3",
            "template_mode Broadcast",
        ],
    )
    s = cfg.sampler
    assert (s.save_tuning, s.tuning_from, s.tuning_chain, s.tuning_iter, s.tuning_mode) == (
        True,
        "/s/tpl.pkl",
        2,
        3,
        "broadcast",
    )


def test_ic_pk_keys(tmp_path):
    cfg = load_tmp(tmp_path, ["pk_nbin 16", "pk_kmin 0.0", "pk_kmax 0.2"])
    assert cfg.output.ic_pk == (16, 0.0, 0.2)
    with pytest.raises(ConfigError, match="pk_nbin"):
        load_tmp(tmp_path, ["pk_nbin 16"])


def test_bias_coords_and_linear_band(tmp_path):
    cfg = load_tmp(tmp_path, ["bias_coords plain", "linear_band sphere"])
    assert cfg.sampler.bias_coords == "plain" and cfg.model.linear_band == "sphere"
    with pytest.raises(ConfigError, match="bias_coords"):
        load_tmp(tmp_path, ["bias_coords raw"])


@pytest.mark.parametrize(
    "value, expected",
    [("none", None), ("NULL", None), ("-", None), ("", None), ("/m/noise.npy", "/m/noise.npy")],
)
def test_noise_path(tmp_path, value, expected):
    assert load_tmp(tmp_path, [f"noise_path {value}"]).data.noise_file == expected


def test_dense_mass_names_are_checked_and_deduplicated(tmp_path):
    cfg = load_tmp(tmp_path, ["dense_mass A Ab1 A log_Perr"])
    assert cfg.sampler.dense_block == ("A", "Ab1", "log_Perr")
    with pytest.raises(ConfigError, match="log_PerrS"):
        load_tmp(tmp_path, ["dense_mass A log_PerrS"])


# ---------------------------------------------------------------------------------------------
# model_name
# ---------------------------------------------------------------------------------------------

# name -> (forward, lpt_order, pt_order, bias_order, rsd, matter), from parse_model_name.
MODEL_NAMES = {
    "1lpt_matter_rsd_quad_c0_c2_c4": ("lpt", 1, 0, 2, True, True),
    "2lpt_matter_cubic": ("lpt", 2, 0, 3, False, True),
    "lpt_lin": ("lpt", 1, 0, 1, False, False),
    "1LPT_Matter_RSD_Lin": ("lpt", 1, 0, 1, True, True),
    "1lpt_matter": ("lpt", 1, 0, 0, False, True),
    "1lpt_lin_quad": ("lpt", 1, 0, 2, False, False),
    "1lpt_quad_cubic": ("lpt", 1, 0, 3, False, False),
    "1lpt_2lpt_lin": ("lpt", 1, 0, 1, False, False),
    "2lpt_ept_lin": ("lpt", 2, 0, 1, False, False),
    "1ept_rsd_quad": ("ept", 0, 1, 2, True, False),
    "2ept_lin": ("ept", 0, 2, 1, False, False),
    "ept_matter": ("ept", 0, 1, 0, False, True),
    "2ept_gauss_lin": ("ept", 0, 1, 1, False, False),
    "gauss_rsd_lin": ("gauss", 0, 1, 1, True, False),
}


def test_model_name_parsing_matches_legacy_rules(tmp_path):
    for name, expected in MODEL_NAMES.items():
        m = load_tmp(tmp_path, [f"model_name {name}"]).model
        got = (m.forward, m.lpt_order, m.pt_order, m.bias_order, m.rsd, m.matter)
        assert got == expected, name
        assert m.name == name
    with pytest.raises(ConfigError, match="unknown model"):
        load_tmp(tmp_path, ["model_name matter_lin"])


# ---------------------------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------------------------


def test_model_hash_ignores_sampler_and_paths_but_not_priors(tmp_path):
    cfg = load_tmp(tmp_path)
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
    assert model_hash(load_tmp(tmp_path, ["A 0.5 1.6"]), FINGERPRINTS) != h
    assert model_hash(load_tmp(tmp_path, ["Ab1 0.0 4.0 1.0"]), FINGERPRINTS) == h
    assert model_hash(cfg, {**FINGERPRINTS, "data": "abd"}) != h
    assert len(h) == 64 and int(h, 16) >= 0


def test_run_hash_changes_with_bias_coords(tmp_path):
    cfg = load_tmp(tmp_path)
    plain = load_tmp(tmp_path, ["bias_coords plain"])
    assert model_hash(plain, FINGERPRINTS) == model_hash(cfg, FINGERPRINTS)
    assert run_hash(plain, FINGERPRINTS) != run_hash(cfg, FINGERPRINTS)
    assert run_hash(cfg, FINGERPRINTS) != model_hash(cfg, FINGERPRINTS)


def test_hash_is_independent_of_parameter_line_order(tmp_path):
    base = dict(BASE_LINES)
    reordered = {k: base[k] for k in ("log_Perr", "Ab1", "A")}
    reordered.update({k: v for k, v in base.items() if k not in reordered})
    a = load_legacy(write_legacy(tmp_path, name="a.dat"))
    b = load_legacy(write_legacy(tmp_path, base=reordered, name="b.dat"))
    assert [p.name for p in a.params] != [p.name for p in b.params]
    assert model_hash(a, FINGERPRINTS) == model_hash(b, FINGERPRINTS)
    assert run_hash(a, FINGERPRINTS) == run_hash(b, FINGERPRINTS)


# ---------------------------------------------------------------------------------------------
# TOML
# ---------------------------------------------------------------------------------------------


def test_toml_round_trip_of_every_optional_field(tmp_path):
    cfg = load_tmp(
        tmp_path,
        [
            "model_name 1lpt_matter_rsd_quad",
            "b2 0.0 1.0",
            "bG2 b1",
            "noise_path '/n \"q\" é.npy'",
            "true_gauss_3d /t.npy",
            "which_ics /m/ic.npy",
            "init_to_truth 1",
            "init_oc 0.12",
            "save_warmup_template 0",
            "template_state_file /s/tpl.pkl",
            "template_chain 2",
            "template_iter 3",
            "template_mode tuning_only",
            "pk_nbin 16",
            "pk_kmin 0.0",
            "pk_kmax 0.2",
            "dense_mass A Ab1",
            "ln1010As 3.0",
            "kmax 16",
        ],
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
def test_toml_rejects_unknown_keys_and_wrong_types(tmp_path, edit, match):
    text = to_toml(load_tmp(tmp_path))
    with pytest.raises(ConfigError, match=match):
        from_toml(edit(text))


def test_toml_ln1010As_must_be_fixed(tmp_path):
    text = (
        to_toml(load_tmp(tmp_path)) + '\n[params.ln1010As]\nprior = "normal"\nmean = 3.0\n'
        "sd = 0.1\n"
    )
    with pytest.raises(ConfigError, match="ln1010As"):
        from_toml(text)


# ---------------------------------------------------------------------------------------------
# The production K-lin file, field by field
# ---------------------------------------------------------------------------------------------


def test_production_klin_file_field_by_field():
    if not KLIN_FILE.is_file():
        pytest.skip("production K-lin params file is absent")
    cfg = load_legacy(str(KLIN_FILE))
    mocks = "/home/akitsukz/works/field-level-inference/mocks/"
    save = (
        "/home/akitsukz/works/field-level-inference/samples/cosmo_2000.0_z0.5_s1995_1lpt_"
        "matter_rsd_lin_512_768_128_cic_interlace_1.0_n2005_8.0_1lpt_matter_rsd_lin_c0_c2_c4_"
        "A_oc_hubble_growth_f_Ab1_c0_c2_c4_log_Perr_cic_128_0.1_k_space"
    )
    assert cfg.data == DataConfig(
        file=mocks + "cosmo_2000.0_z0.5_s1995_1lpt_matter_rsd_lin_512_768_128_cic_interlace_1.0_"
        "fp32.npy",
        box=2000.0,
        redshift=0.5,
        noise_file=mocks + "2000.0_Gaussian_8.0_1024_128_2005_fp32.npy",
        true_ic=None,
    )
    assert cfg.grid == GridConfig(128, 192, 128)
    assert cfg.model == ModelConfig(
        pk="cosmo",
        pk_file=None,
        forward="lpt",
        lpt_order=1,
        pt_order=0,
        matter=True,
        rsd=True,
        bias_order=1,
        window=2,
        interlace=True,
        linear_band="cube",
        include_G2_zz=False,
        name="1lpt_matter_rsd_lin_c0_c2_c4",
    )
    assert cfg.likelihood == LikelihoodConfig(
        "gaussian_k", kmax=0.1, ng_max=None, rate_floor=1.0e-12, assigned_field=False
    )
    assert cfg.params == (
        ParamConfig("A", Uniform(0.5, 1.5)),
        ParamConfig("oc", Uniform(0.05, 0.255)),
        ParamConfig("hubble", Uniform(0.64, 0.82)),
        ParamConfig("growth_f", Uniform(0.0, 2.0)),
        ParamConfig("Ab1", Uniform(0.0, 4.0)),
        ParamConfig("c0", Normal(0.0, 20.0)),
        ParamConfig("c2", Normal(0.0, 20.0)),
        ParamConfig("c4", Normal(0.0, 20.0)),
        ParamConfig("log_Perr", Normal(8.0, 1.0)),
    )
    assert cfg.ic == ICConfig("sampled", None)
    assert cfg.init == InitConfig(
        values=(
            ("A", 1.0),
            ("Ab1", 1.0),
            ("c0", 0.0),
            ("c2", 0.0),
            ("c4", 0.0),
            ("growth_f", 0.7175181128407132),
            ("hubble", 0.73),
            ("log_Perr", 8.0),
            ("oc", 0.11933),
        ),
        to_truth=False,
        growth_f_from_om0=False,
        ic_file=mocks + "2000.0_s1995_gauss_3d_1024_128_fp32.npy",
    )
    assert cfg.sampler == SamplerConfig(
        warmup=2000,
        draws=1000,
        target_accept=0.8,
        seed=10,
        dense_block=("A", "oc", "hubble", "growth_f", "Ab1", "c0", "c2", "c4", "log_Perr"),
        chain=0,
        n_chains=1,
        bias_coords="as_prior",
    )
    assert cfg.output == OutputConfig(
        run_dir=save + "_run", legacy_save_path=save, thin=1, ic_snapshots=False, ic_pk=None
    )
    assert cfg.numerics == NumericsConfig("f64")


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


def test_runner_settings_have_their_defaults(tmp_path):
    cfg = load_tmp(tmp_path)
    s = cfg.sampler
    assert (s.kernel, s.max_doublings, s.initial_step_size, s.follower_warmup) == (
        "nuts",
        10,
        0.05,
        100,
    )
    assert cfg.output.batch_seconds == 300.0


def test_runner_settings_are_optional_legacy_keys(tmp_path):
    extra = [
        "kernel nuts",
        "max_doublings 9",
        "initial_step_size 0.1",
        "follower_warmup 0",
        "batch_seconds 60",
    ]
    cfg = load_tmp(tmp_path, extra)
    s = cfg.sampler
    assert (s.kernel, s.max_doublings, s.initial_step_size, s.follower_warmup) == (
        "nuts",
        9,
        0.1,
        0,
    )
    assert cfg.output.batch_seconds == 60.0


@pytest.mark.parametrize(
    "line, match",
    [
        ("max_doublings 0", "sampler.max_doublings"),
        ("max_doublings 13", "sampler.max_doublings"),
        ("initial_step_size 0", "sampler.initial_step_size"),
        ("follower_warmup -1", "sampler.follower_warmup"),
        ("batch_seconds 0", "output.batch_seconds"),
    ],
)
def test_runner_settings_are_validated(tmp_path, line, match):
    with pytest.raises(ConfigError, match=match):
        load_tmp(tmp_path, [line])


def test_runner_settings_round_trip_through_toml(tmp_path):
    cfg = load_tmp(
        tmp_path,
        ["max_doublings 4", "initial_step_size 0.2", "follower_warmup 7", "batch_seconds 9"],
    )
    text = to_toml(cfg)
    assert "max_doublings = 4" in text and "batch_seconds = 9.0" in text
    assert from_toml(text) == cfg


def test_run_hash_depends_on_kernel_and_doublings_only_among_runner_settings(tmp_path):
    cfg = load_tmp(tmp_path)
    h_model, h_run = model_hash(cfg, FINGERPRINTS), run_hash(cfg, FINGERPRINTS)
    for line in ("max_doublings 9", "kernel hmc"):
        other = load_tmp(tmp_path, [line])
        assert model_hash(other, FINGERPRINTS) == h_model
        assert run_hash(other, FINGERPRINTS) != h_run, line
    for line in ("initial_step_size 0.1", "follower_warmup 3", "batch_seconds 10"):
        other = load_tmp(tmp_path, [line])
        assert run_hash(other, FINGERPRINTS) == h_run, line


def test_doubling_range_matches_the_nuts_kernel():
    from fli.config import MAX_DOUBLINGS, MIN_DOUBLINGS
    from fli.kernels import nuts

    assert (MIN_DOUBLINGS, MAX_DOUBLINGS) == (nuts.MIN_DOUBLINGS, nuts.MAX_DOUBLINGS)


def test_thinning_enters_run_hash_but_not_model_hash(tmp_path):
    cfg = load_tmp(tmp_path)
    thin = load_tmp(tmp_path, ["thin 2"])
    assert model_hash(thin, FINGERPRINTS) == model_hash(cfg, FINGERPRINTS)
    assert run_hash(thin, FINGERPRINTS) != run_hash(cfg, FINGERPRINTS)
