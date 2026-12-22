"""MCMC diagnostics on host arrays (design 5.4): ESS estimators, R-hat, energy and PCA mixing.

Plain numpy / scipy; inputs are (chains, draws) arrays of one scalar quantity unless stated.
"""

from fli.diagnostics.energy import energy_diagnostics, pca_ess
from fli.diagnostics.ess import (
    autocovariance,
    efficiency,
    ess_batch_means,
    ess_bulk,
    ess_equal_weight_mean,
    ess_min,
    ess_multichain,
    ess_per_chain,
    ess_pooled_mean,
    ess_sum,
    ess_tail,
    geyer_tau,
    mcse_mean,
    tail_probability,
)
from fli.diagnostics.rhat import (
    rank_normalized_rhat_bulk,
    rank_normalized_rhat_tail,
    rank_normalized_split_rhat,
    split_rhat,
)

__all__ = [
    "autocovariance",
    "efficiency",
    "energy_diagnostics",
    "ess_batch_means",
    "ess_bulk",
    "ess_equal_weight_mean",
    "ess_min",
    "ess_multichain",
    "ess_per_chain",
    "ess_pooled_mean",
    "ess_sum",
    "ess_tail",
    "geyer_tau",
    "mcse_mean",
    "pca_ess",
    "rank_normalized_rhat_bulk",
    "rank_normalized_rhat_tail",
    "rank_normalized_split_rhat",
    "split_rhat",
    "tail_probability",
]
