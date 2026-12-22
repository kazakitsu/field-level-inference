"""The target density in sampler coordinates and the outputs saved with each draw (design 5.1,
6.4).

q = {"theta": (n_theta,), "z": (ng, ng, ng)} are the sampler coordinates; T = ctx.transform with
the arrays ``tparams`` maps q to the canonical (theta_u, w).  The kernels sample
``logp(q) = logp_canonical(T(q)) + log|det dT/dq|`` with a unit metric.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from fli import cosmology, params
from fli.ic import mode_table, w_to_gauss
from fli.posterior import PART_NAMES, log_density_parts, logp_canonical, parameter_values

__all__ = [
    "OUTPUT_DTYPE",
    "logdensity_fn",
    "canonical",
    "output_value_names",
    "ic_pk_bins",
    "ic_power",
    "draw_outputs",
]

# Every saved output is float64 (design 4.5: densities and parameters in double precision).
OUTPUT_DTYPE = jnp.float64
# H0 = 100 h km/s/Mpc (legacy deterministic site H0 = 100 * hubble).
H0_PER_HUBBLE = 100.0
# Mean square of gauss_k per stored mode (fli.ic convention 7): ic_pk is |gauss_k|^2 / 2, so the
# prior expectation of every bin is 1.
GAUSS_K_MEAN_SQUARE = 2.0
# Cosmological parameters whose sampling makes Omega_m a non-constant output (legacy OM site).
_OM_INPUTS = ("ob", "oc", "hubble")


def canonical(ctx, tparams: tuple, q: dict) -> tuple[jax.Array, jax.Array, jax.Array]:
    """(theta_u (n_theta,), w (ng, ng, ng), logdet) = T(q) with the arrays tparams."""
    return ctx.transform.forward(tparams, q, ctx.taux)


def logdensity_fn(ctx, tparams: tuple, data) -> Callable[[dict], jax.Array]:
    """q -> logp_canonical(T(q)) + logdet, with tparams and data traced arguments of the caller.

    q: {"theta": (n_theta,) real, "z": (ng, ng, ng) real}; returns a float64 scalar."""

    def logdensity(q: dict) -> jax.Array:
        theta_u, w, logdet = canonical(ctx, tparams, q)
        logp, _ = logp_canonical(ctx.post, data, theta_u, w)
        return logp + logdet

    return logdensity


def output_value_names(ctx) -> tuple[str, ...]:
    """The entries of `posterior.parameter_values` saved with every draw: the sampled
    variables, both members of the sampled and tied bias pairs, "A" and "growth_f" (sorted).
    Fixed parameters and fixed pairs are constants of the run and are not saved."""
    pset = ctx.post.pset
    names = set(pset.names) | {"A", "growth_f"}
    for pair in pset.pairs:
        if pair.status in ("sampled", "tied"):
            names |= {pair.scaled, pair.plain}
    return tuple(sorted(names))


def ic_pk_bins(ctx) -> tuple[np.ndarray, np.ndarray] | None:
    """Host side.  (bin index, weight per bin) of the IC power summary, or None without
    cfg.output.ic_pk = (nbin, kmin, kmax).

    Linear bins [lo, hi) of |k| between kmin and kmax on the LINEAR grid (ng, box); the Nyquist
    planes (zero in gauss_k, fli.ic convention 5) belong to no bin.  index: int32 (ng, ng,
    ng // 2 + 1), nbin for modes outside every bin; weight: (nbin,) float64, the sum of the
    multiplicities in each bin (an empty bin has weight 0 and gives nan)."""
    spec = ctx.cfg.output.ic_pk
    if spec is None:
        return None
    nbin, kmin, kmax = spec
    table = mode_table(ctx.cfg.grid.ng, ctx.cfg.data.box)
    edges = np.linspace(kmin, kmax, nbin + 1)
    index = np.digitize(table.kmag, edges) - 1
    outside = (index < 0) | (index >= nbin) | np.asarray(table.nyquist)
    index = np.where(outside, nbin, index).astype(np.int32)
    weight = np.bincount(index.ravel(), weights=table.mult.ravel(), minlength=nbin + 1)[:nbin]
    return index, weight


def ic_power(gauss_k: jax.Array, mult: jax.Array, bins: tuple[np.ndarray, np.ndarray]) -> jax.Array:
    """(nbin,) float64: per bin the mean of |gauss_k|^2 / 2 over the stored modes weighted with
    the multiplicity (1 in expectation for unit white noise).  gauss_k: (ng, ng, ng // 2 + 1)
    complex (fli.ic convention 7); mult: same layout, real; bins: `ic_pk_bins`."""
    index, weight = bins
    nbin = weight.size
    power = mult * (gauss_k.real**2 + gauss_k.imag**2) / GAUSS_K_MEAN_SQUARE
    sums = jax.ops.segment_sum(power.ravel(), jnp.asarray(index.ravel()), nbin + 1)[:nbin]
    return sums / jnp.asarray(weight)


def _derived(ctx, data, theta_u: jax.Array, values: dict) -> dict[str, jax.Array]:
    """sigma8 (model.pk == "cosmo"), OM (ob / oc / hubble sampled), H0 (hubble sampled)."""
    pset, out = ctx.post.pset, {}
    if pset.pk == "cosmo":
        sampled, _ = params.constrain(pset, theta_u)
        primary = {**dict(pset.fixed), **sampled}
        out["sigma8"] = cosmology.sigma8(ctx.post.cosmo, data.cosmo, pset, primary, values["A"])
    if any(name in pset.names for name in _OM_INPUTS):
        out["OM"] = (values["ob"] + values["oc"]) / values["hubble"] ** 2
    if "hubble" in pset.names:
        out["H0"] = H0_PER_HUBBLE * values["hubble"]
    return out


def draw_outputs(ctx, tparams: tuple, data, q: dict) -> dict[str, jax.Array]:
    """Everything saved for one draw, from one extra evaluation of the model at q.

    Scalars (float64): the `output_value_names`, "sigma8" / "OM" / "H0" when not constant, the
    four parts of `posterior.PART_NAMES`, the likelihood's aux entries ("chi2"), "logp" (sum of
    the four parts, in the order of `logp_canonical`), "potential_energy" (= -logp),
    "logdensity_q" (logp + logdet of the transform).  Arrays: "theta_u" (n_theta,), and with
    cfg.output.ic_pk "ic_pk" (nbin,) (`ic_power` of gauss_k = w_to_gauss(grid_lin, w))."""
    theta_u, w, logdet = canonical(ctx, tparams, q)
    values, _, _, _ = parameter_values(ctx.post, data, theta_u)
    parts = log_density_parts(ctx.post, data, theta_u, w)
    out = {name: values[name] for name in output_value_names(ctx)}
    out.update(_derived(ctx, data, theta_u, values))
    out["theta_u"] = theta_u
    out.update(parts)
    logp = parts[PART_NAMES[0]]
    for name in PART_NAMES[1:]:
        logp = logp + parts[name]
    out["logp"] = logp
    out["potential_energy"] = -logp
    out["logdensity_q"] = logp + logdet
    bins = ic_pk_bins(ctx)
    if bins is not None:
        gauss_k = w_to_gauss(ctx.post.model.setup.grid_lin, w)
        out["ic_pk"] = ic_power(gauss_k, ctx.taux["mult"], bins)
    return {key: jnp.asarray(value, dtype=OUTPUT_DTYPE) for key, value in out.items()}
