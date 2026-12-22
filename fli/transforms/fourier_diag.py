"""Component ``fourier_diag``: a diagonal Fourier-space scaling of the IC (design 5.1,
``FourierDiag``), theta' = theta.

With F the orthonormal real FFT (``jnp.fft.rfftn(z, norm="ortho")``), B = ``aux["band"]``,
S = ``p["S"]`` (ng, ng, ng // 2 + 1) real:

    forward:  w = z + F^-1[ where(B, (S - 1) F z, 0) ]
    inverse:  z = w + F^-1[ where(B, (1 / S - 1) F w, 0) ]
    logdet  = sum over B of mult * log(S)

The map is written as the identity plus a correction on the band, not as ``F^-1[S F z]``: the
modes outside the band (the Nyquist planes and the DC mode) pass through unchanged, bit for bit
when S = 1, so the map stays an exact bijection even with an FFT that cannot represent the Nyquist
planes (the slab FFT of lss_utils drops them; design 5.1, 7.3).

S must be positive and even under k -> -k on the m_z = 0 plane within the band.  Then the
correction is the inverse transform of a Hermitian spectrum, w is real, F w = S F z on the band,
and every real degree of freedom of a band mode is scaled by S: hence the multiplicity of
``fli.ic`` convention 6 in the log-determinant.  The band holds no self-conjugate mode
(``make_aux``).  Values of S outside the band are ignored.  Equivalent to HMC with a diagonal
mass matrix of the IC in Fourier space, inverse mass S^2 per mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from fli.errors import ConfigError
from fli.ic import kz0_mirror

Array = jax.Array

# The three grid axes of z (also with a leading batch axis under vmap they are the last three).
_FIELD_AXES = (-3, -2, -1)


def _band_correction(x: Array, factor: Array, band: Array) -> Array:
    """F^-1[ where(band, factor * F x, 0) ] for x (ng, ng, ng) real; factor real on the layout."""
    xk = jnp.fft.rfftn(x, axes=_FIELD_AXES, norm="ortho")
    ck = jnp.where(band, factor * xk, 0.0)
    return jnp.fft.irfftn(ck, s=x.shape[-3:], axes=_FIELD_AXES, norm="ortho")


def _band_scale(p: dict, aux: dict) -> Array:
    # S on the band and 1 elsewhere: out-of-band values never reach the value or the gradient.
    return jnp.where(aux["band"], p["S"], 1.0)


def symmetrize_scale(S: np.ndarray) -> np.ndarray:
    """Host side.  A float64 copy of S, (n, n, n // 2 + 1) real, whose m_z = 0 plane is exactly
    even: the average of S(k) and S(-k) there.  Other planes are copied unchanged."""
    out = np.array(S, dtype=np.float64, copy=True)
    # a + b == b + a exactly in floating point, so the result is exactly even.
    out[..., 0] = 0.5 * (out[..., 0] + kz0_mirror(out))
    return out


@dataclass(frozen=True)
class FourierDiag:
    """w = z + F^-1[where(B, (S - 1) F z, 0)], theta' = theta."""

    kind: ClassVar[str] = "fourier_diag"

    def forward(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array, Array]:
        """z (ng, ng, ng) real -> w (ng, ng, ng) real; theta unchanged;
        logdet = sum over the band of mult * log(S)."""
        S = _band_scale(p, aux)
        w = z + _band_correction(z, S - 1.0, aux["band"])
        logdet = jnp.sum(jnp.where(aux["band"], aux["mult"] * jnp.log(S), 0.0))
        return theta, w, logdet

    def inverse(self, p: dict, theta: Array, z: Array, aux: dict) -> tuple[Array, Array]:
        """w (ng, ng, ng) real -> z = w + F^-1[where(B, (1 / S - 1) F w, 0)]; theta unchanged."""
        S = _band_scale(p, aux)
        return theta, z + _band_correction(z, 1.0 / S - 1.0, aux["band"])

    def validate(self, p: dict, aux: dict) -> None:
        """ConfigError unless S has the shape of aux["band"], is finite and > 0 everywhere, and
        is exactly even under k -> -k on the m_z = 0 plane within the band."""
        if "S" not in p:
            raise ConfigError("fourier_diag params have no 'S' array; give 'S'")
        S = np.asarray(p["S"], dtype=np.float64)
        band = np.asarray(aux["band"], dtype=bool)
        if S.shape != band.shape:
            raise ConfigError(
                f"fourier_diag S has shape {S.shape}; it must have the rfftn layout {band.shape}"
            )
        if not np.all(np.isfinite(S)):
            raise ConfigError("fourier_diag S has non-finite entries; give a finite scale")
        if not np.all(S > 0.0):
            raise ConfigError(
                f"fourier_diag S has min {S.min()!r}; every entry must be > 0 (use 1 outside "
                f"the band)"
            )
        band0 = band[..., 0]
        odd = band0 & (S[..., 0] != kz0_mirror(S))
        if np.any(odd):
            raise ConfigError(
                f"fourier_diag S is not even under k -> -k on the m_z = 0 plane at "
                f"{int(odd.sum())} band modes; apply fli.transforms.symmetrize_scale"
            )

    def identity(self, n_theta: int, ng: int) -> dict:
        """S = 1 on the rfftn layout (ng, ng, ng // 2 + 1) (float64)."""
        return {"S": jnp.ones((ng, ng, ng // 2 + 1), dtype=jnp.float64)}
