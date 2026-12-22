"""Fourier and white-noise conventions of fli, and the initial-condition representation.

Every module of fli refers to the conventions stated here (design 3.4 item 4, 4.3):

1. A real field lives on an n^3 periodic grid of a cubic box of side L [Mpc/h]; V = L^3.
2. Fourier arrays use the rfftn layout ``(n, n, n // 2 + 1)``: integer wave numbers m_x, m_y in
   numpy ``fftfreq`` order, m_z = 0 .. n/2; k = k_f m with k_f = 2 pi / L.
3. Normalization "forward": f_k = (1 / n^3) sum_x f(x) exp(-i k.x).  A field with power
   spectrum P(k) has <|f_k|^2> = P(k) / V.
4. The line of sight is the z axis (the half axis): mu = k_z / |k|, and mu = 0 at k = 0.
5. Nyquist planes (|m_i| = n/2 on any axis) carry no model power and belong to no likelihood
   mode set.
6. Multiplicity of a stored mode: 1 on the planes m_z = 0 and m_z = n/2 (the conjugate partner
   is stored as well), 2 elsewhere (the partner is not stored).  Summing ``mult * |f_k|^2``
   over the stored modes counts every real degree of freedom once.
7. White noise: ``w`` is real ``(n, n, n)``, iid N(0, 1).
   ``gauss_k = nyquist_zero(rfft(grid, w) * sqrt(2 n^3))`` has <|gauss_k|^2> = 2: the
   normalization of ``PT_field.white_noise`` and of the legacy ``gauss_3d`` files.  The DC mode
   of ``gauss_k`` is kept (``PT_field.white_noise`` keeps it too); the linear band removes it.

``w_to_gauss`` and ``gauss_to_w`` are the only functions of fli that touch the non-public
``PT_field.core.grid`` transforms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from PT_field import Grid
from PT_field.core.grid import irfft, nyquist_zero, rfft

from fli.errors import ConfigError

# Smallest grid PT_field accepts (PT_field.core.grid.Grid requires n even and >= 4).
MIN_GRID_SIZE = 4

# Mean square of gauss_k; the forward-normalized transform of unit white noise has
# <|rfft(w)|^2> = 1 / n^3, and the PT_field.white_noise convention has <|gauss_k|^2> = 2
# (convention 7), so gauss_k = rfft(w) * sqrt(GAUSS_K_MEAN_SQUARE * n^3).
GAUSS_K_MEAN_SQUARE = 2


def _check_grid_size(n: object, key: str) -> int:
    """n as an int, or ConfigError unless it is an even integer >= MIN_GRID_SIZE."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ConfigError(
            f"{key} = {n!r} is not an integer; give an even integer >= {MIN_GRID_SIZE}"
        )
    n = int(n)
    if n < MIN_GRID_SIZE or n % 2:
        raise ConfigError(
            f"{key} = {n} is not an even integer >= {MIN_GRID_SIZE}; "
            f"choose an even grid size such as {max(MIN_GRID_SIZE, n + n % 2)}"
        )
    return n


def int_modes(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer wave numbers of the rfftn layout, shapes (n, 1, 1), (1, n, 1), (1, 1, n // 2 + 1).

    int64 arrays: m_x, m_y in numpy ``fftfreq`` order (m = n/2 is stored as -n/2), m_z = 0 .. n/2
    (conventions 2 and 5)."""
    idx = np.arange(n, dtype=np.int64)
    m = np.where(idx < n // 2, idx, idx - n)
    mz = np.arange(n // 2 + 1, dtype=np.int64)
    return m.reshape(n, 1, 1), m.reshape(1, n, 1), mz.reshape(1, 1, n // 2 + 1)


@dataclass(frozen=True)
class ModeTable:
    """Host-side numpy arrays on the rfftn layout ``(n, n, n // 2 + 1)`` of an n^3 grid, box L.

    kmag     float64, |k| [h/Mpc]
    mu       float64, k_z / |k| (0 at k = 0; convention 4)
    mult     float64, 1.0 on the m_z = 0 and m_z = n/2 planes, 2.0 elsewhere (convention 6)
    nyquist  bool, True where any |m_i| = n/2 (convention 5)
    The arrays are read-only.  Build with :func:`mode_table`."""

    n: int
    box: float
    kmag: np.ndarray
    mu: np.ndarray
    mult: np.ndarray
    nyquist: np.ndarray

    @property
    def volume(self) -> float:
        """V = box^3 [(Mpc/h)^3]."""
        return self.box**3

    @property
    def shape_k(self) -> tuple[int, int, int]:
        """The rfftn layout ``(n, n, n // 2 + 1)``."""
        return (self.n, self.n, self.n // 2 + 1)


def _read_only(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def mode_table(n: int, box: float) -> ModeTable:
    """The :class:`ModeTable` of an n^3 grid in a box of side ``box`` [Mpc/h].

    ConfigError unless n is an even integer >= 4 and box is positive and finite."""
    n = _check_grid_size(n, "n")
    if isinstance(box, bool) or not isinstance(box, (int, float, np.floating, np.integer)):
        raise ConfigError(f"box = {box!r} is not a number; give the box side in Mpc/h")
    box = float(box)
    if not (math.isfinite(box) and box > 0.0):
        raise ConfigError(f"box = {box!r} must be positive and finite; give the side in Mpc/h")
    mx, my, mz = int_modes(n)
    shape = (n, n, n // 2 + 1)
    # |k| from the integer |m|^2: every mode of a shell gets the bit-identical |k|, so a strict
    # cut |k| < kmax never splits a shell by one ulp.
    m2 = np.broadcast_to(mx * mx + my * my + mz * mz, shape)
    root = np.sqrt(m2.astype(np.float64))
    kmag = (2.0 * np.pi / box) * root
    mu = np.where(m2 > 0, np.broadcast_to(mz, shape) / np.where(m2 > 0, root, 1.0), 0.0)
    half = n // 2
    nyquist = (np.abs(mx) == half) | (np.abs(my) == half) | (mz == half)
    mult = np.where((mz == 0) | (mz == half), 1.0, 2.0)
    return ModeTable(
        n=n,
        box=box,
        kmag=_read_only(kmag),
        mu=_read_only(mu.astype(np.float64)),
        mult=_read_only(np.broadcast_to(mult, shape).astype(np.float64)),
        nyquist=_read_only(np.broadcast_to(nyquist, shape).copy()),
    )


def _gauss_scale(n: int, dtype) -> jax.Array:
    return jnp.sqrt(jnp.asarray(GAUSS_K_MEAN_SQUARE * n**3, dtype))


def w_to_gauss(grid: Grid, w: jax.Array) -> jax.Array:
    """White noise -> Fourier modes (convention 7).  jit / grad compatible.

    grid: ``PT_field.Grid`` (the model's ``setup.grid_lin``).
    w: (n, n, n) real, unit white noise.
    Returns gauss_k: (n, n, n // 2 + 1) complex, <|gauss_k|^2> = 2, Nyquist planes zero, DC kept.
    """
    w = jnp.asarray(w)
    return nyquist_zero(rfft(grid, w) * _gauss_scale(grid.n, w.dtype), grid)


def gauss_to_w(grid: Grid, gauss_k: jax.Array) -> jax.Array:
    """Fourier modes -> white noise: the inverse of :func:`w_to_gauss` on its image.

    gauss_k: (n, n, n // 2 + 1) complex in the convention 7, Hermitian on the m_z = 0 plane.
    Its Nyquist planes are zeroed first (they are not in the image of :func:`w_to_gauss`).
    Returns w: (n, n, n) real; the Nyquist-plane content of the original w is lost."""
    gauss_k = nyquist_zero(jnp.asarray(gauss_k), grid)
    return irfft(grid, gauss_k) / _gauss_scale(grid.n, gauss_k.real.dtype)


def kz0_mirror(arr: np.ndarray) -> np.ndarray:
    """The m_z = 0 plane of an rfftn-layout array at -k: ``out[i, j] = arr[-i, -j, 0]``.

    arr: (n, n, n // 2 + 1) host array.  Returns an (n, n) array."""
    n = arr.shape[0]
    idx = (-np.arange(n)) % n
    return arr[idx][:, idx, 0]


def hermitize_kz0(arr: np.ndarray) -> np.ndarray:
    """A complex128 copy of an rfftn-layout array whose m_z = 0 plane is exactly Hermitian:
    the average of the two stored copies, (f(k) + conj(f(-k))) / 2."""
    out = np.array(arr, dtype=np.complex128, copy=True)
    out[..., 0] = 0.5 * (out[..., 0] + np.conj(kz0_mirror(out)))
    return out


def legacy_ic_to_w(gauss_3d: np.ndarray) -> np.ndarray:
    """Host side.  A legacy gauss_3d array, complex (n, n, n // 2 + 1), -> w, float64 (n, n, n).

    The Nyquist planes are set to zero (legacy files reduced from a finer grid do not keep the
    conjugate symmetry there), the m_z = 0 plane is made exactly Hermitian (average of the two
    stored copies), then w = irfftn(g, norm='forward') / sqrt(2 n^3).  ConfigError on a wrong
    shape."""
    g = np.asarray(gauss_3d)
    if g.ndim != 3 or g.shape[0] != g.shape[1] or g.shape[2] != g.shape[0] // 2 + 1:
        raise ConfigError(
            f"gauss_3d has shape {g.shape}; a legacy IC file must hold the rfftn "
            f"layout (n, n, n // 2 + 1) of an n^3 grid"
        )
    n = _check_grid_size(g.shape[0], "gauss_3d grid size n")
    # complex128 before any FFT: np.fft keeps single precision for complex64 input
    g = np.array(g, dtype=np.complex128, copy=True)
    mx, my, mz = int_modes(n)
    nyq = (np.abs(mx) == n // 2) | (np.abs(my) == n // 2) | (mz == n // 2)
    g = np.where(nyq, 0.0, g)
    g = hermitize_kz0(g)
    w = np.fft.irfftn(g, s=(n, n, n), axes=(0, 1, 2), norm="forward")
    return w / math.sqrt(GAUSS_K_MEAN_SQUARE * n**3)


def count_real_dof(mask: np.ndarray, table: ModeTable) -> int:
    """Number of real degrees of freedom of the stored modes selected by a boolean mask.

    mask: (n, n, n // 2 + 1) bool on the rfftn layout (e.g. ``LinearBand.mask()``).  Returns
    sum(mult over the mask) (convention 6); for a mask symmetric under k -> -k on the m_z = 0
    plane without self-conjugate points this is the number of integer vectors m it selects."""
    m = np.asarray(mask)
    if m.shape != table.shape_k:
        raise ConfigError(
            f"mask has shape {m.shape}; it must have the rfftn layout "
            f"{table.shape_k} of the table's n = {table.n} grid"
        )
    if m.dtype != np.bool_:
        raise ConfigError(f"mask has dtype {m.dtype}; pass a boolean mask")
    return int(round(float(np.sum(np.where(m, table.mult, 0.0)))))
