"""Coordinate transforms of the sampler (design 5.1): the component protocol, composition, the
npz spec, and the Core components ``global_affine`` and ``fourier_diag``.

Importing this package registers the Core component kinds.
"""

from fli.transforms.base import (
    Component,
    Position,
    Transform,
    from_arrays,
    make_aux,
    make_transform,
    register,
    registered_kinds,
    to_arrays,
)
from fli.transforms.fourier_diag import FourierDiag, symmetrize_scale
from fli.transforms.global_affine import GlobalAffine

# The components of the Core sampler (dense global block + diagonal Fourier IC metric).
CORE_KINDS = ("global_affine", "fourier_diag")

register(GlobalAffine.kind, GlobalAffine)
register(FourierDiag.kind, FourierDiag)

__all__ = [
    "CORE_KINDS",
    "Component",
    "FourierDiag",
    "GlobalAffine",
    "Position",
    "Transform",
    "from_arrays",
    "make_aux",
    "make_transform",
    "register",
    "registered_kinds",
    "symmetrize_scale",
    "to_arrays",
]
