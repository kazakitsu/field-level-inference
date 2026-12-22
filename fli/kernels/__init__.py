"""Markov transition kernels behind one interface (design 5.2).

`make_kernel(name, **settings)` builds a registered kernel; `transition_key` derives the random
key of each transition (design 6.5).  Registered here: `nuts`.
"""

from fli.kernels.base import (
    PHASE_INIT,
    PHASE_SAMPLING,
    PHASE_WARMUP,
    PURPOSE_CONDITIONAL_DRAW,
    PURPOSE_DIAGNOSTIC,
    PURPOSE_TRAJECTORY,
    Kernel,
    StepInfo,
    make_kernel,
    register,
    registered_names,
    transition_key,
)
from fli.kernels.nuts import NUTS

register("nuts", NUTS)

__all__ = [
    "NUTS",
    "PHASE_INIT",
    "PHASE_SAMPLING",
    "PHASE_WARMUP",
    "PURPOSE_CONDITIONAL_DRAW",
    "PURPOSE_DIAGNOSTIC",
    "PURPOSE_TRAJECTORY",
    "Kernel",
    "StepInfo",
    "make_kernel",
    "register",
    "registered_names",
    "transition_key",
]
