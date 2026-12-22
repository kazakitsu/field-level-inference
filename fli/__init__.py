"""fli: field-level inference on blackjax (design: notes/refactor_design_ja.md).

Importing the package enables 64-bit JAX.  Every density in fli is accumulated in float64
(design 4.5), and JAX honours the switch only if it is set before the first array is created.
"""

import jax

jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0.dev0"
