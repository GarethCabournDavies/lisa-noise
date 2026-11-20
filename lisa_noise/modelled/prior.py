# Licensed under an apache style license -- see LICENSE.md
"""Prior on the free knot values of the modelled noise splines."""

import numpy as np

from lisa_noise.modelled.knots import Knots
from lisa_noise.types import Bounds


def build_bounds(knots: Knots, width: float = 4.0) -> tuple[Bounds, np.ndarray]:
    """Uniform prior box and starting point for the free knot values.

    The starting point ``x0`` is the log10 PSD at each free knot (TMA then
    OMS); the prior is uniform over ``x0 ± width / 2`` dex. The optimiser uses
    the box as bounds and the sampler as its uniform prior.

    Returns
    -------
    (lower, upper), x0
    """
    x0 = knots.free_values
    return (x0 - width / 2.0, x0 + width / 2.0), x0
