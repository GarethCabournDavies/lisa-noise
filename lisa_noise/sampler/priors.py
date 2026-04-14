"""
Frequency-dependent uniform priors for spline-knot MCMC sampling.

Provides :func:`build_priors`, which takes the knot dict from
:func:`~lisa_noise.modelled.spline_knots.build_spline_knots` and returns an
``eryn`` :class:`ProbDistContainer` together with the initial parameter vector.
"""

import numpy as np
from eryn.prior import ProbDistContainer, uniform_dist


def build_priors(
    knots,
    crossover_freq=5e-3,
    prior_width_dominant=4.0,
    prior_width_subdominant=4.0,
):
    """Build frequency-dependent uniform priors for the fitted spline knots.

    Below the crossover frequency TMA noise dominates, so TMA knots get the
    wider (dominant) prior there and OMS knots get the narrower (subdominant)
    prior — and vice versa above the crossover.

    Parameters
    ----------
    knots : dict
        Output of :func:`~lisa_noise.modelled.spline_knots.build_spline_knots`,
        with ``'tma'`` and ``'oms'`` sub-dicts each containing ``'freq'``,
        ``'log10_value'``, and ``'ghost_mask'``.
    crossover_freq : float, optional
        Frequency (Hz) below which TMA dominates and above which OMS dominates.
        Default ``5e-3`` (5 mHz).
    prior_width_dominant : float, optional
        Full width of the uniform prior (in log₁₀ space, i.e. decades) for
        knots in the frequency region where that noise source dominates.
        Default ``4.0``.
    prior_width_subdominant : float, optional
        Full width for knots where the source is subdominant.
        Default ``4.0``.

    Returns
    -------
    priors : :class:`eryn.prior.ProbDistContainer`
        Joint prior for all fitted (non-ghost) knot values.
    x0 : (ndim,) array
        Initial parameter vector (log₁₀ PSD values at the fitted knots,
        TMA first, then OMS).
    ndim : int
        Total number of fitted parameters.
    """
    priors_dict = {}
    x0_parts = []
    param_idx = 0

    # TMA priors: dominant (wide) at low f, subdominant (narrow) at high f
    tma = knots["tma"]
    for knot_f, log_val, is_ghost in zip(
        tma["freq"], tma["log10_value"], tma["ghost_mask"]
    ):
        if is_ghost:
            continue
        width = (
            prior_width_dominant
            if knot_f <= crossover_freq
            else prior_width_subdominant
        )
        priors_dict[param_idx] = uniform_dist(
            log_val - width / 2, log_val + width / 2
        )
        x0_parts.append(log_val)
        param_idx += 1

    # OMS priors: subdominant (narrow) at low f, dominant (wide) at high f
    oms = knots["oms"]
    for knot_f, log_val, is_ghost in zip(
        oms["freq"], oms["log10_value"], oms["ghost_mask"]
    ):
        if is_ghost:
            continue
        width = (
            prior_width_subdominant
            if knot_f <= crossover_freq
            else prior_width_dominant
        )
        priors_dict[param_idx] = uniform_dist(
            log_val - width / 2, log_val + width / 2
        )
        x0_parts.append(log_val)
        param_idx += 1

    ndim = param_idx
    priors = ProbDistContainer(priors_dict)
    x0 = np.array(x0_parts)

    return priors, x0, ndim
