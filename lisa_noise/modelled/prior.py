"""
Parameter-space definitions for TMA and OMS spline knots.

Provides two parallel interfaces over the same knot dict:

- :func:`build_bounds` — ``(lb, ub)`` arrays for L-BFGS-B / MLE
- :func:`build_priors` — ``eryn.ProbDistContainer`` for MCMC sampling

Both apply the same frequency-dependent prior width logic: TMA knots dominate
below the crossover frequency (wider prior there), OMS above it.
"""

import numpy as np

Bounds = tuple[np.ndarray, np.ndarray]  # (lb, ub)


def build_bounds(
    knots: dict,
    crossover_freq: float = 5e-3,
    prior_width_dominant: float = 4.0,
    prior_width_subdominant: float = 4.0,
) -> tuple[Bounds, np.ndarray]:
    """Box constraints and initial x0 (log10 PSD at free knots, TMA then OMS).

    knots structure::

        {"tma": {"freq": [...], "log10_value": [...], "ghost_mask": [...]},
         "oms": {"freq": [...], "log10_value": [...], "ghost_mask": [...]}}

    Ghost knots are boundary-condition knots fixed by the spline; they are
    excluded from the free-parameter vector. TMA dominates at f < crossover_freq,
    OMS at f > crossover_freq — dominant noise uses the wider prior box.
    """
    lower, upper, x0_vals = [], [], []
    for noise_type, data in (("tma", knots["tma"]), ("oms", knots["oms"])):
        for freq, log_val, is_ghost in zip(
            data["freq"], data["log10_value"], data["ghost_mask"]
        ):
            if is_ghost:
                continue
            dominant = (
                (freq <= crossover_freq)
                if noise_type == "tma"
                else (freq > crossover_freq)
            )
            width = prior_width_dominant if dominant else prior_width_subdominant
            lower.append(log_val - width / 2.0)
            upper.append(log_val + width / 2.0)
            x0_vals.append(log_val)
    return (np.array(lower), np.array(upper)), np.array(x0_vals)


def build_priors(
    knots,
    crossover_freq=5e-3,
    prior_width_dominant=4.0,
    prior_width_subdominant=4.0,
):
    """WILL NEED REFACTOR LATER TO WORK WITH GENERIC SAMPLER

    .. note::
        Requires the ``eryn`` package.

    Build frequency-dependent uniform priors for the fitted spline knots.

    Below the crossover frequency TMA noise dominates, so TMA knots get the
    wider (dominant) prior there and OMS knots get the narrower (subdominant)
    prior — and vice versa above the crossover.

    Parameters
    ----------
    knots : dict
        Output of :func:`~lisa_noise.modelled.knots.build_knots`,
        with ``'tma'`` and ``'oms'`` sub-dicts each containing ``'freq'``,
        ``'log10_value'``, and ``'ghost_mask'``.
    crossover_freq : float, optional
        Frequency (Hz) below which TMA dominates.  Default 5 mHz.
    prior_width_dominant : float, optional
        Full width (log₁₀ decades) for knots in their dominant region.
        Default 4.0.
    prior_width_subdominant : float, optional
        Full width for knots in their subdominant region.  Default 4.0.

    Returns
    -------
    priors : eryn.prior.ProbDistContainer
    ndim : int
        Total number of fitted parameters.
    """
    priors_dict = {}
    param_idx = 0
    from eryn.prior import ProbDistContainer, uniform_dist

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
        priors_dict[param_idx] = uniform_dist(log_val - width / 2, log_val + width / 2)
        param_idx += 1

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
        priors_dict[param_idx] = uniform_dist(log_val - width / 2, log_val + width / 2)
        param_idx += 1

    return ProbDistContainer(priors_dict), param_idx
