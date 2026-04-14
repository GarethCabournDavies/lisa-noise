# Licensed under an apache style license -- see LICENSE.md

import numpy as np
from scipy.interpolate import interp1d


def knots(
    minimum, maximum, n_knots, ghost_knots=None, log_knots=True,
    ghost_minimum=None, ghost_maximum=None
):
    """Add functionality to return equally spaced knots in either log or
    linear spaces. By default, n_knots are placed between the specified
    minimum and maximum values, ghost_knots/2 are placed between ghost_minimum
    and minimum, and ghost_knots/2 are placed between maximum and ghost_maximum.

    Parameters
    ----------
    minimum: float
        minimum value to start real knot placement
    maximum: float
        maximum value to end real knot placement
    n_knots: int
        number of knots to use for the real knot placement
    ghost_knots: int, optional
        number of ghost knots to place
    ghost_minimum: float, optional
        minimum value to start the ghost knot placement. If None, minimum / 10
        is used. Default None
    ghost_maximum: float, optional
        maximum value to start the ghost knot placement. If None, maximum * 10
        is used. Default None
    log_knots: Bool, optional
        if True, space the knots evenly in log space
    """
    if ghost_minimum is None:
        ghost_minimum = minimum / 10
    if ghost_maximum is None:
        ghost_maximum = maximum * 10

    _func = np.geomspace if log_knots is not None else np.linspace
    if ghost_knots is not None:
        ghost_n = int(ghost_knots / 2)
        _prior = _func(ghost_minimum, minimum, ghost_n, endpoint=False)
        _post = _func(ghost_maximum, maximum, ghost_n, endpoint=False)[::-1]
    else:
        _prior = np.array([])
        _post = np.array([])

    main = _func(minimum, maximum, n_knots)
    return np.concatenate((_prior, main, _post))


def spline(frequency_array, data, knots, bounds=None, kind="cubic", **kwargs):
    """Evaluate a spline that fits the provided data. By default a cubic spline
    is used.
    
    Parameters
    ----------
    frequency_array: np.ndarray
        array of frequencies to evaluate the spline
    data: np.ndarray
        data to interpolate
    knots: np.ndarray
        knot locations for the spline
    bounds: np.ndarray, optional
        frequency bounds to evaluate the interpolant. Default None
    kind: str, optional
        spline type to use. Must be an option for the
        `scipy.interpolate.interp1d` function. Default 'cubic'
    kwargs: dict, optional
        all kwargs passed to the `scipy.interpolate.interp1d` function
    """
    data = np.asarray(data)
    if bounds is None:
        bounds = np.ones_like(frequency_array, dtype=bool)
    try:
        cs = interp1d(knots, data, kind=kind, **kwargs)
    except  Exception as e:
        raise ValueError("Unknown interpolation kind: %s" % (e))
    return cs(frequency_array[bounds])
