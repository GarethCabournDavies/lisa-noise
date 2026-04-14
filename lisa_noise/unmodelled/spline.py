# Licensed under an apache style license -- see LICENSE.md

import numpy as np
from scipy.interpolate import interp1d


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
