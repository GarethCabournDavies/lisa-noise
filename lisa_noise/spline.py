# Licensed under an apache style license -- see LICENSE.md

import numpy as np
from scipy.interpolate import CubicSpline, interp1d


def knots(
    minimum,
    maximum,
    n_knots,
    ghost_knots=None,
    log_knots=True,
    ghost_minimum=None,
    ghost_maximum=None,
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

    _func = np.geomspace if log_knots else np.linspace
    if ghost_knots is not None:
        ghost_n = int(ghost_knots / 2)
        _prior = _func(ghost_minimum, minimum, ghost_n, endpoint=False)
        _post = _func(ghost_maximum, maximum, ghost_n, endpoint=False)[::-1]
    else:
        _prior = np.array([])
        _post = np.array([])

    main = _func(minimum, maximum, n_knots)
    return np.concatenate((_prior, main, _post))


def eval_spline_from_basis(B_free, b_ghost, params):
    """Evaluate a spline at pre-computed frequencies via the design matrix.

    Equivalent to calling the spline directly with the full knot values but
    performs only a matmul — no scipy calls. Intended for use inside MCMC
    hot loops with any array backend.

    Parameters
    ----------
    B_free : (N_eval, N_free) array
        Basis columns for the free (non-ghost) knots, from
        :func:`spline_basis`.
    b_ghost : (N_eval,) array
        Pre-computed contribution of the fixed ghost knots.
    params : (N_free,) array
        Current knot values (e.g. log10 PSD at the free knots).

    Returns
    -------
    (N_eval,) array
        Spline values at the evaluation frequencies.
    """
    return B_free @ params + b_ghost


def spline_basis(knot_x, eval_x, log=True):
    """Build a cubic spline design matrix.

    Converts spline evaluation into a pure matrix-vector multiply with no
    scipy calls at evaluation time:

        y(eval_x) ≈ B @ y_knots

    Parameters
    ----------
    knot_x : (N_knots,) array
        Knot positions.
    eval_x : (N_eval,) array
        Positions at which to evaluate the spline.
    log : bool, optional
        If True, work in log10 space (both axes). Recommended for quantities
        spanning many decades such as PSDs. Default True.

    Returns
    -------
    B : (N_eval, N_knots) ndarray
        Design matrix. ``B @ y_knots`` gives spline values at ``eval_x``.
    """
    x_k = np.log10(knot_x) if log else np.asarray(knot_x, dtype=float)
    x_e = np.log10(eval_x) if log else np.asarray(eval_x, dtype=float)
    return spline(x_e, np.eye(len(knot_x)), x_k)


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
        if kind == "cubic":
            # Cubic Spline is faster than interp1d so call directly
            cs = CubicSpline(knots, data)
        else:
            cs = interp1d(knots, data, kind=kind, **kwargs)
    except Exception as e:
        raise ValueError("Unknown interpolation kind: %s" % (e))
    return cs(frequency_array[bounds])


def spline_plus_inverse_lorentzian(
    frequency_array,
    data,
    knots,
    n_lorentz,
    kind="cubic",
    min_val=1e-16,
    smoothing_window=5,
    smoothing_poly=2,
    alpha=0.7,
    log=True,
):
    """Evaluate a spline plus a series of inverse lorentzians that fits the
    provided data. By default a cubic spline is used.

    Parameters
    ----------
    frequency_array: np.ndarray
        array of frequencies to evaluate the spline
    data: np.ndarray
        data to interpolate
    knots: np.ndarray
        knot locations for the spline
    n_lorentz: int
        number of lorentzians to include in the fit
    kind: str, optional
        spline type to use. Must be an option for the
        `scipy.interpolate.interp1d` function. Default 'cubic'
    min_val: float, optional
        minimum value for the inverse lorentzian. Default 1e-16
    smoothing_window: int, optional
        The length of the filter window used to smooth the final PSD. Default 5
    smoothing_poly: int, optional
        The order of the polynomial used to smooth the final PSD. Default 2
    alpha: float, optional
        The smoothing used in a sine-squared taper when connecting the
        lorentzians to the base spline
    log: bool, optional
        If True, return the log of the spline plus lorentzian
    """
    from lisa_noise.unmodelled.lorentzian import _lorentzian_shape

    data = np.asarray(data)
    if n_lorentz == 0:
        return spline(frequency_array, data, knots, kind=kind)

    frequency_array = frequency_array
    # Separate spline knots and Lorentzian parameters
    spline_data = data[: -4 * n_lorentz]
    lor_params_flat = data[-4 * n_lorentz :]

    # Reshape parameters for easier handling: [[f0, Q, x_low, x_high], ...]
    lor_params = lor_params_flat.reshape(n_lorentz, 4)
    base = spline(
        frequency_array, spline_data, knots, kind=kind, fill_value="extrapolate"
    )
    processed_mask = np.zeros(frequency_array.shape, dtype=bool)
    x_min_val = frequency_array.min()
    x_max_val = frequency_array.max()

    for i in range(n_lorentz):
        f0, Q, x_low, x_high = lor_params[i]
        if x_high < x_min_val or x_low > x_max_val:
            continue

        region_mask = (frequency_array > x_low) & (frequency_array <= x_high)
        active_mask = region_mask & (~processed_mask)

        if not active_mask.any():
            continue

        baseline = base[active_mask]
        if log:
            baseline = np.exp(baseline)
        denominator = _lorentzian_shape(frequency_array[active_mask], f0, Q)
        depth = baseline - min_val
        dip = depth / denominator

        # Apply a smooth window (Sine-squared taper) to the dip
        width = x_high - x_low
        transition_width = width * alpha / 2.0

        if transition_width > 0:
            x_curr = frequency_array[active_mask]
            window = np.ones_like(x_curr)

            # Rise part (x_low to x_low + transition_width)
            mask_rise = x_curr < (x_low + transition_width)
            if mask_rise.any():
                t = (x_curr[mask_rise] - x_low) / transition_width
                window[mask_rise] = np.sin(0.5 * np.pi * t) ** 2

            # Fall part (x_high - transition_width to x_high)
            mask_fall = x_curr > (x_high - transition_width)
            if mask_fall.any():
                t = (x_high - x_curr[mask_fall]) / transition_width
                window[mask_fall] = np.sin(0.5 * np.pi * t) ** 2

            dip *= window

        # Calculate final linear values and convert back to log
        _append = baseline - dip
        if log:
            _append = np.log(_append)
        base[active_mask] = _append

        # Mark these points as processed
        processed_mask |= active_mask

    if smoothing_window is not None:
        from scipy.signal import savgol_filter

        base = savgol_filter(base, smoothing_window, smoothing_poly)
    return base
