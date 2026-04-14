# Licensed under an apache style license -- see LICENSE.md

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np

# Array-agnostic type alias — works with numpy, JAX, or any compatible backend
Array = Any


def log_likelihood(
    frequency_array: Array,
    data: Array,
    parameters: dict,
    model: Callable[[Array, dict], Array],
    N: int,
    delta_t: float,
    mask: Optional[Array] = None,
    xp: Any = np,
    **kwargs,
) -> Array:
    """Whittle log-likelihood for frequency-domain noise data.

    Computes the log-likelihood for Gaussian noise in the frequency domain
    using the Whittle approximation.

    Parameters
    ----------
    frequency_array : Array
        Array of frequencies at which the data and model are evaluated.
    data : Array
        Frequency-domain data, may be real or complex.
    parameters : dict
        Dictionary of model parameters passed to ``model``.
    model : Callable[[Array, dict], Array]
        Function returning the PSD given ``frequency_array`` and ``parameters``.
    N : int
        Number of time-domain samples used to produce ``data``.
    delta_t : float
        Time-domain sample spacing in seconds.
    mask : Array of bool, optional
        Boolean array of the same shape as ``frequency_array``. Only
        frequencies where ``mask`` is True are included in the likelihood.
        If None, all frequencies are used.
    xp : module, optional
        Array module to use (e.g. ``numpy`` or ``jax.numpy``). Defaults to
        ``numpy``. Pass the appropriate module when using a non-numpy backend
        to avoid per-call detection overhead.

    Returns
    -------
    Array
        Scalar log-likelihood value. Returns a large negative value (-1e300)
        if the result is NaN or infinite.
    """
    PSD_prop = model(frequency_array, parameters)

    if mask is not None:
        d = data[mask]
        PSD_prop = PSD_prop[mask]
    else:
        d = data

    first_term = -xp.sum(xp.log(PSD_prop / delta_t))
    second_term = -2 * delta_t * xp.sum(xp.abs(d) ** 2 / (N * PSD_prop))
    constant_0_nonlog_term = -delta_t * xp.abs(d[0]) ** 2 / (N * PSD_prop[0])
    constant_0_log_term = -0.5 * xp.log(PSD_prop[0] / delta_t)
    constant_neg1_nonlog_term = -delta_t * xp.abs(d[-1]) ** 2 / (N * PSD_prop[-1])
    constant_neg1_log_term = -0.5 * xp.log(PSD_prop[-1] / delta_t)

    logl = (
        first_term
        + second_term
        + constant_0_log_term
        + constant_neg1_log_term
        + constant_0_nonlog_term
        + constant_neg1_nonlog_term
    )

    fallback = xp.asarray(-1e300, dtype=xp.asarray(logl).dtype)
    logl = xp.where(xp.isnan(logl) | xp.isinf(logl), fallback, logl)
    return xp.real(logl)
