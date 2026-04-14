# Licensed under an apache style license -- see LICENSE.md

import numpy as np


def log_likelihood(
    frequency_array,
    data,
    parameters,
    model,
    N,
    delta_t,
    mask=None,
    xp=np,
    **kwargs,
):
    """Whittle log-likelihood for frequency-domain noise data. This function
    computes the log-likelihood for Gaussian noise in the frequency domain
    using the Whittle approximation.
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
