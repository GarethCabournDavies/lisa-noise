# Licensed under an apache style license -- see LICENSE.md

import numpy as np


def log_likelihood(
    frequency_array,
    data,
    parameters,
    model,
    N,
    delta_t,
    minimum=1e-4,
    maximum=1e-1,
    log=False,
    **kwargs,
):
    """Whittle log-likelihood for frequency-domain noise data. This function
    computes the log-likelihood for Gaussian noise in the frequency domain
    using the Whittle approximation.
    """
    bounds = (frequency_array > minimum) * (frequency_array < maximum)
    data = data[bounds]
    PSD_prop = model(frequency_array, parameters)
    PSD_prop = PSD_prop[bounds]

    # Log of PSD normalization term (summed over all frequencies)
    if log:
        _real_data = np.real(data)
        coeff = delta_t * (1 / N)
        first_term = -1 * np.sum(PSD_prop - np.log(delta_t))
        second_term = -2 * coeff * np.sum(np.exp(2 * _real_data - PSD_prop))
        constant_0_nonlog_term = (
            -1 * coeff * np.sum(np.exp(2 * _real_data[0] - PSD_prop[0]))
        )
        constant_0_log_term = -0.5 * (PSD_prop[0] - np.log(delta_t))
        constant_neg1_nonlog_term = (
            -1 * coeff * np.sum(np.exp(2 * _real_data[-1] - PSD_prop[-1]))
        )
        constant_neg1_log_term = -0.5 * (PSD_prop[-1] - np.log(delta_t))
    else:
        first_term = -np.sum(np.log(PSD_prop / delta_t))
        second_term = -2 * delta_t * np.sum(np.abs(data) ** 2 / (N * PSD_prop))
        constant_0_nonlog_term = (
            -1 * delta_t * np.sum(np.abs(data[0]) ** 2 / (N * PSD_prop[0]))
        )
        constant_0_log_term = -0.5 * np.log(PSD_prop[0] / delta_t)
        constant_neg1_nonlog_term = (
            -1 * delta_t * np.sum(np.abs(data[-1]) ** 2 / (N * PSD_prop[-1]))
        )
        constant_neg1_log_term = -0.5 * np.log(PSD_prop[-1] / delta_t)

    logl = (
        first_term
        + second_term
        + constant_0_log_term
        + constant_neg1_log_term
        + constant_0_nonlog_term
        + constant_neg1_nonlog_term
    )
    if np.isnan(logl):
        return -1e300
    elif np.isinf(logl):
        return -1e300
    return np.real(logl)
