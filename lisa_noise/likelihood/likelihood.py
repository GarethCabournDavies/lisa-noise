# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
from typing import Any, Callable, Optional
import numpy as np
from lisa_noise.linalg import _inverse_and_logdet_3x3
# Array-agnostic type alias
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
) -> Array:
    """Multivariate Whittle log-likelihood for LISA XYZ frequency-domain data.

    Parameters
    ----------
    frequency_array : Array
        Frequencies passed to ``model``, shape (N_f,).
    data : Array
        Complex frequency-domain XYZ data, shape (N_f, 3).
    parameters : dict
        Model parameters passed to ``model``.
    model : Callable[[Array, dict], Array]
        Returns the one-sided CSD matrix as ``model(frequency_array,
        parameters)``, shape (N_f, 3, 3).
    N : int
        Number of time-domain samples used to produce ``data``.
    delta_t : float
        Time-domain sampling interval in seconds.
    mask : Array of bool, optional
        Boolean mask of shape (N_f,). Only True bins are included.
    xp : module, optional
        Array module (numpy or jax.numpy). Defaults to numpy.

    Returns
    -------
    Array
        Scalar log-likelihood value. Returns -1e300 if NaN or Inf.
    """
    cov = model(frequency_array, parameters)
    return _log_likelihood_from_cov(data, cov, N, delta_t, mask, xp)


def _log_likelihood_from_cov(
    data: Array,
    cov: Array,
    N: int,
    delta_t: float,
    mask: Optional[Array] = None,
    xp: Any = np,
) -> Array:
    """Core Whittle likelihood math on a precomputed covariance.

    Parameters
    ----------
    data : Array
        Complex frequency-domain XYZ data, shape (N_f, 3).
    cov : Array
        One-sided CSD matrix at each frequency, shape (N_f, 3, 3).
    N : int
        Number of time-domain samples used to produce ``data``.
    delta_t : float
        Time-domain sampling interval in seconds.
    mask : Array of bool, optional
        Boolean mask of shape (N_f,). Only True bins are included.
    xp : module, optional
        Array module (numpy or jax.numpy). Defaults to numpy.

    Returns
    -------
    Array
        Scalar log-likelihood value. Returns -1e300 if NaN or Inf.
    """
    cov_norm = cov / delta_t              # effective DFT covariance

    if mask is not None:
        # Substitute excluded bins with identity cov and zero data so masked bins
        # contribute 0 to log_det and quad without changing array shapes (JAX JIT).
        eye = xp.broadcast_to(xp.eye(3, dtype=cov_norm.dtype)[None], cov_norm.shape)
        cov_norm = xp.where(mask[:, None, None], cov_norm, eye)
        data = xp.where(mask[:, None], data, xp.zeros_like(data))

    inv_cov, log_det = _inverse_and_logdet_3x3(cov_norm, xp)

    quad = xp.einsum(
        'fi,fij,fj->f', xp.conj(data), inv_cov, data
    )  # (N_f,)

    # Sum over all bins treating each as a full complex bin
    logl = -xp.sum(log_det) - (2.0 / N) * xp.real(xp.sum(quad))

    fallback = xp.asarray(-1e300, dtype=xp.asarray(logl).dtype)
    logl = xp.where(xp.isnan(logl) | xp.isinf(logl), fallback, logl)
    return xp.real(logl)

