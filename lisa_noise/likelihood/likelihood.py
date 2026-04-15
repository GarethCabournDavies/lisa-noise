# Licensed under an apache style license -- see LICENSE.md

from __future__ import annotations
from typing import Any, Callable, Optional
import numpy as np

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

    Calls ``model`` to obtain the cross-spectral density matrix, then evaluates
    the Whittle log-likelihood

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
    if mask is not None:
        data = data[mask]
        cov = cov[mask]

    cov_norm = cov / delta_t              # effective DFT covariance

    inv_cov, log_det = _inverse_and_logdet_3x3(cov_norm, xp)

    quad = xp.einsum(
        'fi,fij,fj->f', xp.conj(data), inv_cov, data
    )  # (N_f,)

    # Sum over all bins treating each as a full complex bin
    logl = -xp.sum(log_det) - (2.0 / N) * xp.real(xp.sum(quad))

    # DC (k=0) and Nyquist (k=-1) are real-valued: add back the half-weight
    logl = logl + 0.5 * log_det[0] + (1.0 / N) * xp.real(quad[0])
    logl = logl + 0.5 * log_det[-1] + (1.0 / N) * xp.real(quad[-1])

    fallback = xp.asarray(-1e300, dtype=xp.asarray(logl).dtype)
    logl = xp.where(xp.isnan(logl) | xp.isinf(logl), fallback, logl)
    return xp.real(logl)


def _inverse_and_logdet_3x3(cov: Array, xp: Any = np) -> tuple[Array, Array]:
    """Analytic inverse and log-determinant of a batch of 3x3 Hermitian matrices.

    Computes the adjugate once and reuses it for both the determinant and
    the inverse, avoiding two separate LU decompositions.

    Parameters
    ----------
    cov : Array
        Batch of Hermitian matrices, shape (N_f, 3, 3).
    xp : module, optional
        Array module (numpy or jax.numpy). Defaults to numpy.

    Returns
    -------
    inv : Array
        Batch of inverse matrices, shape (N_f, 3, 3).
    log_det : Array
        Log-determinants, shape (N_f,).
    """
    C00, C11, C22 = cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2]
    C01, C02, C12 = cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 2]

    # Adjugate elements — shared between determinant and inverse
    adj00 = C11 * C22 - C12 * xp.conj(C12)
    adj01 = -(C01 * C22 - C02 * xp.conj(C12))
    adj02 = C01 * C12 - C02 * C11
    adj11 = C00 * C22 - C02 * xp.conj(C02)
    adj12 = -(C00 * C12 - C02 * xp.conj(C01))
    adj22 = C00 * C11 - C01 * xp.conj(C01)

    det = xp.real(C00 * adj00 + C01 * xp.conj(adj01) + C02 * xp.conj(adj02))
    log_det = xp.log(det)
    inv_det = 1.0 / det

    inv = xp.stack([
        xp.stack([adj00 * inv_det, adj01 * inv_det, adj02 * inv_det], axis=-1),
        xp.stack([xp.conj(adj01) * inv_det, adj11 * inv_det, adj12 * inv_det], axis=-1),
        xp.stack([xp.conj(adj02) * inv_det, xp.conj(adj12) * inv_det, adj22 * inv_det], axis=-1),
    ], axis=-2)

    return inv, log_det