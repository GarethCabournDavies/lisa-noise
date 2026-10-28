# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
from typing import Any, Callable, Optional
import numpy as np
from lisa_noise.linalg import _inverse_and_logdet_3x3, _quad_and_logdet_3x3
from lisa_noise.types import Array


def log_likelihood(
    parameters: Any,
    frequency_array: Array,
    data: Array,
    model: Callable[[Array, Any], Array],
    N: int,
    delta_t: float,
    mask: Optional[Array] = None,
    xp: Any = np,
) -> Array:
    """Multivariate Whittle log-likelihood for LISA XYZ frequency-domain data.

    ``parameters`` is the first argument so that samplers such as eryn can call
    ``log_likelihood(params, *args)`` and pass the remaining fixed arguments via
    ``args=``.

    Parameters
    ----------
    parameters : Any
        Model parameters passed to ``model``.
    frequency_array : Array
        Frequencies passed to ``model``, shape (N_f,).
    data : Array
        Complex frequency-domain XYZ data, shape (N_f, 3).
    model : Callable[[Array, Any], Array]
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
    cov_norm = cov / delta_t  # effective DFT covariance

    if mask is not None:
        # Substitute excluded bins with identity cov and zero data so masked bins
        # contribute 0 to log_det and quad without changing array shapes (JAX JIT).
        eye = xp.broadcast_to(xp.eye(3, dtype=cov_norm.dtype)[None], cov_norm.shape)
        cov_norm = xp.where(mask[:, None, None], cov_norm, eye)
        data = xp.where(mask[:, None], data, xp.zeros_like(data))

    inv_cov, log_det = _inverse_and_logdet_3x3(cov_norm, xp)

    # Two-step quadratic form: d† C⁻¹ d
    #   v = C⁻¹ d  (batch matvec, avoids contracting over two dims at once)
    #   quad = Re(d† v)
    v = xp.einsum("fij,fj->fi", inv_cov, data)  # (N_f, 3)
    quad = xp.real(xp.einsum("fi,fi->f", xp.conj(data), v))  # (N_f,)

    # Sum over all bins treating each as a full complex bin
    logl = -xp.sum(log_det) - (2.0 / N) * xp.real(xp.sum(quad))

    fallback = xp.asarray(-1e300, dtype=xp.asarray(logl).dtype)
    logl = xp.where(xp.isnan(logl) | xp.isinf(logl), fallback, logl)
    return xp.real(logl)


def data_covariance(data: Array, mask: Optional[Array] = None, xp: Any = np) -> Array:
    """Outer product of the data at every bin, ``D[f, i, j] = conj(d[f, i]) d[f, j]``.

    The quadratic form of the Whittle likelihood is ``d† C⁻¹ d = Tr(C⁻¹ D)``,
    so ``D`` can be formed once and reused by every likelihood call
    (:func:`log_likelihood_from_data_cov`). Masked bins are zeroed, so that
    together with the identity covariance substituted there they contribute
    nothing.

    Parameters
    ----------
    data : Array
        Complex frequency-domain XYZ data, shape (N_f, 3).
    mask : Array of bool, optional
        Boolean mask of shape (N_f,). Only True bins are included.
    xp : module, optional
        Array module (numpy or jax.numpy). Defaults to numpy.

    Returns
    -------
    Array
        Hermitian ``D``, shape (N_f, 3, 3).
    """
    D = xp.einsum("fi,fj->fij", xp.conj(data), data)
    if mask is not None:
        D = xp.where(mask[:, None, None], D, xp.zeros_like(D))
    return D


def log_likelihood_from_data_cov(
    parameters: Any,
    frequency_array: Array,
    data_cov: Array,
    model: Callable[[Array, Any], Array],
    N: int,
    delta_t: float,
    mask: Optional[Array] = None,
    xp: Any = np,
) -> Array:
    """The Whittle likelihood of :func:`log_likelihood` from a precomputed ``d d†``.

    Same value as ``log_likelihood(parameters, frequency_array, data, ...)``
    with ``data_cov = data_covariance(data, mask, xp)``, at a lower cost per
    call: the quadratic form is taken directly from the six cofactors of the
    covariance (:func:`lisa_noise.linalg._quad_and_logdet_3x3`) and the data
    never enter the hot path. This is the form the paper's timings refer to.

    Parameters
    ----------
    parameters : Any
        Model parameters passed to ``model``.
    frequency_array : Array
        Frequencies passed to ``model``, shape (N_f,).
    data_cov : Array
        Output of :func:`data_covariance`, shape (N_f, 3, 3), built with the
        same ``mask``.
    model : Callable[[Array, Any], Array]
        Returns the one-sided CSD matrix as ``model(frequency_array,
        parameters)``, shape (N_f, 3, 3).
    N : int
        Number of time-domain samples used to produce the data.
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
    cov_norm = model(frequency_array, parameters) / delta_t
    if mask is not None:
        eye = xp.broadcast_to(xp.eye(3, dtype=cov_norm.dtype)[None], cov_norm.shape)
        cov_norm = xp.where(mask[:, None, None], cov_norm, eye)
    quad, log_det = _quad_and_logdet_3x3(cov_norm, data_cov, xp)
    logl = -xp.sum(log_det) - (2.0 / N) * xp.sum(quad)
    fallback = xp.asarray(-1e300, dtype=xp.asarray(logl).dtype)
    logl = xp.where(xp.isnan(logl) | xp.isinf(logl), fallback, logl)
    return xp.real(logl)
