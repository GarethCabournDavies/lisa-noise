"""
Three-channel Whittle log-likelihood for TDI noise estimation.

Provides :func:`whittle_log_likelihood`, a modular function that takes masked
data FFTs ``(3, N_freq)`` and a masked covariance matrix ``(N_freq, 3, 3)``
and returns the log-likelihood value.  It is agnostic to how those inputs
were produced — any user who can supply them can call it directly.
"""

import numpy as np


def whittle_log_likelihood(data_fft, cov, N, delta_t):
    r"""Whittle log-likelihood for three-channel TDI data.

    .. math::
        \ln\mathcal{L} = -\sum_k \left[
            \ln\det\!\bigl(\tilde{\Sigma}_k\bigr)
          + \frac{1}{2}\,\mathbf{d}_k^\dagger\,
            \tilde{\Sigma}_k^{-1}\,\mathbf{d}_k
        \right]

    where :math:`\tilde{\Sigma}_k = \frac{N}{2\Delta t}\,\Sigma_k` is the
    normalised covariance and :math:`\mathbf{d}_k = [X_k, Y_k, Z_k]^T`.

    Parameters
    ----------
    data_fft : (3, N_freq) complex array
        Masked FFTs of the three TDI channels ``[X, Y, Z]``.
    cov : (N_freq, 3, 3) complex array
        Masked TDI covariance matrix (from
        :meth:`~lisa_noise.modelled.gen_covariance.TDI2NoiseModel.gen_covariance`).
    N : int
        Number of time-domain samples in the original segment.
    delta_t : float
        Time step of the original time series (seconds).

    Returns
    -------
    log_like : float
        Whittle log-likelihood value.
    """
    prefactor = N / (2.0 * delta_t)
    C = cov * prefactor  # (N_freq, 3, 3)

    # Vectorised 3×3 Hermitian inverse and log-determinant
    C_inv = _inv_3x3_hermitian(C)
    log_det = _logdet_3x3_hermitian(C)

    # Quadratic form: sum_k d_k† C_k^{-1} d_k
    # data_fft is (3, N_freq) → d is (N_freq, 3, 1)
    d = data_fft.T[:, :, np.newaxis]          # (N_freq, 3, 1)
    d_H = np.conj(data_fft.T[:, np.newaxis, :])  # (N_freq, 1, 3)
    quad = np.real(np.squeeze(d_H @ C_inv @ d))   # (N_freq,)

    return -np.sum(log_det) - 0.5 * np.sum(quad)


# ── optimised 3×3 Hermitian linear algebra ───────────────────────────────────

def _inv_3x3_hermitian(C):
    """Vectorised inverse of an array of 3×3 Hermitian matrices.

    Parameters
    ----------
    C : (N, 3, 3) complex array

    Returns
    -------
    C_inv : (N, 3, 3) complex array
    """
    a = C[:, 0, 0]; b = C[:, 0, 1]; c = C[:, 0, 2]
    d = C[:, 1, 1]; e = C[:, 1, 2]
    f = C[:, 2, 2]

    # Cofactors
    A = d * f - e * np.conj(e)
    B = c * np.conj(e) - b * f
    Cc = b * np.conj(e) - c * d
    D = a * f - c * np.conj(c)
    E = b * np.conj(c) - a * e
    F = a * d - b * np.conj(b)

    det = np.real(a * A + b * B + c * Cc)

    inv = np.empty_like(C)
    inv[:, 0, 0] = A / det
    inv[:, 0, 1] = B / det
    inv[:, 0, 2] = Cc / det
    inv[:, 1, 0] = np.conj(B) / det
    inv[:, 1, 1] = D / det
    inv[:, 1, 2] = E / det
    inv[:, 2, 0] = np.conj(Cc) / det
    inv[:, 2, 1] = np.conj(E) / det
    inv[:, 2, 2] = F / det

    return inv


def _logdet_3x3_hermitian(C):
    """Vectorised log-determinant of an array of 3×3 Hermitian matrices.

    Parameters
    ----------
    C : (N, 3, 3) complex array

    Returns
    -------
    logdet : (N,) float array
    """
    a = C[:, 0, 0]; b = C[:, 0, 1]; c = C[:, 0, 2]
    d = C[:, 1, 1]; e = C[:, 1, 2]
    f = C[:, 2, 2]

    det = np.real(
        a * (d * f - e * np.conj(e))
        - b * (np.conj(b) * f - e * np.conj(c))
        + c * (np.conj(b) * np.conj(e) - d * np.conj(c))
    )
    return np.log(np.maximum(det, 1e-300))
