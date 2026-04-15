"""
Build TDI-2 noise covariance matrices via segwo.

The noise chain is:

    S_tma(f) [m²/s⁴/Hz], S_oms(f) [m²/Hz]
        → per-link η_ij fractional-frequency PSD  (6×6 diagonal covariance)
        → TDI-2 mixing matrix M(f)  (from pytdi X2_ETA/Y2_ETA/Z2_ETA with
                                     LTTs interpolated from the orbit file)
        → C_XYZ(f) = M(f) @ C_η(f) @ M†(f)   shape (N_freq, 3, 3)

For parameter inference, use :class:`TDI2NoiseModel` which pre-computes M once
at a fixed epoch and accepts PSD arrays directly at evaluation time.
"""

import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT
from scipy.interpolate import interp1d

from segwo.cov import (
    construct_covariance_from_psds,
    construct_mixing_from_pytdi,
    project_covariance,
)
from pytdi.michelson import X2_ETA, Y2_ETA, Z2_ETA

# Ordered list of η intermediary variables as expected by segwo.
# segwo link ordering: [12, 23, 31, 13, 32, 21]
_ETA_MEASUREMENTS = ["eta_12", "eta_23", "eta_31", "eta_13", "eta_32", "eta_21"]

# Default instrument configuration matching main_mojito.py
DEFAULT_INSTRU_CFG = {
    "testmass_asds": 3.0e-15,         # m/s²/√Hz
    "testmass_fknees": 0.4e-3,        # Hz
    "testmass_fbreak": 8e-3,          # Hz
    "oms_sci_carrier_asds": 15.0e-12, # m/√Hz
    "oms_fknees": 2e-3,               # Hz
}


def _interpolate_ltts(data: dict, t0: float) -> np.ndarray:
    """Interpolate LTTs from data at t0, returning shape ``(1, 6)`` in segwo link order."""
    ltt_times = data["ltt_times"]
    ltts = np.array([
        interp1d(ltt_times, data["ltts"][key], kind="linear",
                 bounds_error=False, fill_value="extrapolate")(t0)
        for key in ["12", "23", "31", "13", "32", "21"]
    ])
    return ltts[np.newaxis, :]  # (1, 6)


def _eta_psd(freq: np.ndarray, S_tma: np.ndarray, S_oms: np.ndarray) -> np.ndarray:
    """Convert physical noise PSDs to η fractional-frequency PSD.

    Both noise sources enter η_ij as equivalent displacement at the optical
    bench.  The Doppler conversion ``(2πf/c)²`` then maps the total
    displacement PSD to fractional-frequency units.

    Parameters
    ----------
    freq : (N_freq,) array
        Frequencies in Hz.
    S_tma : (N_freq,) array
        Test-mass acceleration PSD, m²/s⁴/Hz.
    S_oms : (N_freq,) array
        OMS displacement PSD, m²/Hz.

    Returns
    -------
    S_eta : (N_freq,) array
        Single-link η noise PSD, 1/Hz (fractional-frequency squared per Hz).

    Notes
    -----
    Step 1 — convert TMA acceleration to equivalent displacement:

    .. math::
        S_x^{\\mathrm{TMA}}(f) = \\frac{S_{\\mathrm{tma}}}{(2\\pi f)^4}

    Step 2 — apply Doppler conversion to the total displacement:

    .. math::
        S_\\eta = \\left(S_x^{\\mathrm{TMA}} + S_{\\mathrm{oms}}\\right)
                  \\left(\\frac{2\\pi f}{c}\\right)^2

    At low frequencies ``S_η ∝ f⁻²`` (TMA dominated), so the TDI-2 response
    ``|M_X|² ∝ f²`` cancels it, leaving a white noise floor at low f.
    """
    two_pi_f = 2 * np.pi * freq
    S_x_tm = S_tma / two_pi_f**4          # acceleration → displacement
    return (S_x_tm + S_oms) * (two_pi_f / SPEED_OF_LIGHT) ** 2  # displacement → fractional freq


def psds_from_cfg(freq: np.ndarray, instru_cfg: dict | None = None) -> tuple:
    """Evaluate parametric TMA and OMS noise PSDs from instrument config.

    Useful for initialising spline knots or diagnostic plots. For MCMC
    parameter inference, evaluate your splines and call
    :meth:`TDI2NoiseModel.covariance` directly.

    Parameters
    ----------
    freq : (N_freq,) array
        Frequencies in Hz.
    instru_cfg : dict, optional
        Overrides for ``DEFAULT_INSTRU_CFG``.

    Returns
    -------
    S_tma : (N_freq,) array
        Test-mass acceleration PSD, m²/s⁴/Hz.
    S_oms : (N_freq,) array
        OMS displacement PSD, m²/Hz.
    """
    cfg = {**DEFAULT_INSTRU_CFG, **(instru_cfg or {})}

    S_tma = (
        cfg["testmass_asds"] ** 2
        * (1 + (cfg["testmass_fknees"] / freq) ** 2)
        * (1 + (freq / cfg["testmass_fbreak"]) ** 4)
    )
    S_oms = cfg["oms_sci_carrier_asds"] ** 2 * (1 + (cfg["oms_fknees"] / freq) ** 4)
    return S_tma, S_oms


class TDI2NoiseModel:
    """TDI-2 noise covariance model with the mixing matrix pre-computed at epoch t0.

    Building the frequency-dependent mixing matrix M(f) from the orbit LTTs is
    expensive. This class computes M once on construction so that covariance
    matrices for many different PSD realisations (e.g. MCMC samples) can be
    evaluated cheaply by calling :meth:`covariance`.

    Parameters
    ----------
    freq : (N_freq,) array
        Frequency array in Hz.
    data : dict
        Output of ``read_mojito_data``.
    t0 : float, optional
        Epoch in TCB seconds at which to evaluate the LTTs. Defaults to
        ``data['t_tdi'][0]``.

    Examples
    --------
    Pre-compute once, then call many times during inference:

    >>> model = TDI2NoiseModel(freq, data)
    >>> # Inside likelihood — S_tma and S_oms come from spline evaluation:
    >>> cov = model.gen_covariance(S_tma, S_oms)   # shape (N_freq, 3, 3)
    """

    def __init__(self, freq: np.ndarray, data: dict, t0: float | None = None):
        if t0 is None:
            t0 = float(data["t_tdi"][0])
        self.freq = freq
        ltts = _interpolate_ltts(data, t0)
        M = construct_mixing_from_pytdi(
            f=freq,
            measurements=_ETA_MEASUREMENTS,
            tdi_combinations=[X2_ETA, Y2_ETA, Z2_ETA],
            ltts=ltts,
        )
        self._M = M[0]  # (N_freq, 3, 6) — drop single time dimension

    def gen_covariance(self, S_tma: np.ndarray, S_oms: np.ndarray) -> np.ndarray:
        """Build C_XYZ from physical noise PSD arrays.

        Parameters
        ----------
        S_tma : (N_freq,) array
            Test-mass acceleration PSD, m²/s⁴/Hz.
        S_oms : (N_freq,) array
            OMS displacement PSD, m²/Hz.

        Returns
        -------
        C_XYZ : (N_freq, 3, 3) complex array
            TDI-2 noise covariance in [X, Y, Z] channel order.
        """
        S_eta = _eta_psd(self.freq, S_tma, S_oms)
        C_eta = construct_covariance_from_psds([S_eta] * 6)
        return project_covariance(C_eta, self._M)

# ── optimised 3×3 Hermitian linear algebra ───────────────────────────────────

def _inv_3x3_hermitian(C):
    """Vectorised inverse of an array of 3×3 Hermitian matrices.

    Uses ``C⁻¹ = adj(C) / det(C)`` with the analytical adjugate for
    a Hermitian matrix ``[[a, b, c], [b*, d, e], [c*, e*, f]]``.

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

    # Adjugate elements
    adj00 = d * f - e * np.conj(e)
    adj01 = -(b * f - c * np.conj(e))
    adj02 = b * e - c * d
    adj11 = a * f - c * np.conj(c)
    adj12 = -(a * e - c * np.conj(b))
    adj22 = a * d - b * np.conj(b)

    det = np.real(
        a * (d * f - e * np.conj(e))
        - b * (np.conj(b) * f - e * np.conj(c))
        + c * (np.conj(b) * np.conj(e) - d * np.conj(c))
    )

    inv_det = 1.0 / det
    inv = np.empty_like(C)
    inv[:, 0, 0] = adj00 * inv_det
    inv[:, 0, 1] = adj01 * inv_det
    inv[:, 0, 2] = adj02 * inv_det
    inv[:, 1, 0] = np.conj(adj01) * inv_det
    inv[:, 1, 1] = adj11 * inv_det
    inv[:, 1, 2] = adj12 * inv_det
    inv[:, 2, 0] = np.conj(adj02) * inv_det
    inv[:, 2, 1] = np.conj(adj12) * inv_det
    inv[:, 2, 2] = adj22 * inv_det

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