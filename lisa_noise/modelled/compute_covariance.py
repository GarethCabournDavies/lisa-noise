# Licensed under an apache style license -- see LICENSE.md

"""
TDI-2 XYZ noise covariance model.

``XYZNoiseModel`` precomputes the TDI mixing matrix and spline basis matrices
once at init. ``__call__(params)`` performs only matmuls and elementwise ops —
compatible with numpy and JAX jit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT
from scipy.interpolate import interp1d

from pytdi.michelson import X2_ETA, Y2_ETA, Z2_ETA
from segwo.cov import construct_mixing_from_pytdi

from lisa_noise.spline import eval_spline_from_basis, spline_basis

# Fixed TDI-2 XYZ configuration — segwo link order [12, 23, 31, 13, 32, 21]
_MEASUREMENTS = ["eta_12", "eta_23", "eta_31", "eta_13", "eta_32", "eta_21"]
_TDI_COMBINATIONS = [X2_ETA, Y2_ETA, Z2_ETA]


def _interpolate_ltts(data: dict, t0: float) -> np.ndarray:
    """Interpolate light travel times from data at epoch t0.

    Parameters
    ----------
    data : dict
        Output of ``read_mojito_data``.
    t0 : float
        Epoch in TCB seconds.

    Returns
    -------
    ltts : (1, 6) array
        Light travel times in segwo link order [12, 23, 31, 13, 32, 21].
    """
    ltt_times = data["ltt_times"]
    ltts = np.array(
        [
            interp1d(
                ltt_times,
                data["ltts"][key],
                kind="linear",
                bounds_error=False,
                fill_value="extrapolate",
            )(t0)
            for key in ["12", "23", "31", "13", "32", "21"]
        ]
    )
    return ltts[np.newaxis, :]  # (1, 6)


def _eta_psd(freq, S_tma, S_oms):
    """Convert TMA and OMS PSDs to per-link eta fractional-frequency PSD.

    Both noise sources enter η_ij as equivalent displacement. The Doppler
    conversion ``(2πf/c)²`` maps total displacement PSD to fractional-frequency
    units.

    Parameters
    ----------
    freq : (Nf,) array
    S_tma : (Nf,) array
        Test-mass acceleration PSD, m²/s⁴/Hz.
    S_oms : (Nf,) array
        OMS displacement PSD, m²/Hz.

    Returns
    -------
    S_eta : (Nf,) array
        Single-link eta PSD, 1/Hz.
    """
    two_pi_f = 2 * np.pi * freq
    S_x_tm = S_tma / two_pi_f**4  # acceleration → displacement
    return (S_x_tm + S_oms) * (two_pi_f / SPEED_OF_LIGHT) ** 2


class TDI2NoiseModel:
    """TDI-2 XYZ noise covariance model, array-backend agnostic.

    Precomputes at init:

    - Light travel times interpolated from ``data`` at epoch ``t0``
    - TDI mixing matrix ``M`` via segwo, shape ``(Nf, 3, 6)``
    - Spline basis matrices ``B_free`` and fixed ghost offsets ``b_ghost``
      for both TMA and OMS

    ``__call__(params)`` is a pure sequence of matmuls and elementwise ops,
    compatible with numpy and JAX jit.

    Parameters
    ----------
    freq : (Nf,) array
        Frequency grid in Hz.
    data : dict
        Output of ``read_mojito_data``.
    knots : dict
        Output of :func:`~lisa_noise.modelled.knots.build_knots`.
    t0 : float, optional
        Epoch in TCB seconds at which to evaluate the LTTs. Defaults to
        ``data["t_tdi"][0]``.
    xp : module, optional
        Array backend, e.g. ``numpy`` or ``jax.numpy``. Default ``numpy``.

    Examples
    --------
    >>> knots = build_knots(freq)
    >>> model = XYZNoiseModel(freq, data, knots)
    >>> C_xyz = model(params)  # (Nf, 3, 3)
    """

    def __init__(
        self,
        freq: np.ndarray,
        data: dict,
        knots: dict,
        t0: float | None = None,
        xp: Any = np,
    ) -> None:
        self._xp = xp
        self._freq = xp.asarray(freq)

        # Mixing matrix — built with numpy via segwo, stored as xp array
        if t0 is None:
            t0 = float(data["t_tdi"][0])
        ltts = _interpolate_ltts(data, t0)
        M_np = construct_mixing_from_pytdi(freq, _MEASUREMENTS, _TDI_COMBINATIONS, ltts)
        self._M = xp.asarray(M_np[0])  # (Nf, 3, 6)

        # TMA spline basis — scipy at init, stored as xp for MCMC
        tma = knots["tma"]
        B_tma = spline_basis(tma["freq"], freq)  # (Nf, N_knots_tma)
        self._B_free_tma = xp.asarray(B_tma[:, ~tma["ghost_mask"]])
        self._b_ghost_tma = xp.asarray(
            B_tma[:, tma["ghost_mask"]] @ tma["log10_value"][tma["ghost_mask"]]
        )
        self._n_free_tma = int(np.sum(~tma["ghost_mask"]))

        # OMS spline basis
        oms = knots["oms"]
        B_oms = spline_basis(oms["freq"], freq)  # (Nf, N_knots_oms)
        self._B_free_oms = xp.asarray(B_oms[:, ~oms["ghost_mask"]])
        self._b_ghost_oms = xp.asarray(
            B_oms[:, oms["ghost_mask"]] @ oms["log10_value"][oms["ghost_mask"]]
        )

    def __call__(self, params: Any) -> Any:
        """Compute the XYZ noise covariance matrix.

        Parameters
        ----------
        params : (n_free_tma + n_free_oms,) array
            log10 PSD values at the free (non-ghost) TMA knots, then OMS knots.

        Returns
        -------
        C_XYZ : (Nf, 3, 3) complex array
            XYZ noise covariance. Diagonal entries are auto-PSDs of X, Y, Z;
            off-diagonal entries are CSDs.
        """
        xp = self._xp
        n = self._n_free_tma

        log10_S_tma = eval_spline_from_basis(
            self._B_free_tma, self._b_ghost_tma, params[:n]
        )
        log10_S_oms = eval_spline_from_basis(
            self._B_free_oms, self._b_ghost_oms, params[n:]
        )

        S_tma = 10.0**log10_S_tma
        S_oms = 10.0**log10_S_oms

        # Per-link eta PSD, same for all 6 links (equal noise assumption)
        S_eta = _eta_psd(self._freq, S_tma, S_oms)  # (Nf,)
        link_psds = xp.stack([S_eta] * 6, axis=-1)  # (Nf, 6)

        # Project through mixing matrix: C = M diag(link_psds) M†
        return xp.einsum("fij,fj,fkj->fik", self._M, link_psds, xp.conj(self._M))
