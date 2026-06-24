# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT
from scipy.interpolate import interp1d

from pytdi.michelson import X2_ETA, Y2_ETA, Z2_ETA
from segwo.cov import construct_mixing_from_pytdi

from lisa_noise.spline import eval_spline_from_basis, spline_basis

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult

_LOG10 = math.log(10.0)  # precomputed scalar, avoids repeated math.log calls

# Fixed TDI-2 XYZ configuration — segwo link order [12, 23, 31, 13, 32, 21]
_MEASUREMENTS = ["eta_12", "eta_23", "eta_31", "eta_13", "eta_32", "eta_21"]
_TDI_COMBINATIONS = [X2_ETA, Y2_ETA, Z2_ETA]
_LTT_KEYS = ["12", "23", "31", "13", "32", "21"]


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


class TDI2NoiseModel:
    """TDI-2 XYZ noise covariance model, array-backend agnostic.

    Precomputes at init:

    - Light travel times interpolated from ``data`` at epoch ``t0``
    - TDI mixing matrix ``M`` via segwo, shape ``(Nf, 3, 6)``
    - Frozen covariance kernels ``_tma_kernel`` and ``_oms_kernel``,
      shape ``(Nf, 3, 3)``, that encode all geometry including TMA
      cross-correlations between opposite arms
    - Spline basis matrices ``B_free`` and fixed ghost offsets ``b_ghost``
      for both TMA and OMS

    ``__call__(params)`` performs two elementwise broadcasts and a matmul
    for the spline — compatible with numpy and JAX jit.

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
        self._M = xp.asarray(M_np[0])  # (Nf, 3, 6)  — kept for reference

        # ── Frozen covariance kernels ───────────────────────────────────────────
        #
        # The full link-level covariance Σ_eta has a fixed structure:
        #
        #   Σ_eta[ij, ij] = 2·S_tma_frac + S_oms_frac          (diagonal, same for all 6)
        #   Σ_eta[ij, ji] = S_tma_frac · φ_ij(f)               (opposite-arm pairs)
        #
        # where φ_ij(f) = exp(iωL_ji) + exp(-iωL_ij) depends only on the frozen LTTs.
        #
        # Projecting through the mixing matrix C = M Σ_eta M† gives:
        #
        #   C[f] = S_tma_frac[f] · K_tma[f]  +  S_oms_frac[f] · K_oms[f]
        #
        # where:
        #   K_oms[f]  = M[f] M†[f]                                      (Nf, 3, 3)
        #   K_tma[f]  = 2·K_oms[f] + Σ_p (φ_p[f]·O_p[f] + c.c.)       (Nf, 3, 3)
        #   O_p[f,a,b] = M[f,a,i_p] · M*[f,b,j_p]
        #
        # Both kernels are computed once at init; __call__ reduces to two
        # elementwise broadcasts (real × complex).
        #
        # Link order: [eta_12(0), eta_23(1), eta_31(2), eta_13(3), eta_32(4), eta_21(5)]
        # Opposite-arm pairs (i_idx, j_idx):
        #   eta_12(0) ↔ eta_21(5),  eta_23(1) ↔ eta_32(4),  eta_31(2) ↔ eta_13(3)
        ltts_flat = ltts[0]  # (6,)
        # Evaluated light travel times at t0, segwo link order [12,23,31,13,32,21].
        # Stored as numpy so it can be persisted to the output file for later
        # covariance reconstruction.
        self.ltts = np.asarray(ltts_flat)
        omega_np = 2 * np.pi * freq  # (Nf,)
        M_np_0 = M_np[0]  # (Nf, 3, 6)

        K_oms_np = np.einsum("fij,fkj->fik", M_np_0, np.conj(M_np_0))  # (Nf, 3, 3)

        cross_pairs = [(0, 5), (1, 4), (2, 3)]
        cross_sum = np.zeros_like(K_oms_np)
        for i_idx, j_idx in cross_pairs:
            phi = np.exp(1j * omega_np * ltts_flat[j_idx]) + np.exp(
                -1j * omega_np * ltts_flat[i_idx]
            )
            outer = np.einsum(
                "fa,fb->fab", M_np_0[:, :, i_idx], np.conj(M_np_0[:, :, j_idx])
            )
            cross_sum += phi[:, np.newaxis, np.newaxis] * outer
            cross_sum += np.conj(phi[:, np.newaxis, np.newaxis]) * np.conj(
                outer
            ).swapaxes(-1, -2)

        # _oms_kernel = M M†                shape (Nf, 3, 3) complex
        # _tma_kernel = 2 M M† + cross_sum  shape (Nf, 3, 3) complex
        self._oms_kernel = xp.asarray(K_oms_np)
        self._tma_kernel = xp.asarray(2.0 * K_oms_np + cross_sum)

        # Frequency-conversion scalars (fixed for entire run).
        #   S_tma_frac = S_tma * _tma_conv   (acceleration → fractional frequency)
        #   S_oms_frac = S_oms * _oms_conv   (displacement → fractional frequency)
        self._tma_conv = xp.asarray(1.0 / (omega_np**2 * SPEED_OF_LIGHT**2))
        self._oms_conv = xp.asarray((omega_np / SPEED_OF_LIGHT) ** 2)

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

    def __call__(self, freq_array: Any, params: Any) -> Any:
        """Compute the XYZ noise covariance matrix.

        Parameters
        ----------
        freq_array : ignored
            Accepted for compatibility with the ``model(freq_array, parameters)``
            interface expected by :func:`~lisa_noise.likelihood.log_likelihood`.
            The frequency grid is fixed at construction time and not re-evaluated.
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

        # exp(ln10 * x) uses the vectorised exp kernel; faster than 10**x
        S_tma = xp.exp(_LOG10 * log10_S_tma)
        S_oms = xp.exp(_LOG10 * log10_S_oms)

        # Convert to fractional-frequency units (real × real = real)
        S_tma_frac = S_tma * self._tma_conv  # (Nf,) real
        S_oms_frac = S_oms * self._oms_conv  # (Nf,) real

        # Two frozen kernels — all geometry precomputed at init.
        #   C[f] = S_tma_frac[f] · K_tma[f] + S_oms_frac[f] · K_oms[f]
        return (
            S_tma_frac[:, xp.newaxis, xp.newaxis] * self._tma_kernel
            + S_oms_frac[:, xp.newaxis, xp.newaxis] * self._oms_kernel
        )


def model_from_result(
    result: PipelineResult, frequency: np.ndarray
) -> TDI2NoiseModel:
    """Rebuild the :class:`TDI2NoiseModel` from a stored modelled result.

    Reconstructs the spline knots (ghost values from the stored knot values) and
    the LTT geometry. The returned model can be evaluated on any parameter vector
    ordered as ``result.param_names`` — call it once for the best-fit ``mle`` or
    repeatedly across posterior samples without rebuilding the (expensive) mixing
    geometry each time.

    Parameters
    ----------
    result : PipelineResult
        A ``modelled`` result read back from disk.
    frequency : (Nf,) ndarray
        Frequency grid in Hz.

    Returns
    -------
    TDI2NoiseModel
        Model bound to ``frequency``; evaluate with ``model(frequency, params)``.
    """
    frequency = np.asarray(frequency)
    knot_data = result.extras["knots"]
    knots = {
        "tma": {
            "freq": np.asarray(knot_data["tma_freq"]),
            "log10_value": np.asarray(knot_data["tma_log10_value"]),
            "ghost_mask": np.asarray(knot_data["tma_ghost_mask"]).astype(bool),
        },
        "oms": {
            "freq": np.asarray(knot_data["oms_freq"]),
            "log10_value": np.asarray(knot_data["oms_log10_value"]),
            "ghost_mask": np.asarray(knot_data["oms_ghost_mask"]).astype(bool),
        },
    }

    # Wrap the stored (constant-in-time) LTT scalars in a minimal metadata dict.
    # _interpolate_ltts needs >= 2 points; duplicating the value at two bracketing
    # times gives a constant interpolant returning the stored scalar at t0.
    t0 = float(result.geometry["t0"])
    ltts = np.asarray(result.geometry["ltts"])
    data = {
        "ltt_times": np.array([t0 - 1.0, t0 + 1.0]),
        "ltts": {k: np.array([v, v]) for k, v in zip(_LTT_KEYS, ltts)},
    }

    return TDI2NoiseModel(frequency, data, knots, t0=t0)


def covariance_from_result(result: PipelineResult, frequency: np.ndarray) -> np.ndarray:
    """Rebuild the TDI-2 XYZ covariance from a stored modelled result.

    Reconstructs the spline knots (free values from the best-fit ``mle``, ghost
    values from the stored knot values) and the LTT geometry, then evaluates
    :class:`TDI2NoiseModel` on ``frequency``.

    Parameters
    ----------
    result : PipelineResult
        A ``modelled`` result read back from disk.
    frequency : (Nf,) ndarray
        Frequency grid in Hz.

    Returns
    -------
    (Nf, 3, 3) complex ndarray
        XYZ noise covariance at the best-fit parameters.
    """
    frequency = np.asarray(frequency)
    model = model_from_result(result, frequency)
    # Free-knot values come from the fit, ordered as in param_names (tma then oms).
    params = np.array([result.mle[name] for name in result.param_names])
    return model(frequency, params)
