# Licensed under an apache style license -- see LICENSE.md
"""TDI-2 XYZ instrument covariance and its composition into a data model.

Three layers, each a callable ``model(freq, params) -> (Nf, 3, 3)``:

- :class:`TDI2NoiseModel` — the instrument covariance ``C(f, θ)`` (this module);
- :class:`~lisa_noise.modelled.response.ConditionedModel` — the filter
  response and the power aliased by the decimation;
- :class:`~lisa_noise.modelled.window.WindowedModel` — the taper convolution.

:func:`build_data_model` nests them; the outermost is what the likelihood calls.
"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT
from scipy.interpolate import interp1d

from pytdi.michelson import X2_ETA, Y2_ETA, Z2_ETA
from segwo.cov import construct_mixing_from_pytdi

from lisa_noise.modelled.knots import knots_from_record, psds_from_cfg
from lisa_noise.modelled.response import ConditionedModel
from lisa_noise.modelled.window import WindowedModel, build_window
from lisa_noise.spline import spline_basis

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult, SegmentData

_LOG10 = math.log(10.0)

# TDI-2 XYZ from the six single-link measurements, in segwo link order.
_LINKS = ["12", "23", "31", "13", "32", "21"]
_MEASUREMENTS = [f"eta_{link}" for link in _LINKS]
_TDI_COMBINATIONS = [X2_ETA, Y2_ETA, Z2_ETA]
_OPPOSITE_LINKS = [(0, 5), (1, 4), (2, 3)]  # 12↔21, 23↔32, 31↔13


# ── Instrument model ──────────────────────────────────────────────────────────


def ltts_at_epochs(
    data: dict, t0: float, duration: float | None = None, n_epochs: int = 1
) -> np.ndarray:
    """Light travel times ``(n_epochs, 6)`` in segwo link order.

    One epoch is ``t0``; more are the midpoints of ``n_epochs`` equal slices of
    ``[t0, t0 + duration]``. ``data`` is the output of ``read_mojito_data``.
    """
    n = max(1, int(n_epochs))
    if n > 1 and duration is None:
        raise ValueError("duration is required with n_epochs > 1.")
    times = np.array([float(t0)])
    if n > 1:
        times = float(t0) + (np.arange(n) + 0.5) / n * float(duration)
    links = np.stack([data["ltts"][link] for link in _LINKS], axis=1)
    return interp1d(data["ltt_times"], links, axis=0, fill_value="extrapolate")(times)


def tdi_kernels(freq: np.ndarray, ltts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The XYZ covariance per unit single-link PSD: ``K_tma, K_oms`` ``(Nf, 3, 3)``.

    With ``M`` the TDI mixing matrix, ``C = M Σ M†`` where the single-link
    covariance ``Σ`` is, in fractional-frequency units,

    - OMS: the identity (independent on the six links);
    - TMA: 2 on the diagonal, and ``exp(iωL_ji) + exp(−iωL_ij)`` between
      opposite links, which share their test masses.

    The kernels are averaged over the epochs of ``ltts`` ``(n_epochs, 6)``: the
    spectrum of a slowly drifting geometry is the time average.
    """
    omega = 2 * np.pi * freq
    K_tma = K_oms = 0.0
    for epoch in ltts:
        M = construct_mixing_from_pytdi(
            freq, _MEASUREMENTS, _TDI_COMBINATIONS, epoch[None]
        )[0]  # (Nf, 3, 6)
        sigma = np.zeros((freq.size, 6, 6), dtype=complex)
        sigma[:, range(6), range(6)] = 2.0
        for i, j in _OPPOSITE_LINKS:
            sigma[:, i, j] = np.exp(1j * omega * epoch[j]) + np.exp(
                -1j * omega * epoch[i]
            )
            sigma[:, j, i] = np.conj(sigma[:, i, j])
        M_dagger = np.conj(M).swapaxes(1, 2)
        K_tma = K_tma + M @ sigma @ M_dagger
        K_oms = K_oms + M @ M_dagger
    return K_tma / len(ltts), K_oms / len(ltts)


def _log_psd_terms(component: dict, freq: np.ndarray, parametric: Any):
    """``B, offset`` with ``log10 S(freq) = B @ free_knot_values + offset``.

    Beyond the knots the spline is held at the end (ghost) knot, since a cubic
    turns over when extrapolated, and follows the shape ``parametric(f)``.
    """
    ghost = np.asarray(component["ghost_mask"], dtype=bool)
    knot_freq = np.asarray(component["freq"], dtype=float)
    inside = np.clip(freq, knot_freq.min(), knot_freq.max())
    B = spline_basis(knot_freq, inside)
    offset = B[:, ghost] @ component["log10_value"][ghost]
    return B[:, ~ghost], offset + np.log10(parametric(freq) / parametric(inside))


class TDI2NoiseModel:
    """TDI-2 XYZ instrument noise covariance.

    ``C(f) = S_tma(f) K_tma(f) + S_oms(f) K_oms(f)``, with the two single-link
    PSDs log10 cubic splines. Everything but the PSDs is fixed at construction,
    so a call is two small matmuls and two broadcasts.

    Parameters
    ----------
    freq : (Nf,) array
        Frequencies in Hz, any grid. Beyond the ghost knots the PSDs follow the
        parametric instrument shape; a DC row (``f = 0``) is zero.
    ltts : (6,) or (n_epochs, 6) array
        Light travel times, see :func:`ltts_at_epochs`.
    knots : dict
        Output of :func:`~lisa_noise.modelled.knots.build_knots`.
    xp : module, optional
        ``numpy`` or ``jax.numpy``.
    instru_cfg : dict, optional
        Instrument settings for the parametric shape beyond the ghost knots.
    """

    def __init__(
        self,
        freq: np.ndarray,
        ltts: np.ndarray,
        knots: dict,
        xp: Any = np,
        instru_cfg: dict | None = None,
    ) -> None:
        freq = np.asarray(freq, dtype=float)
        self._xp = xp
        self.ltts = np.atleast_2d(np.asarray(ltts, dtype=float))  # (n_epochs, 6)
        self._n_tma = int(np.sum(~knots["tma"]["ghost_mask"]))

        # Kernels in PSD units: acceleration and displacement to fractional
        # frequency, S_tma / (ω c)² and S_oms (ω / c)². Zero at DC.
        K_tma, K_oms = tdi_kernels(freq, self.ltts)
        omega = 2 * np.pi * freq
        with np.errstate(divide="ignore"):
            tma_units = np.where(omega > 0, 1.0 / (omega * SPEED_OF_LIGHT) ** 2, 0.0)
        oms_units = (omega / SPEED_OF_LIGHT) ** 2
        K_tma, K_oms = (
            K_tma * tma_units[:, None, None],
            K_oms * oms_units[:, None, None],
        )
        K_tma[freq == 0], K_oms[freq == 0] = 0.0, 0.0
        self._K_tma, self._K_oms = xp.asarray(K_tma), xp.asarray(K_oms)

        # log10 S = B @ params + offset (the PSD at DC is never used).
        f_eval = np.where(freq > 0, freq, freq[freq > 0].min())
        B_tma, b_tma = _log_psd_terms(
            knots["tma"], f_eval, lambda f: psds_from_cfg(f, instru_cfg)[0]
        )
        B_oms, b_oms = _log_psd_terms(
            knots["oms"], f_eval, lambda f: psds_from_cfg(f, instru_cfg)[1]
        )
        self._B_tma, self._b_tma = xp.asarray(B_tma), xp.asarray(b_tma)
        self._B_oms, self._b_oms = xp.asarray(B_oms), xp.asarray(b_oms)

    def __call__(self, freq_array: Any, params: Any) -> Any:
        """XYZ covariance ``(Nf, 3, 3)``; ``freq_array`` is ignored.

        ``params`` are the log10 PSDs at the free TMA knots, then the OMS knots.
        """
        xp, n = self._xp, self._n_tma
        # exp(ln10 · x) is faster than 10**x
        S_tma = xp.exp(_LOG10 * (self._B_tma @ params[:n] + self._b_tma))
        S_oms = xp.exp(_LOG10 * (self._B_oms @ params[n:] + self._b_oms))
        return S_tma[:, None, None] * self._K_tma + S_oms[:, None, None] * self._K_oms


# ── Composition ───────────────────────────────────────────────────────────────


def _taper_seeds(knots: dict) -> list[np.ndarray]:
    """Spectra at which the taper locates the bins it convolves: the knot
    values, then each component on its own (the other lowered by 30 dex)."""
    free = [knots[c]["log10_value"][~knots[c]["ghost_mask"]] for c in ("tma", "oms")]
    seed = np.concatenate(free)
    tma_only, oms_only = seed.copy(), seed.copy()
    tma_only[free[0].size :] -= 30.0
    oms_only[: free[0].size] -= 30.0
    return [seed, tma_only, oms_only]


def build_data_model(
    freq: np.ndarray,
    ltts: np.ndarray,
    knots: dict,
    xp: Any = np,
    *,
    instru_cfg: dict | None = None,
    processing: dict[str, Any] | None = None,
    taper: dict[str, Any] | None = None,
    n_samples: int | None = None,
    delta_t: float | None = None,
    method: str = "patches",
    patch_tol: float = 1e-5,
    kernel_tol: float = 1e-10,
) -> Any:
    """The covariance model of the data: instrument, conditioning, taper.

    The keyword arguments are plain settings, so the same dictionary builds
    the model for a fit and is stored with the result to rebuild it.

    Parameters
    ----------
    instru_cfg : dict, optional
        Instrument settings for :class:`TDI2NoiseModel`.
    processing : dict, optional
        Filter and decimation applied to the data
        (:func:`lisa_noise.io.read.read_processing_kwargs`); adds a
        :class:`~lisa_noise.modelled.response.ConditionedModel`.
    taper : dict, optional
        ``window`` name and ``alpha`` of the taper applied to the data; adds a
        :class:`~lisa_noise.modelled.window.WindowedModel`. Needs
        ``n_samples`` and ``delta_t`` of the segment.
    method, patch_tol, kernel_tol
        Options of the :class:`~lisa_noise.modelled.window.WindowedModel`.
    """
    make = partial(TDI2NoiseModel, ltts=ltts, knots=knots, xp=xp, instru_cfg=instru_cfg)
    if processing:
        make = partial(ConditionedModel, make, processing=processing, xp=xp)
    if not taper:
        return make(freq)
    if n_samples is None or delta_t is None:
        raise ValueError("n_samples and delta_t are required with a taper.")
    window = build_window(taper["window"], int(n_samples), taper.get("alpha"))
    seeds = _taper_seeds(knots)
    return WindowedModel(
        make, freq, window, float(delta_t), seeds, xp, method, patch_tol, kernel_tol
    )


def describe(model: Any) -> list[str]:
    """Log lines of the wrappers around a model, outermost last."""
    lines = []
    while hasattr(model, "inner"):
        lines.insert(0, model.describe())
        model = model.inner
    return lines


# ── Rebuilding from a stored result ───────────────────────────────────────────


def _settings(result: PipelineResult) -> dict:
    """The ``build_data_model`` settings a result was fit with."""
    return result.extras.get("data_model") or {}


def _mle_params(result: PipelineResult) -> np.ndarray:
    """Best-fit parameters ordered as ``param_names``."""
    return np.array([result.mle[name] for name in result.param_names])


def model_from_result(result: PipelineResult, frequency: np.ndarray) -> TDI2NoiseModel:
    """The instrument model of a result, on any grid; call it with any
    parameter vector ordered as ``result.param_names``."""
    return TDI2NoiseModel(
        np.asarray(frequency),
        result.geometry["ltts"],
        knots_from_record(result.extras["knots"]),
        instru_cfg=_settings(result).get("instru_cfg"),
    )


def data_model_from_result(result: PipelineResult, frequency: np.ndarray) -> Any:
    """The data model a result was fit with (conditioning and taper).

    ``frequency`` must be the science-band slice of the segment's rfft grid
    when the fit used a taper. Raises ``ValueError`` for a fit made with
    neither a taper nor a conditioning response.
    """
    settings = _settings(result)
    if not (settings.get("taper") or settings.get("processing")):
        raise ValueError(
            "This result was fit without the windowed covariance; nothing to rebuild."
        )
    return build_data_model(
        np.asarray(frequency),
        result.geometry["ltts"],
        knots_from_record(result.extras["knots"]),
        **settings,
    )


def covariance_from_result(result: PipelineResult, frequency: np.ndarray) -> np.ndarray:
    """Instrument XYZ covariance ``(Nf, 3, 3)`` at the best fit, on any grid."""
    return model_from_result(result, frequency)(frequency, _mle_params(result))


def data_covariance_from_result(
    result: PipelineResult, frequency: np.ndarray
) -> np.ndarray:
    """Covariance of the conditioned, tapered data ``(Nf, 3, 3)`` at the best fit."""
    return data_model_from_result(result, frequency)(frequency, _mle_params(result))


def conditioned_covariance_for_segment(
    result: PipelineResult,
    segment: SegmentData,
    n_ltt_epochs: int | None = None,
    method: str = "patches",
) -> np.ndarray:
    """The fitted noise as seen in another processed segment ``(Nf, 3, 3)``.

    The spectra are those of ``result``; the light travel times, conditioning
    and taper are those of ``segment``
    (:func:`lisa_noise.io.read.load_segment`). This is how an analysis that
    conditions its own data gets the covariance of what it analyses without
    redoing the fit. ``n_ltt_epochs`` defaults to what the fit used.
    """
    if segment.window_kwargs is None:
        raise ValueError("The target segment carries no window record.")
    n_epochs = n_ltt_epochs or np.atleast_2d(result.geometry["ltts"]).shape[0]
    duration = float(segment.n_samples * segment.delta_t)
    model = build_data_model(
        segment.freq,
        ltts_at_epochs(segment.ltts, float(segment.t0), duration, n_epochs),
        knots_from_record(result.extras["knots"]),
        instru_cfg=_settings(result).get("instru_cfg"),
        processing=segment.processing_kwargs,
        taper=segment.window_kwargs,
        n_samples=segment.n_samples,
        delta_t=segment.delta_t,
        method=method,
    )
    return np.asarray(model(segment.freq, _mle_params(result)))
