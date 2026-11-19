# Licensed under an apache style license -- see LICENSE.md
"""TDI-2 XYZ instrument covariance and its composition into a data model.

Three layers, each a callable ``model(freq, params) -> (Nf, 3, 3)``:

- :class:`TDI2NoiseModel` — the instrument covariance ``C(f, θ)`` (this module);
- :class:`~lisa_noise.modelled.response.ConditionedModel` — ``R C + A``, the
  filter response and the power aliased by the decimation;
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

from lisa_noise.modelled.knots import psds_from_cfg
from lisa_noise.modelled.response import ConditionedModel
from lisa_noise.modelled.window import WindowedModel, build_window
from lisa_noise.spline import eval_spline_from_basis, spline_basis

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult, SegmentData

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


def ltts_at_epochs(
    data: dict, t0: float, duration: float | None = None, n_epochs: int = 1
) -> np.ndarray:
    """Light travel times at ``n_epochs`` epochs spread over a segment.

    One epoch evaluates at ``t0``; more are the midpoints of ``n_epochs``
    equal slices of ``[t0, t0 + duration]``.

    Returns
    -------
    (n_epochs, 6) array in segwo link order [12, 23, 31, 13, 32, 21].
    """
    n = max(1, int(n_epochs))
    if n == 1:
        return _interpolate_ltts(data, float(t0))
    if duration is None:
        raise ValueError("duration is required with n_epochs > 1.")
    times = float(t0) + (np.arange(n) + 0.5) / n * float(duration)
    return np.concatenate([_interpolate_ltts(data, t) for t in times])


def _frozen_kernels(
    freq: np.ndarray, ltts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TDI-2 mixing matrix and frozen TMA/OMS covariance kernels on ``freq``.

    The full link-level covariance Σ_eta has a fixed structure::

        Σ_eta[ij, ij] = 2·S_tma_frac + S_oms_frac          (diagonal, same for all 6)
        Σ_eta[ij, ji] = S_tma_frac · φ_ij(f)               (opposite-arm pairs)

    where φ_ij(f) = exp(iωL_ji) + exp(-iωL_ij) depends only on the frozen LTTs.
    Projecting through the mixing matrix C = M Σ_eta M† gives::

        C[f] = S_tma_frac[f] · K_tma[f]  +  S_oms_frac[f] · K_oms[f]

    with ``K_oms = M M†`` and ``K_tma = 2 K_oms + Σ_p (φ_p O_p + c.c.)``,
    ``O_p[f,a,b] = M[f,a,i_p] M*[f,b,j_p]``.

    Link order: [eta_12(0), eta_23(1), eta_31(2), eta_13(3), eta_32(4), eta_21(5)];
    opposite-arm pairs eta_12↔eta_21, eta_23↔eta_32, eta_31↔eta_13.

    Returns
    -------
    M : (Nf, 3, 6) complex
    K_tma, K_oms : (Nf, 3, 3) complex
    """
    M_np = construct_mixing_from_pytdi(freq, _MEASUREMENTS, _TDI_COMBINATIONS, ltts)
    M_np_0 = M_np[0]  # (Nf, 3, 6)
    ltts_flat = ltts[0]
    omega_np = 2 * np.pi * freq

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
        cross_sum += np.conj(phi[:, np.newaxis, np.newaxis]) * np.conj(outer).swapaxes(
            -1, -2
        )

    return M_np_0, 2.0 * K_oms_np + cross_sum, K_oms_np


def _averaged_kernels(
    freq: np.ndarray, ltts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen kernels averaged over LTT epochs (``ltts`` of shape ``(n, 6)``).

    The expected periodogram of a slowly drifting geometry is the time average
    of the instantaneous spectrum, so the θ-independent kernels are averaged;
    the mixing matrix returned is that of the middle epoch (reference only).
    """
    ltts = np.atleast_2d(ltts)
    n = ltts.shape[0]
    K_tma = K_oms = None
    M_mid = None
    for j in range(n):
        M_j, K_tma_j, K_oms_j = _frozen_kernels(freq, ltts[j : j + 1])
        K_tma = K_tma_j if K_tma is None else K_tma + K_tma_j
        K_oms = K_oms_j if K_oms is None else K_oms + K_oms_j
        if j == n // 2:
            M_mid = M_j
    return M_mid, K_tma / n, K_oms / n


def _unit_conversions(freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Acceleration→fractional-frequency and displacement→fractional-frequency.

    ``S_tma_frac = S_tma / (ω² c²)`` and ``S_oms_frac = S_oms (ω / c)²``. The
    DC bin (``f = 0``), where the first is singular, is set to zero: TDI
    cancels at DC and the data are high-passed there.
    """
    omega = 2 * np.pi * np.asarray(freq, dtype=float)
    with np.errstate(divide="ignore"):
        tma_conv = np.where(omega > 0, 1.0 / (omega**2 * SPEED_OF_LIGHT**2), 0.0)
    oms_conv = (omega / SPEED_OF_LIGHT) ** 2
    return tma_conv, oms_conv


def _parametric_extensions(
    knots: dict, freq: np.ndarray, instru_cfg: dict | None
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed log10 offsets continuing each spline beyond its ghost knots.

    Inside the knot range the offset is zero. Outside, the spline is held at
    the ghost value and this adds ``log10 S_param(f) − log10 S_param(f_ghost)``
    so the PSD follows the parametric instrument shape, matched continuously
    at the ghost knot.
    """
    freq = np.asarray(freq, dtype=float)
    S_tma, S_oms = psds_from_cfg(freq, instru_cfg)
    out = []
    for comp, S in (("tma", S_tma), ("oms", S_oms)):
        kf = np.asarray(knots[comp]["freq"], dtype=float)
        f_clip = np.clip(freq, kf.min(), kf.max())
        S_clip = psds_from_cfg(f_clip, instru_cfg)[0 if comp == "tma" else 1]
        ext = np.log10(S) - np.log10(S_clip)
        ext[(freq >= kf.min()) & (freq <= kf.max())] = 0.0
        out.append(ext)
    return out[0], out[1]


def _spline_terms(
    component: dict, freq_eval: np.ndarray, extension: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Free-knot design matrix and fixed offset for one PSD spline.

    ``log10 S = B_free @ params + b``. Evaluation points beyond the ghost
    knots are held at the nearest ghost (the cubic would otherwise turn over
    when extrapolated); ``extension`` (zero inside the knots) continues the
    spline with the parametric shape there.
    """
    ghost = np.asarray(component["ghost_mask"], dtype=bool)
    kf = np.asarray(component["freq"], dtype=float)
    f_eval = np.clip(np.asarray(freq_eval, dtype=float), kf.min(), kf.max())
    B = spline_basis(kf, f_eval)
    b = B[:, ghost] @ component["log10_value"][ghost]
    if extension is not None:
        b = b + extension
    return B[:, ~ghost], b


class TDI2NoiseModel:
    """TDI-2 XYZ instrument noise covariance, array-backend agnostic.

    Precomputes at init the frozen covariance kernels ``K_tma`` and ``K_oms``
    (see :func:`_frozen_kernels`), averaged over the LTT epochs, and the spline
    design matrices of the two single-link PSDs. A call is then two matmuls
    and two broadcasts — compatible with numpy and JAX jit::

        C[f] = S_tma_frac[f] · K_tma[f] + S_oms_frac[f] · K_oms[f]

    Averaging the kernels over epochs gives the time-averaged spectrum of the
    slowly drifting geometry: the arm lengths change by ~5e-4 over a 7-day
    segment, which moves the TDI nulls by tens of bins.

    Parameters
    ----------
    freq : (Nf,) array
        Frequencies in Hz, any grid. Beyond the ghost knots the PSDs follow the
        parametric instrument shape; a DC row (``f = 0``) is zero.
    ltts : (6,) or (n_epochs, 6) array
        Light travel times in segwo link order, see :func:`ltts_at_epochs`.
    knots : dict
        Output of :func:`~lisa_noise.modelled.knots.build_knots`.
    xp : module, optional
        Array backend, e.g. ``numpy`` or ``jax.numpy``. Default ``numpy``.
    instru_cfg : dict, optional
        Instrument config for the parametric shape beyond the ghost knots.

    Examples
    --------
    >>> knots = build_knots(freq)
    >>> model = TDI2NoiseModel(freq, ltts_at_epochs(data, t0), knots)
    >>> C_xyz = model(freq, params)  # (Nf, 3, 3)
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
        self._n_free_tma = int(np.sum(~knots["tma"]["ghost_mask"]))

        _, K_tma, K_oms = _averaged_kernels(freq, self.ltts)
        dc = freq == 0.0
        K_tma[dc] = 0.0
        K_oms[dc] = 0.0
        self._tma_kernel = xp.asarray(K_tma)
        self._oms_kernel = xp.asarray(K_oms)

        # S_tma_frac = S_tma * _tma_conv, S_oms_frac = S_oms * _oms_conv
        tma_conv, oms_conv = _unit_conversions(freq)
        self._tma_conv = xp.asarray(tma_conv)
        self._oms_conv = xp.asarray(oms_conv)

        # Spline terms: log10 S = B_free @ params + b (scipy at init).
        f_safe = np.where(dc, freq[~dc].min(), freq)
        ext_tma, ext_oms = _parametric_extensions(knots, f_safe, instru_cfg)
        B_tma, b_tma = _spline_terms(knots["tma"], f_safe, ext_tma)
        B_oms, b_oms = _spline_terms(knots["oms"], f_safe, ext_oms)
        self._B_free_tma, self._b_ghost_tma = xp.asarray(B_tma), xp.asarray(b_tma)
        self._B_free_oms, self._b_ghost_oms = xp.asarray(B_oms), xp.asarray(b_oms)

    def __call__(self, freq_array: Any, params: Any) -> Any:
        """Compute the XYZ noise covariance matrix.

        Parameters
        ----------
        freq_array : ignored
            Accepted for compatibility with the ``model(freq_array, parameters)``
            interface expected by :func:`~lisa_noise.likelihood.log_likelihood`.
            The frequency grid is fixed at construction time.
        params : (n_free_tma + n_free_oms,) array
            log10 PSD values at the free (non-ghost) TMA knots, then OMS knots.

        Returns
        -------
        C_XYZ : (Nf, 3, 3) complex array
            Diagonal entries are auto-PSDs of X, Y, Z; off-diagonal are CSDs.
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
        S_tma_frac = xp.exp(_LOG10 * log10_S_tma) * self._tma_conv
        S_oms_frac = xp.exp(_LOG10 * log10_S_oms) * self._oms_conv
        return (
            S_tma_frac[:, xp.newaxis, xp.newaxis] * self._tma_kernel
            + S_oms_frac[:, xp.newaxis, xp.newaxis] * self._oms_kernel
        )


# ── Composition ───────────────────────────────────────────────────────────────


def _region_seeds(knots: dict) -> list[np.ndarray]:
    """Parameter points at which the leakage regions of the taper are located.

    The knot seed, then each component on its own (the other suppressed by 30
    dex), so the regions do not hinge on the TMA/OMS balance of the seed.
    """
    free = [knots[c]["log10_value"][~knots[c]["ghost_mask"]] for c in ("tma", "oms")]
    seed = np.concatenate(free)
    n = free[0].size
    tma_only, oms_only = seed.copy(), seed.copy()
    tma_only[n:] -= 30.0
    oms_only[:n] -= 30.0
    return [seed, tma_only, oms_only]


def build_data_model(
    freq: np.ndarray,
    ltts: np.ndarray,
    knots: dict,
    xp: Any = np,
    *,
    instru_cfg: dict | None = None,
    processing: dict[str, Any] | None = None,
    window: np.ndarray | None = None,
    delta_t: float | None = None,
    method: str = "patches",
    patch_tol: float = 1e-5,
    kernel_tol: float = 1e-10,
) -> Any:
    """The covariance model of the data: instrument, conditioning, taper.

    Without ``processing`` and ``window`` this is the bare
    :class:`TDI2NoiseModel`. ``processing`` (the conditioning record of the
    data file) wraps it in a
    :class:`~lisa_noise.modelled.response.ConditionedModel`; ``window`` (the
    time-domain taper, with ``delta_t``) wraps the result in a
    :class:`~lisa_noise.modelled.window.WindowedModel`, whose remaining
    arguments are ``method``, ``patch_tol`` and ``kernel_tol``.
    """

    make = partial(TDI2NoiseModel, ltts=ltts, knots=knots, xp=xp, instru_cfg=instru_cfg)
    if processing:
        make = partial(ConditionedModel, make, processing=processing, xp=xp)
    if window is None:
        return make(freq)
    if delta_t is None:
        raise ValueError("delta_t is required with a window.")
    return WindowedModel(
        make,
        freq,
        window,
        delta_t,
        _region_seeds(knots),
        xp,
        method,
        patch_tol,
        kernel_tol,
    )


def describe(model: Any) -> list[str]:
    """Log lines of the wrappers around a model, outermost last."""
    lines = []
    while hasattr(model, "inner"):
        lines.insert(0, model.describe())
        model = model.inner
    return lines


# ── Reconstruction from a stored result ───────────────────────────────────────


def _knots_from_result(result: PipelineResult) -> dict:
    """The knot layout stored with a modelled result, as ``build_knots`` returns it."""
    knot_data = result.extras["knots"]
    return {
        comp: {
            "freq": np.asarray(knot_data[f"{comp}_freq"]),
            "log10_value": np.asarray(knot_data[f"{comp}_log10_value"]),
            "ghost_mask": np.asarray(knot_data[f"{comp}_ghost_mask"]).astype(bool),
        }
        for comp in ("tma", "oms")
    }


def data_model_from_records(
    freq: np.ndarray,
    ltts: np.ndarray,
    knots: dict,
    window: dict | None = None,
    response: dict | None = None,
    xp: Any = np,
) -> Any:
    """Build the data model from the ``window`` / ``response`` records of a result.

    The pipeline builds the model it fits with through this function too, so
    what is stored in the output file is by construction what rebuilds it.
    A record that is missing or has ``enabled`` false switches its layer off.
    """
    win = window if window and window.get("enabled") else None
    resp = response if response and response.get("enabled") else None
    kwargs: dict[str, Any] = {}
    if resp is not None:
        skip = ("enabled", "instru_cfg")
        kwargs["processing"] = {k: v for k, v in resp.items() if k not in skip}
    if win is not None:
        kwargs.update(
            window=build_window(win["window"], int(win["n_samples"]), win.get("alpha")),
            delta_t=float(win["delta_t"]),
            method=win["method"],
            patch_tol=float(win["patch_tol"]),
            kernel_tol=float(win["kernel_tol"]),
        )
    instru_cfg = dict((win or resp or {}).get("instru_cfg") or {}) or None
    return build_data_model(freq, ltts, knots, xp, instru_cfg=instru_cfg, **kwargs)


def _mle_params(result: PipelineResult) -> np.ndarray:
    """Best-fit parameters ordered as ``param_names`` (tma then oms)."""
    return np.array([result.mle[name] for name in result.param_names])


def model_from_result(result: PipelineResult, frequency: np.ndarray) -> TDI2NoiseModel:
    """Rebuild the instrument :class:`TDI2NoiseModel` of a stored modelled result.

    The returned model can be evaluated on any parameter vector ordered as
    ``result.param_names`` — once for the best-fit ``mle`` or repeatedly across
    posterior samples without rebuilding the geometry each time.
    """
    return TDI2NoiseModel(
        np.asarray(frequency), result.geometry["ltts"], _knots_from_result(result)
    )


def data_model_from_result(result: PipelineResult, frequency: np.ndarray) -> Any:
    """Rebuild the data model a result was fit with (conditioning and taper).

    ``frequency`` must be the science-band slice of the segment's rfft grid
    when the fit used the windowed covariance. Raises ``ValueError`` for a fit
    made with neither a window nor a conditioning response.
    """
    model = data_model_from_records(
        np.asarray(frequency),
        result.geometry["ltts"],
        _knots_from_result(result),
        result.extras.get("window"),
        result.extras.get("response"),
    )
    if isinstance(model, TDI2NoiseModel):
        raise ValueError(
            "This result was fit without the windowed covariance; nothing to rebuild."
        )
    return model


def covariance_from_result(result: PipelineResult, frequency: np.ndarray) -> np.ndarray:
    """Instrument XYZ covariance ``(Nf, 3, 3)`` at the best fit, on any grid."""
    frequency = np.asarray(frequency)
    return model_from_result(result, frequency)(frequency, _mle_params(result))


def data_covariance_from_result(
    result: PipelineResult, frequency: np.ndarray
) -> np.ndarray:
    """Covariance of the conditioned, tapered data ``(Nf, 3, 3)`` at the best fit."""
    frequency = np.asarray(frequency)
    return data_model_from_result(result, frequency)(frequency, _mle_params(result))


def conditioned_covariance_for_segment(
    result: PipelineResult,
    segment: SegmentData,
    n_ltt_epochs: int | None = None,
    method: str = "patches",
) -> np.ndarray:
    """The fitted noise re-conditioned for another processed segment.

    Takes the spectra of a fit (the knot values of ``result``) and builds the
    data model ``k * (R C + A)`` of a *different* conditioned segment: the
    kernels from that segment's own light travel times, the response ``R`` and
    the aliased power ``A`` from its conditioning record, and the taper kernel
    ``k`` from its window, length and cadence. This is how a downstream
    analysis that conditions its own data obtains the covariance of what it
    analyses without redoing the noise fit.

    Parameters
    ----------
    result : PipelineResult
        A ``modelled`` result, typically the segment nearest in time.
    segment : SegmentData
        The target segment as :func:`lisa_noise.io.read.load_segment` returns it.
    n_ltt_epochs : int, optional
        Epochs over which the kernels are averaged across the target segment;
        default: what the fit used.
    method : str, optional
        Windowed-covariance evaluation method.

    Returns
    -------
    (Nf, 3, 3) complex ndarray
        The data model of the target segment at the fitted parameters, on
        ``segment.freq``.
    """
    if segment.window_kwargs is None:
        raise ValueError("The target segment carries no window record.")
    n_epochs = n_ltt_epochs or np.atleast_2d(result.geometry["ltts"]).shape[0]
    duration = float(segment.n_samples * segment.delta_t)
    model = build_data_model(
        segment.freq,
        ltts_at_epochs(segment.ltts, float(segment.t0), duration, n_epochs),
        _knots_from_result(result),
        processing=segment.processing_kwargs,
        window=build_window(
            segment.window_kwargs["window"],
            int(segment.n_samples),
            segment.window_kwargs.get("alpha"),
        ),
        delta_t=float(segment.delta_t),
        method=method,
    )
    return np.asarray(model(segment.freq, _mle_params(result)))
