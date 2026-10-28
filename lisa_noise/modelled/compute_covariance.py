# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.constants import c as SPEED_OF_LIGHT
from scipy.fft import next_fast_len
from scipy.interpolate import interp1d

from pytdi.michelson import X2_ETA, Y2_ETA, Z2_ETA
from segwo.cov import construct_mixing_from_pytdi

from lisa_noise.modelled.knots import psds_from_cfg
from lisa_noise.modelled.response import alias_offsets, conditioning_response
from lisa_noise.modelled.window import (
    U_AET,
    build_window,
    fft_length,
    kernel_fft,
    kernel_half_width,
    kernel_sum,
    leakage_regions,
    linear_windowed_covariance,
    relative_deviation,
    rotate_basis,
    spectral_kernel,
    symmetrize_hermitian,
    windowed_covariance,
)
from lisa_noise.spline import eval_spline_from_basis, spline_basis

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult, SegmentData

_LOG10 = math.log(10.0)  # precomputed scalar, avoids repeated math.log calls

# Fixed TDI-2 XYZ configuration — segwo link order [12, 23, 31, 13, 32, 21]
_MEASUREMENTS = ["eta_12", "eta_23", "eta_31", "eta_13", "eta_32", "eta_21"]
_TDI_COMBINATIONS = [X2_ETA, Y2_ETA, Z2_ETA]
_LTT_KEYS = ["12", "23", "31", "13", "32", "21"]

_WINDOW_METHODS = ("patches", "exact")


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


def _rfft_bin_range(
    freq: np.ndarray, n_samples: int, delta_t: float
) -> tuple[int, int]:
    """Locate ``freq`` as a contiguous slice of ``np.fft.rfftfreq(N, Δt)``."""
    freq = np.asarray(freq, dtype=float)
    df = 1.0 / (int(n_samples) * float(delta_t))
    i_lo = int(round(freq[0] / df))
    i_hi = int(round(freq[-1] / df))
    expected = df * np.arange(i_lo, i_hi + 1)
    if len(freq) != i_hi - i_lo + 1 or not np.allclose(freq, expected, rtol=1e-8):
        raise ValueError(
            "The windowed covariance needs the model frequencies to be a "
            "contiguous slice of np.fft.rfftfreq(n_samples, delta_t); got a grid "
            f"of {len(freq)} points between {freq[0]:.6g} and {freq[-1]:.6g} Hz "
            f"for N={n_samples}, Δt={delta_t}."
        )
    if i_lo < 1:
        raise ValueError("The science band must not include the DC bin.")
    return i_lo, i_hi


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


@dataclass
class _AliasBlock:
    """Aliased power whose source frequencies lie inside the spline range.

    ``S(g) = 10^(B_free @ params + b)`` at the source frequencies ``g`` of one
    alias order and one noise component, multiplied by the frozen alias kernel
    ``R(g) conv(g) K(g)`` (conjugated where the alias came from ``−g``), is
    added to the covariance rows ``idx`` of the grid it belongs to.
    """

    idx: Any
    B_free: Any
    b: Any
    kernel: Any
    is_tma: bool


@dataclass
class _AliasTerm:
    """Aliased power on one grid: a θ-independent part plus fitted blocks."""

    fixed: Any  # (n, 3, 3)
    blocks: list[_AliasBlock]

    def evaluate(self, params: Any, n_free_tma: int, xp: Any) -> Any:
        out = self.fixed
        for blk in self.blocks:
            p = params[:n_free_tma] if blk.is_tma else params[n_free_tma:]
            S = xp.exp(_LOG10 * eval_spline_from_basis(blk.B_free, blk.b, p))
            out = _scatter_add(out, blk.idx, S[:, xp.newaxis, xp.newaxis] * blk.kernel)
        return out


def _scatter_add(target: Any, idx: Any, values: Any) -> Any:
    """``target[idx] += values`` for numpy or JAX arrays (``idx`` unique)."""
    if hasattr(target, "at"):
        return target.at[idx].add(values)
    out = np.array(target, copy=True)
    out[idx] += values
    return out


def _alias_terms(
    grid: np.ndarray,
    ltts: np.ndarray,
    knots: dict,
    instru_cfg: dict | None,
    processing: dict[str, Any],
) -> _AliasTerm | None:
    """Aliased power folded onto ``grid`` by the decimation (numpy, set-up).

    For every alias order ``k`` the source frequencies ``g = |f + k fs_out|``
    are evaluated with the same frozen TDI kernels, unit conversions, response
    and spline representation as the direct term. Rows whose source lies beyond
    the ghost knots are held at the (fixed) ghost-continued spectrum and summed
    once; rows whose source lies inside the knot range depend on the free knots
    and are kept as :class:`_AliasBlock` for evaluation per call.
    """
    ks = alias_offsets(processing)
    if not ks:
        return None
    fs_in, fs_out = float(processing["fs_in"]), float(processing["fs_out"])
    n = grid.shape[0]
    fixed = np.zeros((n, 3, 3), dtype=complex)
    blocks: list[_AliasBlock] = []
    for k in ks:
        g = grid + k * fs_out
        ok = (np.abs(g) <= fs_in / 2 * (1 + 1e-12)) & (np.abs(g) > 0)
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        order = np.argsort(np.abs(g[idx]))
        idx = idx[order]
        ga = np.abs(g[idx])
        neg = g[idx] < 0
        _, K_tma, K_oms = _averaged_kernels(ga, ltts)
        tma_conv, oms_conv = _unit_conversions(ga)
        resp = conditioning_response(ga, processing)
        ext_tma, ext_oms = _parametric_extensions(knots, ga, instru_cfg)
        for comp, K, conv, ext in (
            ("tma", K_tma, tma_conv, ext_tma),
            ("oms", K_oms, oms_conv, ext_oms),
        ):
            B, b = _spline_terms(knots[comp], ga, ext)
            kern = (resp * conv)[:, None, None] * K
            kern[neg] = np.conj(kern[neg])  # C(−g) = C(g)^*
            kf = np.asarray(knots[comp]["freq"], dtype=float)
            free = (ga > kf.min()) & (ga < kf.max())
            if (~free).any():
                S_fix = 10.0 ** b[~free]  # B rows vanish on the free knots there
                np.add.at(fixed, idx[~free], S_fix[:, None, None] * kern[~free])
            if free.any():
                blocks.append(
                    _AliasBlock(
                        idx=idx[free],
                        B_free=B[free],
                        b=b[free],
                        kernel=kern[free],
                        is_tma=(comp == "tma"),
                    )
                )
    if grid[0] == 0.0:
        fixed[0] = 0.0  # DC row, kept zero like the direct term
    return _AliasTerm(fixed=fixed, blocks=blocks)


def _slice_alias(
    term: _AliasTerm | None, lo: int, hi: int, rotate: bool, xp: Any
) -> _AliasTerm | None:
    """Restrict an alias term to grid rows ``lo .. hi`` (optionally in AET)."""
    rows = np.arange(int(lo), int(hi) + 1)
    return _gather_alias(term, rows, np.zeros(rows.size, dtype=bool), rotate, xp)


def _gather_alias(
    term: _AliasTerm | None,
    rows: np.ndarray,
    conj_rows: np.ndarray,
    rotate: bool,
    xp: Any,
) -> _AliasTerm | None:
    """Alias term on an arbitrary list of grid ``rows`` (optionally in AET).

    ``conj_rows`` flags rows that stand for the mirror image of a grid bin
    beyond Nyquist, whose covariance is the conjugate of the bin's. A grid bin
    may appear twice (itself and its mirror); each occurrence gets its own
    local destination.
    """
    if term is None:
        return None
    fixed = term.fixed[rows]
    fixed[conj_rows] = np.conj(fixed[conj_rows])
    if rotate:
        fixed = rotate_basis(fixed, U_AET, np)
    where: dict[int, list[int]] = {}
    for local, g in enumerate(rows.tolist()):
        where.setdefault(g, []).append(local)
    blocks = []
    for blk in term.blocks:
        src, dst = [], []
        for i_src, g in enumerate(blk.idx.tolist()):
            for local in where.get(g, ()):
                src.append(i_src)
                dst.append(local)
        if not dst:
            continue
        src_a, dst_a = np.asarray(src), np.asarray(dst)
        kern = blk.kernel[src_a].copy()
        flip = conj_rows[dst_a]
        kern[flip] = np.conj(kern[flip])
        if rotate:
            kern = rotate_basis(kern, U_AET, np)
        blocks.append(
            _AliasBlock(
                idx=xp.asarray(dst_a),
                B_free=xp.asarray(blk.B_free[src_a]),
                b=xp.asarray(blk.b[src_a]),
                kernel=xp.asarray(kern),
                is_tma=blk.is_tma,
            )
        )
    if not blocks and not np.any(fixed):
        return None
    return _AliasTerm(fixed=xp.asarray(fixed), blocks=blocks)


@dataclass
class _Patch:
    """One frequency region convolved exactly per call (``method="patches"``).

    Attributes are backend arrays except the integers. ``dc_anchored`` patches
    start at DC and use :func:`windowed_covariance` (leakage across DC
    included); interior ones use :func:`linear_windowed_covariance`.
    """

    dst_lo: int  # science-grid row range this patch replaces (inclusive)
    dst_hi: int
    out_lo: int  # rows of the convolution output to keep (local, inclusive)
    out_hi: int
    n_fft: int
    dc_anchored: bool
    kernel_fft: Any
    tma_kernel: Any
    oms_kernel: Any
    tma_conv: Any
    oms_conv: Any
    B_free_tma: Any
    b_ghost_tma: Any
    B_free_oms: Any
    b_ghost_oms: Any
    alias: _AliasTerm | None = None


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

    Windowed covariance
    -------------------
    When ``window`` (the time-domain taper applied to the data before the
    FFT) is given, ``__call__`` returns the taper-convolved covariance
    ``C_w = k ⊛ C`` with ``k = |fft(w)|²/N²`` (Burke et al. Eq. 91, applied
    entry-wise to the 3×3 matrix), i.e. the exact expectation
    ``E[d d†] · 2Δt/N`` of the tapered data. The model is then bound to the
    rfft grid of the record (``freq`` must be a contiguous slice of
    ``np.fft.rfftfreq(N, Δt)``) and the untapered instrument covariance is
    available from :meth:`unwindowed`. Two evaluation methods:

    ``"patches"`` (default)
        Leakage reshapes the covariance only where it varies over the kernel
        width — at the TDI transfer nulls and the steep low-frequency band
        edge; elsewhere ``k ⊛ C = mean(w²) C`` to better than ``patch_tol``.
        Those regions are located once at init (from the exact convolution of
        the seed model, dilated for safety) and convolved exactly per call on
        their own short guard-banded grids; the rest is scaled. Per-call cost
        is close to the untapered model.
    ``"exact"``
        Per-call FFT convolution over the whole guard-banded band (≈4×
        slower). The oracle the patches are checked against at init.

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
    window : (N,) array, optional
        Time-domain taper applied to the data. ``None`` (default) gives the
        untapered model.
    delta_t : float, optional
        Sample interval in seconds; required with ``window``.
    method : {"patches", "exact"}, optional
        Windowed evaluation method (see above).
    patch_tol : float, optional
        Relative deviation from ``mean(w²) C`` above which a bin is convolved
        exactly (``method="patches"``). Default 1e-5.
    kernel_tol : float, optional
        Two-sided kernel tail mass neglected beyond the guard band. Default
        1e-10.
    instru_cfg : dict, optional
        Instrument config used to continue the spline PSDs below the lower
        ghost knot with the parametric shape on the guard band.
    duration : float, optional
        Segment length in seconds (``N Δt``); required with ``n_ltt_epochs > 1``.
    n_ltt_epochs : int, optional
        Number of epochs, evenly spread over ``[t0, t0 + duration]``, at which
        the light travel times are evaluated. The frozen kernels are the
        average over the epochs, so the model is the time-averaged spectrum of
        the slowly drifting geometry: the arm lengths change by ~5e-4 over a
        7-day segment, which moves the TDI nulls by tens of bins, and a single
        frozen geometry then mis-places the nulls. ``1`` (default) evaluates
        at ``t0`` only. Averaging is θ-independent, so it costs nothing per
        call; set-up scales with the number of epochs.

    Examples
    --------
    >>> knots = build_knots(freq)
    >>> model = TDI2NoiseModel(freq, data, knots)
    >>> C_xyz = model(freq, params)  # (Nf, 3, 3)
    """

    def __init__(
        self,
        freq: np.ndarray,
        data: dict,
        knots: dict,
        t0: float | None = None,
        xp: Any = np,
        *,
        window: np.ndarray | None = None,
        delta_t: float | None = None,
        method: str = "patches",
        patch_tol: float = 1e-5,
        kernel_tol: float = 1e-10,
        instru_cfg: dict | None = None,
        duration: float | None = None,
        n_ltt_epochs: int = 1,
        response: dict[str, Any] | None = None,
    ) -> None:
        self._xp = xp
        self._freq = xp.asarray(freq)
        freq = np.asarray(freq, dtype=float)
        # Conditioning response (filter + decimation), see
        # ``lisa_noise.modelled.response``. ``None``: the data are modelled as
        # the untouched instrument process.
        self._processing = dict(response) if response else None
        self.response_info: dict[str, Any] | None = None
        self._alias: _AliasTerm | None = None
        self._tma_conv_c: Any = None
        self._oms_conv_c: Any = None

        # Mixing matrix — built with numpy via segwo, stored as xp array
        if t0 is None:
            t0 = float(data["t_tdi"][0])
        self.t0 = float(t0)
        self.n_ltt_epochs = max(1, int(n_ltt_epochs))
        self.duration = None if duration is None else float(duration)
        if self.n_ltt_epochs > 1:
            if self.duration is None:
                raise ValueError("duration is required with n_ltt_epochs > 1.")
            self.ltt_epochs = (
                self.t0
                + ((np.arange(self.n_ltt_epochs) + 0.5) / self.n_ltt_epochs)
                * self.duration
            )
        else:
            self.ltt_epochs = np.array([self.t0])
        # Light travel times at each epoch, segwo link order [12,23,31,13,32,21],
        # shape (n_epochs, 6). Stored as numpy so they can be persisted to the
        # output file for later covariance reconstruction (``self.ltts`` keeps
        # the legacy (6,) shape for a single epoch).
        ltts = np.concatenate([_interpolate_ltts(data, t) for t in self.ltt_epochs])
        self.ltts = ltts[0] if self.n_ltt_epochs == 1 else ltts
        self._n_free_tma = int(np.sum(~knots["tma"]["ghost_mask"]))
        self.window_info: dict[str, Any] | None = None
        self._windowed = window is not None
        self._patches: list[_Patch] = []

        if not self._windowed:
            self._init_unwindowed(freq, ltts, knots, instru_cfg)
            return

        if delta_t is None:
            raise ValueError("delta_t is required with a window.")
        if method not in _WINDOW_METHODS:
            raise ValueError(f"method must be one of {_WINDOW_METHODS}, got {method!r}")
        self._init_windowed(
            freq,
            ltts,
            knots,
            np.asarray(window, dtype=float),
            float(delta_t),
            method,
            float(patch_tol),
            float(kernel_tol),
            instru_cfg,
        )

    # ── set-up ─────────────────────────────────────────────────────────────

    def _conditioning(
        self, grid: np.ndarray, ltts: np.ndarray, knots: dict, instru_cfg: dict | None
    ) -> tuple[np.ndarray, _AliasTerm | None]:
        """``R`` on ``grid`` and the aliased power folded onto it (numpy)."""
        if self._processing is None:
            return np.ones(grid.shape[0]), None
        resp = conditioning_response(grid, self._processing)
        alias = _alias_terms(grid, ltts, knots, instru_cfg, self._processing)
        self.response_info = {
            "fs_in": float(self._processing["fs_in"]),
            "fs_out": float(self._processing["fs_out"]),
            "alias_orders": alias_offsets(self._processing),
            "response_min": float(resp[1:].min()),
            "response_max": float(resp[1:].max()),
            "n_alias_blocks": 0 if alias is None else len(alias.blocks),
        }
        return resp, alias

    def _init_unwindowed(
        self, freq: np.ndarray, ltts: np.ndarray, knots: dict, instru_cfg: dict | None
    ) -> None:
        xp = self._xp
        M_np, K_tma_np, K_oms_np = _averaged_kernels(freq, ltts)
        self._M = xp.asarray(M_np)  # (Nf, 3, 6)  — kept for reference

        # _oms_kernel = M M†                shape (Nf, 3, 3) complex
        # _tma_kernel = 2 M M† + cross_sum  shape (Nf, 3, 3) complex
        self._oms_kernel = xp.asarray(K_oms_np)
        self._tma_kernel = xp.asarray(K_tma_np)

        # Frequency-conversion scalars (fixed for entire run).
        #   S_tma_frac = S_tma * _tma_conv   (acceleration → fractional frequency)
        #   S_oms_frac = S_oms * _oms_conv   (displacement → fractional frequency)
        omega_np = 2 * np.pi * freq
        tma_conv = 1.0 / (omega_np**2 * SPEED_OF_LIGHT**2)
        oms_conv = (omega_np / SPEED_OF_LIGHT) ** 2
        self._tma_conv = xp.asarray(tma_conv)
        self._oms_conv = xp.asarray(oms_conv)

        # Conditioning: the data model multiplies the instrument covariance by
        # R(f) and adds the aliased power; ``unwindowed`` keeps the instrument.
        resp, alias = self._conditioning(freq, ltts, knots, instru_cfg)
        self._tma_conv_c = xp.asarray(tma_conv * resp)
        self._oms_conv_c = xp.asarray(oms_conv * resp)
        self._alias = _slice_alias(alias, 0, freq.shape[0] - 1, False, xp)

        # TMA spline basis — scipy at init, stored as xp for MCMC
        tma = knots["tma"]
        B_tma = spline_basis(tma["freq"], freq)  # (Nf, N_knots_tma)
        self._B_free_tma = xp.asarray(B_tma[:, ~tma["ghost_mask"]])
        self._b_ghost_tma = xp.asarray(
            B_tma[:, tma["ghost_mask"]] @ tma["log10_value"][tma["ghost_mask"]]
        )

        # OMS spline basis
        oms = knots["oms"]
        B_oms = spline_basis(oms["freq"], freq)  # (Nf, N_knots_oms)
        self._B_free_oms = xp.asarray(B_oms[:, ~oms["ghost_mask"]])
        self._b_ghost_oms = xp.asarray(
            B_oms[:, oms["ghost_mask"]] @ oms["log10_value"][oms["ghost_mask"]]
        )
        self._sl = slice(None)

    def _init_windowed(
        self,
        freq: np.ndarray,
        ltts: np.ndarray,
        knots: dict,
        window: np.ndarray,
        delta_t: float,
        method: str,
        patch_tol: float,
        kernel_tol: float,
        instru_cfg: dict | None,
    ) -> None:
        xp = self._xp
        n_samples = window.size
        i_lo, i_hi = _rfft_bin_range(freq, n_samples, delta_t)
        self._method = method
        self._i_lo, self._i_hi = int(i_lo), int(i_hi)
        self._sl = slice(i_lo, i_hi + 1)

        # Spectral kernel on the full one-sided grid, guard band from its tail.
        kern = spectral_kernel(window)  # (N//2 + 1,)
        half_width = kernel_half_width(kern, kernel_tol)
        n_pos = min(i_hi + half_width, n_samples // 2) + 1  # bins 0 .. P
        n_fft = fft_length(n_pos, n_samples)
        wc = kernel_sum(kern, n_samples)

        # Extended one-sided grid 0 .. P; the science slice carries the caller's
        # values exactly (validated equal to the rfft grid above).
        grid = np.fft.rfftfreq(n_samples, delta_t)[:n_pos]
        grid[i_lo : i_hi + 1] = freq

        # Frozen geometry on the extended grid, DC row zeroed.
        M_np, K_tma_np, K_oms_np = _averaged_kernels(grid, ltts)
        tma_conv, oms_conv = _unit_conversions(grid)
        K_tma_np[0] = 0.0
        K_oms_np[0] = 0.0

        # Conditioning response and aliased power on the extended grid. The
        # data model is  k ⊛ [R C + A];  the response is folded into the unit
        # conversions used by the data model (``*_conv_c``), the instrument
        # conversions are kept for ``unwindowed``.
        resp, alias = self._conditioning(grid, ltts, knots, instru_cfg)
        tma_conv_c = tma_conv * resp
        oms_conv_c = oms_conv * resp

        # Spline terms on the extended grid: clipped to the ghost knots and
        # continued beyond them with the parametric shape.
        f_safe = grid.copy()
        f_safe[0] = grid[1]
        ext_tma, ext_oms = _parametric_extensions(knots, f_safe, instru_cfg)
        B_tma_ext, b_tma_ext = _spline_terms(knots["tma"], f_safe, ext_tma)
        B_oms_ext, b_oms_ext = _spline_terms(knots["oms"], f_safe, ext_oms)

        kern_fft_full = kernel_fft(kern, n_samples, n_fft)

        self._M = xp.asarray(M_np[self._sl])
        self._kernel_sum = wc
        self._Ut = xp.asarray(U_AET.T)
        self.window_info = {
            "method": method,
            "n_samples": int(n_samples),
            "delta_t": float(delta_t),
            "i_lo": int(i_lo),
            "i_hi": int(i_hi),
            "half_width": int(half_width),
            "n_grid": int(n_pos),
            "n_fft": int(n_fft),
            "kernel_sum": wc,
            "kernel_0": float(kern[0]),
        }

        # Science-grid model (both methods): the scaled covariance outside the
        # patches, and ``unwindowed``.
        self._tma_kernel = xp.asarray(K_tma_np[self._sl])
        self._oms_kernel = xp.asarray(K_oms_np[self._sl])
        self._tma_conv = xp.asarray(tma_conv[self._sl])
        self._oms_conv = xp.asarray(oms_conv[self._sl])
        self._tma_conv_c = xp.asarray(tma_conv_c[self._sl])
        self._oms_conv_c = xp.asarray(oms_conv_c[self._sl])
        self._alias = _slice_alias(alias, i_lo, i_hi, False, xp)
        self._B_free_tma = xp.asarray(B_tma_ext[self._sl])
        self._b_ghost_tma = xp.asarray(b_tma_ext[self._sl])
        self._B_free_oms = xp.asarray(B_oms_ext[self._sl])
        self._b_ghost_oms = xp.asarray(b_oms_ext[self._sl])

        # Seed data covariance on the extended grid, per component and summed
        # (response applied; the aliased power counted with the sum).
        x_seed = np.concatenate(
            [
                knots["tma"]["log10_value"][~knots["tma"]["ghost_mask"]],
                knots["oms"]["log10_value"][~knots["oms"]["ghost_mask"]],
            ]
        )
        n = self._n_free_tma
        S_tma = 10.0 ** eval_spline_from_basis(B_tma_ext, b_tma_ext, x_seed[:n])
        S_oms = 10.0 ** eval_spline_from_basis(B_oms_ext, b_oms_ext, x_seed[n:])
        C_tma = (S_tma * tma_conv_c)[:, None, None] * K_tma_np
        C_oms = (S_oms * oms_conv_c)[:, None, None] * K_oms_np
        C_sum = C_tma + C_oms
        if alias is not None:
            C_sum = C_sum + alias.evaluate(x_seed, n, np)
        n_bins = i_hi - i_lo + 1
        exact = windowed_covariance(C_sum, kern_fft_full, n_fft, i_lo, i_hi, np)

        if method == "exact":
            regions = [(0, n_bins - 1)]
        else:
            # Locate the leakage regions at the seed, per component and for the
            # sum, so the choice does not hinge on the TMA/OMS balance.
            dev = np.zeros(n_bins)
            for C_ext, ex in (
                (
                    C_tma,
                    windowed_covariance(C_tma, kern_fft_full, n_fft, i_lo, i_hi, np),
                ),
                (
                    C_oms,
                    windowed_covariance(C_oms, kern_fft_full, n_fft, i_lo, i_hi, np),
                ),
                (C_sum, exact),
            ):
                dev = np.maximum(dev, relative_deviation(ex, wc * C_ext[self._sl]))
            regions = _dilate_regions(
                leakage_regions(dev, patch_tol, merge_gap=half_width),
                n_bins=n_bins,
                margin=max(half_width // 2, 50),
                i_lo=i_lo,
            )
            self.window_info["patch_tol"] = float(patch_tol)

        # Numerical splitting: an FFT's absolute error is set by the loudest
        # values sharing the transform, while the likelihood is sensitive to the
        # smallest eigenvalue of C (~1e-7 of the largest at the low band edge,
        # where X, Y, Z are almost identical). Keep Σ_ext trace / T_w bounded
        # within every transform, with T_w the T entry of the AET-rotated
        # windowed covariance as a proxy for that eigenvalue; the bound was
        # tuned on real data (log-likelihood roughness equal to the untapered
        # model's).
        trace_ext = np.real(np.trace(C_sum, axis1=1, axis2=2))
        t_w = np.maximum(
            np.real(rotate_basis(exact, U_AET, np)[:, 2, 2]), np.finfo(float).tiny
        )
        regions = _split_regions(
            regions, trace_ext, t_w, i_lo, half_width, n_pos, _MAX_DYNAMIC_RATIO
        )
        self.window_info["patches"] = [
            (int(a) + i_lo, int(b) + i_lo) for a, b in regions
        ]
        self.window_info["patch_bins"] = int(sum(b - a + 1 for a, b in regions))

        for a, b in regions:
            self._patches.append(
                self._build_patch(
                    a + i_lo,
                    b + i_lo,
                    half_width,
                    n_samples,
                    kern,
                    K_tma_np,
                    K_oms_np,
                    tma_conv_c,
                    oms_conv_c,
                    B_tma_ext,
                    b_tma_ext,
                    B_oms_ext,
                    b_oms_ext,
                    alias,
                )
            )

        # Self-check against the exact convolution at the seed, measured against
        # the local PSD level (inside the patches the two agree to FFT roundoff,
        # which relative to a null floor ~1e9 below the band's loudest bins can
        # reach 1e-3 but is negligible against the neighbouring level).
        approx = np.asarray(self._patches_covariance(xp.asarray(x_seed)))
        dev = relative_deviation(approx, exact, local_max_bins=half_width)
        self.window_info["self_check"] = {
            "max_rel_dev": float(dev.max()),
            "argmax_freq": float(freq[int(dev.argmax())]),
        }

    def _build_patch(
        self,
        a: int,
        b: int,
        half_width: int,
        n_samples: int,
        kern: np.ndarray,
        K_tma_np: np.ndarray,
        K_oms_np: np.ndarray,
        tma_conv: np.ndarray,
        oms_conv: np.ndarray,
        B_tma_ext: np.ndarray,
        b_tma_ext: np.ndarray,
        B_oms_ext: np.ndarray,
        b_oms_ext: np.ndarray,
        alias: _AliasTerm | None = None,
    ) -> _Patch:
        """Precompute one exactly-convolved region ``a .. b`` (rfft bins).

        An interior patch whose guard band reaches the Nyquist bin (only when
        the science band extends to Nyquist) is continued beyond it with the
        mirror image of the grid, ``C(f_N + δ) = C(f_N − δ)^*``, so that the
        linear convolution sees the same neighbours the circulant one would.
        """
        xp = self._xp
        i_lo = self._i_lo
        n_pos = K_tma_np.shape[0]  # extended grid is 0 .. P
        e_hi = min(b + half_width, n_pos - 1)
        dc_anchored = a - half_width <= 0
        e_lo = 0 if dc_anchored else a - half_width
        rows = np.arange(e_lo, e_hi + 1)
        n_ext = rows.size
        conj_rows = np.zeros(n_ext, dtype=bool)
        at_nyquist = (n_pos - 1) == n_samples // 2 and e_hi == n_pos - 1
        if not dc_anchored and at_nyquist:
            n_mirror = min(half_width, n_pos - 2)
            mirror = np.arange(n_pos - 2, n_pos - 2 - n_mirror, -1)
            rows = np.concatenate([rows, mirror])
            conj_rows = np.concatenate([conj_rows, np.ones(n_mirror, dtype=bool)])
        if dc_anchored:
            n_fft = fft_length(n_ext, n_samples)
            out_lo, out_hi = a, b
        else:
            n_fft = int(next_fast_len(2 * rows.size, real=False))
            out_lo, out_hi = a - e_lo, b - e_lo

        def take(arr: np.ndarray, conjugate: bool = False) -> np.ndarray:
            out = np.array(arr[rows], copy=True)
            if conjugate and np.iscomplexobj(out):
                out[conj_rows] = np.conj(out[conj_rows])
            return out

        return _Patch(
            dst_lo=a - i_lo,
            dst_hi=b - i_lo,
            out_lo=int(out_lo),
            out_hi=int(out_hi),
            n_fft=int(n_fft),
            dc_anchored=dc_anchored,
            kernel_fft=xp.asarray(kernel_fft(kern, n_samples, n_fft)),
            # Frozen kernels rotated to AET once: the assembly S·K' is linear,
            # so the patch covariance comes out in AET directly (see U_AET).
            tma_kernel=xp.asarray(rotate_basis(take(K_tma_np, True), U_AET, np)),
            oms_kernel=xp.asarray(rotate_basis(take(K_oms_np, True), U_AET, np)),
            tma_conv=xp.asarray(take(tma_conv)),
            oms_conv=xp.asarray(take(oms_conv)),
            B_free_tma=xp.asarray(take(B_tma_ext)),
            b_ghost_tma=xp.asarray(take(b_tma_ext)),
            B_free_oms=xp.asarray(take(B_oms_ext)),
            b_ghost_oms=xp.asarray(take(b_oms_ext)),
            alias=_gather_alias(alias, rows, conj_rows, True, xp),
        )

    # ── evaluation ─────────────────────────────────────────────────────────

    def _assemble(
        self,
        params: Any,
        B_free_tma: Any,
        b_ghost_tma: Any,
        B_free_oms: Any,
        b_ghost_oms: Any,
        tma_conv: Any,
        oms_conv: Any,
        tma_kernel: Any,
        oms_kernel: Any,
        alias: _AliasTerm | None = None,
    ) -> Any:
        """``S_tma_frac K_tma + S_oms_frac K_oms`` (+ aliased power) on a grid."""
        xp = self._xp
        n = self._n_free_tma

        log10_S_tma = eval_spline_from_basis(B_free_tma, b_ghost_tma, params[:n])
        log10_S_oms = eval_spline_from_basis(B_free_oms, b_ghost_oms, params[n:])

        # exp(ln10 * x) uses the vectorised exp kernel; faster than 10**x
        S_tma = xp.exp(_LOG10 * log10_S_tma)
        S_oms = xp.exp(_LOG10 * log10_S_oms)

        # Convert to fractional-frequency units (real × real = real)
        S_tma_frac = S_tma * tma_conv  # (Nf,) real
        S_oms_frac = S_oms * oms_conv  # (Nf,) real

        # Two frozen kernels — all geometry precomputed at init.
        #   C[f] = S_tma_frac[f] · K_tma[f] + S_oms_frac[f] · K_oms[f]
        C = (
            S_tma_frac[:, xp.newaxis, xp.newaxis] * tma_kernel
            + S_oms_frac[:, xp.newaxis, xp.newaxis] * oms_kernel
        )
        if alias is not None:
            C = C + alias.evaluate(params, n, xp)
        return C

    def _covariance_on_grid(self, params: Any, conditioned: bool = False) -> Any:
        """Untapered covariance on the model's stored (science) grid.

        ``conditioned=True`` returns what the conditioned data measure before
        the taper, ``R C + A``; ``False`` the instrument covariance ``C``.
        """
        if conditioned and self._processing is not None:
            return self._assemble(
                params,
                self._B_free_tma,
                self._b_ghost_tma,
                self._B_free_oms,
                self._b_ghost_oms,
                self._tma_conv_c,
                self._oms_conv_c,
                self._tma_kernel,
                self._oms_kernel,
                self._alias,
            )
        return self._assemble(
            params,
            self._B_free_tma,
            self._b_ghost_tma,
            self._B_free_oms,
            self._b_ghost_oms,
            self._tma_conv,
            self._oms_conv,
            self._tma_kernel,
            self._oms_kernel,
        )

    def _patches_covariance(self, params: Any) -> Any:
        """``mean(w²) C`` with the leakage regions replaced by exact convolutions."""
        xp = self._xp
        C_scaled = self._kernel_sum * self._covariance_on_grid(params, conditioned=True)
        if not self._patches:
            return C_scaled
        pieces = []
        cursor = 0
        for p in self._patches:
            C_ext = self._assemble(
                params,
                p.B_free_tma,
                p.b_ghost_tma,
                p.B_free_oms,
                p.b_ghost_oms,
                p.tma_conv,
                p.oms_conv,
                p.tma_kernel,
                p.oms_kernel,
                p.alias,
            )
            conv = self._convolve(
                windowed_covariance if p.dc_anchored else linear_windowed_covariance,
                C_ext,
                p.kernel_fft,
                p.n_fft,
                p.out_lo,
                p.out_hi,
            )
            pieces.append(C_scaled[cursor : p.dst_lo])
            pieces.append(conv)
            cursor = p.dst_hi + 1
        pieces.append(C_scaled[cursor:])
        return xp.concatenate(pieces, axis=0)

    def _convolve(self, conv_fn, C_aet: Any, kern_fft: Any, n_fft, lo, hi) -> Any:
        """Convolve a patch covariance given in the AET basis; return XYZ.

        The rotation is constant so it commutes with the convolution; working
        in AET reduces the amplification of FFT roundoff in the nearly singular
        low-frequency covariance (see ``U_AET``). The likelihood always sees
        the XYZ matrix.
        """
        xp = self._xp
        conv = conv_fn(C_aet, kern_fft, n_fft, lo, hi, xp)
        return symmetrize_hermitian(rotate_basis(conv, self._Ut, xp), xp)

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
            off-diagonal entries are CSDs. With a window this is the
            taper-convolved covariance ``k ⊛ C`` matching ``E[d d†] 2Δt/N``.
        """
        if not self._windowed:
            return self._covariance_on_grid(params, conditioned=True)
        return self._patches_covariance(params)

    def unwindowed(self, freq_array: Any, params: Any) -> Any:
        """Untapered instrument covariance ``C(f, θ)`` on the science grid.

        Identical to :meth:`__call__` of a model built without a window and
        without a conditioning response. Use for null detection, diagnostics
        and downstream analyses that need the true instrument PSD rather than
        what the conditioned, tapered data look like.
        """
        return self._covariance_on_grid(params, conditioned=False)

    def conditioned(self, freq_array: Any, params: Any) -> Any:
        """``R(f) C(f, θ) + A(f, θ)``: the filtered, decimated process before the taper.

        Equals :meth:`unwindowed` when the model has no conditioning response.
        """
        return self._covariance_on_grid(params, conditioned=True)

    @property
    def windowed(self) -> bool:
        """Whether :meth:`__call__` returns the taper-convolved covariance."""
        return self._windowed

    @property
    def has_response(self) -> bool:
        """Whether the conditioning response (filter, decimation) is modelled."""
        return self._processing is not None


# Bound on Σ_ext trace(C) / min T_w over one transform (T_w: T entry of the
# AET-rotated covariance, a proxy for the smallest eigenvalue). Tuned on real
# data: 1e8–1e10 give a log-likelihood as smooth as the untapered model's
# (line-fit residual ~3e-7), 1e12 does not.
_MAX_DYNAMIC_RATIO = 1e9


def _split_regions(
    regions: list[tuple[int, int]],
    trace_ext: np.ndarray,
    t_min: np.ndarray,
    i_lo: int,
    half_width: int,
    n_pos: int,
    max_ratio: float,
    min_len: int = 64,
) -> list[tuple[int, int]]:
    """Split regions so that each transform keeps ``Σ_ext trace / min T`` bounded.

    ``trace_ext`` is the covariance trace on the extended grid (bins ``0..P``),
    ``t_min`` the T entry of the AET-rotated covariance on the science grid (a
    proxy for the smallest eigenvalue). Sub-patches are grown greedily; every
    one is at least ``min_len`` bins.
    """
    cs = np.concatenate([[0.0], np.cumsum(trace_ext)])
    out: list[tuple[int, int]] = []
    for a, b in regions:
        s = a
        while s <= b:
            e_lo = max(0, s + i_lo - half_width)
            tmin = np.inf
            e = s
            while e <= b:
                tmin = min(tmin, float(t_min[e]))
                e_hi = min(e + i_lo + half_width, n_pos - 1)
                total = cs[e_hi + 1] - cs[e_lo]
                if total / tmin > max_ratio and e - s + 1 > min_len:
                    break
                e += 1
            out.append((s, e - 1))
            s = e
    return out


def _dilate_regions(
    regions: list[tuple[int, int]], n_bins: int, margin: int, i_lo: int
) -> list[tuple[int, int]]:
    """Widen the leakage regions for safety and merge overlaps.

    The regions are found at one parameter point. Around the nulls their
    extent is geometric, so a fixed ``margin`` suffices. The low-frequency
    edge region grows with the steepness of the fitted spectrum (the scaled
    covariance's error is ``∝ (C''/C) Δf²``), so a region touching the band
    edge is doubled in rfft-bin index instead.
    """
    out: list[tuple[int, int]] = []
    for a, b in sorted(regions):
        if a == 0:
            b = max(b + margin, 2 * (b + i_lo) - i_lo)
        else:
            a, b = a - margin, b + margin
        a, b = max(0, a), min(n_bins - 1, b)
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _window_from_extras(result: PipelineResult) -> dict[str, Any]:
    """Validate and return the window record stored in ``result.extras``."""
    win = result.extras.get("window") if result.extras else None
    if not win or not win.get("enabled"):
        raise ValueError(
            "This result was fit without the windowed covariance; nothing to rebuild."
        )
    return win


def model_from_result(
    result: PipelineResult, frequency: np.ndarray, windowed: bool = False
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
    windowed : bool, optional
        Rebuild the taper-convolved model the data were fit with, from the
        window record in ``result.extras``. ``frequency`` must then be the
        science-band slice of the record's rfft grid. Default ``False``: the
        untapered instrument covariance model.

    Returns
    -------
    TDI2NoiseModel
        Model bound to ``frequency``; evaluate with ``model(frequency, params)``.
    """
    frequency = np.asarray(frequency)
    knots = _knots_from_result(result)

    # Wrap the stored (constant-in-time) LTT scalars in a minimal metadata dict.
    # _interpolate_ltts needs >= 2 points; duplicating the value at two bracketing
    # times gives a constant interpolant returning the stored scalar at t0.
    t0 = float(result.geometry["t0"])
    ltts = np.asarray(result.geometry["ltts"])
    n_epochs = int(result.geometry.get("n_ltt_epochs", 1) or 1)
    duration = result.geometry.get("duration")
    if ltts.ndim == 2 and ltts.shape[0] > 1:
        # Averaged geometry: the epochs are reproduced from t0 and duration and
        # the stored per-epoch LTTs interpolate exactly at those epochs.
        n_epochs = ltts.shape[0]
        epochs = t0 + ((np.arange(n_epochs) + 0.5) / n_epochs) * float(duration)
        data = {
            "ltt_times": epochs,
            "ltts": {k: ltts[:, i] for i, k in enumerate(_LTT_KEYS)},
        }
    else:
        ltts = ltts.reshape(-1)
        n_epochs = 1
        data = {
            "ltt_times": np.array([t0 - 1.0, t0 + 1.0]),
            "ltts": {k: np.array([v, v]) for k, v in zip(_LTT_KEYS, ltts)},
        }
    geometry_kwargs = dict(
        duration=None if duration is None else float(duration),
        n_ltt_epochs=n_epochs,
    )

    if not windowed:
        return TDI2NoiseModel(frequency, data, knots, t0=t0, **geometry_kwargs)

    response = _response_from_extras(result)
    win = result.extras.get("window") if result.extras else None
    if not win or not win.get("enabled"):
        if response is None:
            _window_from_extras(result)  # raises with the explanatory message
        return TDI2NoiseModel(
            frequency,
            data,
            knots,
            t0=t0,
            instru_cfg=response.pop("instru_cfg", None),
            response=response,
            **geometry_kwargs,
        )
    alpha = win.get("alpha")
    window = build_window(
        str(win["window"]), int(win["n_samples"]), None if alpha is None else alpha
    )
    instru = win.get("instru_cfg") or None
    if response is not None:
        response.pop("instru_cfg", None)
    return TDI2NoiseModel(
        frequency,
        data,
        knots,
        t0=t0,
        window=window,
        delta_t=float(win["delta_t"]),
        method=str(win.get("method", "patches")),
        patch_tol=float(win.get("patch_tol", 1e-5)),
        kernel_tol=float(win.get("kernel_tol", 1e-10)),
        instru_cfg=instru,
        response=response,
        **geometry_kwargs,
    )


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
        The target segment as :func:`lisa_noise.io.read.load_segment` returns
        it: its science-band frequency grid, light travel times, window record
        and conditioning record.
    n_ltt_epochs : int, optional
        Epochs over which the kernels are averaged across the target segment;
        default: what the fit used.
    method : str, optional
        Windowed-covariance evaluation method (see :class:`TDI2NoiseModel`).

    Returns
    -------
    (Nf, 3, 3) complex ndarray
        The data model of the target segment at the fitted parameters, on
        ``segment.freq``.
    """
    if segment.window_kwargs is None:
        raise ValueError("The target segment carries no window record.")
    knots = _knots_from_result(result)
    n_epochs = int(n_ltt_epochs or result.geometry.get("n_ltt_epochs", 1) or 1)
    window = build_window(
        segment.window_kwargs["window"],
        int(segment.n_samples),
        segment.window_kwargs.get("alpha"),
    )
    model = TDI2NoiseModel(
        segment.freq,
        segment.ltts,
        knots,
        t0=float(segment.t0),
        window=window,
        delta_t=float(segment.delta_t),
        duration=float(segment.n_samples * segment.delta_t),
        n_ltt_epochs=n_epochs,
        method=method,
        response=(
            dict(segment.processing_kwargs) if segment.processing_kwargs else None
        ),
    )
    params = np.array([result.mle[name] for name in result.param_names])
    return np.asarray(model(segment.freq, params))


def _response_from_extras(result: PipelineResult) -> dict[str, Any] | None:
    """The conditioning record stored in ``result.extras`` (or ``None``)."""
    rec = result.extras.get("response") if result.extras else None
    if not rec or not rec.get("enabled"):
        return None
    out = {
        "fs_in": float(rec["fs_in"]),
        "fs_out": float(rec["fs_out"]),
        "filter": dict(rec["filter"]) if rec.get("filter") else None,
        "downsample": dict(rec["downsample"]) if rec.get("downsample") else None,
        "zero_phase": bool(rec.get("zero_phase", True)),
    }
    if out["filter"] is not None:
        for key in ("highpass_cutoff", "lowpass_cutoff"):
            v = out["filter"].get(key)
            out["filter"][key] = None if v is None or v == "None" else float(v)
        out["filter"]["order"] = int(out["filter"].get("order", 2))
        out["filter"]["filter_type"] = str(
            out["filter"].get("filter_type", "butterworth")
        )
    if out["downsample"] is not None:
        d = out["downsample"]
        out["downsample"] = {
            "target_fs": float(d["target_fs"]),
            "kaiser_window": float(d.get("kaiser_window", 5.0)),
            **({"numtaps": int(d["numtaps"])} if d.get("numtaps") is not None else {}),
        }
    if rec.get("instru_cfg"):
        out["instru_cfg"] = dict(rec["instru_cfg"])
    return out


def covariance_from_result(
    result: PipelineResult, frequency: np.ndarray, windowed: bool = False
) -> np.ndarray:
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
    windowed : bool, optional
        Return the taper-convolved covariance the data were fit with (see
        :func:`model_from_result`). Default ``False``: the untapered
        instrument covariance, which is what downstream analyses need.

    Returns
    -------
    (Nf, 3, 3) complex ndarray
        XYZ noise covariance at the best-fit parameters.
    """
    frequency = np.asarray(frequency)
    model = model_from_result(result, frequency, windowed=windowed)
    # Free-knot values come from the fit, ordered as in param_names (tma then oms).
    params = np.array([result.mle[name] for name in result.param_names])
    return model(frequency, params)
