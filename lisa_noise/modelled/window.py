# Licensed under an apache style license -- see LICENSE.md
"""Spectral window kernels and the taper-convolved ("windowed") covariance.

The time series handed to the likelihood are tapered before the FFT,
``d = rfft(w · x)``. For a stationary process with one-sided cross-spectral
matrix ``C(f)`` the exact variance of every frequency bin of the tapered data
is the circular convolution of ``C`` with the squared spectral window
(Burke et al., "Zurückbleiben bitte", Eq. 91)::

    E[d_i d_i†] = (N / 2Δt) · Σ_p k[i − p] · C(f_p),      k[m] = |W[m]|² / N²

with ``W = fft(w)``, the sum running over the full two-sided DFT grid
(index mod ``N``) and ``C(−f) = conj C(f)`` entry-wise. The kernel ``k`` is
real and even with ``Σ_m k[m] = mean(w²)`` and ``k[0] = mean(w)²``. Every
XYZ channel shares the same taper, so the same scalar kernel convolves each of
the nine entries of the 3×3 matrix; a real even kernel preserves Hermiticity
and positive semi-definiteness bin by bin. A rectangular window gives
``k = δ`` and the convolution is the identity.

Two convolution helpers cover the two geometries that occur:

``windowed_covariance``
    A one-sided stack anchored at DC (bins ``0 .. P``). Uses ``hfft`` /
    ``ihfft``, which place the conjugate negative frequencies at ``n_fft − j``
    exactly as the two-sided DFT grid does, so leakage across DC is included.
``linear_windowed_covariance``
    A stack on an interior bin range far (more than the kernel half-width)
    from DC, where the mirrored negative frequencies cannot contribute: a
    plain zero-padded convolution.

Both are array-backend agnostic and safe under ``jax.jit`` / ``jax.grad``.

Where the kernel matters
------------------------
Away from sharp spectral structure ``C`` is constant over the kernel width and
``k ⊛ C = mean(w²) · C`` to high accuracy. Leakage only reshapes the covariance
where ``C`` changes over tens of bins: at the TDI transfer nulls and at the
steep low-frequency band edge. :func:`leakage_regions` locates those bins by
comparing the exact convolution with the scaled covariance, so the per-call
convolution can be confined to a few short patches.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import next_fast_len

# Positions of the six unique entries of a Hermitian 3×3 matrix in the
# ``(..., 6)`` column layout used below: three real diagonals, three
# upper-triangle complex entries.
_UPPER = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


# ── Window construction ───────────────────────────────────────────────────────


def build_window(name: str, n_samples: int, alpha: float | None = None) -> np.ndarray:
    """Rebuild the time-domain taper applied by ``MojitoProcessor``.

    Mirrors ``SignalProcessor.apply_window`` so the taper used on the data
    can be reconstructed from the ``window_kwargs`` recorded in the processed
    HDF5 file. Default ``alpha`` values follow ``MojitoProcessor.process``
    (``tukey``: 0.025, ``planck``: 0.05), which is what applies when the record
    carries no explicit ``alpha``.

    Parameters
    ----------
    name : str
        One of ``"tukey"``, ``"planck"``, ``"hann"``, ``"hamming"``,
        ``"blackman"``, ``"blackmanharris"`` or ``"rectangular"`` (no taper).
    n_samples : int
        Number of time-domain samples of the segment.
    alpha : float, optional
        Taper fraction for ``tukey`` / ``planck``.

    Returns
    -------
    (n_samples,) ndarray
    """
    from scipy.signal.windows import blackman, blackmanharris, hamming, hann, tukey

    key = str(name).lower()
    n = int(n_samples)
    if key == "tukey":
        return tukey(n, alpha=0.025 if alpha is None else float(alpha))
    if key == "planck":
        from MojitoProcessor.process.sigprocess import planck_window

        return planck_window(n, alpha=0.05 if alpha is None else float(alpha))
    if key == "hann":
        return hann(n)
    if key == "hamming":
        return hamming(n)
    if key == "blackman":
        return blackman(n)
    if key == "blackmanharris":
        return blackmanharris(n)
    if key in {"rectangular", "boxcar", "none"}:
        return np.ones(n)
    raise ValueError(
        f"Unknown window {name!r}. Choose from tukey, planck, hann, hamming, "
        "blackman, blackmanharris, rectangular."
    )


# ── Spectral kernel ───────────────────────────────────────────────────────────


def spectral_kernel(window: np.ndarray, n_bins: int | None = None) -> np.ndarray:
    """Squared spectral window ``k[m] = |W[m]|² / N²`` on the rfft lags.

    ``W = fft(w)``. The kernel is real, even and ``N``-periodic, so the
    one-sided lags ``m = 0 .. N//2`` returned here determine it everywhere.
    ``Σ_m k[m]`` over the full two-sided grid equals ``mean(w²)`` (Parseval)
    and ``k[0] = mean(w)²``.

    Parameters
    ----------
    window : (N,) array
        Time-domain taper.
    n_bins : int, optional
        Number of lags to return (default: all ``N//2 + 1``).
    """
    w = np.asarray(window, dtype=float)
    n = w.size
    k = np.abs(np.fft.rfft(w)) ** 2 / float(n) ** 2
    return k if n_bins is None else k[: int(n_bins)]


def kernel_sum(kernel: np.ndarray, n_samples: int) -> float:
    """Two-sided sum ``Σ_m k[m]`` of a one-sided kernel (equals ``mean(w²)``)."""
    k = np.asarray(kernel, dtype=float)
    total = k[0] + 2.0 * k[1:].sum()
    if n_samples % 2 == 0 and k.size == n_samples // 2 + 1:
        total -= k[-1]  # Nyquist lag appears once on the full grid
    return float(total)


def kernel_half_width(kernel: np.ndarray, tol: float = 1e-10) -> int:
    """Smallest lag ``M`` beyond which the two-sided kernel tail mass is ``< tol``.

    ``Σ_{|m| > M} k[m] / Σ_m k[m] < tol``. Used to size the guard band of the
    frequency grid on which the model is evaluated before convolution; the
    kernel itself is never truncated. A rectangular window gives ``M = 0``.
    """
    k = np.asarray(kernel, dtype=float)
    total = k[0] + 2.0 * k[1:].sum()
    if total <= 0.0:
        return 0
    # tail[M] = 2 * Σ_{m > M} k[m]
    tail = 2.0 * (k[1:].sum() - np.cumsum(k[1:]))
    tail = np.concatenate([[2.0 * k[1:].sum()], tail])  # tail[0] .. tail[N//2]
    below = np.nonzero(tail < float(tol) * total)[0]
    return int(below[0]) if below.size else int(k.size - 1)


def kernel_at_lags(kernel: np.ndarray, n_samples: int, lags: np.ndarray) -> np.ndarray:
    """Evaluate the even, ``N``-periodic kernel at arbitrary integer lags."""
    k = np.asarray(kernel, dtype=float)
    m = np.abs(np.asarray(lags, dtype=np.int64)) % int(n_samples)
    m = np.minimum(m, int(n_samples) - m)
    if np.any(m >= k.size):
        raise ValueError("kernel does not cover the requested lags")
    return k[m]


def fft_length(n_grid: int, n_samples: int) -> int:
    """Transform length for a DC-anchored one-sided grid of ``n_grid`` bins.

    At least ``2 · n_grid`` so the mirrored negative-frequency block never
    overlaps the positive one, rounded up to a fast FFT size, and never longer
    than the record (at which point the embedding is the true circulant one).
    """
    n_fft = 2 * int(next_fast_len(int(n_grid), real=True))
    return min(n_fft, int(n_samples))


def kernel_fft(kernel: np.ndarray, n_samples: int, n_fft: int) -> np.ndarray:
    """Real spectrum of the even kernel embedded in a length-``n_fft`` grid.

    Lag ``m`` sits at index ``m`` and lag ``−m`` at ``n_fft − m``. Multiplying
    the spectrum of a sequence laid out the same way by this and transforming
    back performs the circular convolution with ``k``.
    """
    half = kernel_at_lags(kernel, n_samples, np.arange(n_fft // 2 + 1))
    return np.fft.hfft(half, int(n_fft))


# ── Convolution of covariance stacks ──────────────────────────────────────────


def _unique_columns(cov: Any, xp: Any) -> Any:
    """``(P, 3, 3)`` Hermitian stack → ``(P, 6)`` unique entries."""
    return xp.stack([cov[:, a, b] for a, b in _UPPER], axis=-1)


def _hermitian_from_columns(cols: Any, xp: Any) -> Any:
    """``(..., 6)`` unique entries → ``(..., 3, 3)`` Hermitian, real diagonal."""
    d0, d1, d2 = xp.real(cols[..., 0]), xp.real(cols[..., 1]), xp.real(cols[..., 2])
    c01, c02, c12 = cols[..., 3], cols[..., 4], cols[..., 5]
    zero = xp.zeros_like(c01)
    row0 = xp.stack([d0 + zero, c01, c02], axis=-1)
    row1 = xp.stack([xp.conj(c01), d1 + zero, c12], axis=-1)
    row2 = xp.stack([xp.conj(c02), xp.conj(c12), d2 + zero], axis=-1)
    return xp.stack([row0, row1, row2], axis=-2)


def symmetrize_hermitian(cov: Any, xp: Any = np) -> Any:
    """Rebuild a ``(..., 3, 3)`` stack from its upper triangle: exactly
    Hermitian with a real diagonal, removing roundoff asymmetry."""
    return _hermitian_from_columns(_unique_columns(cov, xp), xp)


# XYZ → AET rotation (rows A, E, T). Constant, so it commutes with any
# frequency convolution. At low frequency X, Y and Z are almost identical and
# the XYZ covariance is nearly singular (smallest eigenvalue ~1e-7 of the
# largest at 1e-4 Hz): independent roundoff on its nine entries is amplified by
# that factor in the log-determinant. In the AET basis the small eigen-direction
# lies much closer to an entry (the T entry is within a factor ~250 of the
# smallest eigenvalue there, versus ~1e7 for the XYZ entries), so the
# convolution is done in AET and rotated back to XYZ. This only reduces the
# amplification; the transform splitting in ``compute_covariance`` bounds the
# roundoff itself. The fit remains in XYZ with the cross-spectra.
U_AET = (
    np.array([[-1.0, 0.0, 1.0], [1.0, -2.0, 1.0], [1.0, 1.0, 1.0]])
    / np.sqrt([2.0, 6.0, 3.0])[:, None]
)


def rotate_basis(cov: Any, U: Any, xp: Any = np) -> Any:
    """``U C Uᵀ`` for every matrix of a ``(..., 3, 3)`` stack (``U`` real)."""
    return xp.einsum("ab,fbc,dc->fad", U, cov, U)


def windowed_covariance(
    cov_half: Any,
    kernel_fft: Any,
    n_fft: int,
    i_lo: int,
    i_hi: int,
    xp: Any = np,
) -> Any:
    """Exact taper-convolved covariance on rfft bins ``i_lo .. i_hi``.

    Parameters
    ----------
    cov_half : (P+1, 3, 3) array
        Hermitian covariance stack on the one-sided rfft bins ``0 .. P``
        (DC row zero). ``P`` must exceed ``i_hi`` by the kernel half-width so
        that the neglected bins beyond ``P`` cannot leak into the band.
    kernel_fft : (n_fft,) real array
        From :func:`kernel_fft`.
    n_fft : int
        Transform length from :func:`fft_length`, ``>= 2 (P + 1)`` unless it
        equals the record length.
    i_lo, i_hi : int
        Inclusive rfft-bin range of the returned stack.
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    (i_hi − i_lo + 1, 3, 3) complex array, Hermitian with real diagonal.
    """
    cols = _unique_columns(cov_half, xp)  # (P+1, 6)
    # hfft: Hermitian half-sequence → real full spectrum (negative frequencies
    # at n_fft − j, zero-padded in between). Real × real, then back.
    spec = xp.fft.hfft(cols, int(n_fft), axis=0)  # (n_fft, 6) real
    out = xp.fft.ihfft(spec * kernel_fft[:, None], axis=0)  # (n_fft//2+1, 6)
    return _hermitian_from_columns(out[int(i_lo) : int(i_hi) + 1], xp)


def linear_windowed_covariance(
    cov_ext: Any,
    kernel_fft: Any,
    n_fft: int,
    out_lo: int,
    out_hi: int,
    xp: Any = np,
) -> Any:
    """Taper-convolved covariance on an interior bin range.

    ``cov_ext`` holds the covariance on a contiguous run of rfft bins that
    starts more than the kernel half-width above DC, so the conjugate
    negative frequencies cannot contribute and a zero-padded (linear)
    convolution is exact up to the neglected kernel tail. ``n_fft`` must be at
    least twice the run length.

    Returns rows ``out_lo .. out_hi`` (inclusive, local to ``cov_ext``).
    """
    cols = _unique_columns(cov_ext, xp)
    spec = xp.fft.fft(cols, int(n_fft), axis=0)
    out = xp.fft.ifft(spec * kernel_fft[:, None], axis=0)
    return _hermitian_from_columns(out[int(out_lo) : int(out_hi) + 1], xp)


# ── Where the convolution matters ─────────────────────────────────────────────


def relative_deviation(
    a: np.ndarray, b: np.ndarray, local_max_bins: int = 0
) -> np.ndarray:
    """Per-bin max relative deviation of two ``(Nf, 3, 3)`` covariance stacks.

    Entry ``(p, q)`` is normalised by ``sqrt(b_pp b_qq)`` so that cross terms
    are measured against the corresponding auto-spectra. With
    ``local_max_bins > 0`` the auto-spectra are first replaced by their running
    maximum over ``±local_max_bins``: deviations at a null floor are then
    measured against the surrounding PSD level rather than the floor itself,
    which is what matters for the likelihood (and where FFT roundoff,
    ~1e-15 of the loudest bins sharing the transform, would otherwise
    dominate).
    """
    d = np.real(np.diagonal(b, axis1=1, axis2=2))
    if local_max_bins > 0:
        from scipy.ndimage import maximum_filter1d

        d = maximum_filter1d(
            d, size=2 * int(local_max_bins) + 1, axis=0, mode="nearest"
        )
    scale = np.sqrt(d[:, :, None] * d[:, None, :])
    rel = np.abs(a - b) / np.maximum(scale, np.finfo(float).tiny)
    return rel.reshape(rel.shape[0], -1).max(axis=1)


def leakage_regions(
    deviation: np.ndarray, tol: float, merge_gap: int = 0
) -> list[tuple[int, int]]:
    """Contiguous runs (inclusive, local indices) where ``deviation > tol``.

    Runs separated by fewer than ``merge_gap`` bins are merged.
    """
    idx = np.nonzero(np.asarray(deviation) > float(tol))[0]
    if idx.size == 0:
        return []
    breaks = np.nonzero(np.diff(idx) > max(1, int(merge_gap)))[0]
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]
