# Licensed under an apache style license -- see LICENSE.md
"""Taper-convolved ("windowed") covariance.

The data are tapered before the FFT, ``d = rfft(w · x)``, so the covariance of
frequency bin ``i`` is the model covariance convolved with the squared
spectral window (Burke et al., "Zurückbleiben bitte", Eq. 91)::

    C_w[i] = Σ_m k[m] · C[i − m],      k[m] = |fft(w)[m]|² / N²

with ``C(−f) = conj C(f)``. Where ``C`` is smooth over the width of ``k`` this
is just ``mean(w²) · C``. It differs at the TDI nulls and at the steep
low-frequency end, so :class:`WindowedModel` scales every bin and convolves
only the patches of bins where the two differ.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import maximum_filter1d
from scipy.signal import get_window

WINDOW_METHODS = ("patches", "exact")

# Longest patch, in kernel half-widths. An FFT's round-off is set by the
# loudest bin it contains, so short transforms protect the quiet bins.
MAX_PATCH = 3

# Flattened 3×3 positions of the diagonal and upper triangle, and of the lower.
_UPPER, _LOWER = [0, 4, 8, 1, 2, 5], [3, 6, 7]

# XYZ → AET (rows A, E, T). At low frequency X, Y and Z are almost equal, so
# the XYZ covariance is nearly singular and FFT round-off on its entries would
# swamp its smallest eigenvalue. In AET that eigenvalue is close to the T
# entry, so the convolution is done in AET and rotated back.
U_AET = (
    np.array([[-1.0, 0.0, 1.0], [1.0, -2.0, 1.0], [1.0, 1.0, 1.0]])
    / np.sqrt([2.0, 6.0, 3.0])[:, None]
)


def build_window(name: str, n_samples: int, alpha: float | None = None) -> np.ndarray:
    """The time-domain taper ``MojitoProcessor`` applied, from its recorded kwargs."""
    name, n = str(name).lower(), int(n_samples)
    if name in ("rectangular", "boxcar", "none"):
        return np.ones(n)
    if name == "planck":
        from MojitoProcessor.process.sigprocess import planck_window

        return planck_window(n, alpha=0.05 if alpha is None else float(alpha))
    if name == "tukey":
        name = ("tukey", 0.025 if alpha is None else float(alpha))
    return get_window(name, n, fftbins=False)


def spectral_kernel(window: np.ndarray) -> np.ndarray:
    """``k[m] = |fft(w)[m]|² / N²`` at lags ``0 .. N//2`` (``k`` is even)."""
    return np.abs(np.fft.rfft(window)) ** 2 / window.size**2


def kernel_half_width(kernel: np.ndarray, tol: float = 1e-10) -> int:
    """Smallest lag that leaves a fraction ``tol`` of the kernel sum outside."""
    inside = 2.0 * np.cumsum(kernel) - kernel[0]  # sum over lags −m .. m
    return int(np.argmax(inside >= (1.0 - tol) * inside[-1]))


def relative_deviation(a: np.ndarray, b: np.ndarray, local_max_bins: int = 0):
    """Per-bin largest ``|a − b|`` over the 3×3 entries, relative to the PSDs of ``b``.

    With ``local_max_bins`` the PSDs are replaced by their running maximum over
    ``±local_max_bins``, which measures a null against its surroundings.
    """
    psd = np.real(np.diagonal(b, axis1=1, axis2=2))
    if local_max_bins > 0:
        psd = maximum_filter1d(psd, 2 * local_max_bins + 1, axis=0, mode="nearest")
    scale = np.sqrt(psd[:, :, None] * psd[:, None, :])
    return (np.abs(a - b) / np.maximum(scale, np.finfo(float).tiny)).max(axis=(1, 2))


def bins_to_convolve(deviation: np.ndarray, tol: float, half_width: int, i_lo: int):
    """Mask of the bins where ``deviation > tol``, widened by half the kernel width.

    The low-frequency end grows with the fitted slope, so it is doubled in
    frequency.
    """
    margin = max(half_width // 2, 50)
    mask = maximum_filter1d(deviation, 2 * margin + 1, mode="constant") > tol
    if mask[0] and not mask.all():
        end = int(np.argmin(mask)) - margin  # first bin past the unwidened run
        mask[: 2 * (end + i_lo) - i_lo] = True
    return mask


def mask_to_patches(mask: np.ndarray, max_len: int) -> list[tuple[int, int]]:
    """``(start, stop)`` of every run of True, cut into equal parts of at most
    ``max_len`` bins (short transforms keep the FFT round-off small)."""
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    patches = []
    for a, b in zip(edges[::2], edges[1::2]):
        cuts = np.linspace(a, b, -(-(b - a) // max_len) + 1).astype(int)
        patches += zip(cuts[:-1].tolist(), cuts[1:].tolist())
    return patches


class WindowedModel:
    """Taper-convolved covariance ``k ⊛ C`` of any covariance model.

    Parameters
    ----------
    make_model : callable
        ``make_model(freq)`` returns a ``model(freq, params) -> (Nf, 3, 3)``
        bound to ``freq`` (which may include DC; that row must be zero).
    freq : (Nf,) array
        Science grid: a contiguous slice of ``np.fft.rfftfreq(N, delta_t)``.
    window : (N,) array
        Time-domain taper applied to the data.
    delta_t : float
        Sample interval in seconds.
    seeds : sequence of arrays
        Parameter vectors at which the bins to convolve are located. The first
        is also used for the self-check.
    xp : module, optional
        ``numpy`` or ``jax.numpy``.
    method : {"patches", "exact"}, optional
        ``"exact"`` convolves every bin.
    patch_tol : float, optional
        Relative deviation from ``mean(w²) C`` above which a bin is convolved.
    kernel_tol : float, optional
        Fraction of the kernel sum neglected beyond the guard band.
    """

    name = "window"

    def __init__(
        self,
        make_model: Any,
        freq: np.ndarray,
        window: np.ndarray,
        delta_t: float,
        seeds: Any,
        xp: Any = np,
        method: str = "patches",
        patch_tol: float = 1e-5,
        kernel_tol: float = 1e-10,
    ) -> None:
        if method not in WINDOW_METHODS:
            raise ValueError(f"method must be one of {WINDOW_METHODS}, got {method!r}")
        freq = np.asarray(freq, dtype=float)
        window = np.asarray(window, dtype=float)
        n, n_bins = window.size, freq.size
        df = 1.0 / (n * delta_t)
        i_lo = int(round(freq[0] / df))
        if i_lo < 1 or not np.allclose(
            freq, df * (i_lo + np.arange(n_bins)), rtol=1e-8
        ):
            raise ValueError(
                "The windowed covariance needs the model frequencies to be a "
                "contiguous slice of np.fft.rfftfreq(n_samples, delta_t) without DC."
            )
        kernel = spectral_kernel(window)
        half = kernel_half_width(kernel, kernel_tol)

        # Guard grid: the band plus ``half`` bins either side. Bins below DC or
        # above Nyquist are the conjugate of their mirror image.
        bins = np.arange(i_lo - half, i_lo + n_bins + half)
        mirrored = (bins < 0) | (bins > n // 2)
        rows, fold = np.unique(
            np.where(bins > n // 2, n - bins, np.abs(bins)), return_inverse=True
        )
        grid = rows * df
        grid[np.searchsorted(rows, bins[half : half + n_bins])] = freq

        self._xp = xp
        self._scale = float(np.mean(window**2))
        self._kernel, self._half = kernel, half
        self._fold, self._mirrored = fold, mirrored
        self._band = slice(int(fold[half]), int(fold[half]) + n_bins)
        self.inner = make_model(grid)

        # Exact convolution at the seeds, and the bins where it differs from
        # the scaled covariance.
        max_len = max(MAX_PATCH * half, 64)
        everything = mask_to_patches(np.ones(n_bins, dtype=bool), max_len)
        self._set_patches(everything, np)
        C_seeds = [np.asarray(self.inner(None, s)) for s in seeds]
        exact = [self._evaluate(C, np) for C in C_seeds]
        if method == "patches":
            deviation = np.max(
                [
                    relative_deviation(ex, self._scale * C[self._band])
                    for ex, C in zip(exact, C_seeds)
                ],
                axis=0,
            )
            mask = bins_to_convolve(deviation, patch_tol, half, i_lo)
            patches = mask_to_patches(mask, max_len)
        else:
            patches = everything
        self._set_patches(patches, xp)

        check = relative_deviation(
            np.asarray(self(freq, seeds[0])), exact[0], local_max_bins=max(half, 1)
        )
        self.info = {
            "method": method,
            "n_samples": int(n),
            "delta_t": float(delta_t),
            "i_lo": i_lo,
            "i_hi": i_lo + n_bins - 1,
            "half_width": half,
            "kernel_sum": self._scale,
            "patch_tol": float(patch_tol),
            "patches": [(a + i_lo, b + i_lo - 1) for a, b in patches],
            "patch_bins": sum(b - a for a, b in patches),
            "self_check": {
                "max_rel_dev": float(check.max()),
                "argmax_freq": float(freq[int(check.argmax())]),
            },
        }

    def _set_patches(self, patches: list[tuple[int, int]], xp: Any) -> None:
        """Index arrays for convolving band bins ``start .. stop`` of each patch."""
        half, n_bins = self._half, self._band.stop - self._band.start
        # Input of a patch: its bins plus ``half`` either side on the guard grid.
        guard = np.concatenate(
            [np.arange(a, b + 2 * half) for a, b in patches] or [np.arange(0)]
        )
        self._in_rows = xp.asarray(self._fold[guard])
        self._in_mirrored = xp.asarray(self._mirrored[guard])[:, None, None]
        rotate = np.kron(U_AET, U_AET)  # vec(U C Uᵀ) = rotate · vec(C)
        self._to_aet = xp.asarray(rotate[_UPPER].T)
        self._from_upper = xp.asarray(rotate[_UPPER])
        self._from_lower = xp.asarray(rotate[_LOWER])

        # Per patch: its rows of the gathered input, the transform length and
        # the kernel spectrum. ``pieces`` is the output in band order, slices
        # of the convolved (True) or the scaled (False) covariance.
        self._patches, self._pieces = [], []
        n_in = n_out = done = 0
        for a, b in patches:
            length = b - a + 2 * half
            n_fft = next_fast_len(2 * length, real=True)  # zero-padded: no wrap
            lags = np.minimum(np.arange(n_fft), n_fft - np.arange(n_fft))
            kernel_fft = np.fft.fft(self._kernel[lags]).real[:, None]
            self._patches.append((n_in, n_in + length, n_fft, xp.asarray(kernel_fft)))
            if a > done:
                self._pieces.append((False, done, a))
            self._pieces.append((True, n_out, n_out + b - a))
            n_in, n_out, done = n_in + length, n_out + b - a, b
        if done < n_bins:
            self._pieces.append((False, done, n_bins))

    def _evaluate(self, C: Any, xp: Any) -> Any:
        """Windowed covariance on the band from the inner covariance ``C``."""
        scaled = self._scale * C[self._band]
        if not self._patches:
            return scaled
        C_in = C[self._in_rows]
        C_in = xp.where(self._in_mirrored, xp.conj(C_in), C_in)
        # The six unique entries in AET, convolved patch by patch, back to XYZ.
        cols = xp.reshape(C_in, (-1, 9)) @ self._to_aet
        conv = xp.concatenate(
            [
                xp.fft.ifft(
                    xp.fft.fft(cols[lo:hi], n_fft, axis=0) * kernel_fft, axis=0
                )[self._half : hi - lo - self._half]
                for lo, hi, n_fft, kernel_fft in self._patches
            ]
        )
        conv = conv @ self._from_upper + xp.conj(conv[:, 3:]) @ self._from_lower
        conv = xp.reshape(conv, (-1, 3, 3))
        conv = 0.5 * (conv + xp.conj(xp.swapaxes(conv, -1, -2)))  # exactly Hermitian
        return xp.concatenate(
            [(conv if convolved else scaled)[a:b] for convolved, a, b in self._pieces]
        )

    def __call__(self, freq_array: Any, params: Any) -> Any:
        """Taper-convolved covariance ``(Nf, 3, 3)``; ``freq_array`` is ignored."""
        return self._evaluate(self.inner(None, params), self._xp)

    def describe(self) -> str:
        """One-line summary for the log."""
        i = self.info
        return (
            f"Windowed covariance ({i['method']}): Σk={i['kernel_sum']:.5f}, guard "
            f"half-width {i['half_width']} bins; exact convolution on "
            f"{len(i['patches'])} patches ({i['patch_bins']} of "
            f"{i['i_hi'] - i['i_lo'] + 1} bins), max relative deviation at the seed "
            f"{i['self_check']['max_rel_dev']:.2e} "
            f"(at {i['self_check']['argmax_freq']:.3g} Hz)"
        )
