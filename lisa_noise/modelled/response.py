# Licensed under an apache style license -- see LICENSE.md
"""Effect of the data conditioning (filter and decimation) on the covariance.

MojitoProcessor filters the Level-1 streams (zero-phase Butterworth) and
optionally decimates them (``scipy.signal.resample_poly``) before they are cut
into segments. On a stationary process this multiplies the covariance by a
real factor, the same for every channel::

    R(f) = |H_filter(f)|⁴ · |H_decimation(f)|²

and the decimation to ``fs_out`` folds the power above ``fs_out / 2`` back
into the band::

    C_data(f) = Σ_k R(|f + k fs_out|) · C(|f + k fs_out|)

with ``C(−f) = conj C(f)``. The filters are rebuilt with scipy from the
settings recorded in the processed file
(:func:`lisa_noise.io.read.read_processing_kwargs`).
"""

from __future__ import annotations

from fractions import Fraction
from functools import partial
from typing import Any

import numpy as np
from scipy import signal

# An alias order is kept if it adds more than this fraction to a PSD of the
# conditioned covariance, in any bin, at the seed parameters. With a good
# anti-alias filter only the first fold (k = −1) does.
ALIAS_TOL = 1e-8

# Designs of ``MojitoProcessor.process.sigprocess.SignalProcessor.filter``.
FILTER_DESIGNS = {
    "butterworth": signal.butter,
    "bessel": signal.bessel,
    "chebyshev1": partial(signal.cheby1, rp=1.0),
    "chebyshev2": partial(signal.cheby2, rs=40.0),
}


def filter_sos(
    fs_in: float,
    highpass_cutoff: float | None = None,
    lowpass_cutoff: float | None = None,
    order: int = 2,
    filter_type: str = "butterworth",
) -> np.ndarray:
    """Second-order sections of the high-pass, low-pass or band-pass filter."""
    cutoffs = [float(c) for c in (highpass_cutoff, lowpass_cutoff) if c is not None]
    if not cutoffs:
        raise ValueError("At least one of highpass_cutoff, lowpass_cutoff is needed.")
    if len(cutoffs) == 2:
        btype = "bandpass"
    else:
        btype, cutoffs = "highpass" if lowpass_cutoff is None else "lowpass", cutoffs[0]
    design = FILTER_DESIGNS[filter_type]
    return design(N=int(order), Wn=cutoffs, btype=btype, fs=float(fs_in), output="sos")


def decimation_taps(
    fs_in: float, target_fs: float, kaiser_window: float, numtaps: int | None = None
) -> tuple[np.ndarray, int, int]:
    """Anti-alias FIR taps and ``(up, down)``, as ``resample_poly`` designs them."""
    ratio = Fraction(float(target_fs) / float(fs_in)).limit_denominator(10000)
    up, down = ratio.numerator, ratio.denominator
    if up == 0:
        raise ValueError("target_fs is too far below fs_in.")
    rate = max(up, down)
    numtaps = 2 * 10 * rate + 1 if numtaps is None else int(numtaps)
    taps = signal.firwin(numtaps, 1.0 / rate, window=("kaiser", float(kaiser_window)))
    return taps, up, down


def conditioning_response(freq: np.ndarray, processing: dict[str, Any]) -> np.ndarray:
    """``R(f)`` at the Level-1 rate; zero above the Level-1 Nyquist frequency."""
    freq = np.abs(np.asarray(freq, dtype=float))
    fs_in = float(processing["fs_in"])
    response = np.ones_like(freq)
    if processing.get("filter"):
        sos = filter_sos(fs_in, **processing["filter"])
        power = np.abs(signal.sosfreqz(sos, worN=freq, fs=fs_in)[1]) ** 2
        # zero-phase filtering runs the filter forwards and backwards
        response *= power**2 if processing.get("zero_phase", True) else power
    if processing.get("downsample"):
        taps, up, _ = decimation_taps(fs_in, **processing["downsample"])
        response *= np.abs(signal.freqz(taps, worN=freq, fs=fs_in * up)[1]) ** 2
    return np.where(freq <= fs_in / 2 * (1 + 1e-12), response, 0.0)


def alias_offsets(processing: dict[str, Any]) -> list[int]:
    """Nonzero ``k`` for which ``|f + k fs_out|`` can lie below ``fs_in / 2``.

    Empty without a decimation.
    """
    fs_in, fs_out = float(processing["fs_in"]), float(processing["fs_out"])
    if processing.get("downsample") is None or abs(fs_in - fs_out) < 1e-9 * fs_in:
        return []
    k_max = int(np.floor(fs_in / (2 * fs_out) + 0.5))
    return [k for k in range(-k_max, k_max + 1) if k != 0]


class ConditionedModel:
    """A covariance model seen through the conditioning.

    Parameters
    ----------
    make_model : callable
        ``make_model(freq)`` returns a ``model(freq, params) -> (Nf, 3, 3)``
        bound to ``freq``; called for ``freq`` and once per alias order.
    freq : (Nf,) array
        Frequencies in Hz, within ``[0, fs_out / 2]``. A DC row stays zero.
    processing : dict
        Conditioning record, see :func:`lisa_noise.io.read.read_processing_kwargs`.
    xp : module, optional
        ``numpy`` or ``jax.numpy``.
    seeds : sequence of arrays, optional
        Parameter vectors at which negligible alias orders are found and
        dropped (see ``ALIAS_TOL``). Without them every order is kept.
    """

    name = "response"

    def __init__(
        self,
        make_model: Any,
        freq: np.ndarray,
        processing: dict[str, Any],
        xp: Any = np,
        seeds: Any = (),
    ) -> None:
        freq = np.asarray(freq, dtype=float)
        fs_out = float(processing["fs_out"])
        orders = alias_offsets(processing)
        if orders and freq.max() > fs_out / 2 * (1 + 1e-9):
            raise ValueError("Frequencies must not exceed the decimated Nyquist.")
        self._xp = xp
        self.inner = make_model(freq)
        response = conditioning_response(freq, processing)
        self._response = xp.asarray(response)[:, None, None]

        # Alias order k is the same model on the source frequencies
        # |f + k fs_out|. These run downwards for k < 0, so that model is built
        # on the reversed grid.
        self._aliases = []
        for k in orders:
            source = np.abs(freq + k * fs_out)
            weight = np.where(freq > 0, conditioning_response(source, processing), 0.0)
            if weight.any():
                model = make_model(source[::-1] if k < 0 else source)
                self._aliases.append((k, model, xp.asarray(weight)[:, None, None]))
        if len(seeds):
            self._drop_negligible_aliases(seeds)

        in_band = response[freq > 0]
        self.info = {
            "fs_in": float(processing["fs_in"]),
            "fs_out": fs_out,
            "alias_orders": [k for k, _, _ in self._aliases],
            "response_min": float(in_band.min()),
            "response_max": float(in_band.max()),
        }

    def _alias(self, alias: tuple, params: Any) -> Any:
        """The term one alias order adds to the covariance."""
        k, model, weight = alias
        C = model(None, params)
        if k < 0:  # source frequency is negative: C(−f) = conj C(f)
            C = self._xp.conj(C[::-1])
        return weight * C

    def _drop_negligible_aliases(self, seeds: Any) -> None:
        """Keep the orders adding more than ``ALIAS_TOL`` to a PSD at a seed."""

        def psds(C):
            return np.einsum("fii->fi", np.asarray(C)).real

        totals = [psds(self(None, seed)) for seed in seeds]
        self._aliases = [
            alias
            for alias in self._aliases
            if any(
                (psds(self._alias(alias, seed)) > ALIAS_TOL * total).any()
                for seed, total in zip(seeds, totals)
            )
        ]

    def __call__(self, freq_array: Any, params: Any) -> Any:
        """Conditioned covariance ``(Nf, 3, 3)``; ``freq_array`` is ignored."""
        C = self._response * self.inner(None, params)
        for alias in self._aliases:
            C = C + self._alias(alias, params)
        return C

    def describe(self) -> str:
        """One-line summary for the log."""
        i = self.info
        return (
            f"Conditioning response: {i['fs_in']:.4g} Hz -> {i['fs_out']:.4g} Hz, "
            f"R(f) in [{i['response_min']:.4f}, {i['response_max']:.4f}], "
            f"alias orders {i['alias_orders']}"
        )
