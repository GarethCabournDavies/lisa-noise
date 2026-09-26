# Licensed under an apache style license -- see LICENSE.md
"""Response of the data conditioning (filtering and decimation) in PSD units.

MojitoProcessor conditions the Level-1 TDI streams before they reach the
likelihood: a zero-phase Butterworth filter (``sosfiltfilt``), an optional
polyphase decimation (``scipy.signal.resample_poly`` with a Kaiser-windowed FIR
anti-alias filter), trimming, segmentation and a taper. The filters are linear
and time invariant and are applied to the whole record before it is cut, so on
a stationary process they multiply the covariance by a real, channel-independent
factor

    R(f) = |H_bw(f)|^4 |H_fir(f)|^2      (|H_bw|^2 for a single-pass filter),

and the decimation to ``fs_out`` folds the power above ``fs_out / 2`` back into
the band,

    C_data(f) = R(f) C(f) + Σ_{k≠0} R(|f + k fs_out|) C(|f + k fs_out|),

with ``C(-f) = C(f)^*`` entry-wise for the aliases that land at negative
frequency. Both factors are θ-independent and are folded into the frozen TDI
kernels of :class:`~lisa_noise.modelled.compute_covariance.TDI2NoiseModel` at
set-up; the taper convolution is applied afterwards on the decimated grid.

The functions here reproduce MojitoProcessor's filter designs exactly from the
parameters it records in ``/pipeline_params`` of the processed file
(:func:`read_processing_kwargs`), so that nothing about the conditioning has to
be re-specified by hand.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import h5py
import numpy as np
from scipy import signal


def read_processing_kwargs(data_file: str) -> dict[str, Any] | None:
    """Filter and decimation settings recorded in a MojitoProcessor file.

    Returns ``None`` when the file carries no ``/pipeline_params`` group. The
    original sampling rate is not recorded by MojitoProcessor; it is inferred
    from the spacing of the light-travel-time samples, which are stored at the
    Level-1 rate, and falls back to the processed rate when no decimation was
    applied.

    Returns
    -------
    dict
        ``{"fs_in": float, "fs_out": float, "filter": dict | None,
        "downsample": dict | None, "zero_phase": True}``. The ``filter`` dict
        holds ``highpass_cutoff``, ``lowpass_cutoff`` (or ``None``), ``order``
        and ``filter_type``; ``downsample`` holds ``target_fs`` and
        ``kaiser_window`` (and ``numtaps`` when a custom length was used).
    """
    with h5py.File(data_file, "r") as f:
        if "pipeline_params" not in f:
            return None
        pp = f["pipeline_params"]
        filt = _attrs(pp["filter"]) if "filter" in pp else None
        down = _attrs(pp["downsample"]) if "downsample" in pp else None
        fs_out = None
        if "processed" in f:
            for name in f["processed"]:
                fs_out = float(f["processed"][name].attrs["fs"])
                break
        fs_in = None
        if "raw" in f:
            for name in f["raw"]:
                if name.startswith("segment") and "ltts" in f["raw"][name]:
                    times = f["raw"][name]["ltts"]["times"][:2]
                    if times.size == 2 and times[1] > times[0]:
                        fs_in = 1.0 / float(times[1] - times[0])
                    break
    if fs_out is None:
        raise ValueError(f"{data_file}: no processed segment found.")
    if down is not None and down.get("target_fs") is not None:
        down = {
            "target_fs": float(down["target_fs"]),
            "kaiser_window": float(down.get("kaiser_window", 5.0)),
            **({"numtaps": int(down["numtaps"])} if "numtaps" in down else {}),
        }
        if fs_in is None:
            raise ValueError(
                f"{data_file}: the data were decimated but the original sampling "
                "rate cannot be inferred (no raw light travel times in the file)."
            )
        if abs(down["target_fs"] - fs_out) > 1e-9 * fs_out:
            raise ValueError(
                f"{data_file}: recorded target_fs {down['target_fs']} differs from "
                f"the processed rate {fs_out}."
            )
        if abs(fs_in - fs_out) < 1e-9 * fs_out:
            down = None  # resample_poly was skipped
    else:
        down = None
    if fs_in is None or down is None:
        fs_in = fs_out
    if filt is not None:
        lp = filt.get("lowpass_cutoff")
        filt = {
            "highpass_cutoff": _float_or_none(filt.get("highpass_cutoff")),
            "lowpass_cutoff": _float_or_none(lp),
            "order": int(filt.get("order", 2)),
            "filter_type": str(filt.get("filter_type", "butterworth")),
        }
        if filt["highpass_cutoff"] is None and filt["lowpass_cutoff"] is None:
            filt = None
    return {
        "fs_in": float(fs_in),
        "fs_out": float(fs_out),
        "filter": filt,
        "downsample": down,
        "zero_phase": True,
    }


def _attrs(group: h5py.Group) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in group.attrs.items():
        if isinstance(v, bytes):
            v = v.decode()
        if isinstance(v, np.generic):
            v = v.item()
        out[str(k)] = v
    return out


def _float_or_none(value: Any) -> float | None:
    if value is None or (isinstance(value, str) and value == "None"):
        return None
    return float(value)


# ── Filter designs (mirroring MojitoProcessor.process.sigprocess) ──────────────


def butterworth_sos(
    fs_in: float,
    highpass_cutoff: float | None = None,
    lowpass_cutoff: float | None = None,
    order: int = 2,
    filter_type: str = "butterworth",
) -> np.ndarray:
    """Second-order sections of ``SignalProcessor.filter`` for these settings."""
    if highpass_cutoff is not None and lowpass_cutoff is not None:
        btype, wn = "bandpass", [float(highpass_cutoff), float(lowpass_cutoff)]
    elif highpass_cutoff is not None:
        btype, wn = "highpass", float(highpass_cutoff)
    elif lowpass_cutoff is not None:
        btype, wn = "lowpass", float(lowpass_cutoff)
    else:
        raise ValueError("At least one of highpass_cutoff, lowpass_cutoff is needed.")
    designs = {
        "butterworth": lambda n, w, **kw: signal.butter(n, w, **kw),
        "bessel": lambda n, w, **kw: signal.bessel(n, w, **kw),
        "chebyshev1": lambda n, w, **kw: signal.cheby1(n, 1.0, w, **kw),
        "chebyshev2": lambda n, w, **kw: signal.cheby2(n, 40.0, w, **kw),
    }
    if filter_type not in designs:
        raise ValueError(f"Unknown filter_type {filter_type!r}.")
    return designs[filter_type](
        int(order), wn, btype=btype, fs=float(fs_in), output="sos"
    )


def decimation_taps(
    fs_in: float,
    target_fs: float,
    kaiser_window: float = 5.0,
    numtaps: int | None = None,
) -> tuple[np.ndarray, int, int]:
    """FIR taps (unit DC gain) and ``(up, down)`` of ``SignalProcessor.downsample``.

    Reproduces the filter ``scipy.signal.resample_poly`` designs internally:
    ``firwin(2·10·max(up, down) + 1, 1/max(up, down), window=("kaiser", β))``.
    ``numtaps`` overrides the length for a custom (longer) filter passed to
    ``resample_poly`` as an explicit window.
    """
    ratio = Fraction(float(target_fs) / float(fs_in)).limit_denominator(10000)
    up, down = ratio.numerator, ratio.denominator
    if up == 0:
        raise ValueError("target_fs is too far below fs_in.")
    max_rate = max(up, down)
    if numtaps is None:
        numtaps = 2 * 10 * max_rate + 1
    h = signal.firwin(
        int(numtaps), 1.0 / max_rate, window=("kaiser", float(kaiser_window))
    )
    return h, up, down


# ── Responses in PSD units ─────────────────────────────────────────────────────


def filter_response(
    freq: np.ndarray, fs_in: float, filter_kwargs: dict | None, zero_phase: bool = True
) -> np.ndarray:
    """``|H_bw(f)|^4`` (zero-phase, forward–backward) or ``|H_bw(f)|^2``."""
    freq = np.abs(np.asarray(freq, dtype=float))
    if not filter_kwargs:
        return np.ones_like(freq)
    sos = butterworth_sos(fs_in, **filter_kwargs)
    _, h = signal.sosfreqz(sos, worN=freq, fs=float(fs_in))
    power = np.abs(h) ** 2
    return power**2 if zero_phase else power


def decimation_response(
    freq: np.ndarray, fs_in: float, downsample_kwargs: dict | None
) -> np.ndarray:
    """``|H_fir(f)|^2`` of the polyphase anti-alias filter (1 without decimation)."""
    freq = np.abs(np.asarray(freq, dtype=float))
    if not downsample_kwargs:
        return np.ones_like(freq)
    h, up, _ = decimation_taps(fs_in, **downsample_kwargs)
    # The polyphase filter runs at the up-sampled rate; for the band of interest
    # its response is that of the unit-gain prototype evaluated there.
    _, hf = signal.freqz(h, worN=freq, fs=float(fs_in) * up)
    return np.abs(hf) ** 2


def conditioning_response(freq: np.ndarray, processing: dict[str, Any]) -> np.ndarray:
    """``R(f)``: the PSD factor of the whole conditioning at the Level-1 rate.

    Zero beyond the Level-1 Nyquist frequency (no power exists there).
    """
    freq = np.abs(np.asarray(freq, dtype=float))
    fs_in = float(processing["fs_in"])
    r = filter_response(
        freq, fs_in, processing.get("filter"), bool(processing.get("zero_phase", True))
    ) * decimation_response(freq, fs_in, processing.get("downsample"))
    return np.where(freq <= fs_in / 2 * (1 + 1e-12), r, 0.0)


def alias_offsets(processing: dict[str, Any]) -> list[int]:
    """Nonzero ``k`` for which ``|f + k fs_out|`` can lie below ``fs_in / 2``.

    Empty without decimation (``fs_out == fs_in``): the folding then maps the
    band onto itself only through the DFT mirror, which is not an alias.
    """
    fs_in, fs_out = float(processing["fs_in"]), float(processing["fs_out"])
    if processing.get("downsample") is None or abs(fs_in - fs_out) < 1e-9 * fs_in:
        return []
    k_max = int(np.floor((fs_in / 2) / fs_out + 0.5)) + 1
    ks = []
    for k in range(-k_max, k_max + 1):
        if k == 0:
            continue
        # f in [0, fs_out/2]: |f + k fs_out| ranges over [|k| fs_out - fs_out/2, ...]
        if (abs(k) - 0.5) * fs_out <= fs_in / 2:
            ks.append(k)
    return ks
