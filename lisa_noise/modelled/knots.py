# Licensed under an apache style license -- see LICENSE.md
"""Knot placement and starting values for the TMA and OMS noise splines."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


def psds_from_cfg(freq, instrument: dict):
    """Parametric TMA (m²/s⁴/Hz) and OMS (m²/Hz) PSDs at ``freq``.

    ``instrument`` is the ``modelled.instrument`` section of a loaded config.
    """
    S_tma = (
        instrument["testmass_asds"] ** 2
        * (1 + (instrument["testmass_fknees"] / freq) ** 2)
        * (1 + (freq / instrument["testmass_fbreak"]) ** 4)
    )
    S_oms = instrument["oms_sci_carrier_asds"] ** 2 * (
        1 + (instrument["oms_fknees"] / freq) ** 4
    )
    return S_tma, S_oms


@dataclass(frozen=True)
class SplineKnots:
    """The knots of one log10 PSD spline, all ``(n_knots,)`` arrays.

    ``ghost_mask`` is True for the knots held fixed (those outside the band).
    """

    freq: np.ndarray
    log10_value: np.ndarray
    ghost_mask: np.ndarray

    @property
    def free_values(self) -> np.ndarray:
        """Starting log10 PSDs at the free knots."""
        return self.log10_value[~self.ghost_mask]


@dataclass(frozen=True)
class Knots:
    """The TMA and OMS splines of the modelled noise.

    The parameter vector of the model is the free TMA values followed by the
    free OMS values; this class is the one place that order is defined.
    ``instrument`` holds the settings of the parametric PSDs the knots were
    started from, which the model follows beyond the ghost knots.
    """

    tma: SplineKnots
    oms: SplineKnots
    instrument: dict

    @property
    def n_tma(self) -> int:
        """Number of free TMA knots: where the parameter vector splits."""
        return int(np.sum(~self.tma.ghost_mask))

    @property
    def free_values(self) -> np.ndarray:
        """Starting parameter vector."""
        return np.concatenate([self.tma.free_values, self.oms.free_values])

    @property
    def param_names(self) -> list[str]:
        """Name of each parameter: ``tma_0, …, oms_0, …``."""
        n_oms = self.free_values.size - self.n_tma
        return [f"tma_{i}" for i in range(self.n_tma)] + [
            f"oms_{i}" for i in range(n_oms)
        ]

    def to_dict(self) -> dict:
        """Plain nested dictionary, for the result file."""
        return asdict(self)

    @classmethod
    def from_dict(cls, record: dict) -> Knots:
        """Inverse of :meth:`to_dict`."""

        def spline(d):
            return SplineKnots(
                np.asarray(d["freq"], dtype=float),
                np.asarray(d["log10_value"], dtype=float),
                np.asarray(d["ghost_mask"], dtype=bool),
            )

        return cls(
            spline(record["tma"]), spline(record["oms"]), dict(record["instrument"])
        )


def build_knots(
    freq, instrument: dict, science_band=(1e-4, 1e-1), n_oms_knots: int = 8
) -> Knots:
    """Knot frequencies and starting log10 PSDs for the two splines.

    TMA knots are concentrated around the turning point of its PSD (~8 mHz);
    OMS knots are evenly spaced in log frequency. Each spline also has a ghost
    knot either side of the band, held at the parametric PSD to anchor it.

    Parameters
    ----------
    freq : (Nf,) array
        Frequencies in Hz (only used to locate the TMA turning point).
    instrument : dict
        The ``modelled.instrument`` section of a loaded config.
    science_band : (f_min, f_max)
        Band in Hz the free knots span.
    n_oms_knots : int
        Number of OMS knots in the band.
    """
    f_lo, f_hi = science_band

    # 1. Free knots inside the band.
    # TMA: its PSD falls, turns over at f_turn and rises again, so the knots
    # are closest together around f_turn, with two more between there and each
    # band edge.
    band = freq[(freq >= f_lo) & (freq <= f_hi)]
    f_turn = band[np.argmin(psds_from_cfg(band, instrument)[0])]
    below_turn = np.geomspace(f_lo, 0.3 * f_turn, 3)[1:]
    around_turn = [0.5 * f_turn, f_turn, 2.0 * f_turn]
    above_turn = np.geomspace(3.0 * f_turn, f_hi, 3)[:-1]
    tma_freq = [f_lo, *below_turn, *around_turn, *above_turn, f_hi]
    # OMS: a smooth PSD, so evenly spaced in log frequency.
    oms_freq = np.geomspace(f_lo, f_hi, n_oms_knots)

    # 2. For each spline: add a ghost knot either side of the band, and start
    # every knot at the parametric PSD. A knot outside the band is fixed.
    splines = []
    for i, in_band in enumerate((tma_freq, oms_freq)):
        knot_freq = np.unique([0.7 * f_lo, *in_band, 1.5 * f_hi])  # sorted
        parametric_psd = psds_from_cfg(knot_freq, instrument)[i]  # (S_tma, S_oms)[i]
        # the 1e-10 keeps a knot at the band edge free despite round-off
        outside = (knot_freq < f_lo * (1 - 1e-10)) | (knot_freq > f_hi * (1 + 1e-10))
        splines.append(SplineKnots(knot_freq, np.log10(parametric_psd), outside))
    return Knots(*splines, dict(instrument))
