# Licensed under an apache style license -- see LICENSE.md
"""Knot placement and starting values for the TMA and OMS noise splines."""

import numpy as np

_COMPONENTS = ("tma", "oms")


def psds_from_cfg(freq, instru_cfg=None):
    """Parametric TMA (m²/s⁴/Hz) and OMS (m²/Hz) PSDs at ``freq``.

    ``instru_cfg`` overrides the ``modelled.instrument`` package defaults.
    """
    from lisa_noise.config import load_config

    cfg = {**load_config()["modelled"]["instrument"], **(instru_cfg or {})}
    S_tma = (
        cfg["testmass_asds"] ** 2
        * (1 + (cfg["testmass_fknees"] / freq) ** 2)
        * (1 + (freq / cfg["testmass_fbreak"]) ** 4)
    )
    S_oms = cfg["oms_sci_carrier_asds"] ** 2 * (1 + (cfg["oms_fknees"] / freq) ** 4)
    return S_tma, S_oms


def build_knots(freq, science_band=(1e-4, 1e-1), instru_cfg=None, n_oms_knots=8):
    """Knot frequencies and starting log10 PSDs for the two splines.

    TMA knots are concentrated around the turning point of its PSD (~8 mHz);
    OMS knots are evenly spaced in log frequency. Each spline also has a ghost
    knot either side of the band, held at the parametric PSD to anchor it.

    Parameters
    ----------
    freq : (Nf,) array
        Frequencies in Hz (only used to locate the TMA turning point).
    science_band : (f_min, f_max)
        Band in Hz the free knots span.
    instru_cfg : dict, optional
        Instrument settings for :func:`psds_from_cfg`.
    n_oms_knots : int
        Number of OMS knots in the band.

    Returns
    -------
    dict
        ``"tma"`` and ``"oms"``, each with ``"freq"``, ``"log10_value"`` and
        ``"ghost_mask"`` (True for the fixed ghost knots), all ``(n_knots,)``.
    """
    f_lo, f_hi = science_band

    # 1. Free knots inside the band.
    # TMA: its PSD falls, turns over at f_turn and rises again, so the knots
    # are closest together around f_turn, with two more between there and each
    # band edge.
    band = freq[(freq >= f_lo) & (freq <= f_hi)]
    f_turn = band[np.argmin(psds_from_cfg(band, instru_cfg)[0])]
    below_turn = np.geomspace(f_lo, 0.3 * f_turn, 3)[1:]
    around_turn = [0.5 * f_turn, f_turn, 2.0 * f_turn]
    above_turn = np.geomspace(3.0 * f_turn, f_hi, 3)[:-1]
    tma_freq = [f_lo, *below_turn, *around_turn, *above_turn, f_hi]
    # OMS: a smooth PSD, so evenly spaced in log frequency.
    oms_freq = np.geomspace(f_lo, f_hi, n_oms_knots)

    # 2. For each spline: add a ghost knot either side of the band, and start
    # every knot at the parametric PSD. A knot outside the band is fixed.
    knots = {}
    for i, (comp, in_band) in enumerate((("tma", tma_freq), ("oms", oms_freq))):
        knot_freq = np.unique([0.7 * f_lo, *in_band, 1.5 * f_hi])  # sorted
        parametric_psd = psds_from_cfg(knot_freq, instru_cfg)[i]  # (S_tma, S_oms)[i]
        # the 1e-10 keeps a knot at the band edge free despite round-off
        outside = (knot_freq < f_lo * (1 - 1e-10)) | (knot_freq > f_hi * (1 + 1e-10))
        knots[comp] = {
            "freq": knot_freq,
            "log10_value": np.log10(parametric_psd),
            "ghost_mask": outside,
        }
    return knots


def knots_record(knots: dict) -> dict[str, list]:
    """The knot layout as plain lists, for the result file."""
    record = {}
    for comp in _COMPONENTS:
        record[f"{comp}_freq"] = knots[comp]["freq"].tolist()
        record[f"{comp}_log10_value"] = knots[comp]["log10_value"].tolist()
        record[f"{comp}_ghost_mask"] = knots[comp]["ghost_mask"].astype(int).tolist()
    return record


def knots_from_record(record: dict) -> dict:
    """The knot layout from :func:`knots_record`, as ``build_knots`` returns it."""
    return {
        comp: {
            "freq": np.asarray(record[f"{comp}_freq"]),
            "log10_value": np.asarray(record[f"{comp}_log10_value"]),
            "ghost_mask": np.asarray(record[f"{comp}_ghost_mask"]).astype(bool),
        }
        for comp in _COMPONENTS
    }


def free_param_names(knots: dict) -> list[str]:
    """Names of the free knot values, TMA then OMS."""
    return [
        f"{comp}_{i}"
        for comp in _COMPONENTS
        for i in range(int((~knots[comp]["ghost_mask"]).sum()))
    ]
