# Licensed under an apache style license -- see LICENSE.md

"""
Knot placement and initialisation for TMA and OMS noise splines.

Public API
----------
psds_from_cfg  -- default parametric instrument PSDs (setup only, not MCMC)
build_knots    -- place knots and return knot dict with initial log10 values
"""

import numpy as np


def psds_from_cfg(freq, instru_cfg=None):
    """Evaluate parametric TMA and OMS noise PSDs from an instrument config.

    Used at setup to seed initial knot values. Not called during MCMC.

    Parameters
    ----------
    freq : (N,) array
        Frequencies in Hz.
    instru_cfg : dict, optional
        Instrument configuration dict. If None, loaded from the ``modelled``
        package defaults. If provided, merged with those defaults (overrides
        only the specified keys).

    Returns
    -------
    S_tma : (N,) array
        Test-mass acceleration PSD, m²/s⁴/Hz.
    S_oms : (N,) array
        OMS displacement PSD, m²/Hz.
    """
    from lisa_noise.config import load_config

    defaults = load_config()["modelled"]["instrument"]
    cfg = {**defaults, **(instru_cfg or {})}
    S_tma = (
        cfg["testmass_asds"] ** 2
        * (1 + (cfg["testmass_fknees"] / freq) ** 2)
        * (1 + (freq / cfg["testmass_fbreak"]) ** 4)
    )
    S_oms = cfg["oms_sci_carrier_asds"] ** 2 * (1 + (cfg["oms_fknees"] / freq) ** 4)
    return S_tma, S_oms


def _place_tma_knots(freq_science, S_tma, science_band):
    """Adaptive knot placement for TMA, concentrated around the turning point."""
    f_lo, f_hi = science_band
    f_turn = freq_science[np.argmin(S_tma)]
    knots = np.concatenate(
        [
            [f_lo],
            np.logspace(np.log10(f_lo), np.log10(f_turn * 0.3), 3)[1:],
            [f_turn * 0.5, f_turn, f_turn * 2.0],
            np.logspace(np.log10(f_turn * 3.0), np.log10(f_hi), 3)[:-1],
            [f_hi],
        ]
    )
    return np.unique(knots)


def _place_oms_knots(science_band, n_knots=8):
    """Uniform log-spaced knots for OMS."""
    return np.logspace(np.log10(science_band[0]), np.log10(science_band[1]), n_knots)


def _add_ghosts(knots_science, science_band):
    """Append ghost knots outside the science band.

    Ghost knots anchor the spline at the edges and are held fixed during
    sampling.

    Returns
    -------
    knots : (N_knots,) array — science-band knots plus one ghost on each side
    ghost_mask : (N_knots,) bool — True for ghost knots
    """
    f_lo, f_hi = science_band
    knots = np.unique(np.concatenate([[f_lo * 0.7], knots_science, [f_hi * 1.5]]))
    eps = 1e-10
    ghost_mask = (knots < f_lo * (1 - eps)) | (knots > f_hi * (1 + eps))
    return knots, ghost_mask


def _init_knot_values(knots, ghost_mask, freq_science, S_init, S_ghost):
    """Set initial log10 PSD values: interpolate for fitted, model for ghosts."""
    log_vals = np.zeros(len(knots))
    log_vals[~ghost_mask] = np.interp(
        np.log10(knots[~ghost_mask]),
        np.log10(freq_science),
        np.log10(S_init),
    )
    if np.any(ghost_mask):
        log_vals[ghost_mask] = np.log10(S_ghost)
    return log_vals


def build_knots(freq, science_band=(1e-4, 1e-1), instru_cfg=None, n_oms_knots=8):
    """Place spline knots and initialise log10 PSD values for TMA and OMS.

    TMA knots are placed adaptively around the spectral turning point
    (~8 mHz). OMS knots are uniformly spaced in log-frequency. Both sets
    include ghost knots outside the science band whose values are held fixed
    during sampling to anchor the spline.

    Parameters
    ----------
    freq : (N_freq,) array
        Full frequency array in Hz.
    science_band : (f_min, f_max) tuple, optional
        Science band in Hz. Default ``(1e-4, 1e-1)``.
    instru_cfg : dict, optional
        Instrument config overrides passed to :func:`psds_from_cfg`.
    n_oms_knots : int, optional
        Number of OMS knots inside the science band. Default 8.

    Returns
    -------
    dict with ``'tma'`` and ``'oms'`` sub-dicts, each containing:

    - ``'freq'``        — ``(N_knots,)`` knot frequencies in Hz
    - ``'log10_value'`` — ``(N_knots,)`` initial log10 PSD values
    - ``'ghost_mask'``  — ``(N_knots,)`` bool, True for fixed ghost knots
    """
    f_lo, f_hi = science_band
    freq_science = freq[(freq >= f_lo) & (freq <= f_hi)]

    S_tma, S_oms = psds_from_cfg(freq_science, instru_cfg)

    knots_tma_sci = _place_tma_knots(freq_science, S_tma, science_band)
    knots_tma, ghost_tma = _add_ghosts(knots_tma_sci, science_band)
    S_tma_ghost, _ = psds_from_cfg(knots_tma[ghost_tma], instru_cfg)
    log_vals_tma = _init_knot_values(
        knots_tma, ghost_tma, freq_science, S_tma, S_tma_ghost
    )

    knots_oms_sci = _place_oms_knots(science_band, n_oms_knots)
    knots_oms, ghost_oms = _add_ghosts(knots_oms_sci, science_band)
    _, S_oms_ghost = psds_from_cfg(knots_oms[ghost_oms], instru_cfg)
    log_vals_oms = _init_knot_values(
        knots_oms, ghost_oms, freq_science, S_oms, S_oms_ghost
    )

    return {
        "tma": {
            "freq": knots_tma,
            "log10_value": log_vals_tma,
            "ghost_mask": ghost_tma,
        },
        "oms": {
            "freq": knots_oms,
            "log10_value": log_vals_oms,
            "ghost_mask": ghost_oms,
        },
    }


def knots_record(knots: dict) -> dict[str, list]:
    """The knot layout as plain lists, for the result file."""
    record = {}
    for comp in ("tma", "oms"):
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
        for comp in ("tma", "oms")
    }


def free_param_names(knots: dict) -> list[str]:
    """Names of the free knot values, TMA then OMS."""
    return [
        f"{comp}_{i}"
        for comp in ("tma", "oms")
        for i in range(int((~knots[comp]["ghost_mask"]).sum()))
    ]
