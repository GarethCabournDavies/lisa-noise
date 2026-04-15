"""
Science-informed spline knot placement for TMA and OMS noise PSDs.

Provides :func:`build_spline_knots`, which returns knot frequencies, initial
log₁₀ PSD values, and ghost-point masks for both noise sources.  These are
the inputs needed by an MCMC sampler: the fitted knot values become free
parameters, while ghost knots are held fixed to prevent edge blow-up.

The TMA knots are placed adaptively around the spectral turning point
(~8 mHz), while the OMS knots are uniformly spaced in log-frequency.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from lisa_noise.modelled.gen_covariance import psds_from_cfg


# ── internal helpers ─────────────────────────────────────────────────────────

def _place_tma_knots(freq_science, S_tma, science_band):
    """Adaptive knot placement for TMA, concentrated around the turning point."""
    f_lo, f_hi = science_band

    # Locate turning point (minimum of S_tma)
    f_turn = freq_science[np.argmin(S_tma)]

    knots = np.concatenate([
        [f_lo],
        # Low-frequency region: 2 knots between lower edge and 0.3 × turning point
        np.logspace(np.log10(f_lo), np.log10(f_turn * 0.3), 3)[1:],
        # Bracket the turning point: 3 knots
        [f_turn * 0.5, f_turn, f_turn * 2.0],
        # High-frequency region: 1 knot above turning point
        np.logspace(np.log10(f_turn * 3.0), np.log10(f_hi), 2)[:-1],
        [f_hi],
    ])
    return np.unique(knots)


def _place_oms_knots(science_band, n_knots=8):
    """Uniform log-spaced knots for OMS."""
    return np.logspace(np.log10(science_band[0]), np.log10(science_band[1]), n_knots)


def _add_ghosts(knots_science, science_band):
    """Append ghost knots outside the science band and return (full_knots, ghost_mask)."""
    f_lo, f_hi = science_band

    ghost_low = [f_lo * 0.5]
    ghost_high = [f_hi * 3.0]

    knots = np.unique(np.concatenate([ghost_low, knots_science, ghost_high]))

    eps = 1e-10
    ghost_mask = (knots < f_lo * (1 - eps)) | (knots > f_hi * (1 + eps))
    return knots, ghost_mask


def _init_knot_values(knots, ghost_mask, freq_science, S_init, S_ghost):
    """Set initial log₁₀ PSD values: interpolate for fitted, model for ghosts."""
    log_vals = np.zeros(len(knots))

    # Fitted knots — interpolate in log-log space from the science-band PSD
    log_vals[~ghost_mask] = np.interp(
        np.log10(knots[~ghost_mask]),
        np.log10(freq_science),
        np.log10(S_init),
    )

    # Ghost knots — evaluate parametric model directly
    if np.any(ghost_mask):
        log_vals[ghost_mask] = np.log10(S_ghost)

    return log_vals


# ── public API ───────────────────────────────────────────────────────────────

def build_spline_knots(
    freq,
    science_band=(1e-4, 1e-1),
    instru_cfg=None,
    n_oms_knots=8,
):
    """Place spline knots and initialise their log₁₀-PSD values for TMA and OMS.

    The TMA knots are placed adaptively around the spectral turning point
    (minimum of S_tma in the science band, typically ~8 mHz).  The OMS knots
    are uniformly spaced in log-frequency.  Both sets include *ghost knots*
    outside the science band whose values are held fixed during sampling to
    anchor the spline and prevent extrapolation artefacts.

    Parameters
    ----------
    freq : (N_freq,) array
        Frequency array in Hz (e.g. from ``np.fft.rfftfreq``).
    science_band : tuple of float, optional
        ``(f_min, f_max)`` in Hz.  Default ``(1e-4, 1e-1)``.
    instru_cfg : dict, optional
        Instrument configuration overrides passed to
        :func:`~lisa_noise.modelled.gen_covariance.psds_from_cfg`.
    n_oms_knots : int, optional
        Number of uniformly spaced OMS knots in the science band (default 8).

    Returns
    -------
    knots : dict
        ``'tma'`` and ``'oms'`` sub-dicts, each containing:

        - ``'freq'``        — ``(N_knots,)`` knot frequencies in Hz
        - ``'log10_value'`` — ``(N_knots,)`` initial log₁₀ PSD values
        - ``'ghost_mask'``  — ``(N_knots,)`` bool, ``True`` for fixed ghost knots

    Examples
    --------
    >>> knots = build_spline_knots(freq)
    >>> # Free parameters for MCMC:
    >>> x0_tma = knots['tma']['log10_value'][~knots['tma']['ghost_mask']]
    >>> x0_oms = knots['oms']['log10_value'][~knots['oms']['ghost_mask']]
    """
    # Science-band subset
    f_lo, f_hi = science_band
    mask = (freq >= f_lo) & (freq <= f_hi)
    freq_science = freq[mask]

    # Initial parametric PSDs for knot-value initialisation
    S_tma, S_oms = psds_from_cfg(freq_science, instru_cfg)

    # TMA: adaptive placement around turning point + ghosts
    knots_tma_sci = _place_tma_knots(freq_science, S_tma, science_band)
    knots_tma, ghost_tma = _add_ghosts(knots_tma_sci, science_band)
    S_tma_ghost, _ = psds_from_cfg(knots_tma[ghost_tma], instru_cfg)
    log_vals_tma = _init_knot_values(knots_tma, ghost_tma, freq_science, S_tma, S_tma_ghost)

    # OMS: uniform log-spacing + ghosts
    knots_oms_sci = _place_oms_knots(science_band, n_oms_knots)
    knots_oms, ghost_oms = _add_ghosts(knots_oms_sci, science_band)
    _, S_oms_ghost = psds_from_cfg(knots_oms[ghost_oms], instru_cfg)
    log_vals_oms = _init_knot_values(knots_oms, ghost_oms, freq_science, S_oms, S_oms_ghost)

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


def evaluate_spline(knot_freq, log10_values):
    """Build a natural cubic spline in log₁₀-log₁₀ space and return an evaluator.

    Parameters
    ----------
    knot_freq : (N_knots,) array
        Knot frequencies in Hz.
    log10_values : (N_knots,) array
        log₁₀ PSD values at each knot.

    Returns
    -------
    evaluator : callable
        ``evaluator(freq)`` returns PSD values (linear scale) at the given
        frequencies.
    """
    spline = CubicSpline(np.log10(knot_freq), log10_values, bc_type="natural")
    return lambda freq: 10.0 ** spline(np.log10(freq))


def params_to_psds(params, knots, freq):
    """Reconstruct S_tma(f) and S_oms(f) from an MCMC parameter vector.

    The parameter vector contains log₁₀ PSD values at the *fitted* (non-ghost)
    knots only (TMA first, then OMS).  This function reassembles the full knot
    arrays (inserting fixed ghost values), builds cubic splines in log₁₀-log₁₀
    space, and evaluates them at the requested frequencies.

    Parameters
    ----------
    params : (ndim,) array
        MCMC parameter vector: ``[log10_S_tma_fitted..., log10_S_oms_fitted...]``.
    knots : dict
        Output of :func:`build_spline_knots` with ``'tma'`` and ``'oms'``
        sub-dicts.
    freq : (N_freq,) array
        Frequencies in Hz at which to evaluate the splines.

    Returns
    -------
    S_tma : (N_freq,) array
        Test-mass acceleration PSD in physical units (m²/s⁴/Hz).
    S_oms : (N_freq,) array
        OMS displacement PSD in physical units (m²/Hz).
    """
    tma = knots["tma"]
    oms = knots["oms"]

    n_fitted_tma = int(np.sum(~tma["ghost_mask"]))
    n_fitted_oms = int(np.sum(~oms["ghost_mask"]))

    # Split the parameter vector
    log_tma_fitted = params[:n_fitted_tma]
    log_oms_fitted = params[n_fitted_tma : n_fitted_tma + n_fitted_oms]

    # Reassemble full knot arrays (fitted + ghost)
    log_tma_full = np.empty(len(tma["freq"]))
    log_tma_full[tma["ghost_mask"]] = tma["log10_value"][tma["ghost_mask"]]
    log_tma_full[~tma["ghost_mask"]] = log_tma_fitted

    log_oms_full = np.empty(len(oms["freq"]))
    log_oms_full[oms["ghost_mask"]] = oms["log10_value"][oms["ghost_mask"]]
    log_oms_full[~oms["ghost_mask"]] = log_oms_fitted

    # Evaluate splines
    S_tma = evaluate_spline(tma["freq"], log_tma_full)(freq)
    S_oms = evaluate_spline(oms["freq"], log_oms_full)(freq)

    return S_tma, S_oms
