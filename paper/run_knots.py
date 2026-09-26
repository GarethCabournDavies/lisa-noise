"""Sensitivity of the fit to the knot configuration (segment 0).

Four configurations: the default (9 adaptive test-mass knots + 8 log-uniform
readout knots), 5 and 12 readout knots, and 9 test-mass knots uniform in log f
instead of adaptive. For each: the single start from the seed and the ±10 dex
zoom scheme, the maximum log-likelihood relative to the injected spectra, the
largest fractional deviation of the fitted spectra from the injected ones over
the band, and the whitened-residual band means. Writes
``paper/output/knots_segment0.json``.

Usage: ``.venv/bin/python paper/run_knots.py``
"""

from __future__ import annotations

import time

import numpy as np

from common import OUT, SCIENCE_BAND, SEED, save_json, setup
from lisa_noise.inference.mle import _jax_objective
from lisa_noise.modelled.knots import (
    build_knots,
    psds_from_cfg,
    _add_ghosts,
    _init_knot_values,
)
from run_mle import lbfgsb, zoom_with_stats, TOL


def uniform_tma_knots(freq: np.ndarray, n_tma: int = 9, n_oms: int = 8) -> dict:
    """Knot dict with ``n_tma`` test-mass knots uniform in log f (readout as default)."""
    knots = build_knots(freq, science_band=SCIENCE_BAND, n_oms_knots=n_oms)
    f_lo, f_hi = SCIENCE_BAND
    freq_sci = freq[(freq >= f_lo) & (freq <= f_hi)]
    S_tma, _ = psds_from_cfg(freq_sci)
    k_sci = np.logspace(np.log10(f_lo), np.log10(f_hi), n_tma)
    k, ghost = _add_ghosts(k_sci, SCIENCE_BAND)
    S_ghost, _ = psds_from_cfg(k[ghost])
    knots["tma"] = dict(
        freq=k,
        ghost_mask=ghost,
        log10_value=_init_knot_values(k, ghost, freq_sci, S_tma, S_ghost),
    )
    return knots


def spectra_deviation(S, x, fgrid):
    out = {}
    for comp in ("tma", "oms"):
        sl = slice(0, S.n_free_tma) if comp == "tma" else slice(S.n_free_tma, None)
        S0 = S.spectrum(comp, S.x0[sl], fgrid)
        Sf = S.spectrum(comp, x[sl], fgrid)
        out[comp] = float(np.abs(Sf / S0 - 1).max())
    return out


def main(segment: int = 0) -> None:
    from lisa_noise.io.read import load_segment
    from common import DATA_FILE

    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    fgrid = np.geomspace(*SCIENCE_BAND, 600)
    configs = {
        "default (9 tm adaptive + 8 oms)": dict(n_oms_knots=8),
        "5 oms knots": dict(n_oms_knots=5),
        "12 oms knots": dict(n_oms_knots=12),
        "9 tm knots uniform in log f": dict(knots=uniform_tma_knots(seg.freq)),
    }
    results = {}
    for label, kw in configs.items():
        S = setup(segment, **kw)
        objective = _jax_objective(S.logl)
        lb, ub = S.bounds
        logL0 = float(S.logl(S.x0))
        t = time.perf_counter()
        r = lbfgsb(objective, S.x0, lb, ub, TOL)
        t_single = time.perf_counter() - t
        t = time.perf_counter()
        res, rounds, polish = zoom_with_stats(
            objective, S.bounds, np.random.default_rng(SEED)
        )
        t_zoom = time.perf_counter() - t
        q = S.whitened(S.model(S.freq, res.x))
        results[label] = dict(
            ndim=S.ndim,
            n_bins=int(S.freq.size),
            setup_s=S.t_setup,
            logL_injected=logL0,
            single=dict(
                dlogL=float(-r.fun) - logL0,
                nit=int(r.nit),
                time=t_single,
                dev=spectra_deviation(S, r.x, fgrid),
                max_abs_dex=float(np.abs(r.x - S.x0).max()),
            ),
            zoom=dict(
                dlogL=float(res.log_likelihood) - logL0,
                time=t_zoom,
                within_10_round0=rounds[0]["within_10"],
                dev=spectra_deviation(S, res.x, fgrid),
                max_abs_dex=float(np.abs(res.x - S.x0).max()),
            ),
            whitened_band_means=S.band_means(q),
            whitened_mean=float(q.mean()),
        )
        print(
            f"{label}: ndim {S.ndim}; single ΔlogL {results[label]['single']['dlogL']:+.2f} "
            f"({t_single:.1f} s), zoom ΔlogL {results[label]['zoom']['dlogL']:+.2f} ({t_zoom:.0f} s); "
            f"max |S/S_inj − 1| single tm {results[label]['single']['dev']['tma']:.3f} "
            f"oms {results[label]['single']['dev']['oms']:.3f}; <q> {q.mean():.4f}"
        )
    save_json(OUT / f"knots_segment{segment}.json", results)
    print("written", OUT / f"knots_segment{segment}.json")


if __name__ == "__main__":
    main()
