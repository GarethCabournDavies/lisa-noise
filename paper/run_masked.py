"""The mask and the frozen geometry on segment 0.

Two checks for Sec. "What each ingredient does":

1. A fit of the bare instrument covariance (no response, no aliased power, no
   taper) with the package's default mask around the zeros, started from the
   seed, and the band means of its whitened residual in the bins the mask
   *keeps*.
2. The whitened residual of the full data model at the injected spectra within
   ±20 bins of the three zeros, with the geometry frozen at the segment start
   (``n_ltt_epochs=1``) and averaged over the segment (``n_ltt_epochs=8``).

Writes ``paper/output/masked_segment0.json``.

Usage: ``.venv/bin/python paper/run_masked.py``
"""

from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp

from common import (
    BAND_EDGES,
    N_LTT_EPOCHS,
    OUT,
    SCIENCE_BAND,
    DATA_FILE,
    save_json,
    setup,
)
from lisa_noise.inference.mle import _jax_objective
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.prior import build_bounds
from run_mle import TOL, lbfgsb


def band_means(freq, q, keep):
    rows = []
    for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        s = (freq >= a) & (freq < b) & keep
        rows.append(
            dict(
                lo=float(a),
                hi=float(b),
                mean=float(q[s].mean()),
                sigma=float(np.sqrt(3.0 / s.sum())),
                n=int(s.sum()),
            )
        )
    return rows


def main(segment: int = 0) -> None:
    out = {}

    # ── 1. bare instrument covariance with the default mask ─────────────────
    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    freq, data, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
    knots = build_knots(freq, science_band=SCIENCE_BAND, n_oms_knots=8)
    bounds, x0 = build_bounds(
        knots, prior_width_dominant=20.0, prior_width_subdominant=20.0
    )
    t = time.perf_counter()
    bare = TDI2NoiseModel(
        freq,
        seg.ltts,
        knots,
        t0=t0,
        xp=jnp,
        delta_t=dt,
        duration=N * dt,
        n_ltt_epochs=N_LTT_EPOCHS,
    )
    C0 = np.asarray(bare(freq, x0))
    mask = np.asarray(build_likelihood_mask(freq, C0))
    keep = mask.astype(bool)
    data_j, freq_j, mask_j = jnp.asarray(data), jnp.asarray(freq), jnp.asarray(mask)

    def _logl(p):
        return log_likelihood(p, freq_j, data_j, bare, N, dt, mask=mask_j, xp=jnp)

    logl = jax.jit(_logl)
    logl(jnp.asarray(x0)).block_until_ready()
    t_setup = time.perf_counter() - t
    t = time.perf_counter()
    r = lbfgsb(_jax_objective(logl), x0, *bounds, TOL)
    t_fit = time.perf_counter() - t
    from lisa_noise.linalg import _inverse_and_logdet_3x3

    def whitened(C):
        inv, _ = _inverse_and_logdet_3x3(np.asarray(C), np)
        return (2.0 * dt / N) * np.real(
            np.einsum("fi,fij,fj->f", np.conj(data), inv, data)
        )

    q_masked = whitened(bare(freq, r.x))
    at_bound = int(np.sum(np.isclose(r.x, bounds[0]) | np.isclose(r.x, bounds[1])))
    out["masked_instrument_fit"] = dict(
        n_masked=int((~keep).sum()),
        n_kept=int(keep.sum()),
        setup_s=t_setup,
        fit_s=t_fit,
        nit=int(r.nit),
        converged=bool(r.success),
        logL=float(-r.fun),
        x_minus_inj=(r.x - x0).tolist(),
        n_at_bound=at_bound,
        band_means_kept=band_means(freq, q_masked, keep),
        mean_kept=float(q_masked[keep].mean()),
    )
    print(
        f"masked bare fit: {(~keep).sum()} bins masked; nit {r.nit}; {t_fit:.1f} s; "
        f"{at_bound} knots at a bound; <q> kept {q_masked[keep].mean():.3f}"
    )
    for row in out["masked_instrument_fit"]["band_means_kept"]:
        print(
            f"   {row['lo']:.0e}-{row['hi']:.0e}: {row['mean']:.2f} ± {row['sigma']:.2f} "
            f"({(row['mean'] - 3) / row['sigma']:+.1f} σ)"
        )

    # ── 2. frozen vs averaged geometry at the injected spectra ──────────────
    out["geometry"] = {}
    for n_ep in (1, N_LTT_EPOCHS):
        S = setup(segment, n_ltt_epochs=n_ep)
        C = S.model(S.freq, S.x0)
        q = S.whitened(C)
        centres = S.null_centres(C)
        rows = {}
        for f0, j in zip(("30", "60", "90"), centres):
            sl = slice(j - 20, j + 21)
            rows[f0] = dict(
                mean=float(q[sl].mean()),
                sigma=float(np.sqrt(3.0 / 41)),
                centre_bin=int(j),
                centre_mHz=float(1e3 * S.freq[j]),
            )
        out["geometry"][f"n_ltt_epochs_{n_ep}"] = dict(
            logL_injected=float(S.logl(S.x0)), zeros=rows, whitened_mean=float(q.mean())
        )
        print(
            f"n_ltt_epochs={n_ep}: logL(inj) {float(S.logl(S.x0)):.2f}; ±20-bin residual at the zeros "
            + ", ".join(f"{k}: {v['mean']:.2f}" for k, v in rows.items())
        )
    save_json(OUT / f"masked_segment{segment}.json", out)
    print("written", OUT / f"masked_segment{segment}.json")


if __name__ == "__main__":
    main()
