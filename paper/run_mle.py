"""Maximum-likelihood fits for the paper: single start and the zoom scheme.

Produces ``paper/output/mle_segment{k}.npz`` and ``.json`` with

1. the single L-BFGS-B start from the parametric seed (iterations, gradient
   evaluations, wall time, maximum reached);
2. the multi-round zoom scheme of ``lisa_noise.inference.mle.find_mle_zoom``,
   reproduced here step for step so that per-round statistics can be recorded,
   for prior boxes of full width 4, 10 and 20 dex (±2, ±5, ±10 dex per knot);
3. the Laplace approximation at the ±10 dex zoom maximum, from central
   differences of the automatically differentiated gradient.

Usage: ``.venv/bin/python paper/run_mle.py [segment]``
"""

from __future__ import annotations

import sys
import time

import numpy as np
import scipy.optimize

from common import OUT, SEED, laplace, save_json, setup
from lisa_noise.inference.mle import MLEResult, _jax_objective
from lisa_noise.modelled.prior import build_bounds

WIDTHS = (4.0, 10.0, 20.0)  # full prior width in dex
N_STARTS, N_ROUNDS, ZOOM, TOP_K = 100, 3, 0.5, 3
TOL, POLISH_TOL, MAXITER = 1e-8, 1e-14, 2000


def lbfgsb(objective, x0, lb, ub, gtol):
    r = scipy.optimize.minimize(
        objective,
        np.asarray(x0, float),
        jac=True,
        method="L-BFGS-B",
        bounds=scipy.optimize.Bounds(lb=lb, ub=ub),
        options={"maxiter": MAXITER, "gtol": gtol},
    )
    return r


def zoom_with_stats(objective, bounds, rng):
    """``find_mle_zoom`` with the same draws, returning per-round statistics."""
    lb, ub = bounds
    best = None
    centres = [(lb.copy(), ub.copy())]
    n_this_round = N_STARTS
    rounds = []
    for round_idx in range(N_ROUNDS):
        t_round = time.perf_counter()
        results = []
        starts_per_centre = max(1, n_this_round // len(centres))
        nfev = 0
        for lb_c, ub_c in centres:
            for x0 in rng.uniform(lb_c, ub_c, size=(starts_per_centre, len(lb))):
                r = lbfgsb(objective, x0, lb_c, ub_c, TOL)
                nfev += int(r.nfev)
                results.append(MLEResult._from_scipy(r))
                if best is None or results[-1].log_likelihood > best.log_likelihood:
                    best = results[-1]
        conv = [r for r in results if r.converged and r.nit > 1]
        top = sorted(conv or results, key=lambda r: r.log_likelihood, reverse=True)[
            :TOP_K
        ]
        half_width = (ub - lb) * (ZOOM ** (round_idx + 1)) / 2
        centres = [
            (np.clip(r.x - half_width, lb, ub), np.clip(r.x + half_width, lb, ub))
            for r in top
        ]
        logls = np.array([r.log_likelihood for r in results])
        rounds.append(
            dict(
                round=round_idx,
                n_starts=len(results),
                n_converged=len(conv),
                best=float(logls.max()),
                median=float(np.median(logls)),
                within_10=int((logls > logls.max() - 10).sum()),
                within_100=int((logls > logls.max() - 100).sum()),
                nfev=nfev,
                time=time.perf_counter() - t_round,
            )
        )
        n_this_round = max(TOP_K, n_this_round // 2)
    t_pol = time.perf_counter()
    r = lbfgsb(objective, best.x, lb, ub, POLISH_TOL)
    polish = dict(
        nit=int(r.nit),
        nfev=int(r.nfev),
        time=time.perf_counter() - t_pol,
        converged=bool(r.success),
        logL=float(-r.fun),
    )
    return MLEResult._from_scipy(r), rounds, polish


def main(segment: int = 0) -> None:
    S = setup(segment)
    print(f"set-up {S.t_setup:.0f} s; {S.ndim} parameters; {S.freq.size} bins")
    objective = _jax_objective(S.logl)
    logL0 = float(S.logl(S.x0))
    print(f"log L at the injected spectra: {logL0:.2f}")
    summary: dict = dict(
        segment=segment,
        setup_seconds=S.t_setup,
        logL_injected=logL0,
        n_bins=int(S.freq.size),
        ndim=S.ndim,
        info=S.info,
    )

    # ── 1. single start from the seed ───────────────────────────────────────
    lb, ub = S.bounds
    t = time.perf_counter()
    r = lbfgsb(objective, S.x0, lb, ub, TOL)
    t_single = time.perf_counter() - t
    single = dict(
        x=r.x,
        logL=float(-r.fun),
        nit=int(r.nit),
        nfev=int(r.nfev),
        time=t_single,
        converged=bool(r.success),
        message=str(r.message),
    )
    print(
        f"single start from the seed: logL = {single['logL']:.2f}, nit = {single['nit']}, "
        f"nfev = {single['nfev']}, {t_single:.1f} s, converged = {single['converged']}"
    )
    summary["single"] = {k: v for k, v in single.items() if k != "x"}

    # ── 2. zoom scheme at three prior widths ────────────────────────────────
    zoom: dict = {}
    for width in WIDTHS:
        bounds_w, _ = build_bounds(
            S.knots, prior_width_dominant=width, prior_width_subdominant=width
        )
        rng = np.random.default_rng(SEED)
        t = time.perf_counter()
        res, rounds, polish = zoom_with_stats(objective, bounds_w, rng)
        t_zoom = time.perf_counter() - t
        zoom[width] = dict(
            x=res.x,
            logL=float(res.log_likelihood),
            time=t_zoom,
            rounds=rounds,
            polish=polish,
            converged=bool(res.converged),
        )
        print(
            f"zoom ±{width / 2:g} dex: logL = {res.log_likelihood:.2f}, {t_zoom:.0f} s; "
            + "; ".join(
                f"round {d['round']}: {d['n_converged']}/{d['n_starts']} conv, "
                f"best {d['best']:.1f}, {d['within_10']} within 10"
                for d in rounds
            )
        )
        summary[f"zoom_{width:g}"] = {k: v for k, v in zoom[width].items() if k != "x"}

    # ── 3. Laplace at the ±10 dex maximum ───────────────────────────────────
    x_best = zoom[20.0]["x"]
    t = time.perf_counter()
    lap = laplace(S.grad, x_best)
    t_lap = time.perf_counter() - t
    print(
        f"Laplace: {t_lap:.2f} s; eigenvalues of Γ from {lap['eigenvalues'].min():.3g} "
        f"to {lap['eigenvalues'].max():.3g}; positive definite: {lap['positive_definite']}"
    )
    summary["laplace"] = dict(
        time=t_lap,
        positive_definite=lap["positive_definite"],
        eigenvalues=lap["eigenvalues"],
        sigma=lap["sigma"],
        n_nonpositive=lap.get("n_nonpositive", 0),
    )

    np.savez(
        OUT / f"mle_segment{segment}.npz",
        x0=S.x0,
        names=np.array(S.names),
        knot_f=S.knot_f,
        x_single=single["x"],
        logL_single=single["logL"],
        x_zoom4=zoom[4.0]["x"],
        x_zoom10=zoom[10.0]["x"],
        x_zoom20=zoom[20.0]["x"],
        logL_zoom4=zoom[4.0]["logL"],
        logL_zoom10=zoom[10.0]["logL"],
        logL_zoom20=zoom[20.0]["logL"],
        gamma=lap["gamma"],
        sigma_laplace=lap["sigma"],
        eig_laplace=lap["eigenvalues"],
        logL_injected=logL0,
    )
    save_json(OUT / f"mle_segment{segment}.json", summary)
    print("written", OUT / f"mle_segment{segment}.npz")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
