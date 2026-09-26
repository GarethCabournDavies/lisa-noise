"""Monte Carlo over the starting point of the single L-BFGS-B start.

The single start of ``run_mle.py`` begins at the injected spectra. Here the
start is drawn at random from boxes of increasing half-width about the seed,
with the optimiser, its tolerances and the ±10 dex bounds unchanged, to find
how far from the truth a single start can begin and still reach the maximum,
what it costs, and which knots go astray when it does not.

Success means ending within 10 units of log-likelihood of the zoom maximum of
``run_mle.py`` (the criterion the zoom scheme itself uses). For every start
the wall time, iterations, gradient evaluations, convergence flag and the
departure of each knot from the zoom maximum are recorded.

Outputs ``paper/output/seed_mc_segment{k}.json`` and the LaTeX rows
``paper/output/table_seed_mc_segment{k}.tex``.

Usage: ``.venv/bin/python paper/run_seed_mc.py [segment] [n_starts]``
"""

from __future__ import annotations

import sys
import time

import numpy as np

from common import OUT, SEED, save_json, setup
from lisa_noise.inference.mle import _jax_objective
from run_mle import TOL, lbfgsb

HALF_WIDTHS = (
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0,
)  # dex about the seed; 10 is the whole prior box
DLOGL_SUCCESS = 10.0  # within this of the reference maximum counts as arrived
ASTRAY_DEX = 0.5  # a knot further than this from the reference maximum has gone astray


def main(segment: int = 0, n_starts: int = 20) -> None:
    S = setup(segment)
    objective = _jax_objective(S.logl)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    x_ref, logL_ref = mle["x_zoom20"], float(mle["logL_zoom20"])
    lb, ub = S.bounds
    rng = np.random.default_rng(SEED)
    names = [
        f"{'tm' if n.startswith('tma') else 'oms'} {f * 1e3:.2g} mHz"
        if f < 1e-2
        else f"{'tm' if n.startswith('tma') else 'oms'} {f * 1e3:.0f} mHz"
        for n, f in zip(S.names, S.knot_f)
    ]
    print(f"set-up {S.t_setup:.0f} s; reference maximum logL = {logL_ref:.2f}")

    results = []
    for hw in HALF_WIDTHS:
        lo, hi = np.maximum(S.x0 - hw, lb), np.minimum(S.x0 + hw, ub)
        runs = []
        for i in range(n_starts):
            x_start = rng.uniform(lo, hi)
            t = time.perf_counter()
            r = lbfgsb(objective, x_start, lb, ub, TOL)
            dt = time.perf_counter() - t
            dlogl = logL_ref - float(-r.fun)
            dev = np.asarray(r.x) - x_ref
            at_bound = np.isclose(r.x, lb, atol=1e-6) | np.isclose(r.x, ub, atol=1e-6)
            runs.append(
                dict(
                    dlogl=dlogl,
                    success=bool(dlogl < DLOGL_SUCCESS),
                    converged=bool(r.success),
                    nit=int(r.nit),
                    nfev=int(r.nfev),
                    time=dt,
                    at_bound=int(at_bound.sum()),
                    astray=[names[k] for k in np.flatnonzero(np.abs(dev) > ASTRAY_DEX)],
                    start_dev=(x_start - S.x0).tolist(),
                    dev=dev.tolist(),
                )
            )
            print(
                f"  ±{hw:g} dex start {i:2d}: ΔlogL {dlogl:10.2f}  nit {r.nit:4d}  nfev {r.nfev:4d}"
                f"  {dt:6.1f} s  conv {r.success!s:5}  astray {len(runs[-1]['astray'])}",
                flush=True,
            )
        ok = [u for u in runs if u["success"]]
        bad = [u for u in runs if not u["success"]]
        astray_counts: dict[str, int] = {}
        for u in bad:
            for k in u["astray"]:
                astray_counts[k] = astray_counts.get(k, 0) + 1
        row = dict(
            half_width=hw,
            n=len(runs),
            n_success=len(ok),
            n_converged=sum(u["converged"] for u in runs),
            n_at_bound=sum(u["at_bound"] > 0 for u in runs),
            time_median=float(np.median([u["time"] for u in runs])),
            time_max=float(max(u["time"] for u in runs)),
            nit_median=float(np.median([u["nit"] for u in runs])),
            nfev_median=float(np.median([u["nfev"] for u in runs])),
            dlogl_success_max=float(max([u["dlogl"] for u in ok], default=np.nan)),
            dlogl_fail_median=float(np.median([u["dlogl"] for u in bad]))
            if bad
            else np.nan,
            dlogl_fail_max=float(max([u["dlogl"] for u in bad], default=np.nan)),
            astray_counts=dict(sorted(astray_counts.items(), key=lambda kv: -kv[1])),
            runs=runs,
        )
        results.append(row)
        print(
            f"±{hw:g} dex: {len(ok)}/{len(runs)} reached the maximum; median {row['time_median']:.1f} s, "
            f"{row['nit_median']:.0f} it; failures ΔlogL median {row['dlogl_fail_median']:.1f}; "
            f"astray: {row['astray_counts']}",
            flush=True,
        )

    save_json(
        OUT / f"seed_mc_segment{segment}.json",
        dict(
            segment=segment,
            n_starts=n_starts,
            logL_ref=logL_ref,
            dlogl_success=DLOGL_SUCCESS,
            astray_dex=ASTRAY_DEX,
            names=names,
            rows=results,
        ),
    )

    # LaTeX rows: half-width, reached, converged flag, median time, median iterations,
    # median nfev, worst ΔlogL among failures, the knots that go astray.
    lines = []
    for row in results:
        astray = (
            ", ".join(f"{k} ({v})" for k, v in list(row["astray_counts"].items())[:3])
            or "--"
        )
        fail = (
            "--"
            if np.isnan(row["dlogl_fail_median"])
            else f"{row['dlogl_fail_median']:.0f}"
        )
        lines.append(
            f"$\\pm{row['half_width']:g}$ & {row['n_success']}/{row['n']} & {row['n_converged']}/{row['n']} & "
            f"{row['time_median']:.1f} & {row['nit_median']:.0f} & {row['nfev_median']:.0f} & {fail} & {astray} \\\\"
        )
    (OUT / f"table_seed_mc_segment{segment}.tex").write_text("\n".join(lines) + "\n")
    print("written", OUT / f"seed_mc_segment{segment}.json")


if __name__ == "__main__":
    main(
        int(sys.argv[1]) if len(sys.argv) > 1 else 0,
        int(sys.argv[2]) if len(sys.argv) > 2 else 20,
    )
