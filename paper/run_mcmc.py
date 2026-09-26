"""Parallel-tempered MCMC for the paper, warm-started from the zoom MLE.

Runs eryn's ``EnsembleSampler`` (40 walkers × 3 temperatures) on the full data
model with the uniform ±10 dex prior box, the walkers started in a small ball
around the ±10 dex zoom maximum of ``run_mle.py``. The likelihood is evaluated
for all walkers at once through ``jax.vmap``. Writes
``paper/output/mcmc_segment{k}.npz`` with the cold chain after burn-in, the
per-sample log-likelihoods, acceptance fractions and timings, and the posterior
percentile bands of the XYZ auto- and cross-spectra (data model and instrument
covariance) evaluated on a thinned subset of the chain.

Usage: ``.venv/bin/python paper/run_mcmc.py [segment] [nsteps] [burn]``
"""

from __future__ import annotations

import sys
import time

import numpy as np

import jax.numpy as jnp

from common import OUT, PAIRS, SEED, save_json, setup

# eryn 1.2.6 uses np.in1d, removed in NumPy 2.0
if not hasattr(np, "in1d"):
    np.in1d = lambda a, b, **kw: np.isin(a, b, **kw).ravel()  # type: ignore[attr-defined]

NWALKERS, NTEMPS = 40, 3
BALL_DEX = 0.05  # start-ball width where the Laplace width is unusable
N_BAND_SAMPLES = 400  # posterior draws used for the spectral bands
PERCENTILES = (5.0, 16.0, 50.0, 84.0, 95.0)


def main(segment: int = 0, nsteps: int = 2000, burn: int = 500) -> None:
    from eryn.ensemble import EnsembleSampler
    from eryn.prior import ProbDistContainer, uniform_dist

    S = setup(segment)
    print(f"set-up {S.t_setup:.0f} s")
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    x_mle = mle["x_zoom20"]
    sigma = np.asarray(mle["sigma_laplace"])
    lb, ub = S.bounds
    ndim = S.ndim

    # Start ball: the Laplace width where it is finite and small, BALL_DEX otherwise.
    scale = np.where(
        np.isfinite(sigma) & (sigma > 0) & (sigma < BALL_DEX), sigma, BALL_DEX
    )
    rng = np.random.default_rng(SEED)
    start = x_mle + scale * rng.standard_normal((NTEMPS, NWALKERS, ndim))
    start = np.clip(start, lb + 1e-6, ub - 1e-6)

    priors = ProbDistContainer({i: uniform_dist(lb[i], ub[i]) for i in range(ndim)})

    n_calls = [0]

    def log_like(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        n_calls[0] += X.shape[0]
        out = []
        for i in range(0, X.shape[0], NWALKERS):
            out.append(np.asarray(S.logl_batch(jnp.asarray(X[i : i + NWALKERS]))))
        return np.concatenate(out)

    sampler = EnsembleSampler(
        NWALKERS,
        ndim,
        log_like,
        priors,
        vectorize=True,
        tempering_kwargs=dict(ntemps=NTEMPS),
    )
    t = time.perf_counter()
    sampler.run_mcmc(start, nsteps, burn=burn, progress=True)
    t_run = time.perf_counter() - t
    print(
        f"{nsteps} steps ({burn} burned) in {t_run / 60:.1f} min, "
        f"{n_calls[0]} likelihood calls, {1e3 * t_run / n_calls[0]:.2f} ms per call"
    )

    chain = next(iter(sampler.get_chain().values()))[
        :, 0
    ]  # (nsteps-burn, nwalkers, 1, ndim)
    samples = chain.reshape(-1, ndim)
    logl = sampler.get_log_like()[:, 0].reshape(-1)
    acc = np.asarray(sampler.acceptance_fraction)
    i_map = int(np.argmax(logl))
    x_map = samples[i_map]
    print(
        f"{samples.shape[0]} cold-chain samples; acceptance (cold) {acc[0].mean():.3f}; "
        f"MAP logL {logl[i_map]:.2f} vs zoom MLE {float(mle['logL_zoom20']):.2f}"
    )

    # Integrated autocorrelation time per parameter (cold chain, walker-averaged).
    try:
        from emcee.autocorr import integrated_time

        tau = integrated_time(chain[:, :, 0, :], quiet=True)
    except Exception:  # pragma: no cover - emcee optional
        tau = np.full(ndim, np.nan)

    # ── posterior bands of the spectra ───────────────────────────────────────
    idx = rng.choice(
        samples.shape[0], size=min(N_BAND_SAMPLES, samples.shape[0]), replace=False
    )
    nf = S.freq.size
    diag_data = np.empty((idx.size, nf, 3), dtype=np.float32)
    diag_inst = np.empty((idx.size, nf, 3), dtype=np.float32)
    csd_data = np.empty((idx.size, nf, 3), dtype=np.complex64)
    csd_inst = np.empty((idx.size, nf, 3), dtype=np.complex64)
    t = time.perf_counter()
    for n, i in enumerate(idx):
        p = jnp.asarray(samples[i])
        Cd = np.asarray(S.model(S.freq, p))
        Ci = np.asarray(S.model.unwindowed(S.freq, p))
        diag_data[n] = np.real(np.diagonal(Cd, axis1=1, axis2=2))
        diag_inst[n] = np.real(np.diagonal(Ci, axis1=1, axis2=2))
        for m, (a, b, _) in enumerate(PAIRS):
            csd_data[n, :, m] = Cd[:, a, b]
            csd_inst[n, :, m] = Ci[:, a, b]
    print(f"bands from {idx.size} draws in {time.perf_counter() - t:.0f} s")
    pct = np.array(PERCENTILES)
    bands = dict(
        diag_data=np.percentile(diag_data, pct, axis=0),
        diag_inst=np.percentile(diag_inst, pct, axis=0),
        csd_data_re=np.percentile(np.real(csd_data), pct, axis=0),
        csd_data_im=np.percentile(np.imag(csd_data), pct, axis=0),
        csd_inst_re=np.percentile(np.real(csd_inst), pct, axis=0),
        csd_inst_im=np.percentile(np.imag(csd_inst), pct, axis=0),
        csd_data_abs=np.percentile(np.abs(csd_data), pct, axis=0),
    )

    np.savez(
        OUT / f"mcmc_segment{segment}.npz",
        samples=samples,
        logl=logl,
        x_map=x_map,
        acceptance=acc,
        tau=np.asarray(tau),
        start=start,
        percentiles=pct,
        nsteps=nsteps,
        burn=burn,
        nwalkers=NWALKERS,
        ntemps=NTEMPS,
        time_seconds=t_run,
        n_calls=n_calls[0],
        freq=S.freq,
        **bands,
    )
    save_json(
        OUT / f"mcmc_segment{segment}.json",
        dict(
            segment=segment,
            nsteps=nsteps,
            burn=burn,
            nwalkers=NWALKERS,
            ntemps=NTEMPS,
            time_seconds=t_run,
            n_calls=n_calls[0],
            ms_per_call=1e3 * t_run / n_calls[0],
            acceptance_cold=float(acc[0].mean()),
            acceptance_all=acc.mean(axis=1),
            logL_map=float(logl[i_map]),
            logL_zoom20=float(mle["logL_zoom20"]),
            tau=np.asarray(tau),
            n_samples=int(samples.shape[0]),
            posterior_mean=samples.mean(axis=0),
            posterior_std=samples.std(axis=0),
            x_mle=x_mle,
            names=list(S.names),
        ),
    )
    print("written", OUT / f"mcmc_segment{segment}.npz")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*args)
