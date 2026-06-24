from dataclasses import dataclass
from typing import Callable

import numpy as np

from lisa_noise.types import Bounds

# eryn 1.2.6 uses np.in1d which was removed in NumPy 2.0; patch it back.
if not hasattr(np, "in1d"):
    np.in1d = lambda ar1, ar2, **kw: np.isin(ar1, ar2, **kw).ravel()  # type: ignore[attr-defined]


@dataclass(frozen=True)
class SamplerResult:
    """Holds the result of an eryn MCMC run."""

    samples: np.ndarray  # cold-chain posterior samples, (n_samples, ndim)
    mle: np.ndarray  # highest-likelihood sample (MAP point), (ndim,)
    log_likelihood: np.ndarray  # per-sample log-likelihood, (n_samples,)
    acceptance_fraction: float  # mean cold-chain acceptance fraction
    n_steps: int  # number of MCMC steps taken


def run_sampler(
    log_likelihood_fn: Callable,
    bounds: Bounds,
    *,
    nwalkers: int = 40,
    nsteps: int = 6000,
    ntemps: int = 3,
    burn: int = 0,
    thin: int = 1,
    progress: bool = True,
    rng: np.random.Generator | None = None,
) -> SamplerResult:
    """Sample the posterior with eryn's parallel-tempered ``EnsembleSampler``.

    Uniform priors are built directly from ``bounds`` (one per dimension), so
    this needs only the box constraints the rest of the pipeline already builds.

    Args
    ----------
    log_likelihood_fn : Callable
        A function that takes a parameter vector and returns the log-likelihood.
    bounds : Bounds
        Tuple of (lower_bounds, upper_bounds) for the parameters.
    nwalkers : int
        Number of walkers per temperature.
    nsteps : int
        Number of MCMC steps to run.
    ntemps : int
        Number of temperatures for parallel tempering.
    burn : int
        Number of initial steps discarded from the returned chain.
    thin : int
        Keep every ``thin``-th step in the returned chain.
    progress : bool
        If True, show the eryn progress bar.
    rng : np.random.Generator | None
        Optional random number generator for reproducible starting points.

    Returns
    ----------
    SamplerResult
    """
    from eryn.ensemble import EnsembleSampler
    from eryn.prior import ProbDistContainer, uniform_dist

    if rng is None:
        rng = np.random.default_rng()
    lb, ub = np.asarray(bounds[0]), np.asarray(bounds[1])
    ndim = len(lb)

    # eryn needs a plain float; coerce in case the likelihood is a JAX scalar.
    def log_like(params: np.ndarray) -> float:
        return float(log_likelihood_fn(np.asarray(params, dtype=np.float64)))

    priors = ProbDistContainer(
        {i: uniform_dist(lb[i], ub[i]) for i in range(ndim)}
    )
    start_params = np.tile(rng.uniform(lb, ub, size=(nwalkers, ndim)), (ntemps, 1, 1))

    ensemble = EnsembleSampler(
        nwalkers,
        ndim,
        log_like,
        priors,
        tempering_kwargs=dict(ntemps=ntemps),
    )
    ensemble.run_mcmc(start_params, nsteps, burn=burn, progress=progress)

    # Cold chain (temperature 0); flatten walkers and any leaf dimension.
    chain = ensemble.get_chain(thin=thin)
    cold = next(iter(chain.values()))[:, 0]  # (nsteps, nwalkers, nleaves, ndim)
    samples = cold.reshape(-1, ndim)

    log_like_chain = ensemble.get_log_like(thin=thin)[:, 0]  # (nsteps, nwalkers)
    log_like_flat = log_like_chain.reshape(-1)

    # Best-fit (MAP) point: the drawn sample with the highest likelihood.
    best_idx = int(np.argmax(log_like_flat))

    return SamplerResult(
        samples=samples,
        mle=samples[best_idx],
        log_likelihood=log_like_flat,
        acceptance_fraction=float(np.mean(ensemble.acceptance_fraction[0])),
        n_steps=int(nsteps),
    )
