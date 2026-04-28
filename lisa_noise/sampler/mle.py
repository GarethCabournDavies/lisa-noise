from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class MLEResult:
    """Holds the result of an MLE optimisation run."""

    x: np.ndarray  # optimised parameter vector (log10 PSD knot values)
    log_likelihood: float
    converged: bool  # scipy.OptimizeResult.success
    nit: int  # number of L-BFGS-B iterations

    @classmethod
    def _from_scipy(cls, r: scipy.optimize.OptimizeResult) -> "MLEResult":
        return cls(r.x, float(-r.fun), bool(r.success), r.nit)


def _jax_objective(log_likelihood_fn: Callable) -> Callable:
    """
    JIT-compiled callable for scipy.minimize(jac=True).
    Args
    ----------
    log_likelihood_fn: Callable
        A function that takes a parameter vector and returns the log-likelihood.
    """
    vg = jax.jit(jax.value_and_grad(lambda p: -log_likelihood_fn(p)))

    def objective(x: np.ndarray) -> tuple:
        v, g = vg(jnp.asarray(x, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    return objective


Bounds = tuple[np.ndarray, np.ndarray]  # (lb, ub)


def find_mle(
    log_likelihood_fn: Callable,
    x0: np.ndarray,
    bounds: Bounds,
    tol: float = 1e-8,
    maxiter: int = 2000,
) -> MLEResult:
    """Single-start MLE via L-BFGS-B. Good for warm-starting from a previous segment.
    Args
    ----------
    log_likelihood_fn: Callable
        A function that takes a parameter vector and returns the log-likelihood.
    x0: np.ndarray
        Initial guess for the MLE.
    bounds: Bounds
        Tuple of (lower_bounds, upper_bounds) for the parameters.
    tol: float
        Tolerance for convergence (gradient norm).
    maxiter: int
        Maximum number of iterations for the optimiser.
    Returns
    ----------
    MLEResult"""
    lb, ub = bounds
    r = scipy.optimize.minimize(
        _jax_objective(log_likelihood_fn),
        np.asarray(x0, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=scipy.optimize.Bounds(lb=lb, ub=ub),
        options={"maxiter": maxiter, "gtol": tol},
    )
    return MLEResult._from_scipy(r)


def find_mle_multistart(
    log_likelihood_fn: Callable,
    bounds: Bounds,
    *,
    n_starts: int = 100,
    rng: np.random.Generator | None = None,
    tol: float = 1e-8,
    polish_tol: float = 1e-14,
    maxiter: int = 2000,
) -> MLEResult:
    """MLE from n_starts random prior draws; polishes the best result at tight tolerance.
     Args
    ----------
    log_likelihood_fn: Callable
        A function that takes a parameter vector and returns the log-likelihood.
    bounds: Bounds
        Tuple of (lower_bounds, upper_bounds) for the parameters.
    n_starts: int
        Number of random initial points to try.
    rng: np.random.Generator | None
        Optional random number generator for reproducibility. If None, a new generator is created.
    tol: float
        Tolerance for convergence (gradient norm) in the initial multistart phase.
    polish_tol: float
        Tolerance for convergence in the final polishing phase.
    maxiter: int
        Maximum number of iterations for the optimiser in both phases.
    Returns
    ----------
    MLEResult"""
    if rng is None:
        rng = np.random.default_rng()
    lb, ub = bounds
    objective = _jax_objective(log_likelihood_fn)
    sci_bounds = scipy.optimize.Bounds(lb=lb, ub=ub)
    opts = {"maxiter": maxiter, "gtol": tol}
    best: MLEResult | None = None
    for x0 in rng.uniform(lb, ub, size=(n_starts, len(lb))):
        r = MLEResult._from_scipy(
            scipy.optimize.minimize(
                objective,
                x0.astype(np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=sci_bounds,
                options=opts,
            )
        )
        if best is None or r.log_likelihood > best.log_likelihood:
            best = r
    return MLEResult._from_scipy(
        scipy.optimize.minimize(
            objective,
            best.x,
            jac=True,
            method="L-BFGS-B",
            bounds=sci_bounds,
            options={"maxiter": maxiter, "gtol": polish_tol},
        )
    )


def find_mle_zoom(
    log_likelihood_fn: Callable,
    bounds: Bounds,
    *,
    n_rounds: int = 3,
    n_starts: int = 100,
    zoom_factor: float = 0.5,
    top_k: int = 3,
    rng: np.random.Generator | None = None,
    tol: float = 1e-8,
    polish_tol: float = 1e-14,
    maxiter: int = 2000,
) -> MLEResult:
    """Multi-round zooming MLE. Keeps top-K converged results per round as new centres,
    shrinks windows by zoom_factor, then fine tunes the global best at tight tolerance.
    Args
    ----------
    log_likelihood_fn: Callable
        A function that takes a parameter vector and returns the log-likelihood.
    bounds: Bounds
        Tuple of (lower_bounds, upper_bounds) for the parameters.
    n_rounds: int
        Number of zoom rounds to perform.
    n_starts: int
        Total number of random initial points to try across all rounds (divided among centres).
    zoom_factor: float
        Factor by which to shrink the search windows each round (e.g., 0.5 halves the width).
    top_k: int
        Number of top results to keep as centres for the next round.
    rng: np.random.Generator | None
        Optional random number generator for reproducibility. If None, a new generator is created.
    tol: float
        Tolerance for convergence (gradient norm) in the zoom rounds.
    polish_tol: float
        Tolerance for convergence in the final polishing phase.
    maxiter: int
        Maximum number of iterations for the optimiser in both the zoom rounds and polishing phase.
    Returns
    ----------
    MLEResult"""
    if rng is None:
        rng = np.random.default_rng()
    lb, ub = bounds
    objective = _jax_objective(log_likelihood_fn)
    sci_bounds_full = scipy.optimize.Bounds(lb=lb, ub=ub)
    opts = {"maxiter": maxiter, "gtol": tol}

    best: MLEResult | None = None
    centres = [(lb.copy(), ub.copy())]
    n_this_round = n_starts

    for round_idx in range(n_rounds):
        results = []
        starts_per_centre = max(1, n_this_round // len(centres))
        for lb_c, ub_c in centres:
            sci_bounds = scipy.optimize.Bounds(lb=lb_c, ub=ub_c)
            for x0 in rng.uniform(lb_c, ub_c, size=(starts_per_centre, len(lb))):
                r = MLEResult._from_scipy(
                    scipy.optimize.minimize(
                        objective,
                        x0.astype(np.float64),
                        jac=True,
                        method="L-BFGS-B",
                        bounds=sci_bounds,
                        options=opts,
                    )
                )
                results.append(r)
                if best is None or r.log_likelihood > best.log_likelihood:
                    best = r
        top = sorted(
            [r for r in results if r.converged and r.nit > 1] or results,
            key=lambda r: r.log_likelihood,
            reverse=True,
        )[:top_k]
        half_width = (ub - lb) * (zoom_factor ** (round_idx + 1)) / 2
        centres = [
            (np.clip(r.x - half_width, lb, ub), np.clip(r.x + half_width, lb, ub))
            for r in top
        ]
        n_this_round = max(top_k, n_this_round // 2)

    return MLEResult._from_scipy(
        scipy.optimize.minimize(
            objective,
            best.x,
            jac=True,
            method="L-BFGS-B",
            bounds=sci_bounds_full,
            options={"maxiter": maxiter, "gtol": polish_tol},
        )
    )


def compute_fisher(log_likelihood_fn: Callable, x_mle: np.ndarray) -> np.ndarray:
    """Fisher information I(θ) = -∂²ℓ/∂θ² at the MLE. Inverse gives Laplace covariance.
    Args
    ----------
    log_likelihood_fn: Callable
        A function that takes a parameter vector and returns the log-likelihood.
    x_mle: np.ndarray
        The parameter vector at which to compute the Fisher information (e.g., the MLE).
    Returns
    ----------
    np.ndarray
        The Fisher information matrix evaluated at x_mle.
    """
    x = jnp.asarray(x_mle, dtype=jnp.float64)
    return np.asarray(jax.hessian(lambda p: -log_likelihood_fn(p))(x), dtype=np.float64)
