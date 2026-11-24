from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.optimize

from lisa_noise.types import Bounds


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
    """Objective returning (value, gradient) via JAX autodiff.

    Assumes log_likelihood_fn is already JAX JIT-compiled.
    """
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    vg = jax.value_and_grad(lambda p: -log_likelihood_fn(p))

    # L-BFGS-B's first trial step is the unit-Hessian Cauchy point, which for
    # a gradient of order 1e5 lands on a corner of the prior box. Out there the
    # likelihood is not finite (it returns its -1e300 fallback, with a zero
    # gradient), and a value that far above the start makes the line search's
    # interpolation collapse: it returns the starting point and L-BFGS-B
    # reports convergence after one iteration. The objective therefore
    # remembers the last finite point and, where the likelihood is not finite,
    # continues linearly from it at its gradient magnitude, which is enough for
    # the line search to backtrack into the finite region.
    last: dict = {}

    def objective(x: np.ndarray) -> tuple:
        v, g = vg(jnp.asarray(x, dtype=jnp.float64))
        v, g = float(v), np.asarray(g, dtype=np.float64)
        if np.isfinite(v) and v < 1e299 and np.all(np.isfinite(g)):
            last["x"], last["v"], last["g"] = np.array(x, dtype=np.float64), v, g
            return v, g
        if not last:
            return 1e30, np.zeros_like(g)
        d = np.asarray(x, dtype=np.float64) - last["x"]
        r = float(np.linalg.norm(d))
        k = float(np.linalg.norm(last["g"]))
        return last["v"] + k * r, k * d / max(r, 1e-300)

    return objective


def _numpy_objective(log_likelihood_fn: Callable) -> Callable:
    """Objective returning only the negative log-likelihood for scipy numerical grad."""

    def objective(x: np.ndarray) -> float:
        return float(-log_likelihood_fn(np.asarray(x, dtype=np.float64)))

    return objective


def _make_objective(
    log_likelihood_fn: Callable, use_jax: bool
) -> tuple[Callable, bool]:
    """Return (objective_fn, provides_gradient)."""
    if use_jax:
        return _jax_objective(log_likelihood_fn), True
    return _numpy_objective(log_likelihood_fn), False


def find_mle(
    log_likelihood_fn: Callable,
    x0: np.ndarray,
    bounds: Bounds,
    tol: float = 1e-8,
    maxiter: int = 2000,
    verbose: bool = False,
    x_ref: np.ndarray | None = None,
    use_jax: bool = False,
) -> MLEResult:
    """Single-start MLE via L-BFGS-B. Good for warm-starting from a previous segment.

    If x_ref is provided and the primary result has lower log-likelihood than
    log_likelihood_fn(x_ref), the optimiser re-runs from x_ref automatically.

    Args
    ----------
    log_likelihood_fn : Callable
        A function that takes a parameter vector and returns the log-likelihood.
    x0 : np.ndarray
        Initial guess for the optimiser.
    bounds : Bounds
        Tuple of (lower_bounds, upper_bounds) for the parameters.
    tol : float
        Gradient-norm tolerance for convergence.
    maxiter : int
        Maximum number of iterations.
    verbose : bool
        If True, print L-BFGS-B progress to stdout.
    x_ref : np.ndarray or None
        Optional reference point. If the result is worse than logL(x_ref),
        the optimiser re-runs from x_ref.
    use_jax : bool
        If True, use JAX autodiff for exact gradients.
        If False (default), let scipy estimate gradients numerically.
    Returns
    ----------
    MLEResult
    """
    lb, ub = bounds
    objective, provides_grad = _make_objective(log_likelihood_fn, use_jax)
    sci_bounds = scipy.optimize.Bounds(lb=lb, ub=ub)  # type: ignore[arg-type]
    opts = {"maxiter": maxiter, "gtol": tol, "iprint": 1 if verbose else -1}

    r = MLEResult._from_scipy(
        scipy.optimize.minimize(
            objective,
            np.asarray(x0, dtype=np.float64),
            jac=provides_grad or None,
            method="L-BFGS-B",
            bounds=sci_bounds,
            options=opts,
        )
    )

    if x_ref is not None:
        x_ref_np = np.asarray(x_ref, dtype=np.float64)
        ll_ref = float(log_likelihood_fn(x_ref_np))
        if r.log_likelihood < ll_ref:
            r = MLEResult._from_scipy(
                scipy.optimize.minimize(
                    objective,
                    x_ref_np,
                    jac=provides_grad or None,
                    method="L-BFGS-B",
                    bounds=sci_bounds,
                    options=opts,
                )
            )

    return r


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
    use_jax: bool = False,
) -> MLEResult:
    """Multi-round zooming MLE. Keeps top-K converged results per round as new centres,
    shrinks windows by zoom_factor, then fine tunes the global best at tight tolerance.

    Parameters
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
    use_jax : bool
        If True, use JAX autodiff for exact gradients.
        If False (default), let scipy estimate gradients numerically.

    Returns
    -------
    MLEResult
    """
    if rng is None:
        rng = np.random.default_rng()
    lb, ub = bounds
    objective, provides_grad = _make_objective(log_likelihood_fn, use_jax)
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
                        jac=provides_grad or None,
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
            jac=provides_grad or None,
            method="L-BFGS-B",
            bounds=sci_bounds_full,
            options={"maxiter": maxiter, "gtol": polish_tol},
        )
    )
