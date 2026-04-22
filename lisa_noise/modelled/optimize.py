"""
MLE / MAP optimisation for spline-knot noise estimation.

Because all priors are uniform, the posterior mode equals the MLE exactly.
Finding it with a gradient-based optimiser (L-BFGS-B) instead of MCMC
reduces the number of likelihood evaluations from ~720 000 (40 walkers ×
3 temperatures × 6 000 steps) to O(200–500) — roughly a 1 000× reduction
per segment.

The forward model and likelihood are already JAX-differentiable, so
``jax.value_and_grad`` supplies gradients at no extra cost.

Public API
----------
build_bounds(knots, ...)
    Return a ``scipy.optimize.Bounds`` object encoding the uniform-prior box
    constraints, together with the initial parameter vector ``x0``.

find_mle(log_likelihood_fn, x0, bounds, ...)
    Maximise the log-likelihood inside the prior bounds using L-BFGS-B.
    Returns the full ``scipy.optimize.OptimizeResult``; the MLE lives in
    ``result.x``.

compute_fisher(log_likelihood_fn, x_mle)
    Compute the observed Fisher information matrix (negative Hessian of the
    log-likelihood) at the MLE via ``jax.hessian``.  The inverse gives a
    Gaussian approximation to the posterior covariance.
"""

from __future__ import annotations

import warnings
from typing import Callable, Optional

import numpy as np
import scipy.optimize

try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    _JAX_AVAILABLE = True
except ImportError:
    _JAX_AVAILABLE = False

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _try_build_jax_grad(
    log_likelihood_fn: Callable,
    x0: np.ndarray,
) -> Optional[Callable]:
    """Return a (value, grad) callable using JAX, or None if not possible.

    Returns None when JAX is unavailable or when the likelihood model cannot
    be traced (e.g. it was built with ``xp=numpy`` rather than ``xp=jnp``).
    """
    if not _JAX_AVAILABLE:
        return None

    @jax.jit
    def _neg_logl_and_grad(x):
        return jax.value_and_grad(lambda p: -log_likelihood_fn(p))(x)

    # Probe one evaluation — fails with TracerArrayConversionError if the
    # model internals use numpy ops on JAX tracers.
    try:
        _v, _g = _neg_logl_and_grad(jnp.asarray(x0, dtype=jnp.float64))
        float(_v)  # force device → host
    except Exception:  # noqa: BLE001
        return None

    def _objective(x: np.ndarray) -> tuple:
        val, grad = _neg_logl_and_grad(jnp.asarray(x, dtype=jnp.float64))
        return float(val), np.asarray(grad, dtype=np.float64)

    return _objective


def _build_options(method: str, tol: float, maxiter: int, verbose: bool) -> dict:
    """Return the options dict for the chosen scipy minimiser."""
    if method == "L-BFGS-B":
        return {
            "maxiter": maxiter,
            "gtol": tol,
            "iprint": 1 if verbose else -1,
        }
    if method == "trust-constr":
        return {
            "maxiter": maxiter,
            "gtol": tol,
            "xtol": tol,
            "verbose": 2 if verbose else 0,
        }
    # Generic fallback — not all methods accept all keys, but maxiter is universal
    return {"maxiter": maxiter}


# ---------------------------------------------------------------------------
# Bounds construction
# ---------------------------------------------------------------------------

def build_bounds(
    knots: dict,
    crossover_freq: float = 5e-3,
    prior_width_dominant: float = 4.0,
    prior_width_subdominant: float = 4.0,
) -> tuple[scipy.optimize.Bounds, np.ndarray]:
    """Build L-BFGS-B box constraints from the uniform knot priors.

    Mirrors the logic in :func:`~lisa_noise.sampler.priors.build_priors`
    but returns scipy ``Bounds`` (for the optimiser) instead of an eryn
    ``ProbDistContainer`` (for MCMC).

    Parameters
    ----------
    knots : dict
        Output of :func:`~lisa_noise.modelled.knots.build_knots`, with
        ``'tma'`` and ``'oms'`` sub-dicts each containing ``'freq'``,
        ``'log10_value'``, and ``'ghost_mask'``.
    crossover_freq : float, optional
        Frequency (Hz) below which TMA dominates.  Default 5 mHz.
    prior_width_dominant : float, optional
        Full width of the uniform prior (log₁₀ decades) for knots in their
        dominant frequency region.  Default 4.0.
    prior_width_subdominant : float, optional
        Full width for knots in their subdominant region.  Default 4.0.

    Returns
    -------
    bounds : scipy.optimize.Bounds
        Box constraints for each free parameter.
    x0 : (ndim,) ndarray
        Initial parameter vector (log₁₀ PSD at free knots, TMA then OMS).
    """
    lower, upper, x0_parts = [], [], []

    # TMA: dominant (wide prior) at low-f, subdominant (narrow) at high-f
    tma = knots["tma"]
    for knot_f, log_val, is_ghost in zip(
        tma["freq"], tma["log10_value"], tma["ghost_mask"]
    ):
        if is_ghost:
            continue
        width = (
            prior_width_dominant
            if knot_f <= crossover_freq
            else prior_width_subdominant
        )
        lower.append(log_val - width / 2.0)
        upper.append(log_val + width / 2.0)
        x0_parts.append(log_val)

    # OMS: subdominant (narrow) at low-f, dominant (wide) at high-f
    oms = knots["oms"]
    for knot_f, log_val, is_ghost in zip(
        oms["freq"], oms["log10_value"], oms["ghost_mask"]
    ):
        if is_ghost:
            continue
        width = (
            prior_width_subdominant
            if knot_f <= crossover_freq
            else prior_width_dominant
        )
        lower.append(log_val - width / 2.0)
        upper.append(log_val + width / 2.0)
        x0_parts.append(log_val)

    bounds = scipy.optimize.Bounds(lb=np.array(lower), ub=np.array(upper))
    x0 = np.array(x0_parts)
    return bounds, x0


# ---------------------------------------------------------------------------
# MLE / MAP optimisation
# ---------------------------------------------------------------------------

def find_mle(
    log_likelihood_fn: Callable[[np.ndarray], float],
    x0: np.ndarray,
    bounds: scipy.optimize.Bounds,
    tol: float = 1e-8,
    maxiter: int = 2000,
    use_jax_grad: bool = True,
    verbose: bool = False,
    method: str = "L-BFGS-B",
    x_ref: Optional[np.ndarray] = None,
    fallback_delta: float = 0.0,
) -> scipy.optimize.OptimizeResult:
    """Find the MLE of the knot log₁₀ PSD values.

    Uses scipy's L-BFGS-B (default) with analytic gradients (via JAX) when
    ``use_jax_grad=True``, falling back to finite differences otherwise.

    Parameters
    ----------
    log_likelihood_fn : callable
        Maps a 1-D parameter array to a scalar log-likelihood value.
        Must accept a plain NumPy array (JAX tracing is handled internally).
    x0 : (ndim,) ndarray
        Starting point — typically the parametric knot seed from
        :func:`~lisa_noise.modelled.knots.build_knots`, or the MLE from
        the previous segment for warm-starting.
    bounds : scipy.optimize.Bounds
        Box constraints from :func:`build_bounds`.
    tol : float, optional
        Gradient norm (and function-value change) tolerance for convergence.
        Default 1e-8.
    maxiter : int, optional
        Maximum number of iterations.  Default 2 000.
    use_jax_grad : bool, optional
        If True (default), compile the negative log-likelihood with
        ``jax.jit`` and use ``jax.grad`` for gradient computation.
        Requires JAX to be installed.  Set to False to use scipy's
        built-in finite-difference approximation.
    verbose : bool, optional
        If True, print per-iteration progress.
    method : str, optional
        Scipy minimisation method.  Default ``'L-BFGS-B'``, which is the
        right choice for this problem: smooth, box-constrained, 17 free
        parameters, exact JAX gradients.  ``'trust-constr'`` is also
        supported (more robust near boundary kinks, ~3–5× slower).
    x_ref : (ndim,) ndarray, optional
        Reference parameter vector used as a fallback starting point.
        Typically the parametric seed returned by :func:`build_bounds`.
        When provided, the optimiser result is validated: if
        ``log_likelihood_fn(result.x) < log_likelihood_fn(x_ref) - fallback_delta``
        a second optimisation is run from ``x_ref`` and the better of the
        two solutions is returned.  This catches silent failures caused by
        numerical gradient saturation at extreme starting points (the
        optimiser reports success after one step because the gradient is
        numerically zero far from the optimum).
    fallback_delta : float, optional
        Tolerance for the fallback check.  The fallback is triggered when
        the primary result's log-likelihood is more than ``fallback_delta``
        below ``log_likelihood_fn(x_ref)``.  Default 0.0 (trigger on any
        regression vs the reference).

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        Standard scipy result object.  Key fields:
        ``result.x``        — MLE parameter vector, shape (ndim,)
        ``result.fun``      — negative log-likelihood at MLE
        ``result.success``  — True if converged
        ``result.nit``      — number of iterations
        ``result.message``  — convergence message
    """
    jax_grad_fn = _try_build_jax_grad(log_likelihood_fn, x0) if use_jax_grad else None

    if jax_grad_fn is not None:
        def objective(x: np.ndarray) -> tuple:
            return jax_grad_fn(x)
        jac: bool | str = True
    else:
        def objective(x: np.ndarray) -> float:  # type: ignore[misc]
            return float(-log_likelihood_fn(x))
        jac = "3-point"

    opts = _build_options(method, tol, maxiter, verbose)

    def _run(x_start: np.ndarray) -> scipy.optimize.OptimizeResult:
        return scipy.optimize.minimize(
            objective,
            x0=x_start.astype(np.float64),
            jac=jac,
            method=method,
            bounds=bounds,
            options=opts,
        )

    result = _run(x0)

    # ------------------------------------------------------------------
    # Fallback validation
    # ------------------------------------------------------------------
    # L-BFGS-B can declare success after a single iteration when the
    # gradient is numerically near-zero due to floating-point saturation
    # at extreme starting points (model PSD >> or << data).  The returned
    # solution is not a genuine optimum.  We detect this by comparing the
    # result's log-likelihood to a known-good reference (usually the
    # parametric seed).
    if x_ref is not None and not np.array_equal(x0, x_ref):
        ll_result = float(log_likelihood_fn(result.x))
        ll_ref = float(log_likelihood_fn(x_ref))
        if ll_result < ll_ref - fallback_delta:
            warnings.warn(
                f"MLE from provided x0 returned logL={ll_result:.4f}, which is "
                f"{ll_ref - ll_result:.4f} below the reference point "
                f"(logL={ll_ref:.4f}). This usually means gradient saturation "
                f"at the starting point. Re-running from x_ref.",
                RuntimeWarning,
                stacklevel=2,
            )
            result_ref = _run(x_ref)
            ll_ref_result = float(log_likelihood_fn(result_ref.x))
            if ll_ref_result > ll_result:
                result = result_ref

    return result


# ---------------------------------------------------------------------------
# Uncertainty quantification at the MLE
# ---------------------------------------------------------------------------

def compute_fisher(
    log_likelihood_fn: Callable[[np.ndarray], float],
    x_mle: np.ndarray,
) -> np.ndarray:
    """Compute the observed Fisher information matrix at the MLE.

    The Fisher information is the negative Hessian of the log-likelihood:

        I(θ) = -∂²ℓ/∂θ²

    Its inverse is the Gaussian (Laplace) approximation to the posterior
    covariance.  Diagonal entries give ``var(θᵢ)``, so
    ``sqrt(diag(I⁻¹))`` gives parameter standard errors.

    Parameters
    ----------
    log_likelihood_fn : callable
        Same callable passed to :func:`find_mle`.
    x_mle : (ndim,) ndarray
        MLE from :func:`find_mle`.

    Returns
    -------
    fisher : (ndim, ndim) ndarray
        Observed Fisher information matrix.  Use ``np.linalg.inv(fisher)``
        for the covariance approximation.

    Notes
    -----
    Requires JAX.  For large ``ndim`` the full Hessian is O(ndim²) and
    computed via forward-over-reverse mode differentiation.
    """
    if not _JAX_AVAILABLE:
        raise ImportError("JAX is required for compute_fisher. Install it with: uv add jax")

    x = jnp.asarray(x_mle, dtype=jnp.float64)
    hess = jax.hessian(lambda p: -log_likelihood_fn(p))(x)
    return np.asarray(hess, dtype=np.float64)
