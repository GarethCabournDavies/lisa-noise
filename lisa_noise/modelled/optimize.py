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

find_mle_from_prior(log_likelihood_fn, bounds, ...)
    Repeatedly draw a starting point uniformly from the prior box and call
    ``find_mle``, retrying on explicit or silent failures.  Returns the
    best result found across all attempts.

find_mle_iterative(log_likelihood_fn, bounds, ...)
    Multi-round zooming search.  Each round runs ``n_starts`` independent
    L-BFGS-B optimisations from random prior draws, then recentres the
    search windows on the top-K converged results with ``zoom_factor`` times
    the previous half-width, clipped to the original bounds.  A final polish
    step refines the global best at tight tolerance.  Returns the globally
    best result across all rounds.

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


def find_mle_from_prior(
    log_likelihood_fn: Callable[[np.ndarray], float],
    bounds: scipy.optimize.Bounds,
    *,
    n_starts: int = 10,
    rng: Optional[np.random.Generator] = None,
    tol: float = 1e-8,
    maxiter: int = 2000,
    use_jax_grad: bool = True,
    verbose: bool = False,
    method: str = "L-BFGS-B",
) -> scipy.optimize.OptimizeResult:
    """Find the MLE using a multi-start strategy with random prior draws.

    Runs :func:`find_mle` from ``n_starts`` independent starting points
    drawn uniformly at random from ``bounds``.  All starts are always
    executed; the one with the highest log-likelihood is returned.
    This guards against convergence to local optima or silent failures
    (gradient saturation at extreme starting points).

    Parameters
    ----------
    log_likelihood_fn : callable
        Maps a 1-D parameter array to a scalar log-likelihood value.
    bounds : scipy.optimize.Bounds
        Box constraints; also used as the prior support for sampling.
    n_starts : int, optional
        Number of independent random starts.  Default 10.
    rng : numpy.random.Generator, optional
        Random number generator.  A fresh one is created if not provided.
    tol, maxiter, use_jax_grad, verbose, method
        Forwarded to :func:`find_mle`.

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        Best result found across all starts.  ``result.x`` is the MLE
        estimate; ``result.success`` reflects whether that run converged.
    """
    if rng is None:
        rng = np.random.default_rng()

    best_result: Optional[scipy.optimize.OptimizeResult] = None
    best_ll = -np.inf
    log_likelihoods: list[float] = []

    for start in range(1, n_starts + 1):
        x0 = rng.uniform(bounds.lb, bounds.ub)
        result = find_mle(
            log_likelihood_fn,
            x0,
            bounds,
            tol=tol,
            maxiter=maxiter,
            use_jax_grad=use_jax_grad,
            verbose=verbose,
            method=method,
        )
        ll = float(log_likelihood_fn(result.x))
        log_likelihoods.append(ll)

        if ll > best_ll:
            best_ll = ll
            best_result = result

        status = (
            "OK"
            if (result.success and result.nit > 1)
            else ("silent" if result.nit <= 1 else "failed")
        )
        print(
            f"  start {start:>{len(str(n_starts))}}/{n_starts}  logL={ll:>14.4f}  nit={result.nit:>4}  [{status}]"
        )

    print(f"  best logL={best_ll:.4f}  (start {int(np.argmax(log_likelihoods)) + 1})")
    return best_result


def find_mle_iterative(
    log_likelihood_fn: Callable[[np.ndarray], float],
    bounds: scipy.optimize.Bounds,
    *,
    n_rounds: int = 3,
    n_starts: int = 100,
    zoom_factor: float = 0.5,
    top_k: int = 3,
    rng: Optional[np.random.Generator] = None,
    tol: float = 1e-8,
    polish_tol: float = 1e-14,
    maxiter: int = 2000,
    use_jax_grad: bool = True,
    method: str = "L-BFGS-B",
) -> scipy.optimize.OptimizeResult:
    """Multi-round zooming MLE search with random prior draws.

    Runs ``n_rounds`` rounds of multi-start optimisation.  In round 1 the
    full prior box (``bounds``) is used.  After each round the search windows
    are recentred on the top-K *converged* results from that round, each with
    half-width multiplied by ``zoom_factor``, clipped to the original bounds.
    The next round's ``n_starts`` starts are split evenly across the K centres.
    The number of starts is halved each round (minimum 1 per centre).
    The globally best result across all rounds is always retained.

    After all rounds a final polish step re-runs the optimiser from the global
    best point at a tighter tolerance (``polish_tol``) to extract the last
    digits of precision.

    Improvements over single-centre zooming
    ----------------------------------------
    1. **Top-K multi-centre** — round 2 explores K distinct basins in
       parallel, not just the single best point (which may be a local optimum).
    2. **Converged-only centres** — the zoom centres are chosen only from runs
       that genuinely converged (``success=True`` and ``nit > 1``), preventing
       silent failures from seeding subsequent rounds.
    3. **Polish step** — a final tight optimisation from the best point at
       essentially zero cost (already near the optimum).

    Parameters
    ----------
    log_likelihood_fn : callable
        Maps a 1-D parameter array to a scalar log-likelihood value.
    bounds : scipy.optimize.Bounds
        Original box constraints.  Also used as the prior support for round 1
        and as hard clips for all subsequent rounds.
    n_rounds : int, optional
        Number of zoom rounds.  Default 3.
    n_starts : int, optional
        Number of random starts in round 1.  Halved each subsequent round
        (minimum ``top_k``).  Default 100.
    zoom_factor : float, optional
        Factor by which each parameter's half-width is multiplied after each
        round.  Must be in (0, 1).  Default 0.5 (halve the window).
    top_k : int, optional
        Number of converged centres to keep after each round.  Default 3.
    rng : numpy.random.Generator, optional
        Random number generator.  A fresh one is created if not provided.
    tol : float, optional
        Gradient-norm tolerance for each optimisation run.  Default 1e-8.
    polish_tol : float, optional
        Tighter tolerance for the final polish step.  Default 1e-14.
    maxiter : int, optional
        Maximum iterations per run.  Default 2000.
    use_jax_grad, method
        Forwarded to :func:`find_mle`.

    Returns
    -------
    result : scipy.optimize.OptimizeResult
        Globally best result (after polishing).  ``result.x`` is the MLE
        estimate; ``result.success`` reflects the polish run's convergence.
    """
    if not (0.0 < zoom_factor < 1.0):
        raise ValueError(f"zoom_factor must be in (0, 1), got {zoom_factor}")
    if rng is None:
        rng = np.random.default_rng()

    def _is_converged(r: scipy.optimize.OptimizeResult) -> bool:
        return bool(r.success) and r.nit > 1

    global_best_result: Optional[scipy.optimize.OptimizeResult] = None
    global_best_ll = -np.inf

    # Round 1: single window covering the full prior
    centres = [bounds]  # list of Bounds objects, one per centre
    current_starts = n_starts

    for round_idx in range(1, n_rounds + 1):
        starts_per_centre = max(1, current_starts // len(centres))
        total_starts = starts_per_centre * len(centres)

        half_widths = [(b.ub - b.lb) / 2.0 for b in centres]
        hw_min = min(h.min() for h in half_widths)
        hw_max = max(h.max() for h in half_widths)
        print(
            f"\n── Round {round_idx}/{n_rounds}  "
            f"centres={len(centres)}  starts_per_centre={starts_per_centre}  "
            f"total={total_starts}  "
            f"half-width ∈ [{hw_min:.3g}, {hw_max:.3g}] "
            f"──────────────────"
        )

        round_results: list[tuple[float, scipy.optimize.OptimizeResult]] = []
        global_tag = False
        w = len(str(total_starts))
        abs_start = 0

        for c_idx, centre_bounds in enumerate(centres):
            for _ in range(starts_per_centre):
                abs_start += 1
                x0 = rng.uniform(centre_bounds.lb, centre_bounds.ub)
                result = find_mle(
                    log_likelihood_fn,
                    x0,
                    centre_bounds,
                    tol=tol,
                    maxiter=maxiter,
                    use_jax_grad=use_jax_grad,
                    verbose=False,
                    method=method,
                )
                ll = float(log_likelihood_fn(result.x))
                round_results.append((ll, result))

                global_tag = ll > global_best_ll
                if global_tag:
                    global_best_ll = ll
                    global_best_result = result

                status = (
                    "OK"
                    if _is_converged(result)
                    else ("silent" if result.nit <= 1 else "failed")
                )
                print(
                    f"  start {abs_start:>{w}}/{total_starts}  "
                    f"c={c_idx + 1}  "
                    f"logL={ll:>14.4f}  nit={result.nit:>4}  [{status}]"
                    + ("  ← global best" if global_tag else "")
                )

        round_best_ll = max(ll for ll, _ in round_results)
        print(
            f"  round {round_idx} best  logL={round_best_ll:.4f}  "
            f"global best  logL={global_best_ll:.4f}"
        )

        if round_idx == n_rounds:
            break  # no need to build centres for a non-existent next round

        # Build next round's centres from top-K converged results.
        # Fall back to top-K overall if fewer than top_k runs converged.
        converged = [(ll, r) for ll, r in round_results if _is_converged(r)]
        pool = converged if len(converged) >= top_k else round_results
        pool_sorted = sorted(pool, key=lambda t: t[0], reverse=True)
        top_centres = pool_sorted[:top_k]

        new_half = (bounds.ub - bounds.lb) / 2.0 * (zoom_factor**round_idx)
        centres = []
        for ll_c, r_c in top_centres:
            x_c = r_c.x
            lb_c = np.clip(x_c - new_half, bounds.lb, bounds.ub)
            ub_c = np.clip(x_c + new_half, bounds.lb, bounds.ub)
            centres.append(scipy.optimize.Bounds(lb=lb_c, ub=ub_c))

        current_starts = max(top_k, current_starts // 2)

    # Polish: one final tight optimisation from the global best point
    print(
        f"\n── Polish  (tol={polish_tol}) from global best logL={global_best_ll:.4f} ──"
    )
    polished = find_mle(
        log_likelihood_fn,
        global_best_result.x,
        bounds,
        tol=polish_tol,
        maxiter=maxiter,
        use_jax_grad=use_jax_grad,
        verbose=False,
        method=method,
    )
    ll_polished = float(log_likelihood_fn(polished.x))
    if ll_polished >= global_best_ll:
        global_best_result = polished
        global_best_ll = ll_polished
    print(f"  polished logL={ll_polished:.4f}  (Δ={ll_polished - global_best_ll:.6f})")

    print(
        f"\n── Final  global best logL={global_best_ll:.4f} ─────────────────────────────────"
    )
    return global_best_result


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
        raise ImportError(
            "JAX is required for compute_fisher. Install it with: uv add jax"
        )

    x = jnp.asarray(x_mle, dtype=jnp.float64)
    hess = jax.hessian(lambda p: -log_likelihood_fn(p))(x)
    return np.asarray(hess, dtype=np.float64)
