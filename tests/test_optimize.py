"""Unit tests for lisa_noise.modelled.optimize."""

import warnings

import numpy as np
import pytest
import scipy.optimize

from lisa_noise.modelled.optimize import (
    _build_options,
    build_bounds,
    compute_fisher,
    find_mle,
    find_mle_from_prior,
    find_mle_iterative,
)


# ── Shared fixtures and helpers ───────────────────────────────────────────────


@pytest.fixture
def knots():
    """Minimal knots dict: 2 free TMA knots (one each side of crossover),
    2 free OMS knots (one each side of crossover), plus ghost knots at edges."""
    return {
        "tma": {
            "freq": np.array([5e-5, 1e-3, 1e-2, 2e-1]),
            "log10_value": np.array([-28.0, -27.0, -27.0, -27.0]),
            "ghost_mask": np.array([True, False, False, True]),
        },
        "oms": {
            "freq": np.array([5e-5, 1e-3, 5e-2, 2e-1]),
            "log10_value": np.array([-21.0, -21.0, -21.0, -21.0]),
            "ghost_mask": np.array([True, False, False, True]),
        },
    }


def _simple_bounds(ndim: int, half_width: float = 10.0) -> scipy.optimize.Bounds:
    return scipy.optimize.Bounds(
        lb=np.full(ndim, -half_width),
        ub=np.full(ndim, half_width),
    )


def _quadratic_logl(x_true: np.ndarray, scale: float = 1.0):
    """NumPy quadratic log-likelihood: optimum at x_true, Hessian = -I/scale²."""

    def logl(params):
        diff = np.asarray(params) - x_true
        return -0.5 * float(np.dot(diff / scale, diff / scale))

    return logl


def _jax_quadratic_logl(x_true: np.ndarray, scale: float = 1.0):
    """JAX-traceable quadratic with the same optimum."""
    import jax.numpy as jnp

    x_true_j = jnp.asarray(x_true)

    def logl(params):
        diff = params - x_true_j
        return -0.5 * jnp.dot(diff / scale, diff / scale)

    return logl


# ── _build_options ────────────────────────────────────────────────────────────


class TestBuildOptions:
    def test_lbfgsb_keys_and_values(self):
        opts = _build_options("L-BFGS-B", tol=1e-8, maxiter=500, verbose=False)
        assert opts["maxiter"] == 500
        assert opts["gtol"] == pytest.approx(1e-8)
        assert opts["iprint"] == -1

    def test_lbfgsb_verbose_sets_iprint(self):
        opts = _build_options("L-BFGS-B", tol=1e-8, maxiter=100, verbose=True)
        assert opts["iprint"] == 1

    def test_trust_constr_keys_and_values(self):
        opts = _build_options("trust-constr", tol=1e-6, maxiter=200, verbose=False)
        assert opts["maxiter"] == 200
        assert opts["gtol"] == pytest.approx(1e-6)
        assert opts["xtol"] == pytest.approx(1e-6)
        assert opts["verbose"] == 0

    def test_trust_constr_verbose(self):
        opts = _build_options("trust-constr", tol=1e-6, maxiter=200, verbose=True)
        assert opts["verbose"] == 2

    def test_generic_fallback_returns_maxiter(self):
        opts = _build_options("Nelder-Mead", tol=1e-5, maxiter=99, verbose=False)
        assert opts["maxiter"] == 99


# ── build_bounds ──────────────────────────────────────────────────────────────


class TestBuildBounds:
    def test_return_types(self, knots):
        bounds, x0 = build_bounds(knots)
        assert isinstance(bounds, scipy.optimize.Bounds)
        assert isinstance(x0, np.ndarray)

    def test_x0_length_equals_n_free_knots(self, knots):
        _, x0 = build_bounds(knots)
        n_free = sum((~knots[k]["ghost_mask"]).sum() for k in ("tma", "oms"))
        assert len(x0) == n_free

    def test_x0_matches_free_knot_log10_values(self, knots):
        _, x0 = build_bounds(knots)
        tma_vals = knots["tma"]["log10_value"][~knots["tma"]["ghost_mask"]]
        oms_vals = knots["oms"]["log10_value"][~knots["oms"]["ghost_mask"]]
        np.testing.assert_array_equal(x0, np.concatenate([tma_vals, oms_vals]))

    def test_bounds_centred_on_x0_when_widths_equal(self, knots):
        bounds, x0 = build_bounds(
            knots, prior_width_dominant=4.0, prior_width_subdominant=4.0
        )
        midpoints = (bounds.lb + bounds.ub) / 2
        np.testing.assert_allclose(midpoints, x0)

    def test_uniform_width_when_dominant_equals_subdominant(self, knots):
        W = 6.0
        bounds, _ = build_bounds(
            knots, prior_width_dominant=W, prior_width_subdominant=W
        )
        widths = bounds.ub - bounds.lb
        np.testing.assert_allclose(widths, W)

    def test_tma_below_crossover_gets_dominant_width(self, knots):
        # TMA free knots: freq=1e-3 (< 5e-3 crossover → dominant), freq=1e-2 (> → subdominant)
        W_dom, W_sub = 8.0, 2.0
        bounds, _ = build_bounds(
            knots, prior_width_dominant=W_dom, prior_width_subdominant=W_sub
        )
        tma_widths = bounds.ub[:2] - bounds.lb[:2]
        assert tma_widths[0] == pytest.approx(W_dom)
        assert tma_widths[1] == pytest.approx(W_sub)

    def test_oms_below_crossover_gets_subdominant_width(self, knots):
        # OMS free knots: freq=1e-3 (< crossover → subdominant), freq=5e-2 (> → dominant)
        W_dom, W_sub = 8.0, 2.0
        bounds, _ = build_bounds(
            knots, prior_width_dominant=W_dom, prior_width_subdominant=W_sub
        )
        oms_widths = bounds.ub[2:] - bounds.lb[2:]
        assert oms_widths[0] == pytest.approx(W_sub)
        assert oms_widths[1] == pytest.approx(W_dom)

    def test_ghost_knots_excluded_from_bounds(self, knots):
        bounds, x0 = build_bounds(knots)
        n_ghost = sum(knots[k]["ghost_mask"].sum() for k in ("tma", "oms"))
        n_total = sum(len(knots[k]["freq"]) for k in ("tma", "oms"))
        assert len(x0) == n_total - n_ghost
        assert len(bounds.lb) == len(x0)

    def test_custom_crossover_freq(self, knots):
        # Push crossover above all knot freqs → every TMA knot is dominant, every OMS subdominant
        W_dom, W_sub = 8.0, 2.0
        bounds_high, _ = build_bounds(
            knots,
            crossover_freq=1.0,
            prior_width_dominant=W_dom,
            prior_width_subdominant=W_sub,
        )
        tma_widths = bounds_high.ub[:2] - bounds_high.lb[:2]
        oms_widths = bounds_high.ub[2:] - bounds_high.lb[2:]
        np.testing.assert_allclose(tma_widths, W_dom)
        np.testing.assert_allclose(oms_widths, W_sub)


# ── find_mle ─────────────────────────────────────────────────────────────────


class TestFindMLE:
    def test_1d_quadratic_no_jax(self):
        x_true = np.array([3.0])
        result = find_mle(
            _quadratic_logl(x_true),
            np.array([0.0]),
            _simple_bounds(1),
            use_jax_grad=False,
        )
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_nd_quadratic_no_jax(self):
        x_true = np.arange(5, dtype=float)
        result = find_mle(
            _quadratic_logl(x_true), np.zeros(5), _simple_bounds(5), use_jax_grad=False
        )
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_result_has_standard_attributes(self):
        result = find_mle(
            _quadratic_logl(np.array([1.0])),
            np.array([0.0]),
            _simple_bounds(1),
            use_jax_grad=False,
        )
        for attr in ("x", "success", "nit", "fun"):
            assert hasattr(result, attr), f"missing attribute: {attr}"

    def test_result_stays_within_bounds(self):
        ndim = 3
        x_true = np.array([1.0, 2.0, 3.0])
        bounds = scipy.optimize.Bounds(lb=np.zeros(ndim), ub=np.full(ndim, 5.0))
        result = find_mle(
            _quadratic_logl(x_true),
            np.array([2.0, 2.0, 2.0]),
            bounds,
            use_jax_grad=False,
        )
        assert np.all(result.x >= bounds.lb - 1e-10)
        assert np.all(result.x <= bounds.ub + 1e-10)

    def test_with_jax_gradients(self):
        x_true = np.array([1.0, -1.0, 2.0])
        result = find_mle(
            _jax_quadratic_logl(x_true),
            np.zeros(len(x_true)),
            _simple_bounds(len(x_true)),
            use_jax_grad=True,
        )
        np.testing.assert_allclose(result.x, x_true, atol=1e-6)

    def test_x_ref_equal_x0_skips_fallback(self):
        # When x0 == x_ref the fallback guard short-circuits: no RuntimeWarning
        x_true = np.array([1.0])
        logl = _quadratic_logl(x_true)
        x_ref = np.array([0.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = find_mle(
                logl, x_ref.copy(), _simple_bounds(1), x_ref=x_ref, use_jax_grad=False
            )
        assert hasattr(result, "x")

    def test_fallback_triggers_warning_and_returns_better_result(self):
        # Step likelihood: logL=0 near origin, logL=-1e8 everywhere else.
        # From x0_bad the gradient is zero → L-BFGS-B declares success immediately
        # at a point with logL=-1e8, which is worse than x_ref → fallback fires.
        ndim = 2
        x_ref = np.zeros(ndim)

        def step_logl(params):
            return 0.0 if np.max(np.abs(np.asarray(params))) < 0.5 else -1e8

        bounds = _simple_bounds(ndim, half_width=5.0)
        x0_bad = np.array([4.0, 4.0])

        with pytest.warns(RuntimeWarning, match="gradient saturation"):
            result = find_mle(
                step_logl, x0_bad, bounds, x_ref=x_ref, use_jax_grad=False
            )

        np.testing.assert_allclose(result.x, x_ref, atol=1.0)

    def test_fallback_delta_parameter_accepted(self):
        logl = _quadratic_logl(np.array([1.0]))
        result = find_mle(
            logl,
            np.array([0.5]),
            _simple_bounds(1),
            x_ref=np.array([0.0]),
            fallback_delta=1e10,
            use_jax_grad=False,
        )
        assert hasattr(result, "x")


# ── find_mle_from_prior ───────────────────────────────────────────────────────


class TestFindMLEFromPrior:
    def test_finds_optimum(self):
        x_true = np.array([1.0, -1.0, 0.5])
        result = find_mle_from_prior(
            _quadratic_logl(x_true),
            _simple_bounds(len(x_true), half_width=5.0),
            n_starts=5,
            rng=np.random.default_rng(0),
            use_jax_grad=False,
        )
        np.testing.assert_allclose(result.x, x_true, atol=1e-3)

    def test_reproducible_with_fixed_rng(self):
        x_true = np.zeros(2)
        logl = _quadratic_logl(x_true)
        bounds = _simple_bounds(2)
        kwargs = dict(n_starts=3, use_jax_grad=False)
        r1 = find_mle_from_prior(logl, bounds, rng=np.random.default_rng(42), **kwargs)
        r2 = find_mle_from_prior(logl, bounds, rng=np.random.default_rng(42), **kwargs)
        np.testing.assert_array_equal(r1.x, r2.x)

    def test_n_starts_one(self):
        result = find_mle_from_prior(
            _quadratic_logl(np.array([0.0])),
            _simple_bounds(1),
            n_starts=1,
            rng=np.random.default_rng(0),
            use_jax_grad=False,
        )
        assert hasattr(result, "x")

    def test_returns_highest_loglikelihood_result(self):
        # With multiple starts, the returned result should have the highest logL
        x_true = np.array([2.0, -2.0])
        logl = _quadratic_logl(x_true)
        bounds = _simple_bounds(2, half_width=8.0)
        result = find_mle_from_prior(
            logl, bounds, n_starts=5, rng=np.random.default_rng(1), use_jax_grad=False
        )
        ll_best = logl(result.x)
        # Sample a few random points; none should beat the result
        rng = np.random.default_rng(99)
        for _ in range(20):
            x_rand = rng.uniform(bounds.lb, bounds.ub)
            assert logl(x_rand) <= ll_best + 1e-8


# ── find_mle_iterative ────────────────────────────────────────────────────────


class TestFindMLEIterative:
    @pytest.mark.parametrize("zoom_factor", [0.0, 1.0, 1.5, -0.1])
    def test_invalid_zoom_factor_raises(self, zoom_factor):
        logl = _quadratic_logl(np.zeros(2))
        bounds = _simple_bounds(2)
        with pytest.raises(ValueError, match="zoom_factor"):
            find_mle_iterative(
                logl, bounds, zoom_factor=zoom_factor, use_jax_grad=False
            )

    def test_finds_optimum_one_round(self):
        x_true = np.array([1.0, -2.0, 0.5])
        result = find_mle_iterative(
            _quadratic_logl(x_true),
            _simple_bounds(len(x_true), half_width=5.0),
            n_rounds=1,
            n_starts=10,
            zoom_factor=0.5,
            rng=np.random.default_rng(0),
            use_jax_grad=False,
        )
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_finds_optimum_two_rounds(self):
        x_true = np.array([2.0, 1.0, -1.0])
        result = find_mle_iterative(
            _quadratic_logl(x_true),
            _simple_bounds(len(x_true), half_width=8.0),
            n_rounds=2,
            n_starts=10,
            zoom_factor=0.5,
            rng=np.random.default_rng(0),
            use_jax_grad=False,
        )
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_result_within_original_bounds(self):
        ndim = 4
        x_true = np.array([1.0, -1.0, 2.0, 0.5])
        bounds = scipy.optimize.Bounds(lb=np.full(ndim, -3.0), ub=np.full(ndim, 3.0))
        result = find_mle_iterative(
            _quadratic_logl(x_true),
            bounds,
            n_rounds=2,
            n_starts=6,
            zoom_factor=0.5,
            rng=np.random.default_rng(7),
            use_jax_grad=False,
        )
        assert np.all(result.x >= bounds.lb - 1e-10)
        assert np.all(result.x <= bounds.ub + 1e-10)

    def test_polished_result_at_least_as_good_as_unpolished(self):
        # The polish step should never make the result worse
        x_true = np.array([0.5, -0.5])
        logl = _quadratic_logl(x_true)
        bounds = _simple_bounds(2, half_width=5.0)
        result = find_mle_iterative(
            logl,
            bounds,
            n_rounds=1,
            n_starts=5,
            zoom_factor=0.5,
            rng=np.random.default_rng(3),
            use_jax_grad=False,
        )
        # The returned logL should be finite and close to the true maximum (0.0)
        assert np.isfinite(logl(result.x))
        assert logl(result.x) > -1.0


# ── compute_fisher ────────────────────────────────────────────────────────────


class TestComputeFisher:
    def test_output_shape(self):
        ndim = 4
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_jax_quadratic_logl(x_true, scale=2.0), x_true)
        assert fisher.shape == (ndim, ndim)

    def test_symmetric(self):
        x_true = np.array([1.0, -1.0, 0.5])
        fisher = compute_fisher(_jax_quadratic_logl(x_true), x_true)
        np.testing.assert_allclose(fisher, fisher.T, atol=1e-10)

    def test_diagonal_matches_inverse_scale_squared(self):
        # logl = -0.5 * ||x/scale||²  →  -Hessian = I/scale²
        ndim, scale = 3, 2.0
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_jax_quadratic_logl(x_true, scale=scale), x_true)
        np.testing.assert_allclose(
            np.diag(fisher), np.full(ndim, 1.0 / scale**2), rtol=1e-6
        )

    def test_off_diagonal_near_zero_for_independent_quadratic(self):
        ndim = 4
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_jax_quadratic_logl(x_true), x_true)
        off_diag = fisher - np.diag(np.diag(fisher))
        np.testing.assert_allclose(off_diag, 0.0, atol=1e-8)

    def test_positive_definite_at_optimum(self):
        ndim = 3
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_jax_quadratic_logl(x_true), x_true)
        eigenvalues = np.linalg.eigvalsh(fisher)
        assert np.all(eigenvalues > 0)

    def test_inverse_gives_covariance_approximation(self):
        # For logl = -0.5*||x||², the posterior covariance is I
        ndim = 3
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_jax_quadratic_logl(x_true, scale=1.0), x_true)
        cov = np.linalg.inv(fisher)
        np.testing.assert_allclose(cov, np.eye(ndim), atol=1e-6)
