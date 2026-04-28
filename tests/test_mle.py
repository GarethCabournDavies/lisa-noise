"""Unit tests for lisa_noise.sampler.mle and lisa_noise.modelled.prior."""

import numpy as np
import pytest
import jax.numpy as jnp

from lisa_noise.modelled.prior import build_bounds
from lisa_noise.sampler.mle import (
    MLEResult,
    compute_fisher,
    find_mle,
    find_mle_multistart,
    find_mle_zoom,
)


# ── Shared fixtures and helpers ───────────────────────────────────────────────


@pytest.fixture
def knots():
    """Minimal knots dict: 2 free TMA knots, 2 free OMS knots, ghost knots at edges."""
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


def _simple_bounds(ndim: int, half_width: float = 10.0):
    """Return (lb, ub) tuple as expected by mle.py."""
    return (np.full(ndim, -half_width), np.full(ndim, half_width))


def _logl(x_true: np.ndarray, scale: float = 1.0):
    """JAX-traceable quadratic log-likelihood with optimum at x_true."""
    x_true_j = jnp.asarray(x_true)

    def logl(params):
        diff = params - x_true_j
        return -0.5 * jnp.dot(diff / scale, diff / scale)

    return logl


# ── build_bounds ──────────────────────────────────────────────────────────────


class TestBuildBounds:
    def test_return_types(self, knots):
        (lb, ub), x0 = build_bounds(knots)
        assert isinstance(lb, np.ndarray)
        assert isinstance(ub, np.ndarray)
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
        (lb, ub), x0 = build_bounds(
            knots, prior_width_dominant=4.0, prior_width_subdominant=4.0
        )
        midpoints = (lb + ub) / 2
        np.testing.assert_allclose(midpoints, x0)

    def test_uniform_width_when_dominant_equals_subdominant(self, knots):
        W = 6.0
        (lb, ub), _ = build_bounds(
            knots, prior_width_dominant=W, prior_width_subdominant=W
        )
        np.testing.assert_allclose(ub - lb, W)

    def test_tma_below_crossover_gets_dominant_width(self, knots):
        W_dom, W_sub = 8.0, 2.0
        (lb, ub), _ = build_bounds(
            knots, prior_width_dominant=W_dom, prior_width_subdominant=W_sub
        )
        tma_widths = ub[:2] - lb[:2]
        assert tma_widths[0] == pytest.approx(W_dom)
        assert tma_widths[1] == pytest.approx(W_sub)

    def test_oms_below_crossover_gets_subdominant_width(self, knots):
        W_dom, W_sub = 8.0, 2.0
        (lb, ub), _ = build_bounds(
            knots, prior_width_dominant=W_dom, prior_width_subdominant=W_sub
        )
        oms_widths = ub[2:] - lb[2:]
        assert oms_widths[0] == pytest.approx(W_sub)
        assert oms_widths[1] == pytest.approx(W_dom)

    def test_ghost_knots_excluded(self, knots):
        (lb, ub), x0 = build_bounds(knots)
        n_ghost = sum(knots[k]["ghost_mask"].sum() for k in ("tma", "oms"))
        n_total = sum(len(knots[k]["freq"]) for k in ("tma", "oms"))
        assert len(x0) == n_total - n_ghost
        assert len(lb) == len(x0)

    def test_custom_crossover_freq(self, knots):
        W_dom, W_sub = 8.0, 2.0
        (lb, ub), _ = build_bounds(
            knots,
            crossover_freq=1.0,
            prior_width_dominant=W_dom,
            prior_width_subdominant=W_sub,
        )
        tma_widths = ub[:2] - lb[:2]
        oms_widths = ub[2:] - lb[2:]
        np.testing.assert_allclose(tma_widths, W_dom)
        np.testing.assert_allclose(oms_widths, W_sub)


# ── find_mle ─────────────────────────────────────────────────────────────────


class TestFindMLE:
    def test_1d_finds_optimum(self):
        x_true = np.array([3.0])
        result = find_mle(_logl(x_true), np.array([0.0]), _simple_bounds(1))
        assert isinstance(result, MLEResult)
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_nd_finds_optimum(self):
        x_true = np.arange(5, dtype=float)
        result = find_mle(_logl(x_true), np.zeros(5), _simple_bounds(5))
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_result_attributes(self):
        result = find_mle(_logl(np.array([1.0])), np.array([0.0]), _simple_bounds(1))
        assert hasattr(result, "x")
        assert hasattr(result, "log_likelihood")
        assert hasattr(result, "converged")
        assert hasattr(result, "nit")

    def test_result_stays_within_bounds(self):
        x_true = np.array([1.0, 2.0, 3.0])
        bounds = (np.zeros(3), np.full(3, 5.0))
        result = find_mle(_logl(x_true), np.array([2.0, 2.0, 2.0]), bounds)
        lb, ub = bounds
        assert np.all(result.x >= lb - 1e-10)
        assert np.all(result.x <= ub + 1e-10)

    def test_converged_flag(self):
        x_true = np.array([1.0, -1.0, 2.0])
        result = find_mle(_logl(x_true), np.zeros(3), _simple_bounds(3))
        assert result.converged is True

    def test_log_likelihood_at_optimum(self):
        x_true = np.zeros(3)
        result = find_mle(_logl(x_true), np.array([0.1, 0.1, 0.1]), _simple_bounds(3))
        assert result.log_likelihood == pytest.approx(0.0, abs=1e-6)


# ── find_mle_multistart ───────────────────────────────────────────────────────


class TestFindMLEMultistart:
    def test_finds_optimum(self):
        x_true = np.array([1.0, -1.0, 0.5])
        result = find_mle_multistart(
            _logl(x_true),
            _simple_bounds(len(x_true), half_width=5.0),
            n_starts=5,
            rng=np.random.default_rng(0),
        )
        assert isinstance(result, MLEResult)
        np.testing.assert_allclose(result.x, x_true, atol=1e-3)

    def test_reproducible_with_fixed_rng(self):
        x_true = np.zeros(2)
        logl = _logl(x_true)
        bounds = _simple_bounds(2)
        r1 = find_mle_multistart(
            logl, bounds, n_starts=3, rng=np.random.default_rng(42)
        )
        r2 = find_mle_multistart(
            logl, bounds, n_starts=3, rng=np.random.default_rng(42)
        )
        np.testing.assert_array_equal(r1.x, r2.x)

    def test_n_starts_one(self):
        result = find_mle_multistart(
            _logl(np.array([0.0])),
            _simple_bounds(1),
            n_starts=1,
            rng=np.random.default_rng(0),
        )
        assert hasattr(result, "x")

    def test_returns_best_log_likelihood(self):
        x_true = np.array([2.0, -2.0])
        logl = _logl(x_true)
        bounds = _simple_bounds(2, half_width=8.0)
        result = find_mle_multistart(
            logl, bounds, n_starts=5, rng=np.random.default_rng(1)
        )
        ll_best = float(logl(jnp.asarray(result.x)))
        rng = np.random.default_rng(99)
        lb, ub = bounds
        for _ in range(20):
            x_rand = rng.uniform(lb, ub)
            assert float(logl(jnp.asarray(x_rand))) <= ll_best + 1e-8


# ── find_mle_zoom ─────────────────────────────────────────────────────────────


class TestFindMLEZoom:
    def test_finds_optimum_one_round(self):
        x_true = np.array([1.0, -2.0, 0.5])
        result = find_mle_zoom(
            _logl(x_true),
            _simple_bounds(len(x_true), half_width=5.0),
            n_rounds=1,
            n_starts=10,
            zoom_factor=0.5,
            rng=np.random.default_rng(0),
        )
        assert isinstance(result, MLEResult)
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_finds_optimum_two_rounds(self):
        x_true = np.array([2.0, 1.0, -1.0])
        result = find_mle_zoom(
            _logl(x_true),
            _simple_bounds(len(x_true), half_width=8.0),
            n_rounds=2,
            n_starts=10,
            zoom_factor=0.5,
            rng=np.random.default_rng(0),
        )
        np.testing.assert_allclose(result.x, x_true, atol=1e-4)

    def test_result_within_original_bounds(self):
        x_true = np.array([1.0, -1.0, 2.0, 0.5])
        lb, ub = np.full(4, -3.0), np.full(4, 3.0)
        result = find_mle_zoom(
            _logl(x_true),
            (lb, ub),
            n_rounds=2,
            n_starts=6,
            zoom_factor=0.5,
            rng=np.random.default_rng(7),
        )
        assert np.all(result.x >= lb - 1e-10)
        assert np.all(result.x <= ub + 1e-10)

    def test_polished_result_finite_and_near_optimum(self):
        x_true = np.array([0.5, -0.5])
        logl = _logl(x_true)
        result = find_mle_zoom(
            logl,
            _simple_bounds(2, half_width=5.0),
            n_rounds=1,
            n_starts=5,
            zoom_factor=0.5,
            rng=np.random.default_rng(3),
        )
        assert np.isfinite(result.log_likelihood)
        assert result.log_likelihood > -1.0


# ── compute_fisher ────────────────────────────────────────────────────────────


class TestComputeFisher:
    def test_output_shape(self):
        ndim = 4
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_logl(x_true, scale=2.0), x_true)
        assert fisher.shape == (ndim, ndim)

    def test_symmetric(self):
        x_true = np.array([1.0, -1.0, 0.5])
        fisher = compute_fisher(_logl(x_true), x_true)
        np.testing.assert_allclose(fisher, fisher.T, atol=1e-10)

    def test_diagonal_matches_inverse_scale_squared(self):
        ndim, scale = 3, 2.0
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_logl(x_true, scale=scale), x_true)
        np.testing.assert_allclose(
            np.diag(fisher), np.full(ndim, 1.0 / scale**2), rtol=1e-6
        )

    def test_off_diagonal_near_zero_for_independent_quadratic(self):
        ndim = 4
        x_true = np.zeros(ndim)
        fisher = compute_fisher(_logl(x_true), x_true)
        off_diag = fisher - np.diag(np.diag(fisher))
        np.testing.assert_allclose(off_diag, 0.0, atol=1e-8)

    def test_positive_definite_at_optimum(self):
        x_true = np.zeros(3)
        fisher = compute_fisher(_logl(x_true), x_true)
        assert np.all(np.linalg.eigvalsh(fisher) > 0)

    def test_inverse_gives_identity_covariance(self):
        x_true = np.zeros(3)
        fisher = compute_fisher(_logl(x_true, scale=1.0), x_true)
        np.testing.assert_allclose(np.linalg.inv(fisher), np.eye(3), atol=1e-6)
