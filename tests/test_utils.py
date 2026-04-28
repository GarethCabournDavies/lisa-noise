"""Unit tests for lisa_noise.utils.compute_fisher."""

import numpy as np
import jax.numpy as jnp

from lisa_noise.utils import compute_fisher


def _logl(x_true: np.ndarray, scale: float = 1.0):
    """JAX-traceable quadratic log-likelihood with optimum at x_true."""
    x_true_j = jnp.asarray(x_true)

    def logl(params):
        diff = params - x_true_j
        return -0.5 * jnp.dot(diff / scale, diff / scale)

    return logl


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
