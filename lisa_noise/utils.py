import jax
import jax.numpy as jnp
import numpy as np
from typing import Callable

jax.config.update("jax_enable_x64", True)


# Licensed under an apache style license -- see LICENSE.md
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
    jnp.ndarray
        The Fisher information matrix evaluated at x_mle.
    """
    x = jnp.asarray(x_mle, dtype=jnp.float64)
    return jax.hessian(lambda p: -log_likelihood_fn(p))(x)
