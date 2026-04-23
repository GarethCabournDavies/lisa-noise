from __future__ import annotations
from typing import Any
import numpy as np

# Array-agnostic type alias
Array = Any


def _inverse_and_logdet_3x3(cov: Array, xp: Any = np) -> tuple[Array, Array]:
    """Analytic inverse and log-determinant of a batch of 3x3 Hermitian matrices.

    Computes the adjugate once and reuses it for both the determinant and
    the inverse, avoiding two separate LU decompositions.

    Result is built via a (9, N_f) intermediate stack, reshaped to (3, 3, N_f)
    and transposed to (N_f, 3, 3) — one allocation regardless of backend.

    Parameters
    ----------
    cov : Array
        Batch of Hermitian matrices, shape (N_f, 3, 3).
    xp : module, optional
        Array module (numpy or jax.numpy). Defaults to numpy.

    Returns
    -------
    inv : Array
        Batch of inverse matrices, shape (N_f, 3, 3).
    log_det : Array
        Log-determinants, shape (N_f,).
    """
    C00, C11, C22 = cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2]
    C01, C02, C12 = cov[:, 0, 1], cov[:, 0, 2], cov[:, 1, 2]

    # Adjugate elements — shared between determinant and inverse
    adj00 = C11 * C22 - C12 * xp.conj(C12)
    adj01 = -(C01 * C22 - C02 * xp.conj(C12))
    adj02 = C01 * C12 - C02 * C11
    adj11 = C00 * C22 - C02 * xp.conj(C02)
    adj12 = -(C00 * C12 - C02 * xp.conj(C01))
    adj22 = C00 * C11 - C01 * xp.conj(C01)

    det = xp.real(C00 * adj00 + C01 * xp.conj(adj01) + C02 * xp.conj(adj02))
    # Singular matrices (det=0) produce inf/nan in log and reciprocal;
    # the caller handles them via a fallback value.
    log_det = xp.log(det)
    inv_det = 1.0 / det

    ca01 = xp.conj(adj01)
    ca02 = xp.conj(adj02)
    ca12 = xp.conj(adj12)
    # Stack adjugate elements into (9, N_f), multiply by inv_det in one broadcast
    # pass, then reshape to (N_f, 3, 3). .copy() restores C-contiguity lost by
    # transpose, matching the memory layout needed for downstream einsum.
    inv_stacked = (
        (
            xp.stack([adj00, adj01, adj02, ca01, adj11, adj12, ca02, ca12, adj22])
            * inv_det
        )
        .reshape(3, 3, -1)
        .transpose(2, 0, 1)
    )
    # .copy() restores C-contiguity for numpy's einsum; skip for other backends
    # (JAX manages memory layout automatically).
    inv = inv_stacked.copy() if xp is np else inv_stacked  # (N_f, 3, 3)

    return inv, log_det
