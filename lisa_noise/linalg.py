from __future__ import annotations
from typing import Any
import numpy as np

# Array-agnostic type alias
Array = Any


def _inverse_and_logdet_3x3(cov: Array, xp: Any = np) -> tuple[Array, Array]:
    """Analytic inverse and log-determinant of a batch of 3x3 Hermitian matrices.

    Computes the adjugate once and reuses it for both the determinant and
    the inverse, avoiding two separate LU decompositions.

    For numpy the result is laid out as a single (N_f, 3, 3) stack via a
    (9, N_f) intermediate — one allocation vs the original three inner stacks.
    For other backends (JAX) the same xp.stack path is used so JIT can
    optimise memory layout.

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
    # Singular matrices (det=0) produce inf/nan here; the caller handles them
    # via a fallback, so suppress the intermediate numpy warnings.
    with np.errstate(divide="ignore", invalid="ignore"):
        log_det = xp.log(det)
        inv_det = 1.0 / det

        if xp is np:
            # Fast numpy path: stack all 9 scaled elements into (9, N_f), reshape
            # to (3, 3, N_f), then transpose to contiguous (N_f, 3, 3).
            # One allocation for the stack + one for ascontiguousarray vs the
            # original three inner stacks plus one outer stack.
            ca01 = np.conj(adj01)
            ca02 = np.conj(adj02)
            ca12 = np.conj(adj12)
            flat = np.stack(
                [
                    adj00 * inv_det,
                    adj01 * inv_det,
                    adj02 * inv_det,
                    ca01 * inv_det,
                    adj11 * inv_det,
                    adj12 * inv_det,
                    ca02 * inv_det,
                    ca12 * inv_det,
                    adj22 * inv_det,
                ]
            )  # (9, N_f)
            inv = np.ascontiguousarray(flat.reshape(3, 3, -1).transpose(2, 0, 1))
        else:
            # Generic xp path (JAX, etc.) — let the JIT handle layout.
            inv = xp.stack(
                [
                    xp.stack(
                        [adj00 * inv_det, adj01 * inv_det, adj02 * inv_det], axis=-1
                    ),
                    xp.stack(
                        [xp.conj(adj01) * inv_det, adj11 * inv_det, adj12 * inv_det],
                        axis=-1,
                    ),
                    xp.stack(
                        [
                            xp.conj(adj02) * inv_det,
                            xp.conj(adj12) * inv_det,
                            adj22 * inv_det,
                        ],
                        axis=-1,
                    ),
                ],
                axis=-2,
            )

    return inv, log_det
