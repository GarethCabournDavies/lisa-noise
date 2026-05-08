from __future__ import annotations
from typing import Any
import numpy as np
from lisa_noise.inference.dataclasses import InferenceData


class Inference:
    """
    The class selects the configured method (MLE or sampler)
    """

    def __init__(
        self,
        method: str,
        options: dict[str, Any] | None = None,
        use_jax: bool = False,
    ) -> None:
        self.method = method
        self.options = options or {}
        self.use_jax = use_jax

    def run(
        self,
        log_likelihood: Any,
        bounds: tuple[np.ndarray, np.ndarray],
        param_names: list[str] | None = None,
    ) -> InferenceData:
        """Run inference for the configured method."""
        if self.method == "mle":
            return self._run_mle(log_likelihood, bounds, param_names)
        if self.method == "sampler":
            return self._run_sampler(log_likelihood, bounds, param_names)
        raise ValueError(
            f"Unknown inference method {self.method!r}. Supported: 'mle', 'sampler'."
        )

    def _run_mle(
        self,
        log_likelihood: Any,
        bounds: tuple[np.ndarray, np.ndarray],
        param_names: list[str] | None,
    ) -> InferenceData:
        """Run MLE optimisation and return ``InferenceData``."""
        from lisa_noise.inference.mle import find_mle_zoom

        result = find_mle_zoom(
            log_likelihood,
            bounds,
            use_jax=self.use_jax,
            **self.options,
        )
        return InferenceData(
            method="mle",
            MLE=_params_to_dict(np.asarray(result.x), param_names),
            diagnostics={
                "converged": bool(result.converged),
                "nit": int(result.nit),
                "log_likelihood": float(result.log_likelihood),
            },
        )

    def _run_sampler(
        self,
        log_likelihood: Any,
        bounds: tuple[np.ndarray, np.ndarray],
        param_names: list[str] | None,
    ) -> InferenceData:
        """Run sampler backend and return ``InferenceData``.

        The sampler module is intentionally behind one adapter entry point.
        """
        raise NotImplementedError("Sampler backend not yet implemented.")


def _params_to_dict(params: np.ndarray, names: list[str] | None) -> dict[str, float]:
    """Convert parameter vector to a named dict."""
    params = np.asarray(params, dtype=float).ravel()
    if not names:
        names = [f"param_{idx}" for idx in range(params.size)]
    return {name: float(params[idx]) for idx, name in enumerate(names)}
