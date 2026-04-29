from __future__ import annotations
from typing import Any
import numpy as np
from omegaconf import DictConfig, OmegaConf
from lisa_noise.inference.dataclasses import InferenceData


class Inference:
    """
    The class selects the configured method (MLE or sampler)
    """

    def __init__(self, method: str, kwargs: dict[str, Any] | None = None) -> None:
        self.method = method
        self.kwargs = kwargs or {}

    @classmethod
    def from_config(
        cls,
        config: DictConfig,
        *,
        method: str | None = None,
    ) -> "Inference":
        """Create configured inference from a full pipeline config."""
        selected = OmegaConf.select(config, "inference.method")

        return cls(
            method=selected,
            kwargs=_to_plain_dict(
                OmegaConf.select(config, f"inference.{selected}", default={})
            ),
        )

    def run(self, **kwargs: Any) -> InferenceData:
        """Run inference for the configured method."""
        if self.method == "mle":
            return self._run_mle(**kwargs)
        if self.method == "sampler":
            return self._run_sampler(**kwargs)
        raise ValueError(
            f"Unknown inference method {self.method!r}. Supported: 'mle', 'sampler'."
        )

    def _run_mle(self, **kwargs: Any) -> InferenceData:
        """Run MLE optimisation and return ``InferenceData``."""
        from lisa_noise.inference.mle import find_mle_zoom

        run_kwargs = {**self.kwargs, **kwargs.pop("mle_kwargs", {})}

        bounds = kwargs.get("bounds")
        if bounds is None:
            raise ValueError("Missing bounds for MLE inference.")
        bounds = (
            np.asarray(bounds[0], dtype=float),
            np.asarray(bounds[1], dtype=float),
        )

        def objective(p: np.ndarray) -> float:
            return float(
                kwargs["log_likelihood"](
                    p,
                    kwargs["freq_sci"],
                    kwargs["data_arr"],
                    kwargs["model"],
                    kwargs["N"],
                    kwargs["delta_t"],
                    mask=kwargs.get("mask"),
                    xp=kwargs.get("xp"),
                )
            )

        result = find_mle_zoom(objective, bounds, **run_kwargs)
        return InferenceData(
            method="mle",
            MLE=_params_to_dict(np.asarray(result.x), kwargs.get("param_names")),
            diagnostics={
                "converged": bool(result.converged),
                "nit": int(result.nit),
                "log_likelihood": float(result.log_likelihood),
            },
        )

    def _run_sampler(self, **kwargs: Any) -> InferenceData:
        """Run sampler backend and return ``InferenceData``.

        The sampler module is intentionally behind one adapter entry point.
        """
        return NotImplementedError("Sampler backend not yet implemented.")


def _to_plain_dict(value: Any) -> dict[str, Any]:
    """Convert OmegaConf containers to plain dicts."""
    if value in (None, ""):
        return {}
    if isinstance(value, dict):
        return dict(value)
    return OmegaConf.to_container(value, resolve=True)  # type: ignore[return-value]


def _params_to_dict(params: np.ndarray, names: list[str] | None) -> dict[str, float]:
    """Convert parameter vector to a named dict."""
    params = np.asarray(params, dtype=float).ravel()
    if not names:
        names = [f"param_{idx}" for idx in range(params.size)]
    return {name: float(params[idx]) for idx, name in enumerate(names)}
