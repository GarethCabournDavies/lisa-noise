from __future__ import annotations
import time
from typing import Any
import numpy as np
from dataclasses import dataclass, field


@dataclass
class InferenceData:
    """Internal inference outputs returned by the inference backend.

    This is an internal type used within the inference package.
    The pipeline assembles a :class:`~lisa_noise.types.PipelineResult`
    from this alongside setup metadata before writing to disk.

    Parameters
    ----------
    method
        Inference method used: ``"mle"`` or ``"mcmc"``.
    MLE
        Best-fit parameter dict mapping name to value. For ``mcmc`` this is
        the highest-likelihood (MAP) sample.
    samples
        Raw posterior samples, ``(n_samples, ndim)``. ``None`` for MLE runs.
        Columns are ordered to match :attr:`param_names`.
    param_names
        Ordered parameter names labelling the MLE keys and sample columns.
    diagnostics
        Optional convergence / run diagnostics (e.g. ``converged``, ``nit``).
        Always includes ``runtime_seconds``, the wall-clock time the backend ran.
    """

    method: str
    MLE: dict[str, float] = field(default_factory=dict)
    samples: np.ndarray | None = None
    param_names: list[str] | None = None
    diagnostics: dict[str, Any] | None = None


class Inference:
    """Select and run the configured inference method.

    Two methods are supported: ``"mle"`` (multi-start zoom optimisation) and
    ``"mcmc"`` (the eryn parallel-tempered ensemble sampler, the only sampler
    backend). ``options`` are passed straight through to the chosen backend, so
    its keys must match that backend's parameters — with one convenience: a
    ``seed`` option is converted to the ``rng`` both backends accept.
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
        if self.method == "mcmc":
            return self._run_sampler(log_likelihood, bounds, param_names)
        raise ValueError(
            f"Unknown inference method {self.method!r}. Supported: 'mle', 'mcmc'."
        )

    def _resolved_options(self) -> dict[str, Any]:
        """Return ``options`` with a ``seed`` (if any) turned into an ``rng``.

        Both backends take an ``rng``; config naturally carries a ``seed`` int.
        """
        opts = dict(self.options)
        if "seed" in opts:
            opts["rng"] = np.random.default_rng(opts.pop("seed"))
        return opts

    def _run_mle(
        self,
        log_likelihood: Any,
        bounds: tuple[np.ndarray, np.ndarray],
        param_names: list[str] | None,
    ) -> InferenceData:
        """Run MLE optimisation and return ``InferenceData``."""
        from lisa_noise.inference.mle import find_mle_zoom

        t_start = time.perf_counter()
        result = find_mle_zoom(
            log_likelihood,
            bounds,
            use_jax=self.use_jax,
            **self._resolved_options(),
        )
        runtime_seconds = time.perf_counter() - t_start
        return InferenceData(
            method="mle",
            MLE=_params_to_dict(result.x, param_names),
            param_names=param_names,
            diagnostics={
                "converged": bool(result.converged),
                "nit": int(result.nit),
                "log_likelihood": float(result.log_likelihood),
                "runtime_seconds": float(runtime_seconds),
            },
        )

    def _run_sampler(
        self,
        log_likelihood: Any,
        bounds: tuple[np.ndarray, np.ndarray],
        param_names: list[str] | None,
    ) -> InferenceData:
        """Run the eryn sampler backend and return ``InferenceData``.

        The sampler module is intentionally behind one adapter entry point.
        """
        from lisa_noise.inference.sampler import run_sampler

        t_start = time.perf_counter()
        result = run_sampler(log_likelihood, bounds, **self._resolved_options())
        runtime_seconds = time.perf_counter() - t_start
        return InferenceData(
            method="mcmc",
            MLE=_params_to_dict(result.mle, param_names),
            samples=result.samples,
            param_names=param_names,
            diagnostics={
                "log_likelihood": result.log_likelihood,
                "acceptance_fraction": result.acceptance_fraction,
                "n_steps": result.n_steps,
                "runtime_seconds": float(runtime_seconds),
            },
        )


def _params_to_dict(params: np.ndarray, names: list[str]) -> dict[str, float]:
    """Map each parameter value to its name."""
    params = np.asarray(params, dtype=float).ravel()
    return {name: float(value) for name, value in zip(names, params, strict=True)}
