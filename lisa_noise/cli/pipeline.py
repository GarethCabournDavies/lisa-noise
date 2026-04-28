# Licensed under an apache style license -- see LICENSE.md

from __future__ import annotations

from typing import Any

import numpy as np

from MojitoProcessor.io.read import load_file

from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.sampler.priors import build_priors
from lisa_noise.inference import Inference
from omegaconf import DictConfig

from lisa_noise.config import load_config

_PIPELINE_TYPES: dict[str, type[Pipeline]] = {}


class Pipeline:
    """Base for single-segment noise pipelines."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    @classmethod
    def from_config(cls, config_path: str, segment_idx: int) -> Pipeline:
        """Load config once and return the correct pipeline subclass."""
        config = load_config(config_path)
        config.segment_idx = segment_idx
        model_type = config.model
        if model_type not in _PIPELINE_TYPES:
            raise ValueError(
                f"Unknown model type {model_type!r}. Available: {list(_PIPELINE_TYPES)}"
            )
        return _PIPELINE_TYPES[model_type](config)

    def _load_data(self) -> None:
        """Load and process the Mojito data file."""
        data = load_file(self.config.data_file, load_days=None)
        self._freq_sci, self._data_arr, self._N, self._delta_t, self._t0 = data

    def _apply_jax(self) -> None:
        """Convert arrays to JAX if configured, otherwise use NumPy."""
        if self.config.use_jax:
            import jax.numpy as jnp

            self._xp = jnp
            self._freq_sci = jnp.asarray(self._freq_sci)
            self._data_arr = jnp.asarray(self._data_arr)
            if hasattr(self, "_mask"):
                self._mask = jnp.asarray(self._mask)
        else:
            self._xp = np

    def setup_model(self) -> None:
        """Build the noise model, priors, and mask."""
        raise NotImplementedError

    def _setup_likelihood(self) -> None:
        """Wrap the log-likelihood with JAX JIT if configured."""
        like_fn = log_likelihood
        if self.config.use_jax:
            import jax

            # 3=model (callable), 4=N (int), 5=delta_t (float)
            like_fn = jax.jit(like_fn, static_argnums=(3, 4, 5))
        self._log_likelihood = like_fn

    def initialise(self) -> None:
        """Load data, build model, and prepare for sampling."""
        self._load_data()
        self.setup_model()
        self._apply_jax()
        self._setup_likelihood()
        self._inference = Inference.from_config(self.config)

    def run(self) -> Any:
        """Run the configured inference backend."""
        print(
            f"[segment {self.config.segment_idx}] Running inference "
            f"({self._inference.method})"
        )
        self.inference_result = self._inference.run(
            log_likelihood=self._log_likelihood,
            priors=self._priors,
            x0=getattr(self, "_x0", None),
            freq_sci=self._freq_sci,
            data_arr=self._data_arr,
            model=self._model,
            N=self._N,
            delta_t=self._delta_t,
            mask=getattr(self, "_mask", None),
            xp=self._xp,
            sampler_kwargs=getattr(self, "_sampler_kwargs", {}),
            mle_kwargs=getattr(self, "_mle_kwargs", {}),
        )
        print(f"[segment {self.config.segment_idx}] Inference complete")
        return self.inference_result

    def save(self) -> None:
        """Compute and save the posterior PSD summary."""
        raise NotImplementedError


class ModelledPipeline(Pipeline):
    """Modelled noise pipeline for a single data segment.

    Models OMS and TMA noise as splines, propagates through SEGWO to predict
    the XYZ covariance, and fits the model to the data via the Whittle
    log-likelihood.

    """

    def setup_model(self) -> None:
        """Build spline knots, TDI noise model, priors, and mask."""
        knots = build_knots(self._freq_sci, science_band=self.config.science_band)
        self._model = TDI2NoiseModel(
            self._freq_sci,
            self._data_arr,
            knots,
            t0=self._t0,
        )

        tma, oms = knots["tma"], knots["oms"]
        self._x0 = np.concatenate(
            [
                tma["log10_value"][~tma["ghost_mask"]],
                oms["log10_value"][~oms["ghost_mask"]],
            ]
        )
        C_init = self._model(self._freq_sci, self._x0)
        self._mask = build_likelihood_mask(self._freq_sci, C_init)
        self._priors, self._ndim = build_priors(knots)
        self._knots = knots

    def save(self) -> None:
        """save the covariance and posteirors samples from this segment."""
        return None


class UnmodelledPipeline(Pipeline):
    """Unmodelled noise pipeline for a single data segment.

    Fits splines directly in XYZ space with inverted Lorentzians at the TDI
    turning points.

    Not yet implemented.
    """

    def setup_model(self) -> None:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")

    def save(self) -> None:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")


_PIPELINE_TYPES["modelled"] = ModelledPipeline
_PIPELINE_TYPES["unmodelled"] = UnmodelledPipeline
