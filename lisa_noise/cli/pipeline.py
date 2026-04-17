# Licensed under an apache style license -- see LICENSE.md

from __future__ import annotations

import os
from typing import Any

import numpy as np

from eryn.backends import HDFBackend
from eryn.ensemble import EnsembleSampler

from MojitoProcessor.io.read import load_file

from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.sampler.priors import build_priors
from lisa_noise.config import Config


_REGISTRY: dict[str, type] = {}


class Pipeline:
    """Base for single-segment noise pipelines."""

    def __init_subclass__(cls, model_name: str | None = None, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if model_name is not None:
            _REGISTRY[model_name] = cls

    def __init__(self, config_path: str, segment_idx: int) -> None:
        self.config = Config(config_path)
        self.config.segment_idx = segment_idx

    @classmethod
    def from_config(cls, config_path: str, segment_idx: int) -> Pipeline:
        """Create the appropriate pipeline subclass from a config file."""
        config = Config(config_path)
        model_type = config.model
        if model_type not in _REGISTRY:
            raise ValueError(
                f"Unknown model type {model_type!r}. Available: {list(_REGISTRY)}"
            )
        return _REGISTRY[model_type](config_path, segment_idx)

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

    def run(self) -> None:
        """Build the sampler using the Sampler interface."""
        from lisa_noise.sampler import Sampler

        self._sampler = Sampler(
            self._log_likelihood,
            self._priors,
            **getattr(self, "_sampler_kwargs", {}),
        )

        print(f"[segment {self.config.segment_idx}] Running sampler")
        self._sampler.run_sampler()
        print(f"[segment {self.config.segment_idx}] Sampling complete")

    def save(self) -> None:
        """Compute and save the posterior PSD summary."""
        raise NotImplementedError


class ModelledPipeline(Pipeline, model_name="modelled"):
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

    def run(self) -> tuple[EnsembleSampler, Any]:
        """sampler THIS IS TEMPORARY AS SAMPLER INTERFACE WILL REPLACE IT

        Returns
        -------
        sampler : EnsembleSampler
            Configured sampler ready for :meth:`run_mcmc`.
        start_params : ndarray
            Initial walker positions (resumed or freshly drawn).
        """
        os.makedirs(self.config.segment_dir, exist_ok=True)

        if self.config.overwrite and os.path.exists(self.config.samples_file):
            os.remove(self.config.samples_file)

        backend = HDFBackend(self.config.samples_file)

        if backend.initialized:
            start_params = backend.get_last_sample()
        else:
            rng = np.random.default_rng(self.config.seed + self.config.segment_idx)
            start_params = np.tile(
                self._priors.rvs(size=self.config.n_walkers, random_state=rng),
                (self.config.n_temps, 1, 1),
            )

        self._sampler = EnsembleSampler(
            self.config.n_walkers,
            self._ndim,
            self._log_likelihood,
            self._priors,
            args=[self._freq_sci, self._data_arr, self._model, self._N, self._delta_t],
            kwargs={"mask": self._mask, "xp": self._xp},
            backend=backend,
            tempering_kwargs=dict(ntemps=self.config.n_temps),
        )

        self._backend = backend

        print(f"[segment {self.config.segment_idx}] Running MCMC")

        self._sampler.run_mcmc(start_params, self.config.n_steps, burn=0, progress=True)

        print(
            f"[segment {self.config.segment_idx}] Chain saved → {self.config.samples_file}"
        )

    def save(self) -> None:
        """save the covariance and posteirors samples from this segment."""
        return None


class UnmodelledPipeline(Pipeline, model_name="unmodelled"):
    """Unmodelled noise pipeline for a single data segment.

    Fits splines directly in XYZ space with inverted Lorentzians at the TDI
    turning points.

    Not yet implemented
    """

    def setup_model(self) -> None:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")

    def save(self) -> None:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")
