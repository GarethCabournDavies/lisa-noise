# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from lisa_noise.io.read import load_segment
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.inference import Inference, InferenceMetadata
from lisa_noise.io.write import write_inference_result
from lisa_noise.config import load_config
from MojitoProcessor import load_processed

_PIPELINE_TYPES: dict[str, type[Pipeline]] = {}


class Pipeline:
    """Base for single-segment noise pipelines."""

    def __init__(self, config: dict) -> None:
        self.config = config

    @classmethod
    def from_config(cls, config_path: str, segment_idx: int) -> Pipeline:
        """Load config once and return the correct pipeline subclass."""
        config = load_config(config_path)
        config["segment_idx"] = segment_idx
        model_type = str(config["general"]["model"])
        if model_type not in _PIPELINE_TYPES:
            raise ValueError(
                f"Unknown model type {model_type!r}. Available: {list(_PIPELINE_TYPES)}"
            )
        return _PIPELINE_TYPES[model_type](config)

    def _load_data_raw(self) -> None:
        """Load and process the Mojito data file."""
        processing_cfg = self.config["processing"]
        science_band_cfg = self.config[self.config["general"]["model"]]["science_band"]
        science_band = (science_band_cfg["f_min"], science_band_cfg["f_max"])
        (
            self._freq_sci,
            self._data_arr,
            self._N,
            self._delta_t,
            self._t0,
            self._raw_data,
        ) = load_segment(
            self.config["general"]["input_file"],
            self.config["segment_idx"],
            science_band,
            processing_cfg=processing_cfg,
        )

    def _load_data(self) -> None:
        # Load processed data
        self.data, self.metadata = load_processed(
            self.config["general"]["input_file"], self.config["segment_idx"]
        )

    def _apply_jax(self) -> None:
        """Convert arrays to JAX if configured, otherwise use NumPy."""
        if self.config["use_jax"]:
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
        if self.config["use_jax"]:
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
        method = self.config["inference"]["method"]
        options = self.config["inference"].get(method, {})
        self._inference = Inference(method=method, options=options)

    def run(self) -> Any:
        """Run the configured inference backend."""
        print(
            f"[segment {self.config['segment_idx']}] Running inference "
            f"({self._inference.method})"
        )
        self.inference_result = self._inference.run(
            log_likelihood=self._log_likelihood,
            x0=getattr(self, "_x0", None),
            bounds=getattr(self, "_bounds", None),
            param_names=getattr(self, "_param_names", None),
            freq_sci=self._freq_sci,
            data_arr=self._data_arr,
            model=self._model,
            N=self._N,
            delta_t=self._delta_t,
            mask=getattr(self, "_mask", None),
            xp=self._xp,
        )
        print(f"[segment {self.config['segment_idx']}] Inference complete")
        return self.inference_result

    def save(self) -> None:
        """Save unified inference result for this segment."""
        output_file = self.config.get("result_file") or self.config.get("samples_file")
        if output_file is None:
            output_file = Path(self.config["general"]["output_directory"]) / (
                f"segment_{self.config['segment_idx']}.h5"
            )
        else:
            output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        write_inference_result(str(output_file), self._metadata, self.inference_result)


class ModelledPipeline(Pipeline):
    """Modelled noise pipeline for a single data segment.

    Models OMS and TMA noise as splines, propagates through SEGWO to predict
    the XYZ covariance, and fits the model to the data via the Whittle
    log-likelihood.

    """

    def setup_model(self) -> None:
        """Build spline knots, TDI noise model, priors, and mask."""
        model_cfg = self.config["modelled"]
        science_band_cfg = model_cfg["science_band"]
        science_band = (science_band_cfg["f_min"], science_band_cfg["f_max"])
        knots_cfg = model_cfg.get("knots", {})
        mask_cfg = model_cfg.get("mask", {})
        knots = build_knots(
            self._freq_sci,
            science_band=science_band,
            instru_cfg=model_cfg.get("instrument"),
            n_oms_knots=int(knots_cfg.get("n_oms_knots", 8)),
        )
        self._model = TDI2NoiseModel(
            self._freq_sci,
            self.metadata[f"segment{self.config['segment_idx']}_ltts"],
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
        self._mask = build_likelihood_mask(
            self._freq_sci,
            C_init,
            n_buffer=int(mask_cfg.get("n_buffer", 100)),
            min_null_depth=float(mask_cfg.get("min_null_depth", 1e2)),
            min_null_depth_cross=float(mask_cfg.get("min_null_depth_cross", 10.0)),
            cluster_tolerance=int(mask_cfg.get("cluster_tolerance", 10)),
            search_window=int(mask_cfg.get("search_window", 20)),
        )
        self._knots = knots
        prior_width = float(self.config["prior"]["width_dex"])
        self._bounds, _ = build_bounds(
            knots,
            prior_width_dominant=prior_width,
            prior_width_subdominant=prior_width,
        )

        n_tma = int((~tma["ghost_mask"]).sum())
        n_oms = int((~oms["ghost_mask"]).sum())
        self._param_names = [f"tma_{idx}" for idx in range(n_tma)] + [
            f"oms_{idx}" for idx in range(n_oms)
        ]
        self._metadata = InferenceMetadata(
            model="modelled",
            segment_idx=int(self.config["segment_idx"]),
            science_band=[float(science_band[0]), float(science_band[1])],
            knots={
                "tma_freq": tma["freq"].tolist(),
                "tma_ghost_mask": tma["ghost_mask"].astype(int).tolist(),
                "oms_freq": oms["freq"].tolist(),
                "oms_ghost_mask": oms["ghost_mask"].astype(int).tolist(),
            },
        )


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
