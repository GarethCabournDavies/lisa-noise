# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.inference import Inference
from lisa_noise.inference.dataclasses import InferenceData
from lisa_noise.io.write import write_inference_result
from lisa_noise.config import load_config
from lisa_noise.pipeline.dataclasses import SegmentData, SetupData, PipelineResult

_PIPELINE_TYPES: dict[str, type[Pipeline]] = {}


class Pipeline:
    """Base for single-segment noise pipelines."""

    def __init__(self, config: dict, segment_idx: int) -> None:
        self.config = config
        self.segment_idx = segment_idx

    @classmethod
    def from_config(cls, config_path: str, segment_idx: int) -> Pipeline:
        """Load config once and return the correct pipeline subclass."""
        config = load_config(config_path)
        model_type = str(config["general"]["model"])
        if model_type not in _PIPELINE_TYPES:
            raise ValueError(
                f"Unknown model type {model_type!r}. Available: {list(_PIPELINE_TYPES)}"
            )
        return _PIPELINE_TYPES[model_type](config, segment_idx)

    def _science_band(self) -> tuple[float, float]:
        """Extract science band from config for this pipeline's model."""
        cfg = self.config[self.config["general"]["model"]]["science_band"]
        return float(cfg["f_min"]), float(cfg["f_max"])

    def _load_data(self) -> None:
        """Load and process the data file into a SegmentData."""
        from lisa_noise.io.read import load_segment

        self._segment: SegmentData = load_segment(
            self.config["general"]["input_file"],
            self.segment_idx,
            self._science_band(),
        )

    def _apply_jax(self) -> None:
        """Convert arrays to the configured backend."""
        if self._xp is np:
            return
        self._segment.freq = self._xp.asarray(self._segment.freq)
        self._segment.data_xyz = self._xp.asarray(self._segment.data_xyz)
        if self._setup.mask is not None:
            self._setup.mask = self._xp.asarray(self._setup.mask)

    def setup_model(self) -> SetupData:
        """Build the noise model, priors, and mask — return SetupData."""
        raise NotImplementedError

    def _setup_likelihood(self) -> None:
        """Build a params-only log-likelihood and JIT it when configured."""
        xp_arg = self._xp
        seg = self._segment
        setup = self._setup

        def like_fn(parameters: Any) -> Any:
            return log_likelihood(
                parameters,
                seg.freq,
                seg.data_xyz,
                setup.model_callable,
                seg.n_samples,
                seg.delta_t,
                mask=setup.mask,
                xp=xp_arg,
            )

        if self.config["general"].get("use_jax", False):
            import jax

            like_fn = jax.jit(like_fn)
        self._log_likelihood = like_fn

    def initialise(self) -> None:
        """Load data, build model, and prepare for inference."""
        self._load_data()
        self._xp = np
        if self.config["general"].get("use_jax", False):
            import jax.numpy as jnp
            import jax

            jax.config.update("jax_enable_x64", True)
            self._xp = jnp

        self._setup = self.setup_model()
        self._apply_jax()
        self._setup_likelihood()
        method = self.config["inference"]["method"]
        options = self.config["inference"].get(method, {})
        self._inference = Inference(
            method=method,
            options=options,
            use_jax=self.config["general"].get("use_jax", False),
        )

    def run(self) -> InferenceData:
        """Run the configured inference backend."""
        print(
            f"[segment {self.segment_idx}] Running inference ({self._inference.method})"
        )
        self._inference_result: InferenceData = self._inference.run(
            log_likelihood=self._log_likelihood,
            bounds=self._setup.bounds,
            param_names=self._setup.param_names,
        )
        print(f"[segment {self.segment_idx}] Inference complete")
        return self._inference_result

    def save(self) -> None:
        """Assemble a PipelineResult and write it to disk."""
        output_file = (
            Path(self.config["general"]["output_directory"])
            / f"segment_{self.segment_idx}.h5"
        )
        output_file.parent.mkdir(parents=True, exist_ok=True)
        result = PipelineResult(
            schema_version="1",
            model_name=self._setup.model_name,
            segment_idx=self.segment_idx,
            method=self._inference_result.method,
            science_band=list(self._setup.science_band),
            param_names=self._setup.param_names,
            mle=self._inference_result.MLE,
            diagnostics=self._inference_result.diagnostics,
            samples=self._inference_result.samples,
            geometry={
                "t0": float(self._setup.t0),
                "ltts": np.asarray(self._setup.ltts),
            },
            extras=self._setup.output_extras,
        )
        write_inference_result(str(output_file), result)


class ModelledPipeline(Pipeline):
    """Modelled noise pipeline for a single data segment.

    Models OMS and TMA noise as splines, propagates through SEGWO to predict
    the XYZ covariance, and fits the model to the data via the Whittle
    log-likelihood.
    """

    def setup_model(self) -> SetupData:
        """Build spline knots, TDI noise model, priors, and mask."""
        model_cfg = self.config["modelled"]
        science_band = self._science_band()

        knots_cfg = model_cfg.get("knots", {})
        mask_cfg = model_cfg.get("mask", {})
        knots = build_knots(
            self._segment.freq,
            science_band=science_band,
            instru_cfg=model_cfg.get("instrument"),
            n_oms_knots=int(knots_cfg.get("n_oms_knots", 8)),
        )
        model = TDI2NoiseModel(
            self._segment.freq,
            self._segment.ltts,
            knots,
            t0=self._segment.t0,
            xp=self._xp,
        )

        prior_width = float(self.config["prior"]["width_dex"])
        bounds, x0 = build_bounds(
            knots,
            prior_width_dominant=prior_width,
            prior_width_subdominant=prior_width,
        )

        C_init = model(self._segment.freq, x0)
        mask = build_likelihood_mask(
            self._segment.freq,
            C_init,
            n_buffer=int(mask_cfg.get("n_buffer", 100)),
            min_null_depth=float(mask_cfg.get("min_null_depth", 1e2)),
            min_null_depth_cross=float(mask_cfg.get("min_null_depth_cross", 10.0)),
            cluster_tolerance=int(mask_cfg.get("cluster_tolerance", 10)),
            search_window=int(mask_cfg.get("search_window", 20)),
        )

        tma, oms = knots["tma"], knots["oms"]
        n_tma = int((~tma["ghost_mask"]).sum())
        n_oms = int((~oms["ghost_mask"]).sum())
        param_names = [f"tma_{i}" for i in range(n_tma)] + [
            f"oms_{i}" for i in range(n_oms)
        ]

        return SetupData(
            model_name="modelled",
            science_band=science_band,
            model_callable=model,
            x0=x0,
            bounds=bounds,
            param_names=param_names,
            mask=mask,
            t0=float(self._segment.t0),
            ltts=np.asarray(model.ltts),
            output_extras={
                "knots": {
                    "tma_freq": tma["freq"].tolist(),
                    "tma_log10_value": tma["log10_value"].tolist(),
                    "tma_ghost_mask": tma["ghost_mask"].astype(int).tolist(),
                    "oms_freq": oms["freq"].tolist(),
                    "oms_log10_value": oms["log10_value"].tolist(),
                    "oms_ghost_mask": oms["ghost_mask"].astype(int).tolist(),
                }
            },
        )


class UnmodelledPipeline(Pipeline):
    """Unmodelled noise pipeline for a single data segment.

    Fits splines directly in XYZ space with inverted Lorentzians at the TDI
    turning points.

    Not yet implemented.
    """

    def setup_model(self) -> SetupData:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")


_PIPELINE_TYPES["modelled"] = ModelledPipeline
_PIPELINE_TYPES["unmodelled"] = UnmodelledPipeline
