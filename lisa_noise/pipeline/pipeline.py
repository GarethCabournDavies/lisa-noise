# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
import numpy as np
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.inference import Inference, InferenceData
from lisa_noise.io.write import write_inference_result
from lisa_noise.types import SegmentData, PipelineResult

logger = logging.getLogger(__name__)

_PIPELINE_TYPES: dict[str, type[Pipeline]] = {}


@dataclass
class SetupData:
    """Model-setup output assembled by each pipeline mode.

    Pipeline-internal: produced by :meth:`Pipeline.setup_model` and consumed
    within :meth:`Pipeline.execute`. The cross-layer contracts that flow in and
    out of the pipeline (``SegmentData``, ``PipelineResult``) live in
    :mod:`lisa_noise.types`.

    Parameters
    ----------
    model_name
        Pipeline mode identifier, e.g. ``"modelled"``.
    science_band
        ``(f_min, f_max)`` in Hz.
    model_callable
        Callable noise model, e.g. a ``TDI2NoiseModel`` instance.
    x0
        Initial parameter vector (log₁₀ PSD at free knots, TMA then OMS).
    bounds
        ``(lower, upper)`` arrays for the optimiser, same ordering as ``x0``.
    param_names
        Human-readable name for each free parameter, same ordering as ``x0``.
    mask
        Boolean frequency mask applied inside the likelihood, or ``None``.
    t0
        Segment start epoch (TCB seconds) at which the LTTs were evaluated.
    ltts
        Light travel times evaluated at ``t0``, shape ``(6,)`` in segwo link
        order ``[12, 23, 31, 13, 32, 21]``. Persisted so the covariance can be
        rebuilt from the output file alone.
    output_extras
        Mode-specific metadata passed through to ``PipelineResult.extras``.
        For ``modelled`` this contains knot frequencies, ghost masks and values.
    """

    model_name: str
    science_band: tuple[float, float]
    model_callable: Any
    x0: np.ndarray
    bounds: tuple[np.ndarray, np.ndarray]
    param_names: list[str]
    mask: np.ndarray | None = None
    t0: float = 0.0
    ltts: np.ndarray | None = None
    output_extras: dict[str, Any] = field(default_factory=dict)


# ── Stage helpers (pure functions; inputs in, outputs out) ────────────────────


def _resolve_backend(config: dict) -> Any:
    """Return the array backend module (numpy or jax.numpy) for this run."""
    if not config["general"].get("use_jax", False):
        return np
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    return jnp


def _to_backend(
    segment: SegmentData, setup: SetupData, xp: Any
) -> tuple[SegmentData, SetupData]:
    """Return copies of the inputs with arrays converted to ``xp``.

    A no-op for the numpy backend. Returns new dataclasses rather than mutating
    in place, so the caller's data flow stays explicit.
    """
    if xp is np:
        return segment, setup
    segment = replace(
        segment,
        freq=xp.asarray(segment.freq),
        data_xyz=xp.asarray(segment.data_xyz),
    )
    if setup.mask is not None:
        setup = replace(setup, mask=xp.asarray(setup.mask))
    return segment, setup


def _build_likelihood(
    config: dict, segment: SegmentData, setup: SetupData, xp: Any
) -> Callable[[Any], Any]:
    """Build a params-only log-likelihood closure and JIT it when configured."""

    def like_fn(parameters: Any) -> Any:
        return log_likelihood(
            parameters,
            segment.freq,
            segment.data_xyz,
            setup.model_callable,
            segment.n_samples,
            segment.delta_t,
            mask=setup.mask,
            xp=xp,
        )

    if config["general"].get("use_jax", False):
        import jax

        like_fn = jax.jit(like_fn)
    return like_fn


# ── Pipeline ──────────────────────────────────────────────────────────────────


class Pipeline:
    """Base for single-segment noise pipelines.

    Subclasses implement :meth:`setup_model`; the orchestration in
    :meth:`execute` is shared. The only stored state is the two inputs
    (``config`` and ``segment_idx``) — every intermediate result flows through
    return values, so the stages cannot be run out of order.
    """

    def __init__(self, config: dict, segment_idx: int) -> None:
        self.config = config
        self.segment_idx = segment_idx

    @classmethod
    def from_config(cls, config: dict, segment_idx: int) -> Pipeline:
        """Return the correct pipeline subclass for an already-loaded config."""
        model_type = str(config["general"]["model"])
        if model_type not in _PIPELINE_TYPES:
            raise ValueError(
                f"Unknown model type {model_type!r}. Available: {list(_PIPELINE_TYPES)}"
            )
        return _PIPELINE_TYPES[model_type](config, segment_idx)

    # ---- subclass hook -------------------------------------------------------

    def setup_model(self, segment: SegmentData, xp: Any) -> SetupData:
        """Build the noise model, priors, and mask for this segment."""
        raise NotImplementedError

    # ---- shared orchestration ------------------------------------------------

    def execute(self) -> PipelineResult:
        """Run the full segment pipeline and return the assembled result.

        Data flows through locals: backend → segment → setup → likelihood →
        inference → result. No hidden attributes, no required call order.
        """
        xp = _resolve_backend(self.config)
        segment = self._load_data()
        setup = self.setup_model(segment, xp)
        segment, setup = _to_backend(segment, setup, xp)
        log_likelihood = _build_likelihood(self.config, segment, setup, xp)
        inference_result = self._run_inference(log_likelihood, setup)
        return self._assemble_result(setup, inference_result)

    def output_path(self) -> Path:
        """Path to this segment's output file (whether or not it exists yet)."""
        return (
            Path(self.config["general"]["output_directory"])
            / f"segment_{self.segment_idx}.h5"
        )

    def save(self, result: PipelineResult) -> Path:
        """Write an assembled :class:`PipelineResult` to disk and return its path."""
        output_file = self.output_path()
        output_file.parent.mkdir(parents=True, exist_ok=True)
        write_inference_result(str(output_file), result)
        return output_file

    # ---- internal stages -----------------------------------------------------

    def _science_band(self) -> tuple[float, float]:
        """Extract science band from config for this pipeline's model."""
        cfg = self.config[self.config["general"]["model"]]["science_band"]
        return float(cfg["f_min"]), float(cfg["f_max"])

    def _load_data(self) -> SegmentData:
        """Load and process the data file into a SegmentData."""
        from lisa_noise.io.read import load_segment

        return load_segment(
            self.config["general"]["input_file"],
            self.segment_idx,
            self._science_band(),
        )

    def _run_inference(
        self, log_likelihood: Callable[[Any], Any], setup: SetupData
    ) -> InferenceData:
        """Construct the inference backend and run it for this segment."""
        method = self.config["inference"]["method"]
        options = self.config["inference"].get(method, {})
        inference = Inference(
            method=method,
            options=options,
            use_jax=self.config["general"].get("use_jax", False),
        )
        logger.info("[segment %d] Running inference (%s)", self.segment_idx, method)
        result = inference.run(
            log_likelihood=log_likelihood,
            bounds=setup.bounds,
            param_names=setup.param_names,
        )
        logger.info("[segment %d] Inference complete", self.segment_idx)
        return result

    def _assemble_result(
        self, setup: SetupData, inference_result: InferenceData
    ) -> PipelineResult:
        """Combine setup metadata and inference outputs into a PipelineResult."""
        return PipelineResult(
            schema_version="1",
            model_name=setup.model_name,
            segment_idx=self.segment_idx,
            method=inference_result.method,
            science_band=list(setup.science_band),
            param_names=setup.param_names,
            mle=inference_result.MLE,
            diagnostics=inference_result.diagnostics,
            samples=inference_result.samples,
            geometry={
                "t0": float(setup.t0),
                "ltts": np.asarray(setup.ltts),
            },
            extras=setup.output_extras,
        )


class ModelledPipeline(Pipeline):
    """Modelled noise pipeline for a single data segment.

    Models OMS and TMA noise as splines, propagates through SEGWO to predict
    the XYZ covariance, and fits the model to the data via the Whittle
    log-likelihood.
    """

    def setup_model(self, segment: SegmentData, xp: Any) -> SetupData:
        """Build spline knots, TDI noise model, priors, and mask."""
        model_cfg = self.config["modelled"]
        science_band = self._science_band()

        knots_cfg = model_cfg.get("knots", {})
        mask_cfg = model_cfg.get("mask", {})
        knots = build_knots(
            segment.freq,
            science_band=science_band,
            instru_cfg=model_cfg.get("instrument"),
            n_oms_knots=int(knots_cfg.get("n_oms_knots", 8)),
        )
        model = TDI2NoiseModel(
            segment.freq,
            segment.ltts,
            knots,
            t0=segment.t0,
            xp=xp,
        )

        prior_width = float(self.config["prior"]["width_dex"])
        bounds, x0 = build_bounds(
            knots,
            prior_width_dominant=prior_width,
            prior_width_subdominant=prior_width,
        )

        C_init = model(segment.freq, x0)
        mask = build_likelihood_mask(
            segment.freq,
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
            t0=float(segment.t0),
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

    def setup_model(self, segment: SegmentData, xp: Any) -> SetupData:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")


_PIPELINE_TYPES["modelled"] = ModelledPipeline
_PIPELINE_TYPES["unmodelled"] = UnmodelledPipeline
