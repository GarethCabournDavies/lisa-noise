# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
import numpy as np
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.modelled.compute_covariance import (
    TDI2NoiseModel,
    data_model_from_records,
    describe,
    ltts_at_epochs,
)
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
        Light travel times in segwo link order ``[12, 23, 31, 13, 32, 21]``:
        shape ``(6,)`` when evaluated at ``t0`` only, ``(n_ltt_epochs, 6)``
        when the geometry is averaged over the segment. Persisted so the
        covariance can be rebuilt from the output file alone.
    output_extras
        Mode-specific metadata passed through to ``PipelineResult.extras``.
        For ``modelled`` this contains knot frequencies, ghost masks and values.
    duration
        Segment length ``N Δt`` in seconds (needed to reproduce the epochs).
    n_ltt_epochs
        Number of LTT epochs averaged over.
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
    duration: float | None = None
    n_ltt_epochs: int = 1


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
                "duration": setup.duration,
                "n_ltt_epochs": int(setup.n_ltt_epochs),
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
        """Build spline knots, the data model, priors, and mask."""
        cfg = self.config["modelled"]
        science_band = self._science_band()
        n_ltt_epochs = int(cfg["geometry"]["n_ltt_epochs"])
        duration = float(segment.n_samples * segment.delta_t)
        knots = build_knots(
            segment.freq,
            science_band=science_band,
            instru_cfg=cfg["instrument"],
            n_oms_knots=int(cfg["knots"]["n_oms_knots"]),
        )
        ltts = ltts_at_epochs(segment.ltts, segment.t0, duration, n_ltt_epochs)

        # The records stored in the output file are what the model is built from.
        window = _window_record(cfg, segment)
        response = self._response_record(cfg, segment)
        model = data_model_from_records(segment.freq, ltts, knots, window, response, xp)
        for line in describe(model):
            logger.info("[segment %d] %s", self.segment_idx, line)

        prior_width = float(self.config["prior"]["width_dex"])
        bounds, x0 = build_bounds(
            knots,
            prior_width_dominant=prior_width,
            prior_width_subdominant=prior_width,
        )

        # Null detection on the untapered instrument covariance, so the mask
        # does not depend on the taper (leakage fills the nulls).
        mask = None
        mask_kwargs = {k: v for k, v in cfg["mask"].items() if k != "enabled"}
        if cfg["mask"]["enabled"]:
            instrument = TDI2NoiseModel(segment.freq, ltts, knots)
            mask = build_likelihood_mask(
                segment.freq, instrument(segment.freq, x0), **mask_kwargs
            )
            logger.info(
                "[segment %d] Null mask excludes %d of %d bins",
                self.segment_idx,
                int((~mask).sum()),
                int(mask.size),
            )
        elif not window["enabled"]:
            logger.warning(
                "[segment %d] Null mask disabled with the untapered covariance: "
                "the model is singular at the TDI nulls where the data have a "
                "leaked floor, and the fit will be badly biased. Enable "
                "modelled.windowed_covariance or re-enable the mask.",
                self.segment_idx,
            )

        knot_extras = {}
        for comp in ("tma", "oms"):
            knot = knots[comp]
            knot_extras[f"{comp}_freq"] = knot["freq"].tolist()
            knot_extras[f"{comp}_log10_value"] = knot["log10_value"].tolist()
            knot_extras[f"{comp}_ghost_mask"] = knot["ghost_mask"].astype(int).tolist()
        param_names = [
            f"{comp}_{i}"
            for comp in ("tma", "oms")
            for i in range(int((~knots[comp]["ghost_mask"]).sum()))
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
            ltts=ltts[0] if n_ltt_epochs == 1 else ltts,
            duration=duration,
            n_ltt_epochs=n_ltt_epochs,
            output_extras={
                "knots": knot_extras,
                "window": window,
                "response": response,
            },
        )

    def _response_record(self, cfg: dict, segment: SegmentData) -> dict[str, Any]:
        """The conditioning (filter, decimation) record stored with the result."""
        if not cfg["conditioning_response"]["enabled"]:
            return {"enabled": False}
        if segment.processing_kwargs is None:
            logger.warning(
                "[segment %d] conditioning_response is enabled but the data "
                "file carries no /pipeline_params record; the filter and "
                "decimation responses are not modelled.",
                self.segment_idx,
            )
            return {"enabled": False}
        return {
            "enabled": True,
            **segment.processing_kwargs,
            "instru_cfg": dict(cfg["instrument"]),
        }


def _window_record(cfg: dict, segment: SegmentData) -> dict[str, Any]:
    """The taper record stored with the result (and used to build the model)."""
    window_cfg = cfg["windowed_covariance"]
    if not window_cfg["enabled"]:
        return {"enabled": False}
    taper = _resolve_window_kwargs(segment.window_kwargs, window_cfg["window_kwargs"])
    alpha = taper.get("alpha")
    return {
        "enabled": True,
        "window": str(taper["window"]),
        "alpha": None if alpha is None else float(alpha),
        "n_samples": int(segment.n_samples),
        "delta_t": float(segment.delta_t),
        "method": str(window_cfg["method"]),
        "patch_tol": float(window_cfg["patch_tol"]),
        "kernel_tol": float(window_cfg["kernel_tol"]),
        "instru_cfg": dict(cfg["instrument"]),
    }


def _resolve_window_kwargs(
    from_file: dict[str, Any] | None, from_config: dict[str, Any] | None
) -> dict[str, Any]:
    """Pick the taper record for the windowed covariance.

    The processed HDF5 file is the source of truth (it records the taper that
    was actually applied). A config override is accepted when the file has no
    record, or when it agrees with the file; a disagreement is an error rather
    than a silent choice.
    """
    if from_config:
        override = {str(k): v for k, v in dict(from_config).items()}
        if "window" not in override:
            raise ValueError("windowed_covariance.window_kwargs needs a 'window' key.")
        if from_file:
            same_name = (
                str(override["window"]).lower()
                == str(from_file.get("window", "")).lower()
            )
            a_cfg, a_file = override.get("alpha"), from_file.get("alpha")
            same_alpha = (
                a_cfg is None
                or a_file is None
                or np.isclose(float(a_cfg), float(a_file))
            )
            if not (same_name and same_alpha):
                raise ValueError(
                    "windowed_covariance.window_kwargs disagrees with the taper "
                    f"recorded in the data file: config {override}, file {from_file}."
                )
        return override
    if from_file:
        return {str(k): v for k, v in from_file.items()}
    raise ValueError(
        "windowed_covariance is enabled but the data file carries no "
        "/pipeline_params/window record. Set modelled.windowed_covariance."
        "window_kwargs (e.g. {window: tukey, alpha: 0.025}) or disable it."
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
