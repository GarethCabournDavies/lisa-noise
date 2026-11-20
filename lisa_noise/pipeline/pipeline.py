# Licensed under an apache style license -- see LICENSE.md
from __future__ import annotations
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
import numpy as np
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.inference import Inference, InferenceData
from lisa_noise.io.write import write_inference_result
from lisa_noise.types import SCHEMA_VERSION, SegmentData, PipelineResult

logger = logging.getLogger(__name__)

# Filled by the modules that define a pipeline (see ``pipeline/__init__.py``).
_PIPELINE_TYPES: dict[str, type[Pipeline]] = {}


@dataclass
class SetupData:
    """What :meth:`Pipeline.setup_model` hands to the shared stages.

    Parameters
    ----------
    model_name
        Pipeline mode, e.g. ``"modelled"``.
    science_band
        ``(f_min, f_max)`` in Hz.
    model_callable
        ``model(freq, params) -> (Nf, 3, 3)`` covariance.
    x0
        Initial parameter vector.
    bounds
        ``(lower, upper)`` arrays, ordered as ``x0``.
    param_names
        Name of each parameter, ordered as ``x0``.
    mask
        Boolean frequency mask for the likelihood, or ``None``.
    geometry
        What is stored as ``PipelineResult.geometry``.
    output_extras
        What is stored as ``PipelineResult.extras``.
    """

    model_name: str
    science_band: tuple[float, float]
    model_callable: Any
    x0: np.ndarray
    bounds: tuple[np.ndarray, np.ndarray]
    param_names: list[str]
    mask: np.ndarray | None = None
    geometry: dict[str, Any] = field(default_factory=dict)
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
            schema_version=SCHEMA_VERSION,
            model_name=setup.model_name,
            segment_idx=self.segment_idx,
            method=inference_result.method,
            science_band=list(setup.science_band),
            param_names=setup.param_names,
            mle=inference_result.MLE,
            diagnostics=inference_result.diagnostics,
            samples=inference_result.samples,
            geometry=setup.geometry,
            extras=setup.output_extras,
        )
