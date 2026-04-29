from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class InferenceMetadata:
    """Model and run metadata, built by the pipeline's setup_model().

    Parameters
    ----------
    model
        Pipeline type, e.g. ``"modelled"`` or ``"unmodelled"``.
    segment_idx
        Index of the data segment being processed.
    science_band
        ``[f_min, f_max]`` science-band limits in Hz.
    knots
        Model-specific knot information (structure differs by model type).
    """

    model: str
    segment_idx: int
    science_band: list[float]
    knots: dict[str, Any] | None = None


@dataclass
class InferenceData:
    """Inference outputs, returned by the inference backend's run().

    Parameters
    ----------
    method
        Inference method used: ``"mle"`` or ``"sampler"``.
    MLE
        Best-fit parameter dict mapping name to value. For MLE this is the
        optimised result; for the sampler this is the posterior mean.
    samples
        Raw posterior samples. ``None`` until sampler is implemented.
    diagnostics
        Optional convergence / run diagnostics (e.g. ``converged``, ``nit``).
    """

    method: str
    MLE: dict[str, float] = field(default_factory=dict)
    samples: np.ndarray | None = None
    diagnostics: dict[str, Any] | None = None
