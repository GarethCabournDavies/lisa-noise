from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass
class InferenceData:
    """Internal inference outputs returned by the inference backend.

    This is an internal type used within the inference package.
    The pipeline assembles a :class:`~lisa_noise.pipeline.dataclasses.PipelineResult`
    from this alongside setup metadata before writing to disk.

    Parameters
    ----------
    method
        Inference method used: ``"mle"`` or ``"sampler"``.
    MLE
        Best-fit parameter dict mapping name to value.
    samples
        Raw posterior samples. ``None`` until sampler is implemented.
    diagnostics
        Optional convergence / run diagnostics (e.g. ``converged``, ``nit``).
    """

    method: str
    MLE: dict[str, float] = field(default_factory=dict)
    samples: np.ndarray | None = None
    diagnostics: dict[str, Any] | None = None
