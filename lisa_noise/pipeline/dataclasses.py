# Licensed under an apache style license -- see LICENSE.md
"""Shared dataclasses used across all pipeline stages.

Three types flow through the pipeline in order:

- :class:`SegmentData`   — output of IO read; what the data file provides.
- :class:`SetupData`     — output of model setup; what each mode contributes.
- :class:`PipelineResult`— unified output written to disk for every mode.

Mode-specific fields (e.g. knots for ``modelled``) live in
``SetupData.output_extras`` and are passed through to
``PipelineResult.extras``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SegmentData:
    """Loaded and cropped segment ready for model setup and inference.

    Parameters
    ----------
    segment_idx
        Index of this segment within the data file.
    input_file
        Path to the source HDF5 file.
    freq
        Frequency array cropped to the science band, shape ``(Nf,)``.
    data_xyz
        Complex FFT of X, Y, Z cropped to the science band, shape ``(Nf, 3)``.
    n_samples
        Number of time-domain samples in the segment.
    delta_t
        Sample interval in seconds.
    t0
        Segment start epoch (TCB seconds).
    ltts
        Light-travel-time structure required by the noise model.
    """

    segment_idx: int
    input_file: str
    freq: np.ndarray
    data_xyz: np.ndarray
    n_samples: int
    delta_t: float
    t0: float
    ltts: Any


@dataclass
class SetupData:
    """Model setup outputs assembled by each pipeline mode.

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


@dataclass
class PipelineResult:
    """Unified pipeline output written to disk for every mode.

    The core fields are always present regardless of mode or inference method.
    Mode-specific metadata lives in ``extras``.

    Parameters
    ----------
    schema_version
        Version string for the HDF5 file layout, incremented on breaking changes.
    model_name
        Pipeline mode used, e.g. ``"modelled"``.
    segment_idx
        Segment index that was processed.
    method
        Inference method used, e.g. ``"mle"`` or ``"sampler"``.
    science_band
        ``[f_min, f_max]`` in Hz.
    param_names
        Ordered list of free-parameter names.
    mle
        Best-fit parameter dict mapping name → value.
    diagnostics
        Convergence / run diagnostics, e.g. ``{"converged": True, "nit": 42}``.
    samples
        Posterior samples array, ``None`` until sampler is implemented.
    geometry
        Detector geometry needed to rebuild the covariance: ``t0`` (epoch in
        TCB seconds) and ``ltts`` (shape ``(6,)`` evaluated light travel times
        in segwo link order). Model-agnostic.
    extras
        Mode-specific metadata, e.g. knot information for ``modelled``.
    """

    schema_version: str
    model_name: str
    segment_idx: int
    method: str
    science_band: list[float]
    param_names: list[str]
    mle: dict[str, float]
    diagnostics: dict[str, Any] | None = None
    samples: np.ndarray | None = None
    geometry: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
