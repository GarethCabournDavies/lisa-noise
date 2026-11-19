# Licensed under an apache style license -- see LICENSE.md
"""Shared types for lisa-noise.

Centralizes the vocabulary used across package boundaries: lightweight type
aliases plus the data contracts that flow *between* layers (IO ↔ pipeline ↔
inference). Types used by only a single package live with that package — e.g.
``SetupData`` (pipeline-internal) and ``InferenceData`` (inference-internal).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Array-agnostic type for functions that accept numpy or jax.numpy arrays
Array = Any

# Bounds for optimization/sampling: (lower_bounds, upper_bounds)
Bounds = tuple[np.ndarray, np.ndarray]


@dataclass
class SegmentData:
    """Loaded and cropped segment ready for model setup and inference.

    Produced by :func:`lisa_noise.io.read.load_segment`; consumed by the
    pipeline and model-setup code.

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
    window_kwargs
        Taper applied to the time series before the FFT, as recorded by the
        processing step (e.g. ``{"window": "tukey", "alpha": 0.025}``), or
        ``None`` when the data file carries no window record.
    processing_kwargs
        Filter and decimation settings recorded by the processing step, as
        returned by :func:`lisa_noise.io.read.read_processing_kwargs`
        (``fs_in``, ``fs_out``, ``filter``, ``downsample``), or ``None``.
    science_band
        ``(f_min, f_max)`` in Hz that ``freq`` and ``data_xyz`` were cropped to.
    """

    segment_idx: int
    input_file: str
    freq: np.ndarray
    data_xyz: np.ndarray
    n_samples: int
    delta_t: float
    t0: float
    ltts: Any
    window_kwargs: dict[str, Any] | None = None
    processing_kwargs: dict[str, Any] | None = None
    science_band: tuple[float, float] | None = None


# Layout of the result file. Raise it whenever a file written by the previous
# code can no longer be read; the reader refuses any other version.
#   1: initial layout
#   2: data-model settings under extras/data_model; knots stored as the nested
#      Knots dictionary, with the instrument settings
SCHEMA_VERSION = "2"


@dataclass
class PipelineResult:
    """Unified pipeline output written to disk for every mode.

    Produced by the pipeline; consumed by :mod:`lisa_noise.io`. The core fields
    are always present regardless of mode or inference method; mode-specific
    metadata lives in ``extras``.

    Parameters
    ----------
    schema_version
        Layout version of the result file, see ``SCHEMA_VERSION``.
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
