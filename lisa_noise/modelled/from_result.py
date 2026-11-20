# Licensed under an apache style license -- see LICENSE.md
"""Models rebuilt from a stored modelled result.

A covariance at the best fit is ``model(frequency, mle_params(result))``; the
models can equally be called on posterior samples.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from lisa_noise.modelled.knots import Knots
from lisa_noise.modelled.compute_covariance import (
    TDI2NoiseModel,
    build_data_model,
    ltts_at_epochs,
)

if TYPE_CHECKING:
    from lisa_noise.types import PipelineResult, SegmentData


def knots_of(result: PipelineResult) -> Knots:
    """The knots a result was fit with."""
    return Knots.from_dict(result.extras["knots"])


def mle_params(result: PipelineResult) -> np.ndarray:
    """Best-fit parameters, ordered as the models expect."""
    return np.array([result.mle[name] for name in result.param_names])


def model_from_result(result: PipelineResult, frequency: np.ndarray) -> TDI2NoiseModel:
    """The instrument model of a fit, on any frequency grid."""
    return TDI2NoiseModel(
        np.asarray(frequency), result.geometry["ltts"], knots_of(result)
    )


def data_model_from_result(
    result: PipelineResult,
    frequency: np.ndarray | None = None,
    segment: SegmentData | None = None,
) -> Any:
    """The data model of a fit: the instrument model, conditioned and tapered.

    Without ``segment`` this is the model the fit used; ``frequency`` must be
    the science-band slice of the fitted segment's rfft grid.

    With ``segment`` (:func:`lisa_noise.io.read.load_segment`) it is the same
    fitted noise as seen in that segment: its light travel times, conditioning
    and taper, on ``segment.freq``. This is how an analysis that conditions
    its own data gets the covariance of what it analyses without redoing the
    fit.
    """
    settings = dict(result.extras.get("data_model") or {})
    ltts = result.geometry["ltts"]
    if segment is not None:
        if segment.window_kwargs is None:
            raise ValueError("The target segment carries no window record.")
        frequency = segment.freq
        duration = float(segment.n_samples * segment.delta_t)
        n_epochs = len(np.atleast_2d(ltts))  # as the fit used
        ltts = ltts_at_epochs(segment.ltts, float(segment.t0), duration, n_epochs)
        settings.update(
            processing=segment.processing_kwargs,
            taper=segment.window_kwargs,
            n_samples=segment.n_samples,
            delta_t=segment.delta_t,
        )
    if not (settings.get("taper") or settings.get("processing")):
        raise ValueError(
            "This result was fit without the windowed covariance; nothing to rebuild."
        )
    return build_data_model(np.asarray(frequency), ltts, knots_of(result), **settings)
