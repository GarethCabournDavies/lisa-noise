# Licensed under an apache style license -- see LICENSE.md
"""The unmodelled pipeline (not yet implemented)."""

from __future__ import annotations

from typing import Any

from lisa_noise.pipeline.pipeline import _PIPELINE_TYPES, Pipeline, SetupData
from lisa_noise.types import SegmentData


class UnmodelledPipeline(Pipeline):
    """Fit splines directly in XYZ, with inverted Lorentzians at the TDI nulls."""

    def setup_model(self, segment: SegmentData, xp: Any) -> SetupData:
        raise NotImplementedError("UnmodelledPipeline is not yet implemented.")


_PIPELINE_TYPES["unmodelled"] = UnmodelledPipeline
