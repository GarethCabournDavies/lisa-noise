"""Pipeline orchestration and setup dataclass.

The cross-layer data contracts ``SegmentData`` and ``PipelineResult`` live in
:mod:`lisa_noise.types`; they are re-exported here for convenience.
"""

from lisa_noise.types import PipelineResult, SegmentData
from lisa_noise.pipeline.pipeline import Pipeline, SetupData
from lisa_noise.pipeline.modelled import ModelledPipeline
from lisa_noise.pipeline.unmodelled import UnmodelledPipeline

__all__ = [
    "SegmentData",
    "SetupData",
    "PipelineResult",
    "Pipeline",
    "ModelledPipeline",
    "UnmodelledPipeline",
]
