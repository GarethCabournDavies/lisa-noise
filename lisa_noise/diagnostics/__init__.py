# Licensed under an apache style license -- see LICENSE.md
"""Post-processing diagnostics for inspecting pipeline outputs."""

from lisa_noise.diagnostics.verify import (
    SegmentVerification,
    plot_verification,
    verify_segment,
    whitened_residual,
    whiteness_summary,
)

__all__ = [
    "SegmentVerification",
    "verify_segment",
    "plot_verification",
    "whitened_residual",
    "whiteness_summary",
]
