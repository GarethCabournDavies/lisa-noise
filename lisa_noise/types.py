# Licensed under an apache style license -- see LICENSE.md
"""Shared type aliases for lisa-noise.

Centralizes type definitions to avoid duplication across modules.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Array-agnostic type for functions that accept numpy or jax.numpy arrays
Array = Any

# Bounds for optimization/sampling: (lower_bounds, upper_bounds)
Bounds = tuple[np.ndarray, np.ndarray]
