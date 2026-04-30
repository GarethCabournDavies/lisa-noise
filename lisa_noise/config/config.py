"""YAML configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

_CONFIG_DIR = Path(__file__).parent
_PACKAGE_DEFAULTS = [
    _CONFIG_DIR / "defaults.yaml",
    _CONFIG_DIR / "mojito_processor_defaults.yaml",
]


def load_config(*paths: str | Path) -> dict[str, Any]:
    """Load and merge config files on top of the package defaults.

    Package defaults are always the base layer; each subsequent file overrides
    the previous ones.

    Parameters
    ----------
    *paths : str | Path
        User-supplied YAML config files, merged in order on top of defaults.

    Returns
    -------
    dict
        Plain Python dict; no OmegaConf types leak out.
    """
    configs = [OmegaConf.load(p) for p in _PACKAGE_DEFAULTS + list(paths)]
    merged = OmegaConf.merge(*configs)
    config = OmegaConf.to_container(merged, resolve=True)
    return config  # type: ignore[arg-type, return-value]
