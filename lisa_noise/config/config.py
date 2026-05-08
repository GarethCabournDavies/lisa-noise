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


def validate_config(config: dict[str, Any]) -> None:
    """Check required config fields and raise early with a clear message.

    Raises
    ------
    ValueError
        If a required field is missing or empty.
    """
    general = config.get("general", {})

    if not general.get("input_file"):
        raise ValueError("config.general.input_file is required and must not be empty.")

    output_dir = general.get("output_directory")
    if not output_dir:
        raise ValueError(
            "config.general.output_directory is required and must not be empty."
        )

    model = general.get("model")
    if not model:
        raise ValueError("config.general.model is required.")

    science_band = config.get(model, {}).get("science_band", {})
    if science_band and (
        not science_band.get("f_min") or not science_band.get("f_max")
    ):
        raise ValueError(f"config.{model}.science_band must define f_min and f_max.")
