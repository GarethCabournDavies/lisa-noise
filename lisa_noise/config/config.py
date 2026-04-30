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


def _normalise_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalise config aliases and derived runtime paths.

    Keeps backward compatibility with older config layouts while exposing
    input/output locations via the ``general`` section.
    """
    general = config.setdefault("general", {})
    output = config.get("output", {})

    if "output_directory" not in general and "directory" in output:
        general["output_directory"] = output["directory"]
    if "input_file" not in general and "data_file" in config:
        general["input_file"] = config["data_file"]

    if "output_directory" in general:
        output["directory"] = general["output_directory"]
        config["output"] = output
        config["segment_dir"] = str(general["output_directory"])

    if "input_file" in general:
        config["data_file"] = str(general["input_file"])

    return config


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
    return _normalise_config(config)  # type: ignore[arg-type, return-value]
