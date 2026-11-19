"""YAML configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

_CONFIG_DIR = Path(__file__).parent
_PACKAGE_DEFAULTS = [
    _CONFIG_DIR / "defaults.yaml",
    _CONFIG_DIR / "mojito_processor_defaults.yaml",
    _CONFIG_DIR.parent / "modelled" / "modelled_default.yaml",
]


def load_config(*paths: str | Path) -> dict[str, Any]:
    """Load and merge config files on top of the package defaults.

    The merged package defaults act as the schema: every key a user config
    sets must already exist in the defaults. A typo or an unknown key is
    rejected with a clear error rather than being silently dropped (which would
    leave the run using a default value the user never intended).

    Parameters
    ----------
    *paths : str | Path
        User-supplied YAML config files, merged in order on top of defaults.

    Returns
    -------
    dict
        Plain Python dict; no OmegaConf types leak out. Relative
        ``general.input_file`` and ``general.output_directory`` are resolved
        against the directory of the last config file.

    Raises
    ------
    ValueError
        If a user config sets a key not defined in the package defaults.
    """
    schema = OmegaConf.merge(*[OmegaConf.load(p) for p in _PACKAGE_DEFAULTS])
    OmegaConf.set_struct(schema, True)
    try:
        merged = OmegaConf.merge(schema, *[OmegaConf.load(p) for p in paths])
    except OmegaConfBaseException as exc:
        raise ValueError(
            f"Invalid configuration: {exc}. This usually means a key is "
            "misspelled or not defined in the package defaults."
        ) from exc
    config: dict[str, Any] = OmegaConf.to_container(merged, resolve=True)  # type: ignore[assignment]
    if paths:
        _resolve_paths(config["general"], Path(paths[-1]).expanduser().resolve().parent)
    return config


def _resolve_paths(general: dict[str, Any], config_dir: Path) -> None:
    """Make the input and output paths absolute, relative to the config file.

    The same config then means the same files from any working directory
    (the submit host, a cluster job, ``collect``).
    """
    for key in ("input_file", "output_directory"):
        if general.get(key):
            path = Path(str(general[key])).expanduser()
            general[key] = str((config_dir / path).resolve())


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

    model_cfg = config.get(model)
    if not model_cfg:
        raise ValueError(f"config.{model} section is required for model {model!r}.")

    science_band = model_cfg.get("science_band")
    if (
        not science_band
        or not science_band.get("f_min")
        or not science_band.get("f_max")
    ):
        raise ValueError(f"config.{model}.science_band must define f_min and f_max.")
