"""YAML configuration loader using OmegaConf."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf


def load_config(*paths: str | Path) -> DictConfig:
    """Load and merge one or more YAML config files.

    Later files override earlier ones.

    Parameters
    ----------
    *paths : str | Path
        Paths to YAML config files.

    Returns
    -------
    DictConfig
        Dot-accessible configuration object.
    """
    configs = [OmegaConf.load(p) for p in paths]
    return OmegaConf.merge(*configs)
