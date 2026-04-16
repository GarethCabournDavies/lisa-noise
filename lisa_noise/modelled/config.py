"""
Default processing configuration for the modelled noise pipeline.

Builds keyword-argument dicts that are passed directly to
:func:`MojitoProcessor.process.sigprocess.process_pipeline`.

Usage
-----
>>> from lisa_noise.modelled.config import processing_config
>>> from MojitoProcessor.process.sigprocess import process_pipeline
>>> cfg = processing_config()
>>> processed = process_pipeline(data, **cfg)
"""


def processing_config(overrides=None):
    """
    Return the default processing kwargs for ``process_pipeline``.

    Parameters
    ----------
    overrides : dict, optional
        Nested dict keyed by kwarg group name (e.g. ``"downsample_kwargs"``,
        ``"filter_kwargs"``, etc.).  Values are merged on top of the defaults.

    Returns
    -------
    dict
        Ready to unpack into ``process_pipeline(data, **cfg)``.
        Keys: ``channels``, ``filter_kwargs``, ``downsample_kwargs``,
        ``trim_kwargs``, ``truncate_kwargs``, ``window_kwargs``.
    """
    overrides = overrides or {}

    downsample_kwargs = {
        "target_fs": 0.2,           # Hz — target sampling rate
        "kaiser_window": 31.0,      # Kaiser window beta for anti-aliasing
    }

    filter_kwargs = {
        "highpass_cutoff": 5e-6,    # Hz — high-pass cutoff
        "lowpass_cutoff": 0.8 * downsample_kwargs["target_fs"],  # Hz — low-pass cutoff
        "order": 2,                 # Butterworth filter order
    }

    trim_kwargs = {
        "fraction": 0.02,           # Fraction trimmed from each end
    }

    truncate_kwargs = {
        "days": 7.0,                # Segment length in days
    }

    window_kwargs = {
        "window": "tukey",          # Window type
        "alpha": 0.0125,            # Taper fraction
    }

    channels = ["X", "Y", "Z"]

    # Merge user overrides
    cfg = {
        "channels": overrides.get("channels", channels),
        "downsample_kwargs": {**downsample_kwargs, **overrides.get("downsample_kwargs", {})},
        "filter_kwargs": {**filter_kwargs, **overrides.get("filter_kwargs", {})},
        "trim_kwargs": {**trim_kwargs, **overrides.get("trim_kwargs", {})},
        "truncate_kwargs": {**truncate_kwargs, **overrides.get("truncate_kwargs", {})},
        "window_kwargs": {**window_kwargs, **overrides.get("window_kwargs", {})},
    }

    return cfg
