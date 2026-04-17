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
        "target_fs": 4.0,           # Hz — native sampling rate of the L1 file (no downsampling)
        "kaiser_window": 31.0,      # Kaiser window beta (unused at native rate)
    }

    filter_kwargs = {
        "highpass_cutoff": 5e-6,    # Hz — high-pass only; removes DC drift
        "order": 2,                 # Butterworth filter order
        # No lowpass_cutoff — science-band FFT crop handles frequency restriction.
        # A low-pass at ~0.16 Hz (even order-2 Butterworth) has a gradual roll-off
        # that leaks power into the science band [1e-4, 0.1 Hz] and biases the
        # Whittle likelihood.
    }

    trim_kwargs = {
        "fraction": 0.02,  # Fraction trimmed from each end
    }

    truncate_kwargs = {
        "days": 7.0,  # Segment length in days
    }

    window_kwargs = {
        "window": "tukey",          # Window type
        "alpha": 0.025,               # Taper fraction — needs to be >= ~0.1 to suppress
                                    # spectral leakage into PSD nulls; 0.0125 (near-
                                    # rectangular) caused severe leakage across nulls.
    }

    channels = ["X", "Y", "Z"]

    # Merge user overrides
    cfg = {
        "channels": overrides.get("channels", channels),
        "downsample_kwargs": {
            **downsample_kwargs,
            **overrides.get("downsample_kwargs", {}),
        },
        "filter_kwargs": {**filter_kwargs, **overrides.get("filter_kwargs", {})},
        "trim_kwargs": {**trim_kwargs, **overrides.get("trim_kwargs", {})},
        "truncate_kwargs": {**truncate_kwargs, **overrides.get("truncate_kwargs", {})},
        "window_kwargs": {**window_kwargs, **overrides.get("window_kwargs", {})},
    }

    return cfg
