# Licensed under an apache style license -- see LICENSE.md
"""Settings the modelled pipeline builds its data model from."""

from types import SimpleNamespace

import pytest

from lisa_noise.pipeline.modelled import data_model_settings

PROCESSING = {"fs_in": 4.0, "fs_out": 4.0, "filter": None, "downsample": None}


def _cfg(window=True, response=True, window_kwargs=None):
    return {
        "instrument": {"testmass_asds": 3.0e-15},
        "conditioning_response": {"enabled": response},
        "windowed_covariance": {
            "enabled": window,
            "window_kwargs": window_kwargs,
            "method": "patches",
            "patch_tol": 1e-5,
            "kernel_tol": 1e-10,
        },
    }


def _segment(window_kwargs={"window": "tukey", "alpha": 0.05}, processing=PROCESSING):
    return SimpleNamespace(
        window_kwargs=window_kwargs,
        processing_kwargs=processing,
        n_samples=1000,
        delta_t=0.25,
    )


def test_settings_come_from_the_config_and_the_data_file():
    settings = data_model_settings(_cfg(), _segment())
    assert settings == {
        "instru_cfg": {"testmass_asds": 3.0e-15},
        "processing": PROCESSING,
        "taper": {"window": "tukey", "alpha": 0.05},
        "n_samples": 1000,
        "delta_t": 0.25,
        "method": "patches",
        "patch_tol": 1e-5,
        "kernel_tol": 1e-10,
    }


def test_disabled_layers_are_none():
    settings = data_model_settings(_cfg(window=False, response=False), _segment())
    assert settings["taper"] is None and settings["processing"] is None


def test_config_taper_is_the_fallback_and_must_agree_with_the_file():
    in_file = {"window": "tukey", "alpha": 0.05}
    # no record in the file: the config entry is used
    fallback = data_model_settings(
        _cfg(window_kwargs={"window": "hann"}), _segment(None)
    )
    assert fallback["taper"] == {"window": "hann"}
    # an identical entry is accepted
    settings = data_model_settings(_cfg(window_kwargs=dict(in_file)), _segment())
    assert settings["taper"] == in_file
    for differing in ({"window": "hann"}, {"window": "tukey", "alpha": 0.1}):
        with pytest.raises(ValueError, match="disagrees"):
            data_model_settings(_cfg(window_kwargs=differing), _segment())
    # not checked when the windowed covariance is off
    off = _cfg(window=False, window_kwargs={"window": "hann"})
    assert data_model_settings(off, _segment())["taper"] is None


def test_no_taper_known_is_an_error():
    with pytest.raises(ValueError, match="records no taper"):
        data_model_settings(_cfg(), _segment(None))
    # not an error when the windowed covariance is off
    assert data_model_settings(_cfg(window=False), _segment(None))["taper"] is None
