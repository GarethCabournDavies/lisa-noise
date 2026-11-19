# Licensed under an apache style license -- see LICENSE.md
"""End-to-end run of the modelled pipeline on a small simulated data file.

Simulate tapered XYZ noise from a known instrument model, write it as a
MojitoProcessor processed file, then: fit → result file → collect →
``get_XYZ_inst_cov`` / ``get_XYZ_cov`` → whiteness of the data.
"""

from argparse import Namespace

import numpy as np
import pytest
import yaml

from lisa_noise.cli.lisa_noise_pipe import cmd_collect, cmd_run
from lisa_noise.config import load_config
from lisa_noise.diagnostics.verify import whitened_residual, whiteness_summary
from lisa_noise.io.read import (
    get_XYZ_inst_cov,
    get_XYZ_cov,
    load_segment,
    read_inference_result,
)
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.types import SCHEMA_VERSION

pytest.importorskip("jax")

N_SAMPLES, DELTA_T, T0 = 2**15, 2.0, 1.0e6
BAND = (1.0e-3, 1.0e-1)
TAPER = {"window": "tukey", "alpha": 0.05}
LINKS = ["12", "23", "31", "13", "32", "21"]
INSTRUMENT = load_config()["modelled"]["instrument"]


def _simulate(rng):
    """Time series ``(N, 3)`` with covariance ``C_true`` and the truth itself."""
    freq = np.fft.rfftfreq(N_SAMPLES, DELTA_T)
    in_band = (freq >= BAND[0]) & (freq <= BAND[1])
    ltts = np.array([8.3 + 0.01 * i for i in range(6)])  # unequal arms: finite nulls
    knots = build_knots(freq[in_band], INSTRUMENT, science_band=BAND)
    params = knots.free_values + rng.uniform(-0.3, 0.3, knots.free_values.size)
    cov = TDI2NoiseModel(freq, ltts, knots)(None, params)  # DC row is zero

    # d = rfft(x) with E[d d†] = (N / 2Δt) C: colour unit complex noise with a
    # matrix square root of C in every bin.
    eigval, eigvec = np.linalg.eigh(N_SAMPLES / (2.0 * DELTA_T) * cov)
    root = eigvec * np.sqrt(np.clip(eigval, 0.0, None))[:, None, :]
    white = rng.normal(size=(freq.size, 3)) + 1j * rng.normal(size=(freq.size, 3))
    spectrum = np.einsum("fab,fb->fa", root, white / np.sqrt(2.0))
    spectrum[-1] = spectrum[-1].real  # Nyquist bin of a real series
    series = np.fft.irfft(spectrum, n=N_SAMPLES, axis=0)
    return series, ltts, freq[in_band], cov[in_band]


def _write_processed_file(path, series, ltts):
    """A processed file as MojitoProcessor writes it: tapered data and its record."""
    from MojitoProcessor.io.write import write
    from MojitoProcessor.process.sigprocess import SignalProcessor

    segment = SignalProcessor(
        {ch: series[:, i] for i, ch in enumerate("XYZ")}, fs=1.0 / DELTA_T, t0=T0
    )
    segment.apply_window(**TAPER)
    times = T0 + DELTA_T * np.arange(N_SAMPLES)
    raw = {
        "ltt_times": times,
        "ltts": {link: np.full(times.size, ltt) for link, ltt in zip(LINKS, ltts)},
    }
    write(path, {"segment0": segment}, raw, window_kwargs=TAPER)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Simulate, fit and collect once; the tests below read the outputs."""
    tmp = tmp_path_factory.mktemp("modelled_run")
    series, ltts, freq, cov_true = _simulate(np.random.default_rng(0))
    data_file = tmp / "processed.h5"
    _write_processed_file(data_file, series, ltts)

    config = {
        "general": {
            "input_file": str(data_file),
            "output_directory": str(tmp / "output"),
            "model": "modelled",
            "n_segments": "all",
            "use_jax": True,
        },
        "inference": {"method": "mle", "mle": {"n_starts": 8, "n_rounds": 2}},
        "prior": {"width_dex": 2.0},
        "modelled": {
            "science_band": {"f_min": BAND[0], "f_max": BAND[1]},
            "geometry": {"n_ltt_epochs": 1},
            "mask": {"enabled": False},
        },
    }
    config_file = tmp / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))

    cmd_run(Namespace(config=str(config_file), segment=None))
    cmd_collect(Namespace(config=str(config_file)))
    return {
        "data_file": str(data_file),
        "segment_file": str(tmp / "output" / "segment_0.h5"),
        "combined": str(tmp / "output" / "combined_results.h5"),
        "freq": freq,
        "cov_true": cov_true,
    }


def test_result_file_is_written_and_readable(run):
    result = read_inference_result(run["segment_file"])
    assert result.schema_version == SCHEMA_VERSION
    assert result.model_name == "modelled" and result.method == "mle"
    assert set(result.mle) == set(result.param_names)
    settings = result.extras["data_model"]
    assert settings["taper"] == TAPER
    assert settings["n_samples"] == N_SAMPLES and settings["delta_t"] == DELTA_T


def test_fitted_covariance_recovers_the_truth(run):
    """The fitted XYZ PSDs match the simulated ones away from the nulls."""
    freq, truth = run["freq"], run["cov_true"]
    fitted = get_XYZ_inst_cov(run["combined"], freq, time=T0)
    assert fitted.shape == truth.shape
    psd_fit = np.real(np.diagonal(fitted, axis1=1, axis2=2))
    psd_true = np.real(np.diagonal(truth, axis1=1, axis2=2))
    # the taper lowers the measured power by mean(w²), which the fit accounts for
    ratio = psd_fit / psd_true
    assert np.median(np.abs(ratio - 1.0)) < 0.03
    away_from_nulls = psd_true > 1e-2 * np.median(psd_true)
    assert np.all(np.abs(ratio[away_from_nulls] - 1.0) < 0.25)


def test_data_covariance_whitens_the_data(run):
    """Whitened by the data covariance, the data follow the expected law."""
    freq, cov_data = get_XYZ_cov(run["combined"], time=T0)
    segment = load_segment(run["data_file"], 0, BAND)
    np.testing.assert_allclose(freq, segment.freq)
    assert cov_data.shape == (freq.size, 3, 3)

    q = whitened_residual(segment.data_xyz, cov_data, N_SAMPLES, DELTA_T)
    summary = whiteness_summary(freq, q)
    # q follows Gamma(3, 1): mean 3 with standard error sqrt(3 / n)
    assert abs(summary["mean"] - 3.0) < 5.0 * summary["std_error"]
    assert summary["ks_p"] > 1e-3


def test_setup_model_is_usable_on_its_own(run):
    """The public entry point for a likelihood in another analysis."""
    from lisa_noise.likelihood.likelihood import log_likelihood
    from lisa_noise.pipeline.modelled import setup_model

    segment = load_segment(run["data_file"], 0, BAND)
    setup = setup_model(segment)  # package defaults
    assert segment.science_band == BAND
    assert setup.x0.size == len(setup.param_names)
    logl = log_likelihood(
        setup.x0,
        segment.freq,
        segment.data_xyz,
        setup.model_callable,
        segment.n_samples,
        segment.delta_t,
        mask=setup.mask,
    )
    assert np.isfinite(logl) and logl > -1e299
