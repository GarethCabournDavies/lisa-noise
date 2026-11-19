import numpy as np
import pytest

from lisa_noise.io.read import get_XYZ_cov, read_inference_result
from lisa_noise.io.write import collect_segments, write_inference_result
from lisa_noise.modelled.compute_covariance import (
    TDI2NoiseModel,
    build_data_model,
    ltts_at_epochs,
)
from lisa_noise.modelled.knots import build_knots
from lisa_noise.types import PipelineResult


@pytest.fixture
def freq():
    return np.geomspace(1e-4, 1e-1, 200)


@pytest.fixture
def knots_dict(freq):
    return build_knots(freq)


@pytest.fixture
def mock_data():
    """Constant-LTT data dict matching the read_mojito_data structure."""
    t = np.linspace(0.0, 100.0, 10)
    ltt_val = 8.3
    return {
        "t_tdi": np.array([0.0]),
        "ltt_times": t,
        "ltts": {
            k: np.full_like(t, ltt_val) for k in ["12", "23", "31", "13", "32", "21"]
        },
    }


def _free_params(knots_dict):
    tma, oms = knots_dict["tma"], knots_dict["oms"]
    return np.concatenate(
        [tma["log10_value"][~tma["ghost_mask"]], oms["log10_value"][~oms["ghost_mask"]]]
    )


def _make_result(
    knots_dict,
    model,
    params,
    segment_idx,
    t0,
    data_model=None,
    geometry=None,
    ltts=None,
):
    """Build a modelled PipelineResult mirroring ModelledPipeline.setup_model/save."""
    tma, oms = knots_dict["tma"], knots_dict["oms"]
    n_tma = int((~tma["ghost_mask"]).sum())
    n_oms = int((~oms["ghost_mask"]).sum())
    param_names = [f"tma_{i}" for i in range(n_tma)] + [
        f"oms_{i}" for i in range(n_oms)
    ]
    return PipelineResult(
        schema_version="1",
        model_name="modelled",
        segment_idx=segment_idx,
        method="mle",
        science_band=[1e-4, 1e-1],
        param_names=param_names,
        mle={name: float(v) for name, v in zip(param_names, params)},
        diagnostics={"converged": True, "nit": 1},
        geometry={
            "t0": float(t0),
            "ltts": np.asarray(model.ltts if ltts is None else ltts),
            **(geometry or {}),
        },
        extras={
            "knots": {
                "tma_freq": tma["freq"].tolist(),
                "tma_log10_value": tma["log10_value"].tolist(),
                "tma_ghost_mask": tma["ghost_mask"].astype(int).tolist(),
                "oms_freq": oms["freq"].tolist(),
                "oms_log10_value": oms["log10_value"].tolist(),
                "oms_ghost_mask": oms["ghost_mask"].astype(int).tolist(),
            },
            "data_model": data_model or {},
        },
    )


def test_read_inference_result_roundtrip(tmp_path, freq, knots_dict, mock_data):
    model = TDI2NoiseModel(freq, ltts_at_epochs(mock_data, 0.0), knots_dict)
    params = _free_params(knots_dict)
    result = _make_result(knots_dict, model, params, segment_idx=0, t0=0.0)

    path = tmp_path / "segment_0.h5"
    write_inference_result(str(path), result)
    loaded = read_inference_result(str(path))

    assert loaded.model_name == "modelled"
    assert loaded.segment_idx == 0
    assert loaded.param_names == result.param_names
    assert loaded.mle == result.mle
    assert loaded.geometry["t0"] == 0.0
    np.testing.assert_allclose(loaded.geometry["ltts"], model.ltts)


def test_get_XYZ_cov_matches_in_memory_model(tmp_path, freq, knots_dict, mock_data):
    model = TDI2NoiseModel(freq, ltts_at_epochs(mock_data, 0.0), knots_dict)
    params = _free_params(knots_dict)
    expected = model(freq, params)

    out_dir = tmp_path / "run"
    out_dir.mkdir()
    result = _make_result(knots_dict, model, params, segment_idx=0, t0=0.0)
    write_inference_result(str(out_dir / "segment_0.h5"), result)

    combined = tmp_path / "combined.h5"
    collect_segments(str(out_dir), str(combined))

    C = get_XYZ_cov(str(combined), freq, time=0.0)
    assert C.shape == (len(freq), 3, 3)
    np.testing.assert_allclose(C, expected, rtol=1e-10, atol=1e-30)


def test_get_XYZ_cov_picks_nearest_t0(tmp_path, freq, knots_dict, mock_data):
    model = TDI2NoiseModel(freq, ltts_at_epochs(mock_data, 0.0), knots_dict)
    params = _free_params(knots_dict)

    out_dir = tmp_path / "run"
    out_dir.mkdir()
    # Two segments with distinct params and far-apart epochs.
    write_inference_result(
        str(out_dir / "segment_0.h5"),
        _make_result(knots_dict, model, params, segment_idx=0, t0=0.0),
    )
    write_inference_result(
        str(out_dir / "segment_1.h5"),
        _make_result(knots_dict, model, params + 2.0, segment_idx=1, t0=1.0e6),
    )

    combined = tmp_path / "combined.h5"
    collect_segments(str(out_dir), str(combined))

    C0 = get_XYZ_cov(str(combined), freq, time=10.0)  # nearest t0=0
    C1 = get_XYZ_cov(str(combined), freq, time=9.9e5)  # nearest t0=1e6

    np.testing.assert_allclose(C0, model(freq, params), rtol=1e-10, atol=1e-30)
    np.testing.assert_allclose(C1, model(freq, params + 2.0), rtol=1e-10, atol=1e-30)


def test_windowed_result_roundtrip(tmp_path, mock_data):
    """The data-model settings persist, get_XYZ_cov stays untapered, and the
    taper-convolved model can be rebuilt from the file alone."""
    from lisa_noise.modelled.compute_covariance import data_covariance_from_result

    n_samples, delta_t = 2**16, 0.25
    freq_full = np.fft.rfftfreq(n_samples, delta_t)
    freq = freq_full[(freq_full >= 1e-3) & (freq_full <= 1e-1)]
    knots_dict = build_knots(freq, science_band=(1e-3, 1e-1))
    params = _free_params(knots_dict)
    settings = {
        "instru_cfg": {"testmass_asds": 3.0e-15},
        "processing": None,
        "taper": {"window": "tukey", "alpha": 0.2},
        "n_samples": n_samples,
        "delta_t": delta_t,
        "method": "patches",
        "patch_tol": 1e-6,
        "kernel_tol": 1e-10,
    }
    ltts = ltts_at_epochs(mock_data, 0.0)
    instrument = TDI2NoiseModel(freq, ltts, knots_dict)
    model = build_data_model(freq, ltts, knots_dict, **settings)
    result = _make_result(
        knots_dict, model, params, 0, 0.0, data_model=settings, ltts=ltts
    )

    out_dir = tmp_path / "run"
    out_dir.mkdir()
    write_inference_result(str(out_dir / "segment_0.h5"), result)
    loaded = read_inference_result(str(out_dir / "segment_0.h5"))
    stored = loaded.extras["data_model"]
    assert stored["taper"] == {"window": "tukey", "alpha": 0.2}
    assert stored["processing"] is None
    assert stored["instru_cfg"]["testmass_asds"] == 3.0e-15

    combined = tmp_path / "combined.h5"
    collect_segments(str(out_dir), str(combined))
    C_instrument = get_XYZ_cov(str(combined), freq, time=0.0)
    np.testing.assert_allclose(
        C_instrument, instrument(freq, params), rtol=1e-10, atol=1e-30
    )

    C_w = data_covariance_from_result(loaded, freq)
    np.testing.assert_allclose(C_w, model(freq, params), rtol=1e-10, atol=1e-30)

    # get_XYZ_data_cov rebuilds the same model on the segment's own grid
    from lisa_noise.io.read import get_XYZ_data_cov

    f_band, C_band = get_XYZ_data_cov(str(combined), time=0.0)
    expected = build_data_model(f_band, ltts, knots_dict, **settings)(f_band, params)
    np.testing.assert_allclose(C_band, expected, rtol=1e-10, atol=1e-30)

    # A result fit without the window cannot be rebuilt as windowed.
    plain = _make_result(knots_dict, model, params, 1, 0.0, ltts=ltts)
    with pytest.raises(ValueError, match="without the windowed covariance"):
        data_covariance_from_result(plain, freq)


def test_ltt_averaged_geometry_roundtrip(tmp_path, freq, knots_dict):
    """A result fit with LTT-epoch averaging rebuilds the identical covariance."""
    from lisa_noise.modelled.compute_covariance import covariance_from_result

    t = np.linspace(0.0, 1.0e6, 50)
    drift = {
        "t_tdi": np.array([0.0]),
        "ltt_times": t,
        "ltts": {
            k: 8.3 * (1.0 + 5e-3 * np.sin(2 * np.pi * t / 1.0e6 + i))
            for i, k in enumerate(["12", "23", "31", "13", "32", "21"])
        },
    }
    T, n_ep = 6.0e5, 4
    model = TDI2NoiseModel(freq, ltts_at_epochs(drift, 1.0e5, T, n_ep), knots_dict)
    params = _free_params(knots_dict)
    result = _make_result(
        knots_dict,
        model,
        params,
        0,
        1.0e5,
        geometry={"duration": T, "n_ltt_epochs": n_ep},
    )
    path = tmp_path / "segment_0.h5"
    write_inference_result(str(path), result)
    loaded = read_inference_result(str(path))
    assert loaded.geometry["n_ltt_epochs"] == n_ep
    assert loaded.geometry["duration"] == T
    assert np.asarray(loaded.geometry["ltts"]).shape == (n_ep, 6)
    np.testing.assert_allclose(
        covariance_from_result(loaded, freq),
        model(freq, params),
        rtol=1e-10,
        atol=1e-30,
    )
