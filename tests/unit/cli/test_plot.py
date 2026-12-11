"""Run the lisa-noise plotting entry points on synthetic combined results."""

import numpy as np

from lisa_noise.cli.plot import main_final, main_round
from lisa_noise.config import load_config
from lisa_noise.io.write import collect_segments, write_inference_result
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel, ltts_at_epochs
from lisa_noise.modelled.knots import build_knots
from lisa_noise.types import SCHEMA_VERSION, PipelineResult

INSTRUMENT = load_config()["modelled"]["instrument"]


def _combined(tmp_path, name, offset):
    freq = np.geomspace(1e-4, 1e-1, 200)
    knots = build_knots(freq, INSTRUMENT)
    t = np.linspace(0.0, 100.0, 10)
    data = {"t_tdi": np.array([0.0]), "ltt_times": t,
            "ltts": {k: np.full_like(t, 8.3) for k in ["12", "23", "31", "13", "32", "21"]}}
    model = TDI2NoiseModel(freq, ltts_at_epochs(data, 0.0), knots)
    fits = tmp_path / f"{name}_work" / "fits"
    fits.mkdir(parents=True)
    for index, t0 in enumerate((0.0, 1e6)):
        params = knots.free_values + offset + 0.1 * index
        write_inference_result(str(fits / f"segment_{index}.h5"), PipelineResult(
            schema_version=SCHEMA_VERSION, model_name="modelled", segment_idx=index,
            method="mle", science_band=[1e-4, 1e-1], param_names=knots.param_names,
            mle=dict(zip(knots.param_names, map(float, params))),
            diagnostics={"converged": True}, geometry={"t0": t0, "ltts": model.ltts},
            extras={"knots": knots.to_dict(), "data_model": {}}))
    combined = tmp_path / f"{name}.hdf"
    collect_segments(str(fits), str(combined))
    return combined


def test_round_and_final_plots(tmp_path):
    first = _combined(tmp_path, "round_000_noise", 0.0)
    second = _combined(tmp_path, "round_001_noise", 0.5)
    assert main_round(["--noise-file", str(first), "--data", "residual.hdf",
                       "--output-dir", str(tmp_path / "round")]) == 0
    assert (tmp_path / "round" / "psds.png").stat().st_size > 0
    assert (tmp_path / "round" / "cross_terms.png").stat().st_size > 0
    assert main_final(["--noise-file", str(first), "--noise-file", str(second),
                       "--output-dir", str(tmp_path / "final")]) == 0
    for name in ("psds.png", "ratio.png"):
        assert (tmp_path / "final" / name).stat().st_size > 0
