"""Write LISA noise estimation results to HDF5 files."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from lisa_noise.types import PipelineResult


def write_inference_result(filepath: str, result: PipelineResult) -> None:
    """Write a :class:`~lisa_noise.types.PipelineResult` to HDF5.

    Layout::

        /
          attrs: schema_version
          metadata/
            attrs: model_name, segment_idx, method, science_band
            param_names  (dataset, string array)
          geometry/
            attrs: t0, duration (optional), n_ltt_epochs (optional)
            ltts         (dataset, (6,) light travel times at t0, or
                          (n_ltt_epochs, 6) at the epochs averaged over)
          inference/
            mle/         (one attr per parameter name)
            diagnostics/ (optional, one attr per key)
            samples      (optional dataset)
          extras/        (optional, mode-specific metadata)

    Parameters
    ----------
    filepath
        Output HDF5 path.
    result
        :class:`~lisa_noise.types.PipelineResult` instance.
    """
    with h5py.File(filepath, "w") as f:
        f.attrs["schema_version"] = result.schema_version

        meta = f.create_group("metadata")
        meta.attrs["model_name"] = result.model_name
        meta.attrs["segment_idx"] = result.segment_idx
        meta.attrs["method"] = result.method
        meta.attrs["science_band"] = result.science_band
        meta.create_dataset(
            "param_names",
            data=np.array(result.param_names, dtype="S"),
        )

        if result.geometry:
            geo = f.create_group("geometry")
            geo.attrs["t0"] = float(result.geometry["t0"])
            geo.create_dataset("ltts", data=np.asarray(result.geometry["ltts"]))
            if result.geometry.get("duration") is not None:
                geo.attrs["duration"] = float(result.geometry["duration"])
            if result.geometry.get("n_ltt_epochs") is not None:
                geo.attrs["n_ltt_epochs"] = int(result.geometry["n_ltt_epochs"])

        grp = f.create_group("inference")
        _write_mapping(grp.create_group("mle"), result.mle)
        if result.diagnostics:
            _write_mapping(grp.create_group("diagnostics"), result.diagnostics)
        if result.samples is not None:
            grp.create_dataset("samples", data=np.asarray(result.samples))

        if result.extras:
            _write_mapping(f.create_group("extras"), result.extras)


def collect_segments(output_dir: str, out_path: str) -> None:
    """Merge per-segment output files into one combined HDF5.

    Reads every ``segment_*.h5`` in ``output_dir`` and copies each into its own
    group of ``out_path`` (one group per segment, mirroring the per-segment
    layout). The combined file is the product consumed by
    :func:`lisa_noise.io.read.get_XYZ_inst_cov`.

    Parameters
    ----------
    output_dir : str
        Directory containing ``segment_*.h5`` files written by
        :func:`write_inference_result`.
    out_path : str
        Path for the combined output file (overwritten if it exists).
    """
    seg_files = sorted(Path(output_dir).glob("segment_*.h5"))
    if not seg_files:
        raise FileNotFoundError(f"No segment_*.h5 files found in {output_dir!r}.")

    with h5py.File(out_path, "w") as out:
        for seg_file in seg_files:
            with h5py.File(seg_file, "r") as src:
                grp = out.create_group(seg_file.stem)
                for key in src:
                    src.copy(key, grp)
                if "schema_version" in src.attrs:
                    out.attrs["schema_version"] = src.attrs["schema_version"]


def write_mle(
    filepath: str,
    x_mle: np.ndarray,
    knots: dict,
    *,
    converged: bool = True,
    n_iter: int = 0,
    segment: str = "segment0",
    science_band: tuple = (1e-4, 1e-1),
) -> None:
    """Write MLE results to an HDF5 file.

    .. deprecated::
        Use :func:`write_inference_result` with a
        :class:`~lisa_noise.types.PipelineResult` instead.

    Parameters
    ----------
    filepath : str
        Path to the output HDF5 file (will be overwritten if it exists).
    x_mle : (ndim,) ndarray
        MLE parameter vector — log₁₀ PSD values at free knots, TMA then OMS.
    knots : dict
        Output of ``build_knots``, used to extract knot frequencies.
    converged : bool, optional
        Whether the optimiser converged according to scipy.
    n_iter : int, optional
        Number of optimiser iterations.
    segment : str, optional
        Label for the data segment processed, e.g. ``"segment0"``.
    science_band : (float, float), optional
        ``(f_low, f_high)`` science-band limits in Hz.
    """
    tma, oms = knots.tma, knots.oms
    tma_freqs = tma.freq[~tma.ghost_mask]
    oms_freqs = oms.freq[~oms.ghost_mask]
    n_free_tma = len(tma_freqs)
    n_free_oms = len(oms_freqs)

    with h5py.File(filepath, "w") as f:
        # ── MLE results ──────────────────────────────────────────────────────
        mle = f.create_group("mle")
        mle.create_dataset("params", data=x_mle)
        mle.create_dataset("tma_knot_freqs", data=tma_freqs)
        mle.create_dataset("oms_knot_freqs", data=oms_freqs)
        mle.attrs["n_free_tma"] = n_free_tma
        mle.attrs["n_free_oms"] = n_free_oms

        # ── Run metadata ─────────────────────────────────────────────────────
        meta = f.create_group("metadata")
        meta.attrs["segment"] = segment
        meta.attrs["n_dim"] = n_free_tma + n_free_oms
        meta.attrs["converged"] = bool(converged)
        meta.attrs["n_iter"] = int(n_iter)
        meta.attrs["science_band_low_hz"] = float(science_band[0])
        meta.attrs["science_band_high_hz"] = float(science_band[1])


def _write_mapping(group: h5py.Group, mapping: dict) -> None:
    """Recursively write a dict to an HDF5 group."""
    for key, value in mapping.items():
        if isinstance(value, dict):
            _write_mapping(group.create_group(key), value)
        elif value is None:
            group.attrs[key] = "None"
        elif isinstance(value, (str, bytes, bool, int, float, np.number)):
            group.attrs[key] = value
        else:
            arr = np.asarray(value)
            group.create_dataset(
                key, data=arr.astype("S") if arr.dtype.kind in {"U", "O"} else arr
            )
