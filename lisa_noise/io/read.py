"""
Read and process LISA TDI data from Mojito L1 HDF5 files.
"""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np

from lisa_noise.modelled.response import read_processing_kwargs
from lisa_noise.types import PipelineResult, SegmentData


def load_segment(
    data_file: str,
    segment_idx: int,
    science_band: tuple[float, float],
):
    """Load, process, and crop a single segment ready for inference.

    Parameters
    ----------
    data_file : str
        Path to the Mojito L1 HDF5 file.
    segment_idx : int
        Index of the segment to extract (``segment0``, ``segment1``, …).
    science_band : (f_min, f_max)
        Frequency band in Hz used to crop the FFT output.

    Returns
    -------
    SegmentData
        Loaded and science-band-cropped segment ready for model setup.
    """
    from MojitoProcessor.io.read import load_processed

    processed_data, metadata = load_processed(data_file, segment_ids=[segment_idx])

    segment_key = f"segment{int(segment_idx)}"
    if segment_key not in processed_data:
        raise KeyError(
            f"Segment {segment_key!r} not found in processed data. "
            f"Available: {list(processed_data)}"
        )

    ltts = metadata[f"{segment_key}_ltts"]

    noise_data = processed_data[segment_key]
    freq, fft_dict = noise_data.fft()

    f_min, f_max = float(science_band[0]), float(science_band[1])
    mask = (freq >= f_min) & (freq <= f_max)

    freq_sci = np.asarray(freq[mask])
    data_arr = np.column_stack(
        [fft_dict["X"][mask], fft_dict["Y"][mask], fft_dict["Z"][mask]]
    )

    return SegmentData(
        segment_idx=int(segment_idx),
        input_file=str(data_file),
        freq=freq_sci,
        data_xyz=data_arr,
        n_samples=int(noise_data.N),
        delta_t=float(noise_data.dt),
        t0=float(noise_data.t0),
        ltts=ltts,
        window_kwargs=read_window_kwargs(data_file),
        processing_kwargs=read_processing_kwargs(data_file),
    )


def read_window_kwargs(data_file: str) -> dict[str, Any] | None:
    """Return the taper record MojitoProcessor stored in a processed HDF5 file.

    ``MojitoProcessor.io.write.write`` saves the ``window_kwargs`` used when
    the segments were tapered as attributes of ``/pipeline_params/window``
    (e.g. ``window="tukey"``, ``alpha=0.025``), but ``load_processed`` does
    not return them. They are needed to rebuild the taper for the windowed
    covariance.

    Returns
    -------
    dict or None
        ``{"window": str, "alpha": float, ...}`` with plain Python values, or
        ``None`` if the file has no window record (no taper information).
    """
    with h5py.File(data_file, "r") as f:
        if "pipeline_params" not in f or "window" not in f["pipeline_params"]:
            return None
        attrs = dict(f["pipeline_params"]["window"].attrs)
    if not attrs:
        return None
    out: dict[str, Any] = {}
    for key, value in attrs.items():
        value = _decode(value)
        if isinstance(value, np.generic):
            value = value.item()
        out[str(key)] = value
    return out


def count_segments(data_file: str) -> int:
    """Return the number of processed segments in a Mojito L1 HDF5 file.

    Counts the ``/processed/segment*`` groups directly without reconstructing
    any segment, so it is cheap enough to call at submit time.

    Parameters
    ----------
    data_file : str
        Path to the Mojito L1 HDF5 file.

    Returns
    -------
    int
        Number of segments available in the file.
    """
    with h5py.File(data_file, "r") as f:
        if "processed" not in f:
            return 0
        return sum(1 for key in f["processed"] if key.startswith("segment"))


def _decode(value: Any) -> Any:
    """Decode HDF5 byte strings (and arrays of them) to str."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.ndarray) and value.dtype.kind == "S":
        return [v.decode() for v in value]
    return value


def _read_mapping(group: h5py.Group) -> dict:
    """Recursively read an HDF5 group into a dict (inverse of ``_write_mapping``)."""
    out: dict[str, Any] = {}
    for key, value in group.attrs.items():
        out[key] = None if value == "None" else _decode(value)
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            out[key] = _read_mapping(item)
        else:
            out[key] = _decode(item[()])
    return out


def _read_result_group(grp: h5py.Group, schema_version: str) -> PipelineResult:
    """Read a :class:`PipelineResult` from an HDF5 group or file.

    Works on a single-segment file (top-level groups) or a per-segment subgroup
    of a combined file, since both share the same internal layout.
    """
    meta = grp["metadata"]
    param_names = list(_decode(meta["param_names"][()]))

    inference = grp["inference"]
    mle = {name: float(inference["mle"].attrs[name]) for name in param_names}
    diagnostics = (
        dict(inference["diagnostics"].attrs) if "diagnostics" in inference else None
    )
    samples = inference["samples"][()] if "samples" in inference else None

    geometry: dict[str, Any] = {}
    if "geometry" in grp:
        geo = grp["geometry"]
        geometry = {"t0": float(geo.attrs["t0"]), "ltts": geo["ltts"][()]}
        if "duration" in geo.attrs:
            geometry["duration"] = float(geo.attrs["duration"])
        if "n_ltt_epochs" in geo.attrs:
            geometry["n_ltt_epochs"] = int(geo.attrs["n_ltt_epochs"])

    extras = _read_mapping(grp["extras"]) if "extras" in grp else {}

    return PipelineResult(
        schema_version=schema_version,
        model_name=_decode(meta.attrs["model_name"]),
        segment_idx=int(meta.attrs["segment_idx"]),
        method=_decode(meta.attrs["method"]),
        science_band=[float(x) for x in np.atleast_1d(meta.attrs["science_band"])],
        param_names=param_names,
        mle=mle,
        diagnostics=diagnostics,
        samples=samples,
        geometry=geometry,
        extras=extras,
    )


def read_inference_result(path: str) -> PipelineResult:
    """Read a single-segment pipeline output file into a :class:`PipelineResult`.

    Inverse of :func:`lisa_noise.io.write.write_inference_result`.
    """
    with h5py.File(path, "r") as f:
        return _read_result_group(f, _decode(f.attrs["schema_version"]))


def get_XYZ_cov(path: str, frequency: np.ndarray, time: float) -> np.ndarray:
    """Reconstruct the XYZ noise covariance from a pipeline output file.

    Reads a combined (collected) output file, selects the segment whose stored
    ``t0`` is nearest ``time``, and rebuilds the covariance from the best-fit
    parameters using whichever model was fit (recorded in the file).

    Parameters
    ----------
    path : str
        Path to a combined HDF5 file written by
        :func:`lisa_noise.io.write.collect_segments` (one group per segment).
    frequency : (Nf,) ndarray
        Frequency grid in Hz at which to evaluate the covariance.
    time : float
        Requested TCB epoch in seconds. The segment with the nearest stored
        ``t0`` is used.

    Returns
    -------
    (Nf, 3, 3) complex ndarray
        XYZ noise covariance: auto-PSDs on the diagonal, CSDs off-diagonal.
    """
    frequency = np.asarray(frequency)
    with h5py.File(path, "r") as f:
        schema_version = _decode(f.attrs["schema_version"])
        seg_names = list(f.keys())
        t0s = np.array([f[name]["geometry"].attrs["t0"] for name in seg_names])
        nearest = seg_names[int(np.argmin(np.abs(t0s - time)))]
        result = _read_result_group(f[nearest], schema_version)

    if result.model_name == "modelled":
        from lisa_noise.modelled.compute_covariance import covariance_from_result

        return covariance_from_result(result, frequency)
    if result.model_name == "unmodelled":
        raise NotImplementedError(
            "Covariance reconstruction for unmodelled noise not yet implemented."
        )
    raise NotImplementedError(
        f"No covariance reconstructor for model {result.model_name!r}."
    )
