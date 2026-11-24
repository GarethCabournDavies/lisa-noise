"""
Read and process LISA TDI data from Mojito L1 HDF5 files.
"""

from __future__ import annotations

from typing import Any

import h5py
import numpy as np

from lisa_noise.types import SCHEMA_VERSION, PipelineResult, SegmentData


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
        science_band=(f_min, f_max),
    )


def read_window_kwargs(data_file: str) -> dict[str, Any] | None:
    """The taper MojitoProcessor applied, e.g. ``{"window": "tukey", "alpha": 0.025}``.

    ``None`` when the file records no window (``/pipeline_params/window``).
    """
    with h5py.File(data_file, "r") as f:
        if "pipeline_params/window" not in f:
            return None
        return _read_mapping(f["pipeline_params/window"]) or None


def read_processing_kwargs(data_file: str) -> dict[str, Any] | None:
    """The filter and decimation MojitoProcessor applied, with its defaults.

    ``None`` when the file has no ``/pipeline_params`` group. MojitoProcessor
    does not record the original sampling rate; it is taken from the spacing
    of the light travel times, which are stored at the Level-1 rate.

    Returns
    -------
    dict
        ``fs_in``, ``fs_out``, ``filter`` (``highpass_cutoff``,
        ``lowpass_cutoff``, ``order``), ``downsample`` (``target_fs``,
        ``kaiser_window``; ``None`` at the native rate) and ``zero_phase``.
    """
    from MojitoProcessor.process.sigprocess import KAISER_BETA_DEFAULT

    with h5py.File(data_file, "r") as f:
        if "pipeline_params" not in f:
            return None
        filt = _read_mapping(f["pipeline_params/filter"])
        down = _read_mapping(f["pipeline_params/downsample"])
        name = next(iter(f["processed"]))
        fs_out = float(f["processed"][name].attrs["fs"])
        fs_in = fs_out
        if f"raw/{name}/ltts/times" in f:
            t = f[f"raw/{name}/ltts/times"][:2]
            fs_in = 1.0 / float(t[1] - t[0])
        elif down.get("target_fs") is not None:
            raise ValueError(
                f"{data_file}: decimated data, but the original sampling rate "
                "cannot be inferred (no raw light travel times in the file)."
            )

    downsample = None
    if fs_in > fs_out * (1 + 1e-9):
        beta = down.get("kaiser_window", KAISER_BETA_DEFAULT)
        downsample = {"target_fs": fs_out, "kaiser_window": float(beta)}
    return {
        "fs_in": fs_in,
        "fs_out": fs_out,
        "filter": {
            "highpass_cutoff": filt.get("highpass_cutoff", 5e-6),
            "lowpass_cutoff": filt.get("lowpass_cutoff"),
            "order": int(filt.get("order", 2)),
        },
        "downsample": downsample,
        "zero_phase": True,
    }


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


def _schema_version(f: h5py.File) -> str:
    """The layout version of a result file; an error unless it is the current one."""
    version = _decode(f.attrs.get("schema_version", "missing"))
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"{f.filename}: result file layout version {version!r}, but this "
            f"version of lisa_noise reads {SCHEMA_VERSION!r}. Rerun the fit to "
            "write a current file."
        )
    return version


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
        return _read_result_group(f, _schema_version(f))


def _select_segment(f: "h5py.File", time: float) -> str:
    """Name of the segment to use for epoch ``time``.

    The segment whose interval ``[t0, t0 + duration)`` contains ``time`` if one
    does; otherwise the segment whose midpoint is nearest. Segments written
    without a ``duration`` attribute are compared by ``t0`` alone.
    """
    names = list(f.keys())
    t0s = np.array([f[n]["geometry"].attrs["t0"] for n in names], dtype=float)
    durs = np.array(
        [f[n]["geometry"].attrs.get("duration", np.nan) for n in names], dtype=float
    )
    inside = (time >= t0s) & (time < t0s + durs)
    if inside.any():
        return names[int(np.flatnonzero(inside)[0])]
    mid = np.where(np.isfinite(durs), t0s + 0.5 * durs, t0s)
    return names[int(np.argmin(np.abs(mid - time)))]


def get_XYZ_inst_cov(path: str, frequency: np.ndarray, time: float) -> np.ndarray:
    """Reconstruct the XYZ noise covariance from a pipeline output file.

    Reads a combined (collected) output file, selects the segment that
    contains ``time`` (else the one with the nearest midpoint), and rebuilds the covariance from the best-fit
    parameters using whichever model was fit (recorded in the file).

    Parameters
    ----------
    path : str
        Path to a combined HDF5 file written by
        :func:`lisa_noise.io.write.collect_segments` (one group per segment).
    frequency : (Nf,) ndarray
        Frequency grid in Hz at which to evaluate the covariance.
    time : float
        Requested TCB epoch in seconds. The segment containing it is used,
        or, if none does, the one whose midpoint is nearest.

    Returns
    -------
    (Nf, 3, 3) complex ndarray
        XYZ noise covariance: auto-PSDs on the diagonal, CSDs off-diagonal.
    """
    frequency = np.asarray(frequency)
    with h5py.File(path, "r") as f:
        schema_version = _schema_version(f)
        result = _read_result_group(f[_select_segment(f, time)], schema_version)

    if result.model_name == "modelled":
        from lisa_noise.modelled.from_result import mle_params, model_from_result

        return model_from_result(result, frequency)(frequency, mle_params(result))
    if result.model_name == "unmodelled":
        raise NotImplementedError(
            "Covariance reconstruction for unmodelled noise not yet implemented."
        )
    raise NotImplementedError(
        f"No covariance reconstructor for model {result.model_name!r}."
    )


def get_XYZ_cov(
    path: str,
    time: float,
    data_file: str | None = None,
    segment: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The covariance of conditioned data, from the fit of the segment at ``time``.

    Where :func:`get_XYZ_inst_cov` returns the instrument covariance ``C(f)`` on any
    frequency grid, this returns a data model, ``C_data = k * (R C + A)``: the
    filter response, the aliased power and the taper convolution of a
    conditioning, applied to the fitted spectra. Without ``data_file`` it is
    the model the segment was fitted with, i.e. the covariance of the tapered
    segment in the processed file the fit was made on, and it lives on that
    segment's own DFT grid, which is returned with it. With ``data_file`` and
    ``segment`` it is the covariance of that segment of *another* processed
    file, rebuilt from its own light travel times, conditioning record and
    window (:func:`lisa_noise.modelled.from_result.data_model_from_result`),
    which is how an analysis that conditions its own data obtains the
    covariance of what it analyses. In both cases the signal templates of the
    analysis must be passed through the same conditioning.

    Parameters
    ----------
    path : str
        Path to a combined HDF5 file written by
        :func:`lisa_noise.io.write.collect_segments`.
    time : float
        Requested TCB epoch in seconds. The fit of the segment containing it
        is used, or, if none does, of the one whose midpoint is nearest.
    data_file : str, optional
        Another processed (MojitoProcessor) file to condition the fit for.
    segment : int, optional
        The segment of ``data_file`` to use; required with ``data_file``.

    Returns
    -------
    freq : (Nf,) ndarray
        The science-band slice of ``np.fft.rfftfreq(N, delta_t)`` of the segment.
    cov : (Nf, 3, 3) complex ndarray
        ``C_data`` at those frequencies, in the convention of ``get_XYZ_inst_cov``.
    """
    with h5py.File(path, "r") as f:
        schema_version = _schema_version(f)
        result = _read_result_group(f[_select_segment(f, time)], schema_version)

    if result.model_name != "modelled":
        raise NotImplementedError(
            f"No data-model reconstructor for model {result.model_name!r}."
        )
    from lisa_noise.modelled.from_result import data_model_from_result, mle_params

    if data_file is not None:
        if segment is None:
            raise ValueError("`segment` is required with `data_file`.")
        seg = load_segment(str(data_file), int(segment), tuple(result.science_band))
        model = data_model_from_result(result, segment=seg)
        return seg.freq, np.asarray(model(seg.freq, mle_params(result)))
    settings = (result.extras or {}).get("data_model") or {}
    if not settings.get("taper"):
        raise ValueError(
            "This result was not fit with the windowed covariance; the data model "
            "is not defined. Use get_XYZ_inst_cov for the instrument covariance."
        )
    n_samples, delta_t = int(settings["n_samples"]), float(settings["delta_t"])
    freq = np.fft.rfftfreq(n_samples, delta_t)
    f_min, f_max = result.science_band
    freq = freq[(freq >= f_min) & (freq <= f_max)]
    model = data_model_from_result(result, freq)
    return freq, np.asarray(model(freq, mle_params(result)))
