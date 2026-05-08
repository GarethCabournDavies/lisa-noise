"""
Read and process LISA TDI data from Mojito L1 HDF5 files.
"""

from __future__ import annotations

import numpy as np
from MojitoProcessor.io.read import load_processed

from lisa_noise.pipeline.dataclasses import SegmentData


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
    )
