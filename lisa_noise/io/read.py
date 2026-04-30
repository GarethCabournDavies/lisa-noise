"""
Read and process LISA TDI data from Mojito L1 HDF5 files.
"""

from __future__ import annotations

import numpy as np
from MojitoProcessor.io.read import load_processed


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
    processing_cfg : dict
        Fully resolved processing kwargs for ``process_pipeline``.
        Comes from ``config.processing`` after ``load_config`` merges
        package defaults with any user overrides.

    Returns
    -------
    freq_sci : ndarray, shape (Nf,)
    data_arr : ndarray, shape (Nf, 3)   — complex FFT of X, Y, Z
    N        : int                       — number of time samples
    delta_t  : float                     — sample interval in seconds
    t0       : float                     — segment start epoch (TCB seconds)
    raw_data : dict                      — full Mojito data dict (needed by TDI2NoiseModel)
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

    return (
        freq_sci,
        data_arr,
        int(noise_data.N),
        float(noise_data.dt),
        float(noise_data.t0),
        processed_data,
        ltts,
    )
