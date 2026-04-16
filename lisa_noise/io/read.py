"""
Read and process LISA TDI data from Mojito L1 HDF5 files.

This module provides two functions for ingesting raw LISA data products:

- `read_mojito_data`: Loads TDI observables, light travel times, spacecraft
  orbits, and noise estimates from a Mojito pipeline output file.
- `process_mojito_data`: Applies a configurable processing pipeline to the
  loaded data, including downsampling, bandpass filtering, edge trimming,
  temporal segmentation, and windowing.
"""
from mojito import MojitoL1File
from MojitoProcessor import process_pipeline
import h5py

def read_mojito_data(mojito_data_file, load_days=None):
    """
    Read LISA TDI data from a Mojito L1 HDF5 file.

    Load TDI observables, light travel times, spacecraft orbits, and noise
    estimates from a Mojito pipeline output file. Optionally truncates the
    data to a specified duration.

    Parameters
    ----------
    mojito_data_file : str
        Path to the Mojito L1 HDF5 file containing LISA data products.
    load_days : float, optional
        Number of days of data to load from the file. If None, loads the
        entire dataset. Default is 731 days (~2 years).

    Returns
    -------
    data : dict
        Dictionary containing the following keys:
        
        - 'tdis' : dict
            TDI observables with keys 'X', 'Y', 'Z', 'A', 'E', 'T'.
            Each value is a 1D array of TDI channel data.
        - 'fs' : float
            Sampling frequency in Hz.
        - 'dt' : float
            Sampling time interval in seconds.
        - 't_tdi' : ndarray
            Time array for TDI data in seconds.
        - 'ltts' : dict
            Light travel times between spacecraft with keys '12', '13', '21',
            '23', '31', '32'. Each value is a 1D array.
        - 'ltt_derivatives' : dict
            Time derivatives of light travel times with the same keys as 'ltts'.
        - 'ltt_times' : ndarray
            Time array for light travel time data in seconds.
        - 'orbits' : ndarray
            Spacecraft positions with shape (n_orbit, 3, 3).
        - 'velocities' : ndarray
            Spacecraft velocities with shape (n_orbit, 3, 3).
        - 'orbit_times' : ndarray
            Time array for orbit data in seconds.
        - 'noise_estimates' : dict
            Frequency-domain noise estimates with keys 'xyz' and 'aet'.
        - 'metadata' : dict
            Additional metadata including 'laser_frequency' and 'pipeline_name'.

    Examples
    --------
    >>> data = read_mojito_data('NOISE_data.h5', load_days=7)
    >>> print(data['tdis']['X'].shape)
    >>> print(f"Sampling rate: {data['fs']} Hz")
    """
    with MojitoL1File(mojito_data_file) as f:
        tdi_sampling = f.tdis.time_sampling
        ltt_sampling = f.ltts.time_sampling
        orbit_sampling = f.orbits.time_sampling

        # Consistent sample counts across all data streams
        n_tdi = int(load_days * 86400 * tdi_sampling.fs) if load_days else tdi_sampling.size
        n_ltt = int(load_days * 86400 * ltt_sampling.fs) if load_days else ltt_sampling.size
        n_orbit = (
            int(load_days * 86400 * orbit_sampling.fs) if load_days else orbit_sampling.size
        )
        print(dir(f))
        data = {
            # ── TDI observables ──────────────────────────────────────────────────
            "tdis": {
                "X": f.tdis.x2[:n_tdi],
                "Y": f.tdis.y2[:n_tdi],
                "Z": f.tdis.z2[:n_tdi],
                "A": f.tdis.a2[:n_tdi],
                "E": f.tdis.e2[:n_tdi],
                "T": f.tdis.t2[:n_tdi],
            },
            "fs": tdi_sampling.fs,
            "dt": tdi_sampling.dt,
            "t_tdi": tdi_sampling.t()[:n_tdi],
            # ── Light travel times ───────────────────────────────────────────────
            "ltts": {
                "12": f.ltts.ltt_12[:n_ltt],
                "13": f.ltts.ltt_13[:n_ltt],
                "21": f.ltts.ltt_21[:n_ltt],
                "23": f.ltts.ltt_23[:n_ltt],
                "31": f.ltts.ltt_31[:n_ltt],
                "32": f.ltts.ltt_32[:n_ltt],
            },
            "ltt_derivatives": {
                "12": f.ltts.ltt_derivative_12[:n_ltt],
                "13": f.ltts.ltt_derivative_13[:n_ltt],
                "21": f.ltts.ltt_derivative_21[:n_ltt],
                "23": f.ltts.ltt_derivative_23[:n_ltt],
                "31": f.ltts.ltt_derivative_31[:n_ltt],
                "32": f.ltts.ltt_derivative_32[:n_ltt],
            },
            "ltt_times": ltt_sampling.t()[:n_ltt],
            # ── Spacecraft orbits ────────────────────────────────────────────────
            "orbits": f.orbits.positions[:n_orbit],  # (n_orbit, 3, 3)
            "velocities": f.orbits.velocities[:n_orbit],  # (n_orbit, 3, 3)
            "orbit_times": orbit_sampling.t()[:n_orbit],
            # ── Noise estimates (frequency-domain, not truncated) ────────────────
            "noise_estimates": {
                "xyz": f.noise_estimates.xyz[:],
                "aet": f.noise_estimates.aet[:],
            },
            # ── Metadata ─────────────────────────────────────────────────────────
            "metadata": {
                "laser_frequency": f.laser_frequency,
                "pipeline_name": f.pipeline_names,
            },
        }
        print(f.noise_estimates.xyz[:].shape)

    n_samples = len(data["tdis"]["X"])
    duration = n_samples * data["dt"]
    print(f"Loaded: {n_samples:,} samples @ {data['fs']} Hz ({duration / 86400:.2f} days)")
    print(f"TDI channels: {list(data['tdis'].keys())}")

    return data

def process_mojito_data(data, **kwargs):
    """
    Process LISA TDI data with downsampling, filtering, and segmentation.

    Apply a complete processing pipeline to raw TDI data including anti-aliased
    downsampling, high/low-pass filtering, edge trimming, temporal segmentation,
    and optional windowing.

    Parameters
    ----------
    data : dict
        Dictionary containing TDI data as returned by `read_mojito_data`.
        Must include 'tdis', 'fs', 'dt', and related time series.
    **kwargs : dict, optional
        Processing parameters organized into groups. Each group can be
        overridden by passing a dict with the corresponding name:
        
        - downsample_kwargs : dict, optional
            - 'target_fs' : float, default 0.2
                Target sampling frequency in Hz. Set to None to skip downsampling.
            - 'kaiser_window' : float, default 31.0
                Kaiser window beta parameter for anti-aliasing filter.
                Higher values provide stronger anti-aliasing.
        
        - filter_kwargs : dict, optional
            - 'highpass_cutoff' : float, default 5e-6
                High-pass filter cutoff frequency in Hz.
            - 'lowpass_cutoff' : float, default 0.8 * target_fs
                Low-pass filter cutoff frequency in Hz. Set to None for
                high-pass only.
            - 'order' : int, default 2
                Butterworth filter order.
        
        - trim_kwargs : dict, optional
            - 'fraction' : float, default 0.02
                Fraction of data to trim from each end after downsampling
                to remove edge effects.
        
        - truncate_kwargs : dict, optional
            - 'days' : float, default 7.0
                Length of each data segment in days. The dataset is split
                into chunks of this duration.
        
        - window_kwargs : dict, optional
            - 'window' : str, default 'tukey'
                Window function type. Options: 'tukey', 'hann', 'hamming',
                'blackman', 'planck', or None for no windowing.
            - 'alpha' : float, default 0.0125
                Taper fraction for Tukey window (ignored for other window types).

    Returns
    -------
    processed_segments : list
        List of processed data segments, each containing downsampled, filtered,
        and windowed TDI data ready for analysis.

    """
    # Downsampling parameters
    downsample_kwargs = {
        "target_fs": 0.2,  # Hz — target sampling rate (None = no downsampling).
        "kaiser_window": 31.0,  # Kaiser window beta parameter (higher = more aggressive anti-aliasing)
    }

    # Filter parameters
    filter_kwargs = {
        "highpass_cutoff": 5e-6,  # Hz — high-pass cutoff (always applied)
        "lowpass_cutoff": 0.8
        * downsample_kwargs[
            "target_fs"
        ],  # Hz — low-pass cutoff (set None for high-pass only)
        "order": 2,  # Butterworth filter order
    }

    # Trim parameters
    trim_kwargs = {
        "fraction": 0.02,  # Fraction of post-downsample duration trimmed from each end.
        # Total amount of data remaining is (1 - fraction) * N, for N
        # the number of samples after downsampling.
    }

    # Segmentation parameters
    truncate_kwargs = {
        "days": 7.0,  # Segment length in days (splits dataset into 7-day chunks)
    }

    # Window parameters
    window_kwargs = {
        "window": "tukey",  # Window type: 'tukey', 'hann', 'hamming', 'blackman', `planck`, or None for no windowing
        "alpha": 0.0125,  # Taper fraction for Tukey window
    }
    # ─────────────────────────────────────────────────────────────────────────────

    # Merge user-provided kwargs with defaults
    downsample_kwargs.update(kwargs.get("downsample_kwargs", {}))
    filter_kwargs.update(kwargs.get("filter_kwargs", {}))
    trim_kwargs.update(kwargs.get("trim_kwargs", {}))
    truncate_kwargs.update(kwargs.get("truncate_kwargs", {}))
    window_kwargs.update(kwargs.get("window_kwargs", {}))

    processed_segments = process_pipeline(
        data,
        downsample_kwargs=downsample_kwargs,
        filter_kwargs=filter_kwargs,
        trim_kwargs=trim_kwargs,
        truncate_kwargs=truncate_kwargs,
        window_kwargs=window_kwargs,
    )

    return processed_segments
