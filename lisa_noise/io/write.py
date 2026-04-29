"""Write LISA noise estimation results to HDF5 files."""

from __future__ import annotations

from dataclasses import asdict

import h5py
import numpy as np

from lisa_noise.inference.dataclasses import InferenceData, InferenceMetadata


def write_inference_result(
    filepath: str,
    metadata: InferenceMetadata,
    data: InferenceData,
) -> None:
    """Write inference metadata and results to HDF5.

    Parameters
    ----------
    filepath
        Output HDF5 path.
    metadata
        :class:`~lisa_noise.inference.dataclasses.InferenceMetadata` instance.
    data
        :class:`~lisa_noise.inference.dataclasses.InferenceData` instance.
    """
    with h5py.File(filepath, "w") as f:
        _write_mapping(f.create_group("metadata"), asdict(metadata))
        grp = f.create_group("inference")
        _write_mapping(grp.create_group("MLE"), data.MLE)
        if data.diagnostics:
            _write_mapping(grp.create_group("diagnostics"), data.diagnostics)
        if data.samples is not None:
            grp.create_dataset("samples", data=np.asarray(data.samples))
        grp.attrs["method"] = data.method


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
    """Write MLE results to an HDF5 file. WILL REFACTOR INTO PIPELINE LATER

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
    tma, oms = knots["tma"], knots["oms"]
    tma_freqs = tma["freq"][~tma["ghost_mask"]]
    oms_freqs = oms["freq"][~oms["ghost_mask"]]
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
