from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from lisa_noise.io.read import read_inference_result
from lisa_noise.modelled.compute_covariance import covariance_from_result


@dataclass
class SegmentVerification:
    """Diagonal comparison curves for one segment, in the XYZ and AET bases.

    Every array is indexed by science-band frequency bin. The ``*_xyz`` /
    ``*_aet`` pairs each give the three diagonal channels (X,Y,Z or A,E,T) of
    the periodogram, the best-fit model PSD, and the L1 noise estimate.
    """

    segment_idx: int
    science_band: tuple[float, float]
    freq: np.ndarray  # (Nf,)
    periodogram_xyz: np.ndarray  # (Nf, 3)
    periodogram_aet: np.ndarray  # (Nf, 3)
    model_xyz: np.ndarray  # (Nf, 3)
    model_aet: np.ndarray  # (Nf, 3)
    l1_xyz: np.ndarray  # (Nf, 3)
    l1_aet: np.ndarray  # (Nf, 3)


def _diag(cov: np.ndarray) -> np.ndarray:
    """Real diagonal channels of a ``(Nf, 3, 3)`` covariance stack → ``(Nf, 3)``."""
    return np.real(np.diagonal(cov, axis1=1, axis2=2))


def _interp_l1(
    cov_day: np.ndarray, freq_full: np.ndarray, freq_sci: np.ndarray, scale: float
) -> np.ndarray:
    """Interpolate a ``(Nf0, 3, 3)`` L1 covariance onto ``freq_sci`` → ``(Nf, 3, 3)``."""
    out = np.empty((len(freq_sci), 3, 3))
    for i in range(3):
        for j in range(3):
            out[:, i, j] = np.interp(freq_sci, freq_full, cov_day[:, i, j] * scale)
    return out


def verify_segment(result_file: str, data_file: str) -> SegmentVerification:
    """Build the comparison curves for one segment.

    Parameters
    ----------
    result_file
        A single-segment pipeline output HDF5 (see
        :func:`lisa_noise.io.write.write_inference_result`).
    data_file
        The processed segment data HDF5 (MojitoProcessor output) the result was
        fit to.
    """
    from MojitoProcessor.io.read import load_processed

    # XYZ → AET rotation matrix.
    U_AET = np.array(
        [
            [-1 / np.sqrt(2), 0, 1 / np.sqrt(2)],
            [1 / np.sqrt(6), -2 / np.sqrt(6), 1 / np.sqrt(6)],
            [1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)],
        ]
    )

    result = read_inference_result(str(result_file))
    seg_idx = result.segment_idx
    f_min, f_max = float(result.science_band[0]), float(result.science_band[1])

    processed, metadata = load_processed(str(data_file), segment_ids=[seg_idx])
    noise_data = processed[f"segment{seg_idx}"]

    freq, fft_dict = noise_data.fft()
    mask = (freq >= f_min) & (freq <= f_max)
    freq_sci = np.asarray(freq[mask])
    data_xyz = np.column_stack(
        [fft_dict["X"][mask], fft_dict["Y"][mask], fft_dict["Z"][mask]]
    )
    N, dt = noise_data.N, noise_data.dt

    # Periodogram: |FFT|² normalised to a one-sided PSD, rotated into AET.
    psd_fac = 2.0 * dt / N
    periodogram_xyz = np.abs(data_xyz) ** 2 * psd_fac
    periodogram_aet = np.abs(data_xyz @ U_AET.T) ** 2 * psd_fac

    # Best-fit model covariance (rebuilds knots + LTT geometry internally).
    C_mle = np.asarray(covariance_from_result(result, freq_sci))
    C_aet = U_AET @ C_mle @ U_AET.T

    # L1 noise estimates: nearest stored day, interpolated onto the science band.
    ne = metadata["noise_estimates"]
    laser_freq = float(metadata["metadata"]["laser_frequency"])
    freq_full = np.logspace(-5, 0, ne["xyz"].shape[1])
    seg_days = N * dt / 86400.0
    day_idx = min(int(round(seg_idx * seg_days)), ne["xyz"].shape[0] - 1)
    scale = 1.0 / laser_freq**2
    l1_xyz = _interp_l1(ne["xyz"][day_idx], freq_full, freq_sci, scale)
    l1_aet = _interp_l1(ne["aet"][day_idx], freq_full, freq_sci, scale)

    return SegmentVerification(
        segment_idx=seg_idx,
        science_band=(f_min, f_max),
        freq=freq_sci,
        periodogram_xyz=periodogram_xyz,
        periodogram_aet=periodogram_aet,
        model_xyz=_diag(C_mle),
        model_aet=_diag(C_aet),
        l1_xyz=_diag(l1_xyz),
        l1_aet=_diag(l1_aet),
    )


def plot_verification(v: SegmentVerification):
    """Render the 3×2 (XYZ | AET) comparison figure and return the ``Figure``."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    fig.suptitle(
        f"Segment {v.segment_idx} — model covariance vs L1 estimate & periodogram",
        fontsize=13,
    )

    columns = [
        ("XYZ", v.periodogram_xyz, v.model_xyz, v.l1_xyz),
        ("AET", v.periodogram_aet, v.model_aet, v.l1_aet),
    ]
    for col, (name, pgram, model, l1) in enumerate(columns):
        for row in range(3):
            ax = axes[row, col]
            ax.loglog(
                v.freq,
                pgram[:, row],
                color="0.72",
                lw=0.5,
                alpha=0.8,
                label="Periodogram",
            )
            ax.loglog(v.freq, model[:, row], color="C0", lw=1.8, label="Model")
            ax.loglog(
                v.freq,
                l1[:, row],
                color="red",
                lw=1.4,
                ls="--",
                label="L1 noise estimate",
            )
            ax.set_ylabel(f"TDI-{name[row]} PSD [Hz$^{{-1}}$]")
            ax.set_xlim(v.science_band)
            ax.grid(True, which="both", alpha=0.3)
        axes[0, col].set_title(f"{name} channels")
        axes[-1, col].set_xlabel("Frequency [Hz]")
    axes[0, 0].legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    return fig
