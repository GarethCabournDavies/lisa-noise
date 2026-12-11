"""Plots of lisa-noise results, one set per fit and one across fits.

``lisa-noise-plot-round`` plots one combined result (``collect`` output):

* ``psds.png``: the A, E and T model PSDs of every segment, coloured by the
  segment's start time, over the science band of each segment;
* ``cross_terms.png``: the coherence |C_ij| / sqrt(C_ii C_jj) of the AE, AT
  and ET pairs of every segment's model covariance; zero where the AET
  rotation diagonalises the XYZ model;
* ``verify_segment_NNNN.png`` (index zero-padded to four digits): for each
  segment with a single-segment result and processed data in ``--work-dir`` (``fits/segment_N.h5`` and
  ``processed_segments.h5``), the ``lisa-noise-verify`` figure.

``lisa-noise-plot-final`` plots several combined results given in order (for
example one per global-fit round): ``psds.png`` overlays their A, E and T
PSDs for one segment epoch, and ``ratio.png`` shows each divided by the last.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import h5py
import numpy as np

logger = logging.getLogger(__name__)

# XYZ to AET rotation.
XYZ_TO_AET = np.array(
    [
        [-1 / np.sqrt(2), 0.0, 1 / np.sqrt(2)],
        [1 / np.sqrt(6), -2 / np.sqrt(6), 1 / np.sqrt(6)],
        [1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)],
    ]
)
CHANNELS = "AET"
FREQUENCIES = np.geomspace(1e-5, 1e-1, 2000)


def read_segments(path: str | Path) -> list:
    """Return the segment results of a combined file, ordered by start time."""
    from lisa_noise.io.read import _read_result_group, _schema_version

    with h5py.File(path, "r") as f:
        version = _schema_version(f)
        results = [_read_result_group(f[name], version) for name in f.keys()]
    return sorted(results, key=lambda r: r.geometry["t0"])


def aet_cov(result, frequency: np.ndarray) -> np.ndarray | None:
    """Model AET covariance (Nf, 3, 3) of a modelled result; None otherwise."""
    if result.model_name != "modelled":
        logger.warning("Segment %s: no PSD for model %r", result.segment_idx, result.model_name)
        return None
    from lisa_noise.modelled.from_result import mle_params, model_from_result

    cov = model_from_result(result, frequency)(frequency, mle_params(result))
    return np.einsum("ij,fjk,lk->fil", XYZ_TO_AET, cov, XYZ_TO_AET)


def aet_psds(result, frequency: np.ndarray) -> np.ndarray | None:
    """Model A, E and T PSDs (3, Nf) of a modelled result; None otherwise."""
    cov = aet_cov(result, frequency)
    return None if cov is None else np.real(np.einsum("fii->if", cov))


# Channel pairs of the AET cross terms.
PAIRS = ((0, 1), (0, 2), (1, 2))


def aet_coherence(cov: np.ndarray) -> np.ndarray:
    """|C_ij| / sqrt(C_ii C_jj) (3, Nf) for the AE, AT and ET pairs."""
    diag = np.real(np.einsum("fii->fi", cov))
    return np.array([np.abs(cov[:, i, j]) / np.sqrt(diag[:, i] * diag[:, j]) for i, j in PAIRS])


def _channel_axes(title: str):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    for ax, name in zip(axes, CHANNELS):
        ax.set_title(name)
        ax.set_xlabel("frequency [Hz]")
    fig.suptitle(title)
    return fig, axes


def plot_round(noise_file: Path, output_dir: Path, work_dir: Path | None) -> list[Path]:
    """Write the plots of one combined result; return the files written."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors

    output_dir.mkdir(parents=True, exist_ok=True)
    segments = read_segments(noise_file)
    t0s = np.array([r.geometry["t0"] for r in segments])
    norm = colors.Normalize(t0s.min(), t0s.max() if t0s.max() > t0s.min() else t0s.min() + 1)
    title = f"{noise_file.name}: {len(segments)} segments"
    fig, axes = _channel_axes(title)
    cfig, caxes = _channel_axes(f"{title}: AET cross-term coherence")
    for result, t0 in zip(segments, t0s):
        lo, hi = result.science_band
        band = (FREQUENCIES >= lo) & (FREQUENCIES <= hi)
        cov = aet_cov(result, FREQUENCIES[band])
        if cov is None:
            continue
        color = cm.viridis(norm(t0))
        for ax, psd in zip(axes, np.real(np.einsum("fii->if", cov))):
            ax.loglog(FREQUENCIES[band], psd, lw=0.7, color=color)
        for ax, coh in zip(caxes, aet_coherence(cov)):
            ax.loglog(FREQUENCIES[band], coh, lw=0.7, color=color)
    axes[0].set_ylabel("PSD [1/Hz]")
    caxes[0].set_ylabel("|C_ij| / sqrt(C_ii C_jj)")
    for ax, (i, j) in zip(caxes, PAIRS):
        ax.set_title(CHANNELS[i] + CHANNELS[j])
    written = []
    for name, f in (("psds", fig), ("cross_terms", cfig)):
        f.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), ax=f.axes, label="segment t0 [s]")
        written.append(output_dir / f"{name}.png")
        f.savefig(written[-1], dpi=110, bbox_inches="tight")
        plt.close(f)

    processed = work_dir / "processed_segments.h5" if work_dir else None
    if processed is None or not processed.is_file():
        logger.info("No processed data in %s; skipping per-segment verification", work_dir)
        return written
    from lisa_noise.diagnostics.verify import plot_verification, verify_segment

    fits = (work_dir / "fits").glob("segment_*.h5")
    for fit in sorted(fits, key=lambda path: int(path.stem.split("_")[-1])):
        try:
            fig = plot_verification(verify_segment(str(fit), str(processed)))
        except Exception as exc:
            logger.warning("%s: verification failed (%s)", fit.name, exc)
            continue
        # Zero-padded, so the files list in segment order.
        path = output_dir / f"verify_segment_{int(fit.stem.split('_')[-1]):04d}.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def plot_final(noise_files: list[Path], output_dir: Path, time: float | None) -> list[Path]:
    """Overlay the PSDs of several combined results at one epoch."""
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    curves = {}
    for path in noise_files:
        segments = read_segments(path)
        epoch = time
        if epoch is None:
            epoch = float(np.median([r.geometry["t0"] for r in segments]))
            time = epoch
        result = min(segments, key=lambda r: abs(r.geometry["t0"] - epoch))
        lo, hi = result.science_band
        band = (FREQUENCIES >= lo) & (FREQUENCIES <= hi)
        psds = aet_psds(result, FREQUENCIES)
        if psds is not None:
            curves[path] = np.where(band, psds, np.nan)
    if not curves:
        raise RuntimeError("No modelled PSDs to plot")
    labels = {path: f"{i}: {path.parent.name}/{path.name}" for i, path in enumerate(curves)}
    written = []
    last = list(curves.values())[-1]
    for name, scale, ylabel in (("psds", None, "PSD [1/Hz]"), ("ratio", last, "PSD / last PSD")):
        fig, axes = _channel_axes(f"lisa-noise PSDs at t = {time:.6g} s")
        for path, psds in curves.items():
            for ax, psd, ref in zip(axes, psds, last):
                ax.loglog(FREQUENCIES, psd if scale is None else psd / ref, lw=0.9, label=labels[path])
        axes[0].set_ylabel(ylabel)
        axes[0].legend(fontsize=7)
        written.append(output_dir / f"{name}.png")
        fig.savefig(written[-1], dpi=110, bbox_inches="tight")
        plt.close(fig)
    return written


def _setup(argv, doc: str, multiple: bool):
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("--noise-file", required=True, type=Path,
                        action="append" if multiple else "store",
                        help="Combined lisa-noise result" + (" (repeat, in order)" if multiple else ""))
    parser.add_argument("--data", type=Path, action="append",
                        help="Data the result was fitted to; accepted for workflow use, not read")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main_round(argv=None) -> int:
    parser = _setup(argv, "Plot one combined lisa-noise result.", multiple=False)
    parser.add_argument("--work-dir", type=Path,
                        help="Directory with fits/segment_N.h5 and processed_segments.h5 "
                             "(default: <noise-file stem>_work next to the noise file, if present)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    import matplotlib

    matplotlib.use("Agg")
    work_dir = args.work_dir or args.noise_file.with_name(f"{args.noise_file.stem}_work")
    for path in plot_round(args.noise_file, args.output_dir, work_dir if work_dir.is_dir() else None):
        logger.info("Wrote %s", path)
    return 0


def main_final(argv=None) -> int:
    parser = _setup(argv, "Compare several combined lisa-noise results.", multiple=True)
    parser.add_argument("--time", type=float,
                        help="Epoch (TCB s) of the segment to compare (default: median segment start)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    import matplotlib

    matplotlib.use("Agg")
    for path in plot_final(args.noise_file, args.output_dir, args.time):
        logger.info("Wrote %s", path)
    return 0
