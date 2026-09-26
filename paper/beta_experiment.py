"""Does a sharper anti-alias filter remove the aliased power in the T channel?

Reprocesses the raw L1 file with MojitoProcessor exactly as for the paper's data
set except for the Kaiser parameter of the anti-alias FIR, beta = 31 instead of
5 (same 401 taps), writes ``lisa_data/processed_L1_30d_0p2Hz_hp5e-5_trim1d_beta31.h5``
and compares segment 0 of the two files: the FIR response, the T-channel
periodogram against the data model and the instrument covariance at the injected
spectra, the fraction of aliased power in T, and the whitened residual per band.

Outputs ``paper/output/beta_experiment.json`` and ``paper/figures/fig_T_beta.png``.

Usage: ``.venv/bin/python paper/beta_experiment.py``
"""

from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (
    DATA_FILE,
    FIG,
    N_LTT_EPOCHS,
    OUT,
    ROOT,
    SCIENCE_BAND,
    save_json,
    to_aet,
)  # noqa: E402
from lisa_noise.io.read import load_segment  # noqa: E402
from lisa_noise.linalg import _inverse_and_logdet_3x3  # noqa: E402
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel  # noqa: E402
from lisa_noise.modelled.knots import build_knots  # noqa: E402
from lisa_noise.modelled.prior import build_bounds  # noqa: E402
from lisa_noise.modelled.response import decimation_response  # noqa: E402
from lisa_noise.modelled.window import build_window  # noqa: E402

RAW_FILE = ROOT / "lisa_data" / "simulated_noise_30_days_L1_ext.h5"
BETA_FILE = ROOT / "lisa_data" / "processed_L1_30d_0p2Hz_hp5e-5_trim1d_beta31.h5"
BETA_NEW = 31.0
BAND_EDGES = np.array([1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2, 0.1])

plt.rcParams.update(
    {
        "font.size": 18,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 15,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def pipeline_params(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        return {
            k: {
                kk: (vv.item() if hasattr(vv, "item") else vv)
                for kk, vv in f[f"pipeline_params/{k}"].attrs.items()
            }
            for k in f["pipeline_params"]
        }


def reprocess(beta: float) -> None:
    """The paper's conditioning with only the Kaiser parameter changed."""
    from MojitoProcessor.io.read import load_file
    from MojitoProcessor.io.write import write
    from MojitoProcessor.process.sigprocess import process_pipeline

    p = pipeline_params(DATA_FILE)
    filter_kwargs = dict(
        highpass_cutoff=p["filter"]["highpass_cutoff"],
        lowpass_cutoff=p["filter"]["lowpass_cutoff"],
        order=int(p["filter"]["order"]),
    )
    downsample_kwargs = dict(
        target_fs=p["downsample"]["target_fs"], kaiser_window=float(beta)
    )
    trim_kwargs = dict(fraction=p["trim"]["fraction"])
    truncate_kwargs = dict(days=p["truncate"]["days"])
    window_kwargs = dict(window=str(p["window"]["window"]), alpha=p["window"]["alpha"])
    print("paper settings:", p)
    print("reprocessing with", downsample_kwargs, flush=True)
    t = time.perf_counter()
    data = load_file(str(RAW_FILE), load_days=None)
    segments = process_pipeline(
        data,
        filter_kwargs=filter_kwargs,
        downsample_kwargs=downsample_kwargs,
        trim_kwargs=trim_kwargs,
        truncate_kwargs=truncate_kwargs,
        window_kwargs=window_kwargs,
    )
    write(
        BETA_FILE,
        segments,
        raw_data=data,
        filter_kwargs=filter_kwargs,
        downsample_kwargs=downsample_kwargs,
        trim_kwargs=trim_kwargs,
        truncate_kwargs=truncate_kwargs,
        window_kwargs=window_kwargs,
    )
    print(
        f"written {BETA_FILE} ({len(segments)} segments) in {time.perf_counter() - t:.0f} s",
        flush=True,
    )


def analyse(path: Path, label: str) -> dict:
    """Segment 0: data model and instrument covariance at the injected spectra, T channel."""
    seg = load_segment(str(path), 0, SCIENCE_BAND)
    freq, d, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
    proc = seg.processing_kwargs
    knots = build_knots(freq, science_band=SCIENCE_BAND)
    _, x0 = build_bounds(knots, prior_width_dominant=20, prior_width_subdominant=20)
    window = build_window(
        seg.window_kwargs["window"], N, seg.window_kwargs.get("alpha")
    )
    t = time.perf_counter()
    model = TDI2NoiseModel(
        freq,
        seg.ltts,
        knots,
        t0=t0,
        window=window,
        delta_t=dt,
        duration=N * dt,
        n_ltt_epochs=N_LTT_EPOCHS,
        response=proc,
    )
    C_data = np.asarray(model(freq, x0))
    C_inst = np.asarray(model.unwindowed(freq, x0))
    C_cond = np.asarray(model.conditioned(freq, x0))  # R C + A, no taper
    print(
        f"{label}: model built in {time.perf_counter() - t:.0f} s; response info {model.response_info}",
        flush=True,
    )
    R_fir = decimation_response(freq, proc["fs_in"], proc["downsample"])
    P = (2.0 * dt / N) * np.abs(d) ** 2
    d_T = d.sum(axis=1) / np.sqrt(3)
    P_T = (2.0 * dt / N) * np.abs(d_T) ** 2
    TT = lambda C: np.real(to_aet(C)[:, 2, 2])  # noqa: E731
    inv, _ = _inverse_and_logdet_3x3(C_data, np)
    q = (2.0 * dt / N) * np.real(np.einsum("fi,fij,fj->f", np.conj(d), inv, d))
    band_means = [
        dict(
            lo=float(a),
            hi=float(b),
            mean=float(q[(freq >= a) & (freq < b)].mean()),
            se=float(np.sqrt(3.0 / ((freq >= a) & (freq < b)).sum())),
        )
        for a, b in zip(BAND_EDGES[:-1], BAND_EDGES[1:])
    ]
    return dict(
        label=label,
        freq=freq,
        P_T=P_T,
        P=P,
        C_data_T=TT(C_data),
        C_inst_T=TT(C_inst),
        C_cond_T=TT(C_cond),
        C_data=C_data,
        C_inst=C_inst,
        R_fir=R_fir,
        q=q,
        band_means=band_means,
        kaiser=float(proc["downsample"]["kaiser_window"]),
        proc=proc,
    )


def main() -> None:
    if not BETA_FILE.exists():
        reprocess(BETA_NEW)
    else:
        print("using existing", BETA_FILE)
    res = [analyse(DATA_FILE, "beta = 5"), analyse(BETA_FILE, f"beta = {BETA_NEW:g}")]

    summary = {}
    for r in res:
        f = r["freq"]
        lo = f < 3e-3
        ratio_T = (
            r["P_T"][lo].mean() / r["C_inst_T"][lo].mean()
        )  # data over instrument, T, low band
        excess_T = r["C_data_T"][lo].mean() / r["C_inst_T"][lo].mean()
        Rf = {
            float(x): float(np.interp(x, f, r["R_fir"]))
            for x in (0.01, 0.03, 0.06, 0.09, 0.1)
        }
        summary[r["label"]] = dict(
            kaiser=r["kaiser"],
            R_fir_in_band=Rf,
            T_data_over_inst_below_3mHz=float(excess_T),
            T_periodogram_over_inst_below_3mHz=float(ratio_T),
            T_periodogram_over_data_model_below_3mHz=float(
                (r["P_T"][lo] / r["C_data_T"][lo]).mean()
            ),
            q_band_means=r["band_means"],
            q_whole_band=float(r["q"].mean()),
        )
        print(f"\n== {r['label']} ==")
        print("  |H_fir|^2 in band:", {k: f"{v:.3g}" for k, v in Rf.items()})
        print(
            f"  T below 3 mHz: data model / instrument = {excess_T:.3g}; periodogram / instrument = {ratio_T:.3g}; "
            f"periodogram / data model = {summary[r['label']]['T_periodogram_over_data_model_below_3mHz']:.3f}"
        )
        print(
            "  whitened residual band means at the injected spectra:",
            " ".join(f"{b['mean']:.2f}±{b['se']:.2f}" for b in r["band_means"]),
            f"| whole band {r['q'].mean():.3f}",
        )
    save_json(OUT / "beta_experiment.json", summary)

    # ── figure: top, T at the low-frequency edge; bottom, X at the 60 mHz zero ──
    # where the fill moves to. Each row shares one vertical scale.
    fig, axes = plt.subplots(
        2, 2, figsize=(16, 12), gridspec_kw=dict(wspace=0.08, hspace=0.28)
    )
    f = res[0]["freq"]
    sel_T = f <= 3e-3
    j = int(
        np.flatnonzero((f > 0.058) & (f < 0.062))[
            np.argmin(np.real(res[0]["C_inst"][(f > 0.058) & (f < 0.062), 0, 0]))
        ]
    )
    sel_X = (f > f[j] - 4e-3) & (f < f[j] + 4e-3)
    rows = (
        (
            "T",
            sel_T,
            lambda r: (r["P_T"], r["C_data_T"], r["C_inst_T"]),
            r"$S_T$ [Hz$^{-1}$]",
            "f [Hz]",
            1.0,
        ),
        (
            "X",
            sel_X,
            lambda r: tuple(
                np.real(a[:, 0, 0]) if a.ndim == 3 else a[:, 0]
                for a in (r["P"], r["C_data"], r["C_inst"])
            ),
            r"$S_X$ [Hz$^{-1}$]",
            "f [mHz]",
            1e3,
        ),
    )
    for row, (ch, sel, pick, ylab, xlab, scale) in enumerate(rows):
        y_lo = 0.3 * min(pick(r)[2][sel].min() for r in res)
        y_hi = 4 * max(pick(r)[0][sel].max() for r in res)
        for col, r in enumerate(res):
            ax = axes[row, col]
            P, Cd, Ci = pick(r)
            ax.plot(f[sel] * scale, P[sel], color="0.65", lw=0.6, label="periodogram")
            ax.plot(
                f[sel] * scale,
                Cd[sel],
                color="C3",
                lw=2.4,
                ls="--",
                label=r"data model $\boldsymbol{C}_{\rm data}$",
            )
            ax.plot(
                f[sel] * scale,
                Ci[sel],
                color="C0",
                lw=2.4,
                ls="--",
                label=r"instrument covariance $\boldsymbol{C}$",
            )
            ax.set_yscale("log")
            ax.set_ylim(y_lo, y_hi)
            if ch == "T":
                ax.set_xscale("log")
                ax.set_xlim(SCIENCE_BAND[0], 3e-3)
                ax.set_title(
                    rf"TDI $T$, low-frequency edge, Kaiser $\beta = {r['kaiser']:g}$"
                )
            else:
                ax.set_xlim(f[sel][0] * scale, f[sel][-1] * scale)
                ax.set_title(
                    rf"TDI $X$, {f[j] * 1e3:.0f} mHz zero, Kaiser $\beta = {r['kaiser']:g}$"
                )
            ax.set_xlabel(xlab)
            ax.tick_params(labelleft=(col == 0))
        axes[row, 0].set_ylabel(ylab)
    axes[0, 0].legend(loc="lower right")
    fig.savefig(FIG / "fig_T_beta.png")
    plt.close(fig)
    print("written", FIG / "fig_T_beta.png")


if __name__ == "__main__":
    main()
