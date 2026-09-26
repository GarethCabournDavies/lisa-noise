"""The fits across the month: one panel figure from the four per-segment MLE runs.

Reads ``paper/output/mle_segment{0..3}.npz`` and writes
``paper/figures/fig_sweep.png`` and ``paper/output/sweep.json``:

(a) recovered knot values (single start and zoom) against the injected values,
    segment by segment;
(b) the frequency of the first zero of the X transfer in each segment's
    instrument covariance against c/(4 L̄) from the stored light travel times;
(c) wall time of the single start and of the zoom scheme per segment;
(d) the instrument covariance of X at the zoom maximum of each segment around
    the three zeros, i.e. what ``get_XYZ_cov`` would return at each epoch.

Usage: ``.venv/bin/python paper/fig_sweep.py``
"""

from __future__ import annotations

import json

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIG, OUT, save_json, setup  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)

SEGMENTS = (0, 1, 2, 3)


def main() -> None:
    runs, setups = {}, {}
    for s in SEGMENTS:
        runs[s] = dict(
            npz=np.load(OUT / f"mle_segment{s}.npz"),
            js=json.loads((OUT / f"mle_segment{s}.json").read_text()),
        )
        setups[s] = setup(s)  # needed for the LTTs and the instrument covariance
    S0 = setups[0]
    names, x0 = list(S0.names), runs[0]["npz"]["x0"]
    ndim = x0.size
    t0s = np.array([setups[s].t0 for s in SEGMENTS])
    days = (t0s - t0s[0]) / 86400.0

    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1], hspace=0.35, wspace=0.25)

    # (a) knot values per segment
    ax = fig.add_subplot(gs[0, :])
    xi = np.arange(ndim)
    for k, s in enumerate(SEGMENTS):
        z = runs[s]["npz"]
        off = (k - 1.5) * 0.18
        ax.plot(
            xi + off,
            z["x_single"] - x0,
            "o",
            ms=3.5,
            color=f"C{k}",
            label=f"segment {s}: single start",
        )
        ax.plot(
            xi + off, z["x_zoom20"] - x0, "x", ms=5, mew=1.2, color=f"C{k}", alpha=0.7
        )
    ax.plot([], [], "kx", ms=5, mew=1.2, label="zoom, $\\pm10$ dex (crosses)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(S0.n_free_tma - 0.5, color="0.6", lw=0.8, ls=":")
    ax.set_xticks(xi)
    ax.set_xticklabels(
        [n.replace("tma_", "tm$_{").replace("oms_", "oms$_{") + "}$" for n in names],
        fontsize=8,
    )
    ax.set_ylabel("fit − injected [dex]")
    ax.set_ylim(-1.6, 1.6)
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    ax.set_title("recovered knots on the four segments", fontsize=9)

    # (b) first zero of X against c/(4 L̄)
    ax = fig.add_subplot(gs[1, 0])
    f_zero, f_pred = [], []
    for s in SEGMENTS:
        S = setups[s]
        C = np.asarray(S.model.unwindowed(S.freq, runs[s]["npz"]["x_zoom20"]))
        j = S.null_centres(C)[0]
        f_zero.append(S.freq[j])
        ltts = np.atleast_2d(S.model.ltts)
        # arms adjacent to spacecraft 1 in segwo order [12, 23, 31, 13, 32, 21]
        L_bar = np.mean(ltts[:, [0, 3, 5, 2]])  # d12, d13, d21, d31 in seconds
        f_pred.append(1.0 / (4.0 * L_bar))
    f_zero, f_pred = np.array(f_zero), np.array(f_pred)
    df = 1.0 / (S0.N * S0.dt)
    ax.plot(
        days,
        f_zero * 1e3,
        "o",
        color="C3",
        label="zero of the fitted $[\\mathbf{C}]_{XX}$",
    )
    ax.plot(
        days, f_pred * 1e3, "k--", lw=0.9, label=r"$1/(4\bar{d})$ from the stored LTTs"
    )
    ax.set_xlabel("segment start [days]")
    ax.set_ylabel("first zero [mHz]")
    ax.legend(fontsize=7)
    ax.set_title(f"drift of the first zero (1 bin = {df * 1e3:.4f} mHz)", fontsize=9)

    # (c) wall times
    ax = fig.add_subplot(gs[1, 1])
    t_single = [runs[s]["js"]["single"]["time"] for s in SEGMENTS]
    t_zoom = [runs[s]["js"]["zoom_20"]["time"] for s in SEGMENTS]
    t_setup = [runs[s]["js"]["setup_seconds"] for s in SEGMENTS]
    w = 0.25
    ax.bar(np.array(SEGMENTS) - w, t_setup, w, color="0.6", label="set-up")
    ax.bar(np.array(SEGMENTS), t_single, w, color="C0", label="single start")
    ax.bar(np.array(SEGMENTS) + w, t_zoom, w, color="C3", label="zoom, $\\pm10$ dex")
    ax.set_yscale("log")
    ax.set_xticks(SEGMENTS)
    ax.set_xlabel("segment")
    ax.set_ylabel("wall time [s]")
    ax.legend(fontsize=7)
    ax.set_title("cost per segment", fontsize=9)
    fig.savefig(FIG / "fig_sweep.png")
    plt.close(fig)

    # (d) instrument covariance around the zeros at the four epochs (separate small figure)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for k, s in enumerate(SEGMENTS):
        S = setups[s]
        C = np.real(
            np.asarray(S.model.unwindowed(S.freq, runs[s]["npz"]["x_zoom20"]))[:, 0, 0]
        )
        for ax, f0 in zip(axes, (0.03, 0.06, 0.09)):
            sel = (S.freq > f0 - 0.0006) & (S.freq < f0 + 0.0006)
            ax.semilogy(
                S.freq[sel] * 1e3,
                C[sel],
                color=f"C{k}",
                lw=1.0,
                label=f"day {days[k]:.0f}",
            )
    for ax, f0 in zip(axes, (30, 60, 90)):
        ax.set_xlabel("f [mHz]")
        ax.set_title(f"$[\\mathbf{{C}}]_{{XX}}$ near {f0} mHz", fontsize=9)
    axes[0].set_ylabel("PSD [Hz$^{-1}$]")
    axes[0].legend(fontsize=7)
    fig.savefig(FIG / "fig_sweep_zeros.png")
    plt.close(fig)

    summary = dict(
        segments=list(SEGMENTS),
        t0=t0s.tolist(),
        days=days.tolist(),
        f_zero_mHz=(f_zero * 1e3).tolist(),
        f_pred_mHz=(f_pred * 1e3).tolist(),
        zero_drift_bins=float((f_zero[-1] - f_zero[0]) / df),
        setup_s=t_setup,
        single_s=t_single,
        zoom_s=t_zoom,
        single_nit=[runs[s]["js"]["single"]["nit"] for s in SEGMENTS],
        single_dlogL=[
            runs[s]["js"]["single"]["logL"] - runs[s]["js"]["logL_injected"]
            for s in SEGMENTS
        ],
        zoom_dlogL=[
            runs[s]["js"]["zoom_20"]["logL"] - runs[s]["js"]["logL_injected"]
            for s in SEGMENTS
        ],
        max_abs_single_minus_inj=[
            float(np.abs(runs[s]["npz"]["x_single"] - x0).max()) for s in SEGMENTS
        ],
        constrained_max_abs_zoom_minus_inj=[
            float(
                np.abs(
                    (runs[s]["npz"]["x_zoom20"] - x0)[[3, 4, 5, 13, 14, 15, 16]]
                ).max()
            )
            for s in SEGMENTS
        ],
    )
    save_json(OUT / "sweep.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
