"""Full-page figure: maximum likelihood and the sampled posterior on one segment.

Three rows, two columns, sized for the full text width (20 pt here prints at
about 10 pt):

1. the recovered test-mass and readout spectra: injected seed, ±10 dex zoom
   maximum, posterior median and 90% band from the chain;
2. the X channel: periodogram, the data model and the instrument covariance at
   the zoom maximum (dashed), and the posterior median and 90% band of the data
   model, over the band and within 4 mHz of each zero;
3. the T channel likewise, with a zoom on the low-frequency edge of the band
   on the right and an inset on the 60 mHz zero on the left.

Encoding, the same in every row: black is the injected seed, red dashed the
zoom maximum, green the posterior (solid median, shaded 90% band), and blue
dashed the instrument covariance at the zoom maximum, which carries no band.
The posterior bands of X come from ``run_mcmc.py`` / ``bands.py``; those of T
are drawn here from ``N_T_DRAWS`` posterior samples and cached in
``paper/output/bands_T_segment{k}.npz``.

Usage: ``.venv/bin/python paper/fig_mle_mcmc.py [segment]``
"""

from __future__ import annotations

import sys
import time

import numpy as np
import jax.numpy as jnp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from common import FIG, OUT, SEED, setup, to_aet  # noqa: E402
from lisa_noise.modelled.window import U_AET  # noqa: E402
from lisa_noise.spline import spline_basis  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)

N_T_DRAWS = 400
ZOOM_HALF = 4e-3  # Hz about each zero
T_LOW_EDGE = 3e-3  # Hz, top of the low-frequency zoom of the T channel
RED, BLUE, GREEN, GREY = "C3", "C0", "C2", "0.65"
F = dict(label=20, tick=15, legend=14, title=18, inset=11)


def spectrum_bands(S, samples, comp, fgrid, thin=4):
    """5, 50 and 95 percentiles of the spline spectrum over the chain."""
    kd = S.knots[comp]
    ghost = kd["ghost_mask"]
    sl = slice(0, S.n_free_tma) if comp == "tma" else slice(S.n_free_tma, None)
    sub = samples[::thin]
    vals = np.tile(kd["log10_value"], (sub.shape[0], 1))
    vals[:, ~ghost] = sub[:, sl]
    spec = 10.0 ** (vals @ spline_basis(kd["freq"], fgrid).T)
    return np.percentile(spec, [5, 50, 95], axis=0)


def t_bands(S, samples, freq):
    """Posterior 5/50/95 percentiles of C_TT for the data model and the instrument."""
    path = OUT / f"bands_T_segment{S.segment}.npz"
    if path.exists():
        z = np.load(path)
        return z["data"], z["inst"]
    rng = np.random.default_rng(SEED + 1)
    idx = rng.choice(
        samples.shape[0], size=min(N_T_DRAWS, samples.shape[0]), replace=False
    )
    dat, inst = np.empty((idx.size, freq.size)), np.empty((idx.size, freq.size))
    t = time.perf_counter()
    for n, i in enumerate(idx):
        p = jnp.asarray(samples[i])
        dat[n] = np.real(to_aet(np.asarray(S.model(freq, p)))[:, 2, 2])
        inst[n] = np.real(to_aet(np.asarray(S.model.unwindowed(freq, p)))[:, 2, 2])
    print(f"T bands from {idx.size} draws in {time.perf_counter() - t:.0f} s")
    out = dict(
        data=np.percentile(dat, [5, 50, 95], axis=0),
        inst=np.percentile(inst, [5, 50, 95], axis=0),
    )
    np.savez(path, **out)
    return out["data"], out["inst"]


def posterior_handle(lw=2.2):
    """One legend entry for the posterior: shaded band with the median line on it."""
    return (Patch(color=GREEN, alpha=0.45), Line2D([], [], color=GREEN, lw=lw))


def draw_channel(ax, f, P, band, mle_data, mle_inst, lw=2.0):
    """Periodogram, posterior band and median of the data model, and the two
    models at the zoom maximum (dashed) on one axis; the MLE is drawn last."""
    ax.plot(f, P, color=GREY, lw=0.5)
    ax.fill_between(f, band[0], band[2], color=GREEN, alpha=0.45, lw=0)
    ax.plot(f, band[1], color=GREEN, lw=lw)
    ax.plot(f, mle_data, color=RED, lw=lw, ls="--")
    ax.plot(f, mle_inst, color=BLUE, lw=lw, ls="--")


CHANNEL_LABELS = [
    "periodogram",
    "MCMC, median and 90% band",
    r"MLE, data model $\boldsymbol{C}_{\rm data}$",
    r"MLE, instrument covariance $\boldsymbol{C}$",
]


def channel_handles():
    return [
        Line2D([], [], color=GREY, lw=1.2),
        posterior_handle(),
        Line2D([], [], color=RED, lw=2.0, ls="--"),
        Line2D([], [], color=BLUE, lw=2.0, ls="--"),
    ]


def main(segment: int = 0) -> None:
    S = setup(segment)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    mc = np.load(OUT / f"mcmc_segment{segment}.npz")
    x0, x_zoom, samples = mle["x0"], mle["x_zoom20"], mc["samples"]
    freq, dt, N = S.freq, S.dt, S.N
    pct = list(mc["percentiles"])
    i05, i50, i95 = (pct.index(p) for p in (5.0, 50.0, 95.0))

    # models at the zoom maximum, X and T
    C_data = np.asarray(S.model(freq, x_zoom))
    C_inst = np.asarray(S.model.unwindowed(freq, x_zoom))
    mleX = (np.real(C_data[:, 0, 0]), np.real(C_inst[:, 0, 0]))
    mleT = (np.real(to_aet(C_data)[:, 2, 2]), np.real(to_aet(C_inst)[:, 2, 2]))
    assert np.allclose(np.asarray(U_AET)[2], 1 / np.sqrt(3)), "T is not (X+Y+Z)/sqrt(3)"
    P = S.periodogram()
    d_T = S.data.sum(axis=1) / np.sqrt(3)
    P_T = (2.0 * dt / N) * np.abs(d_T) ** 2
    bandX = [mc["diag_data"][i, :, 0] for i in (i05, i50, i95)]  # data model, X
    bandT = t_bands(S, samples, freq)[0]  # data model, T
    centres = S.null_centres(C_inst)

    fig = plt.figure(figsize=(14, 17.5))
    outer = fig.add_gridspec(3, 2, hspace=0.30, wspace=0.22)

    # ── row 1: spectra ──────────────────────────────────────────────────────
    fgrid = np.geomspace(freq[0], freq[-1], 600)
    for c, (comp, unit, title) in enumerate(
        (
            (
                "tma",
                r"$S_{\rm tm}$ [m$^2$ s$^{-4}$ Hz$^{-1}$]",
                "test-mass acceleration (TM)",
            ),
            ("oms", r"$S_{\rm oms}$ [m$^2$ Hz$^{-1}$]", "readout (OMS)"),
        )
    ):
        sl = slice(0, S.n_free_tma) if comp == "tma" else slice(S.n_free_tma, None)
        S0, Sz = (S.spectrum(comp, x[sl], fgrid) for x in (x0, x_zoom))
        band = spectrum_bands(S, samples, comp, fgrid)
        ax = fig.add_subplot(outer[0, c])
        ax.fill_between(fgrid, band[0], band[2], color=GREEN, alpha=0.45, lw=0)
        ax.loglog(fgrid, band[1], color=GREEN, lw=2.2)
        ax.loglog(fgrid, S0, "k", lw=3.0)
        ax.loglog(fgrid, Sz, color=RED, lw=2.2, ls="--")
        ax.plot(S.knot_f[sl], 10 ** x_zoom[sl], "o", color=RED, ms=8)
        ax.set_ylabel(unit, fontsize=F["label"])
        ax.set_xlabel("f [Hz]", fontsize=F["label"])
        ax.set_title(title, fontsize=F["title"])
        ax.tick_params(labelsize=F["tick"])
        if c == 0:
            ax.legend(
                [
                    Line2D([], [], color="k", lw=3.0),
                    Line2D([], [], color=RED, lw=2.2, ls="--"),
                    posterior_handle(),
                ],
                [
                    "injected (seed)",
                    r"zoom scheme MLE, $\pm10$ dex",
                    "MCMC, median and 90% band",
                ],
                fontsize=F["legend"],
                loc="upper center",
            )

    # ── row 2: X channel ────────────────────────────────────────────────────
    ax = fig.add_subplot(outer[1, 0])
    draw_channel(ax, freq, P[:, 0], bandX, *mleX)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-46, 1e-36)
    ax.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=F["label"])
    ax.set_xlabel("f [Hz]", fontsize=F["label"])
    ax.set_title(r"TDI $X$", fontsize=F["title"])
    ax.tick_params(labelsize=F["tick"])
    ax.legend(channel_handles(), CHANNEL_LABELS, fontsize=F["legend"], loc="upper left")
    inner = outer[1, 1].subgridspec(1, 3, wspace=0.08)
    lo = 0.3 * min(mleX[1][j] for j in centres)
    hi = 3 * max(
        mleX[0][(freq > freq[j] - ZOOM_HALF) & (freq < freq[j] + ZOOM_HALF)].max()
        for j in centres
    )
    for col, j in enumerate(centres):
        axz = fig.add_subplot(inner[0, col])
        s = (freq > freq[j] - ZOOM_HALF) & (freq < freq[j] + ZOOM_HALF)
        draw_channel(
            axz, freq[s] * 1e3, P[s, 0], [b[s] for b in bandX], mleX[0][s], mleX[1][s]
        )
        axz.set_yscale("log")
        axz.set_ylim(lo, hi)
        axz.set_xlim(freq[s][0] * 1e3, freq[s][-1] * 1e3)
        axz.xaxis.set_major_locator(MaxNLocator(3))
        axz.set_title(f"{freq[j] * 1e3:.0f} mHz", fontsize=F["title"])
        axz.tick_params(labelsize=F["tick"], labelleft=(col == 0))
        axz.set_xlabel("f [mHz]", fontsize=F["label"])
        if col == 0:
            axz.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=F["label"])

    # ── row 3: T channel ────────────────────────────────────────────────────
    ax = fig.add_subplot(outer[2, 0])
    draw_channel(ax, freq, P_T, bandT, *mleT)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.3 * mleT[1].min(), 4 * P_T.max())
    ax.set_ylabel(r"$S_T$ [Hz$^{-1}$]", fontsize=F["label"])
    ax.set_xlabel("f [Hz]", fontsize=F["label"])
    ax.set_title(r"TDI $T$", fontsize=F["title"])
    ax.tick_params(labelsize=F["tick"])
    j = centres[
        1
    ]  # the 60 mHz zero, as an inset in the empty upper left of the T panel
    s = (freq > freq[j] - ZOOM_HALF) & (freq < freq[j] + ZOOM_HALF)
    ins = ax.inset_axes([0.12, 0.54, 0.38, 0.36])
    draw_channel(
        ins,
        freq[s] * 1e3,
        P_T[s],
        [b[s] for b in bandT],
        mleT[0][s],
        mleT[1][s],
        lw=1.5,
    )
    ins.set_yscale("log")
    ins.set_xlim(freq[s][0] * 1e3, freq[s][-1] * 1e3)
    ins.xaxis.set_major_locator(MaxNLocator(3))
    ins.tick_params(labelsize=F["inset"])
    ins.set_title(f"{freq[j] * 1e3:.0f} mHz", fontsize=F["inset"] + 2, pad=3)
    ins.set_xlabel("f [mHz]", fontsize=F["inset"])

    ax = fig.add_subplot(outer[2, 1])
    s = freq <= T_LOW_EDGE
    draw_channel(ax, freq[s], P_T[s], [b[s] for b in bandT], mleT[0][s], mleT[1][s])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.3 * mleT[1][s].min(), 4 * P_T[s].max())
    ax.set_ylabel(r"$S_T$ [Hz$^{-1}$]", fontsize=F["label"])
    ax.set_xlabel("f [Hz]", fontsize=F["label"])
    ax.set_title(r"TDI $T$, low-frequency edge", fontsize=F["title"])
    ax.tick_params(labelsize=F["tick"])

    fig.tight_layout()
    fig.savefig(FIG / "fig_mle_mcmc.png")
    plt.close(fig)
    print("written", FIG / "fig_mle_mcmc.png")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
