"""Figures that need only the MLE output of ``run_mle.py`` (no chain).

- ``paper/figures/fig_model_ingredients.png``  seed spectra, knots, ghosts, a prior draw
- ``paper/figures/fig_mle_spectra.png``        single start and zoom against the injected spectra
- ``paper/figures/fig_whiteness.png``          whitened residual: distribution, QQ, band means

``analyse.py`` regenerates the last two once the chain exists (adding the MAP sample).

Usage: ``.venv/bin/python paper/fig_mle_only.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from analyse import whiteness_tests  # noqa: E402
from common import FIG, OUT, SEED, save_json, setup  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def fig_ingredients(S) -> None:
    """Single-column, stacked: sized so that 15 pt here prints at about 8 pt."""
    fgrid = np.geomspace(S.freq[0] * 0.6, S.freq[-1] * 1.7, 600)
    rng = np.random.default_rng(SEED)
    from lisa_noise.spline import spline_basis

    fig, axes = plt.subplots(
        2, 1, figsize=(6.4, 7.8), sharex=True, gridspec_kw=dict(hspace=0.16)
    )
    for ax, (comp, unit, title) in zip(
        axes,
        (
            (
                "tma",
                r"$S_{\rm tm}$ [m$^2$ s$^{-4}$ Hz$^{-1}$]",
                "test-mass acceleration (TM)",
            ),
            ("oms", r"$S_{\rm oms}$ [m$^2$ Hz$^{-1}$]", "readout (OMS)"),
        ),
    ):
        kd = S.knots[comp]
        ghost = kd["ghost_mask"]
        seed = kd["log10_value"]
        draw = seed.copy()
        draw[~ghost] += rng.uniform(
            -2, 2, size=(~ghost).sum()
        )  # prior draw, narrowed to ±2 dex
        B = spline_basis(kd["freq"], fgrid)
        ax.loglog(fgrid, 10 ** (B @ seed), "k", lw=2.0, label="seed (injected)")
        ax.loglog(
            fgrid,
            10 ** (B @ draw),
            "C1",
            lw=1.5,
            ls="--",
            label=r"one prior draw ($\pm2$ dex)",
        )
        ax.plot(
            kd["freq"][~ghost],
            10 ** seed[~ghost],
            "o",
            color="C0",
            ms=7,
            label="free knots",
        )
        ax.plot(
            kd["freq"][ghost],
            10 ** seed[ghost],
            "x",
            color="C3",
            ms=9,
            mew=2.0,
            label="ghost knots",
        )
        ax.axvspan(S.freq[0], S.freq[-1], color="0.93", zorder=0)
        if comp == "tma":
            f_turn = kd["freq"][~ghost][np.argmin(seed[~ghost])]
            ax.axvline(f_turn, color="0.5", ls=":", lw=1.0)
            ax.text(
                f_turn * 1.1,
                10 ** seed.min() * 3,
                r"$f_{\rm turn}$",
                fontsize=13,
                color="0.4",
            )
        ax.set_ylabel(unit, fontsize=15)
        ax.set_title(title, fontsize=16)
        ax.tick_params(labelsize=12)
    axes[-1].set_xlabel("f [Hz]", fontsize=15)
    axes[0].legend(
        fontsize=12, loc="upper center"
    )  # the entries are the same in both panels
    fig.savefig(FIG / "fig_model_ingredients.png")
    plt.close(fig)


def fig_mle_spectra(S, x0, x_single, x_zoom) -> None:
    """Full-page 2x2: the two recovered spectra (top) and the X-channel fit at the
    zoom maximum, over the band and within 4 mHz of each zero (bottom).
    Sized for the full text width: 20 pt here prints at about 10 pt."""
    F = dict(label=20, tick=16, legend=15, title=18)
    fgrid = np.geomspace(S.freq[0], S.freq[-1], 600)
    fig = plt.figure(figsize=(14, 12))
    outer = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.22)

    # ── top row: test-mass and readout spectra ──────────────────────────────
    for c, (comp, unit) in enumerate(
        (
            ("tma", r"$S_{\rm tm}$ [m$^2$ s$^{-4}$ Hz$^{-1}$]"),
            ("oms", r"$S_{\rm oms}$ [m$^2$ Hz$^{-1}$]"),
        )
    ):
        sl = slice(0, S.n_free_tma) if comp == "tma" else slice(S.n_free_tma, None)
        S0, Ss, Sz = (S.spectrum(comp, x[sl], fgrid) for x in (x0, x_single, x_zoom))
        ax = fig.add_subplot(outer[0, c])
        ax.loglog(fgrid, S0, "k", lw=3.0, label="injected (seed)")
        ax.loglog(fgrid, Ss, color="C0", lw=2.0, label="single start MLE")
        ax.loglog(
            fgrid,
            Sz,
            color="C3",
            lw=2.0,
            ls="--",
            label=r"zoom scheme MLE, $\pm10$ dex",
        )
        ax.plot(S.knot_f[sl], 10 ** x_zoom[sl], "o", color="C3", ms=8)
        ax.set_ylabel(unit, fontsize=F["label"])
        ax.set_xlabel("f [Hz]", fontsize=F["label"])
        ax.tick_params(labelsize=F["tick"])
        ax.set_title(
            "test-mass acceleration (TM)" if c == 0 else "readout (OMS)",
            fontsize=F["title"],
        )
        if c == 0:
            ax.legend(fontsize=F["legend"], loc="upper center")

    # ── bottom row: the X channel at the zoom maximum ───────────────────────
    freq, P = S.freq, S.periodogram()[:, 0]
    C_data = np.real(np.asarray(S.model(freq, x_zoom))[:, 0, 0])
    C_inst = np.real(np.asarray(S.model.unwindowed(freq, x_zoom))[:, 0, 0])
    ax = fig.add_subplot(outer[1, 0])
    ax.loglog(freq, P, color="0.65", lw=0.5, label="periodogram")
    ax.loglog(
        freq,
        C_data,
        color="C3",
        lw=2.2,
        label=r"zoom scheme, $\boldsymbol{C}_{\rm data}$",
    )
    ax.loglog(
        freq,
        C_inst,
        color="C0",
        lw=2.2,
        label=r"instrument covariance $\boldsymbol{C}$",
    )
    ax.set_ylim(1e-46, 1e-36)
    ax.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=F["label"])
    ax.set_xlabel("f [Hz]", fontsize=F["label"])
    ax.tick_params(labelsize=F["tick"])
    ax.set_title(r"TDI $X$ at the zoom maximum", fontsize=F["title"])
    ax.legend(fontsize=F["legend"], loc="upper left")

    centres = S.null_centres(np.asarray(S.model.unwindowed(freq, x_zoom)))
    inner = outer[1, 1].subgridspec(1, 3, wspace=0.08)
    lo = 0.3 * min(C_inst[j] for j in centres)
    hi = 3 * max(
        C_data[(freq > freq[j] - 0.004) & (freq < freq[j] + 0.004)].max()
        for j in centres
    )
    for col, j in enumerate(centres):
        axz = fig.add_subplot(inner[0, col])
        s = (freq > freq[j] - 0.004) & (freq < freq[j] + 0.004)
        fz = freq[s] * 1e3
        axz.semilogy(fz, P[s], color="0.65", lw=0.6)
        axz.semilogy(fz, C_data[s], color="C3", lw=2.2)
        axz.semilogy(fz, C_inst[s], color="C0", lw=2.2)
        axz.set_ylim(lo, hi)
        axz.set_xlim(fz[0], fz[-1])
        axz.xaxis.set_major_locator(MaxNLocator(3))
        axz.set_title(f"{freq[j] * 1e3:.0f} mHz", fontsize=F["title"])
        axz.tick_params(labelsize=F["tick"], labelleft=(col == 0))
        axz.set_xlabel("f [mHz]", fontsize=F["label"])
        if col == 0:
            axz.set_ylabel(r"$S_X$ [Hz$^{-1}$]", fontsize=F["label"])
    fig.savefig(FIG / "fig_mle_spectra.png")
    plt.close(fig)


def fig_whiteness(S, q_inj, q_zoom) -> None:
    """One panel, single-column: the distribution of the whitened residual at the
    zoom maximum against the Gamma(3, 1) law. Sized so 20 pt prints at ~10 pt."""
    del q_inj  # the band means at the injected spectra are in the tables
    fig, ax = plt.subplots(figsize=(7, 5.2))
    grid = np.linspace(0, 20, 400)
    n_bins = f"{q_zoom.size:,}".replace(",", " ")  # thin space as thousands separator
    ax.hist(
        q_zoom,
        bins=120,
        range=(0, 20),
        density=True,
        color="0.6",
        label=f"whitened residual $q_j$, {n_bins} bins",
    )
    ax.plot(
        grid,
        stats.gamma.pdf(grid, 3.0),
        "C3",
        lw=3.0,
        label=r"Gamma$(3, 1)$: $\frac{1}{2}\,q^{2}e^{-q}$",
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlim(0, 20)
    ax.set_xlabel(r"$q_j$", fontsize=20)
    ax.set_ylabel(r"$p(q_j)$", fontsize=20)
    ax.tick_params(labelsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=15, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_whiteness.png", dpi=200)
    plt.close(fig)


def main(segment: int = 0) -> None:
    S = setup(segment)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    x0, x_single, x_zoom = mle["x0"], mle["x_single"], mle["x_zoom20"]
    fig_ingredients(S)
    fig_mle_spectra(S, x0, x_single, x_zoom)
    q = {
        k: S.whitened(S.model(S.freq, x))
        for k, x in (("injected", x0), ("single", x_single), ("zoom", x_zoom))
    }
    fig_whiteness(S, q["injected"], q["zoom"])
    tests = {k: whiteness_tests(v, k) for k, v in q.items()}
    save_json(OUT / f"whiteness_mle_segment{segment}.json", tests)
    for k, t in tests.items():
        print(
            f"{k:9s} mean {t['mean']:.4f} var {t['var']:.3f} KS p {t['ks_p']:.3f} A2 {t['ad_stat']:.3f} p {t['ad_p']:.3f}"
        )
    print("figures written to", FIG)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
