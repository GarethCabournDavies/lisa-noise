"""Figures, tables and the whiteness test for the paper's results section.

Reads ``paper/output/mle_segment{k}.npz`` and ``mcmc_segment{k}.npz`` and writes

- ``paper/figures/fig_mle_spectra.png``   recovered spectra: single start, zoom, injected
- ``paper/figures/fig_mcmc_bands_xyz.png`` XYZ auto-spectra with posterior bands (+ zooms)
- ``paper/figures/fig_mcmc_bands_csd.png`` cross-spectra (real parts) with posterior bands
- ``paper/figures/fig_mle_vs_mcmc.png``    per-knot MLE vs posterior
- ``paper/figures/fig_whiteness.png``      whitened residual: distribution, QQ, band means
- ``paper/output/tables_segment{k}.tex``  LaTeX rows for the paper's tables
- ``paper/output/analysis_segment{k}.json`` every number quoted in the text

Usage: ``.venv/bin/python paper/analyse.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

from common import FIG, OUT, PAIRS, XYZ, save_json, setup  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


# ── Anderson–Darling for a fully specified continuous distribution ───────────
def _adinf(z: float) -> float:
    """Asymptotic CDF of the Anderson–Darling statistic (Marsaglia & Marsaglia 2004).

    Valid for a fully specified continuous distribution (no fitted parameters);
    accurate to a few 1e-5, and the finite-sample correction is negligible for
    the 6e4 bins used here.
    """
    if z < 2.0:
        return (
            z**-0.5
            * np.exp(-1.2337141 / z)
            * (
                2.00012
                + (
                    0.247105
                    - (0.0649821 - (0.0347962 - (0.011672 - 0.00168691 * z) * z) * z)
                    * z
                )
                * z
            )
        )
    return np.exp(
        -np.exp(
            1.0776
            - (
                2.30695
                - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * z) * z) * z) * z
            )
            * z
        )
    )


def anderson_darling(u: np.ndarray) -> tuple[float, float]:
    """A² for PIT values ``u`` (uniform under H0) and its asymptotic p-value."""
    u = np.sort(np.clip(u, 1e-300, 1 - 1e-16))
    n = u.size
    i = np.arange(1, n + 1)
    a2 = -n - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1])))
    p = 1.0 - _adinf(float(a2))
    return float(a2), float(min(max(p, 0.0), 1.0))


def autocorr_time(chain: np.ndarray, c: float = 5.0) -> np.ndarray:
    """Integrated autocorrelation time per parameter of an ensemble chain.

    ``chain`` has shape ``(nsteps, nwalkers, ndim)``. The autocorrelation
    function is averaged over walkers and integrated with Sokal's automatic
    window (the estimator used by ``emcee``).
    """
    nsteps, nwalkers, ndim = chain.shape
    tau = np.empty(ndim)
    for d in range(ndim):
        x = chain[:, :, d] - chain[:, :, d].mean(axis=0)
        n = 1 << (2 * nsteps - 1).bit_length()
        f = np.fft.fft(x, n=n, axis=0)
        acf = np.fft.ifft(f * np.conj(f), axis=0)[:nsteps].real
        acf = acf.mean(axis=1)
        acf /= acf[0]
        taus = 2.0 * np.cumsum(acf) - 1.0
        m = np.arange(nsteps)
        window = np.argmin(m < c * taus) if np.any(m >= c * taus) else nsteps - 1
        tau[d] = taus[window]
    return tau


def whiteness_tests(q: np.ndarray, label: str) -> dict:
    """Test q_j against Gamma(3, 1) (= χ²₆/2): KS, AD, moments."""
    ks = stats.kstest(q, "gamma", args=(3.0,))
    u = stats.gamma.cdf(q, 3.0)
    a2, p_ad = anderson_darling(u)
    return dict(
        label=label,
        n=int(q.size),
        mean=float(q.mean()),
        var=float(q.var()),
        mean_expected=3.0,
        var_expected=3.0,
        ks_stat=float(ks.statistic),
        ks_p=float(ks.pvalue),
        ad_stat=a2,
        ad_p=p_ad,
        frac_above_10=float(np.mean(q > 10)),
        frac_above_10_expected=float(stats.gamma.sf(10, 3.0)),
    )


def main(segment: int = 0) -> None:
    S = setup(segment)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    mc = np.load(OUT / f"mcmc_segment{segment}.npz")
    freq, P = S.freq, S.periodogram()
    x0, x_single, x_zoom = mle["x0"], mle["x_single"], mle["x_zoom20"]
    samples, x_map = mc["samples"], mc["x_map"]
    post_mean, post_std = samples.mean(axis=0), samples.std(axis=0)
    nsteps_stored, nwalkers = int(mc["nsteps"]), int(mc["nwalkers"])
    chain = samples.reshape(nsteps_stored, nwalkers, -1)
    tau = autocorr_time(chain)
    n_indep = float(samples.shape[0] / tau.max())
    sig_lap = np.asarray(mle["sigma_laplace"])
    pct = list(mc["percentiles"])
    i05, i16, i50, i84, i95 = (pct.index(p) for p in (5.0, 16.0, 50.0, 84.0, 95.0))
    analysis: dict = dict(segment=segment)

    # ── 1. spectra: injected, single start, zoom (shared with fig_mle_only) ──
    from fig_mle_only import fig_mle_spectra

    fig_mle_spectra(S, x0, x_single, x_zoom)

    # ── 2. posterior bands, XYZ auto-spectra ────────────────────────────────
    dd, di = mc["diag_data"], mc["diag_inst"]
    C_inst_zoom = np.asarray(S.model.unwindowed(freq, x_zoom))
    centres = S.null_centres(C_inst_zoom)
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(3, 4, width_ratios=[2.2, 1, 1, 1], hspace=0.35, wspace=0.3)
    for ch in range(3):
        ax = fig.add_subplot(gs[ch, 0])
        ax.loglog(freq, P[:, ch], color="0.8", lw=0.3)
        ax.fill_between(
            freq,
            dd[i05, :, ch],
            dd[i95, :, ch],
            color="C3",
            alpha=0.35,
            lw=0,
            label="data model, 90% band",
        )
        ax.loglog(freq, dd[i50, :, ch], color="C3", lw=0.8, label="data model, median")
        ax.fill_between(
            freq,
            di[i05, :, ch],
            di[i95, :, ch],
            color="C0",
            alpha=0.35,
            lw=0,
            label="instrument $\\mathbf{C}$, 90% band",
        )
        ax.loglog(freq, di[i50, :, ch], color="C0", lw=0.8)
        ax.set_ylabel(f"$S_{XYZ[ch]}$ [Hz$^{{-1}}$]")
        ax.set_ylim(1e-46, 1e-36)
        if ch == 0:
            ax.legend(fontsize=7, loc="upper left")
        if ch == 2:
            ax.set_xlabel("f [Hz]")
        for col, j in enumerate(centres):
            axz = fig.add_subplot(gs[ch, col + 1])
            s = (freq > freq[j] - 0.004) & (freq < freq[j] + 0.004)
            axz.semilogy(freq[s], P[s, ch], color="0.8", lw=0.4)
            axz.fill_between(
                freq[s], dd[i05, s, ch], dd[i95, s, ch], color="C3", alpha=0.4, lw=0
            )
            axz.semilogy(freq[s], dd[i50, s, ch], color="C3", lw=0.9)
            axz.fill_between(
                freq[s], di[i05, s, ch], di[i95, s, ch], color="C0", alpha=0.4, lw=0
            )
            axz.semilogy(freq[s], di[i50, s, ch], color="C0", lw=0.8)
            axz.set_title(f"{XYZ[ch]}: {freq[j] * 1e3:.1f} mHz", fontsize=8)
            axz.tick_params(labelsize=7)
            if ch == 2:
                axz.set_xlabel("f [Hz]", fontsize=8)
    fig.savefig(FIG / "fig_mcmc_bands_xyz.png")
    plt.close(fig)

    # ── 3. posterior bands, cross-spectra (real parts, 41-bin averaged data) ─
    re_d, re_i = mc["csd_data_re"], mc["csd_inst_re"]
    n_avg = 41
    box = np.ones(n_avg) / n_avg
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.5))
    for row, (a, b, lab) in enumerate(PAIRS):
        Pc = np.real(S.cross_periodogram(a, b))
        Pc_avg = np.convolve(Pc, box, mode="same")
        sig_avg = np.sqrt(P[:, a] * P[:, b] / 2) / np.sqrt(n_avg)
        ax = axes[row, 0]
        ax.plot(
            freq,
            Pc_avg,
            ".",
            color="0.5",
            ms=1,
            label=f"Re cross-periodogram, {n_avg}-bin mean",
        )
        ax.fill_between(
            freq,
            re_d[i05, :, row],
            re_d[i95, :, row],
            color="C3",
            alpha=0.4,
            lw=0,
            label="data model, 90% band",
        )
        ax.plot(freq, re_d[i50, :, row], color="C3", lw=0.8)
        ax.plot(
            freq,
            re_i[i50, :, row],
            color="C0",
            lw=0.7,
            label="instrument $\\mathbf{C}$, median",
        )
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1e-42)
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.set_ylabel(f"Re $S_{{{lab}}}$ [Hz$^{{-1}}$]")
        if row == 0:
            ax.legend(fontsize=6, loc="upper left")
        if row == 2:
            ax.set_xlabel("f [Hz]")
        for col, j in enumerate(centres):
            axz = axes[row, col + 1]
            s = (freq > freq[j] - 0.004) & (freq < freq[j] + 0.004)
            axz.fill_between(
                freq[s],
                re_d[i50, s, row] - sig_avg[s],
                re_d[i50, s, row] + sig_avg[s],
                color="0.85",
                lw=0,
                label="$\\pm1\\sigma$ of the average",
            )
            axz.plot(freq[s], Pc_avg[s], ".", color="0.4", ms=2)
            axz.fill_between(
                freq[s],
                re_d[i05, s, row],
                re_d[i95, s, row],
                color="C3",
                alpha=0.5,
                lw=0,
            )
            axz.plot(freq[s], re_d[i50, s, row], color="C3", lw=0.9)
            axz.plot(freq[s], re_i[i50, s, row], color="C0", lw=0.7)
            axz.ticklabel_format(
                axis="y", style="sci", scilimits=(0, 0), useMathText=True
            )
            axz.yaxis.get_offset_text().set_fontsize(7)
            axz.set_title(f"Re {lab}: {freq[j] * 1e3:.1f} mHz", fontsize=8)
            axz.tick_params(labelsize=7)
            if row == 2:
                axz.set_xlabel("f [Hz]", fontsize=8)
    fig.savefig(FIG / "fig_mcmc_bands_csd.png")
    plt.close(fig)

    # ── 4. MLE against the posterior, knot by knot ──────────────────────────
    ndim = S.ndim
    q16, q50, q84 = np.percentile(samples, [16, 50, 84], axis=0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xi = np.arange(ndim)
    ax.errorbar(
        xi - 0.15,
        q50 - x0,
        yerr=[q50 - q16, q84 - q50],
        fmt="o",
        ms=3,
        color="C1",
        label="posterior median, 16–84%",
    )
    ax.errorbar(
        xi + 0.15,
        x_zoom - x0,
        yerr=np.where(np.isfinite(sig_lap), sig_lap, 0),
        fmt="s",
        ms=3,
        color="C3",
        label="zoom MLE, Laplace $\\sigma$",
    )
    ax.plot(xi, x_single - x0, "^", ms=4, color="C0", label="single start")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xi)
    ax.set_xticklabels(S.names, rotation=60, fontsize=7)
    ax.set_ylabel("fit − injected [dex]")
    ax.set_ylim(-1.5, 1.5)
    ax.legend(fontsize=7)
    fig.savefig(FIG / "fig_mle_vs_mcmc.png")
    plt.close(fig)

    # ── 5. whiteness of the whitened residual ───────────────────────────────
    C_map = np.asarray(S.model(freq, x_map))
    C_zoom = np.asarray(S.model(freq, x_zoom))
    C_single = np.asarray(S.model(freq, x_single))
    C_inj = np.asarray(S.model(freq, x0))
    q = {
        k: S.whitened(C)
        for k, C in (
            ("injected", C_inj),
            ("single", C_single),
            ("zoom", C_zoom),
            ("map", C_map),
        )
    }
    tests = {k: whiteness_tests(v, k) for k, v in q.items()}
    bands = {k: S.band_means(v) for k, v in q.items()}
    dips = {
        k: [float(v[j - 20 : j + 21].mean()) for j in centres] for k, v in q.items()
    }
    # KS per band for the zoom fit
    per_band = []
    for row in bands["zoom"]:
        s = (freq >= row["lo"]) & (freq < row["hi"])
        ks = stats.kstest(q["zoom"][s], "gamma", args=(3.0,))
        per_band.append(
            dict(
                lo=row["lo"],
                hi=row["hi"],
                n=int(s.sum()),
                mean=row["mean"],
                sigma=row["sigma"],
                ks_stat=float(ks.statistic),
                ks_p=float(ks.pvalue),
            )
        )
    analysis.update(
        whiteness=tests, band_means=bands, dip_means=dips, per_band_ks=per_band
    )

    # the figure itself is shared with fig_mle_only (one panel: histogram against Gamma(3, 1))
    from fig_mle_only import fig_whiteness

    fig_whiteness(S, q["injected"], q["zoom"])

    # ── 6. numbers and LaTeX rows ───────────────────────────────────────────
    import json

    mle_js = json.loads((OUT / f"mle_segment{segment}.json").read_text())
    mc_js = json.loads((OUT / f"mcmc_segment{segment}.json").read_text())
    mc_js["tau"] = tau.tolist()
    mc_js["n_independent"] = n_indep
    analysis.update(
        mle=mle_js,
        mcmc={
            k: v
            for k, v in mc_js.items()
            if k not in ("posterior_mean", "posterior_std")
        },
    )
    analysis["knots"] = [
        dict(
            name=n,
            f=float(S.knot_f[i]),
            injected=float(x0[i]),
            single=float(x_single[i] - x0[i]),
            zoom=float(x_zoom[i] - x0[i]),
            sigma_laplace=float(sig_lap[i]),
            post_mean=float(post_mean[i] - x0[i]),
            post_std=float(post_std[i]),
            pull=float((post_mean[i] - x_zoom[i]) / post_std[i]),
            xi=float(post_std[i] / sig_lap[i])
            if np.isfinite(sig_lap[i]) and sig_lap[i] > 0
            else float("nan"),
        )
        for i, n in enumerate(S.names)
    ]
    save_json(OUT / f"analysis_segment{segment}.json", analysis)

    lines = []
    lines.append(f"% --- Table: single start vs zoom scheme (segment {segment}) ---")
    s1 = mle_js["single"]
    lines.append(
        f"single start from the seed & 1 & {s1['nit']} & {s1['nfev']} & {s1['time']:.1f}\\,s & {s1['logL']:.1f} \\\\"
    )
    for w in (4, 10, 20):
        z = mle_js[f"zoom_{w}"]
        n_opt = sum(r["n_starts"] for r in z["rounds"]) + 1
        nfev = sum(r["nfev"] for r in z["rounds"]) + z["polish"]["nfev"]
        conv = "/".join(f"{r['n_converged']}" for r in z["rounds"])
        lines.append(
            f"zoom, $\\pm{w / 2:g}$ dex & {n_opt} & {conv} & {nfev} & {z['time']:.0f}\\,s & {z['logL']:.1f} \\\\"
        )
    lines.append("% --- Table: MLE vs posterior per knot ---")
    for k in analysis["knots"]:
        lines.append(
            f"{k['name'].replace('tma_', 'tm$_').replace('oms_', 'oms$_')}$ & {k['f'] * 1e3:.3g} & {k['injected']:.3f} & "
            f"{k['zoom']:+.3f} & {k['sigma_laplace']:.3f} & {k['post_mean']:+.3f} & {k['post_std']:.3f} & {k['pull']:+.2f} \\\\"
        )
    lines.append("% --- whiteness ---")
    for k, t in tests.items():
        lines.append(
            f"{k} & {t['n']} & {t['mean']:.4f} & {t['var']:.3f} & {t['ks_stat']:.4f} & {t['ks_p']:.3f} & {t['ad_stat']:.3f} & {t['ad_p']:.3f} \\\\"
        )
    lines.append("% --- band means (zoom fit) with per-band KS p ---")
    for r in per_band:
        lines.append(
            f"{r['lo']:.0e}--{r['hi']:.0e} & {r['n']} & {r['mean']:.3f} & {r['sigma']:.3f} & {r['ks_p']:.3f} \\\\"
        )
    (OUT / f"tables_segment{segment}.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("figures written to", FIG)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
