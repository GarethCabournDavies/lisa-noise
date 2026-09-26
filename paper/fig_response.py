"""The conditioning in the frequency domain (Fig. preprocessing), two-column width.

Left: the power response of the zero-phase Butterworth band-pass, of the
anti-alias FIR and their product R(f) of Eq. (response), at the Level-1 rate,
with the analysis band shaded and the decimated Nyquist frequency marked.
Right: the power folded into the band by the decimation, Eq. (alias_fold),
relative to the filtered direct term, for the X channel at the injected spectra.

Sized for the full text width (20 pt here prints at about 10 pt).

Usage: ``.venv/bin/python paper/fig_response.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import FIG, SCIENCE_BAND, setup  # noqa: E402
from lisa_noise.modelled.response import (  # noqa: E402
    conditioning_response,
    decimation_response,
    filter_response,
)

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
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def main(segment: int = 0) -> None:
    S = setup(segment)
    proc = S.info["processing"]
    freq, x0 = S.freq, S.x0
    f_wide = np.geomspace(1e-5, proc["fs_in"] / 2, 4000)
    R_bw = filter_response(f_wide, proc["fs_in"], proc["filter"])
    R_fir = decimation_response(f_wide, proc["fs_in"], proc["downsample"])
    R = conditioning_response(freq, proc)
    C0 = np.asarray(S.model.unwindowed(freq, x0))
    A0 = np.asarray(S.model.conditioned(freq, x0)) - R[:, None, None] * C0
    ratio = np.real(A0[:, 0, 0]) / np.real(R * C0[:, 0, 0])
    f_nyq = proc["fs_out"] / 2

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw=dict(wspace=0.22))

    ax.loglog(f_wide, R_bw, color="C0", lw=2.5, label=r"band-pass, $|H_{\rm bw}|^{4}$")
    ax.loglog(
        f_wide, R_fir, color="C1", lw=2.5, label=r"anti-alias FIR, $|H_{\rm fir}|^{2}$"
    )
    ax.loglog(f_wide, R_bw * R_fir, color="k", lw=3.0, label=r"$R(f)$")
    ax.axvspan(*SCIENCE_BAND, color="0.92", lw=0, zorder=0, label="analysis band")
    ax.axvline(
        f_nyq, color="C3", ls=":", lw=2.0, label=f"decimated Nyquist, {f_nyq:g} Hz"
    )
    ax.set_xlim(f_wide[0], f_wide[-1])
    ax.set_ylim(1e-14, 3)
    ax.set_xlabel("f [Hz]")
    ax.set_ylabel("power response")
    ax.set_title("response of the conditioning")
    ax.legend(loc="lower left", framealpha=0.95, fontsize=14)

    bx.loglog(freq, ratio, color="C3", lw=1.5)
    bx.axhline(1.0, color="k", ls="--", lw=2.0)
    bx.set_xlim(*SCIENCE_BAND)
    bx.set_xlabel("f [Hz]")
    bx.set_ylabel(r"$A_{XX}\,/\,R\,C_{XX}$")
    bx.set_title(r"aliased power relative to the direct term, $X$")

    fig.savefig(FIG / "fig_response.png")
    plt.close(fig)
    print(
        "R at 0.03, 0.06, 0.09, 0.1 Hz:",
        [f"{np.interp(x, freq, R):.3f}" for x in (0.03, 0.06, 0.09, 0.1)],
    )
    print("written", FIG / "fig_response.png")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
