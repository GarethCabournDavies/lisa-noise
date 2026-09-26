"""Corner plots of the sampled posterior of ``run_mcmc.py`` (appendix figures).

Every axis is the departure of a knot value from the injected one, in decades
(log10 of the spectrum at the knot, in requirement units, minus the seed), so the
truth sits at zero on every panel.

- ``paper/figures/fig_corner_all.png``  all seventeen knots, cross-correlations included
- ``paper/figures/fig_corner_tm.png``   the nine test-mass knots
- ``paper/figures/fig_corner_oms.png``  the eight readout knots

Usage: ``.venv/bin/python paper/fig_corner.py [segment]``
"""

from __future__ import annotations

import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import corner  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from common import FIG, OUT, SCIENCE_BAND  # noqa: E402
from lisa_noise.modelled.knots import build_knots  # noqa: E402

plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})

LEVELS = (1 - np.exp(-0.5), 1 - np.exp(-2.0))  # 1 and 2 sigma of a 2-d Gaussian


def fmt_freq(f: float) -> str:
    return f"{f * 1e3:.2f} mHz" if f < 1e-2 else f"{f * 1e3:.0f} mHz"


def load(segment: int):
    mc = np.load(OUT / f"mcmc_segment{segment}.npz")
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    samples, x0 = mc["samples"], mle["x0"]
    knots = build_knots(mc["freq"], science_band=SCIENCE_BAND)
    f_tm = knots["tma"]["freq"][~knots["tma"]["ghost_mask"]]
    f_oms = knots["oms"]["freq"][~knots["oms"]["ghost_mask"]]
    n_tm = f_tm.size
    assert n_tm + f_oms.size == samples.shape[1]
    labels = [f"tm\n{fmt_freq(f)}" for f in f_tm] + [
        f"oms\n{fmt_freq(f)}" for f in f_oms
    ]
    return samples - x0, labels, n_tm


def make_corner(dev, labels, path, big: bool):
    # Printed at full text width (7 in): the 17-knot figure shrinks by ~0.3, the blocks by ~0.5.
    n = dev.shape[1]
    size = 1.3 * n if big else 1.6 * n
    kw = dict(
        bins=40,
        smooth=1.0,
        levels=LEVELS,
        truths=np.zeros(n),
        truth_color="C3",
        color="k",
        plot_datapoints=False,
        fill_contours=True,
        label_kwargs=dict(fontsize=17 if big else 18),
        max_n_ticks=3,
        labelpad=0.02 if big else 0.12,
    )
    if big:
        fig = corner.corner(dev, labels=labels, **kw)
        for (
            ax
        ) in fig.get_axes():  # keep the shapes, drop the tick labels: too dense to read
            ax.tick_params(labelbottom=False, labelleft=False, length=2)
    else:
        titles = [
            lab.split("\n")[1] for lab in labels
        ]  # frequency only, the block is the same
        fig = corner.corner(
            dev,
            labels=labels,
            titles=titles,
            show_titles=True,
            quantiles=(0.16, 0.5, 0.84),
            title_fmt=".2f",
            title_kwargs=dict(fontsize=16),
            **kw,
        )
        for ax in fig.get_axes():
            ax.tick_params(labelsize=13)
    fig.set_size_inches(size, size)
    fig.savefig(path)
    plt.close(fig)


def main(segment: int = 0) -> None:
    dev, labels, n_tm = load(segment)
    make_corner(dev, labels, FIG / "fig_corner_all.png", big=True)
    make_corner(dev[:, :n_tm], labels[:n_tm], FIG / "fig_corner_tm.png", big=False)
    make_corner(dev[:, n_tm:], labels[n_tm:], FIG / "fig_corner_oms.png", big=False)
    sd = dev.std(axis=0)
    print("posterior width (dex) per knot:", " ".join(f"{s:.2f}" for s in sd))
    print("figures written to", FIG)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
