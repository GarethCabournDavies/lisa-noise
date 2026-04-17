"""
Diagnostic: XYZ/AET periodogram vs modelled noise covariance.

Shows for each channel:
  - One-sided PSD estimate from the data (periodogram)
  - Model PSD at seed params x0 (t0 = segment start)
  - Masked frequencies (likelihood_mask = False) shaded in red,
    with the number of masked bins annotated per null region

Run from examples/:
    uv run python plot_data_vs_model.py
"""

import numpy as np
import matplotlib.pyplot as plt

from MojitoProcessor.io.read import load_file
from MojitoProcessor.process.sigprocess import process_pipeline

from lisa_noise.modelled.config import processing_config
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask

# ── Config ───────────────────────────────────────────────────────────────────
DATA_FILE = (
    "../mojito_data/noise_data/NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
)
SCIENCE_BAND = (1e-4, 1e-1)
LOAD_DAYS = None  # short load for speed

# ── Load and process ─────────────────────────────────────────────────────────
data = load_file(DATA_FILE, load_days=LOAD_DAYS)
print("Finished loading data.")
cfg = processing_config()
processed_data = process_pipeline(data, **cfg)
print("Finished processing data.")

noise_data = processed_data["segment0"]
freq, fft_dict = noise_data.fft()
N = noise_data.N
dt = noise_data.dt
t0_seg = noise_data.t0  # epoch of segment start used in modelled.py

# One-sided PSD estimate: E[|FFT|²] = N * PSD / (2*dt)  =>  PSD_est = |FFT|² * 2*dt/N
psd_data = {ch: np.abs(fft_dict[ch]) ** 2 * (2 * dt / N) for ch in ("X", "Y", "Z")}

# AET via the standard equal-arm linear combination applied to the FFT
X_f, Y_f, Z_f = fft_dict["X"], fft_dict["Y"], fft_dict["Z"]
aet_fft = {
    "A": (Z_f - X_f) / np.sqrt(2),
    "E": (X_f - 2 * Y_f + Z_f) / np.sqrt(6),
    "T": (X_f + Y_f + Z_f) / np.sqrt(3),
}
psd_data.update({ch: np.abs(aet_fft[ch]) ** 2 * (2 * dt / N) for ch in ("A", "E", "T")})

# Science-band mask
science_mask = (freq >= SCIENCE_BAND[0]) & (freq <= SCIENCE_BAND[1])
freq_sci = freq[science_mask]

# ── Seed params and likelihood mask ─────────────────────────────────────────
knots = build_knots(freq_sci)
tma, oms = knots["tma"], knots["oms"]
x0 = np.concatenate(
    [
        tma["log10_value"][~tma["ghost_mask"]],
        oms["log10_value"][~oms["ghost_mask"]],
    ]
)

# Build a throwaway model just to get the initial covariance for the mask
noise_model_t0 = TDI2NoiseModel(freq_sci, data, knots, t0=t0_seg)
C_init = noise_model_t0(x0)
likelihood_mask = build_likelihood_mask(freq_sci, C_init)

n_masked = int(likelihood_mask.sum())
print(f"Segment t0    : {t0_seg:.6e} s")
print(f"Likelihood mask: {n_masked} / {len(freq_sci)} bins kept")

# ── Evaluate model at segment start t0 ──────────────────────────────────────
# AET mixing matrix  U  (3×3, real) — same as MojitoProcessor.to_aet()
#   A = (Z - X) / sqrt(2)
#   E = (X - 2Y + Z) / sqrt(6)
#   T = (X + Y + Z) / sqrt(3)
U_aet = np.array(
    [
        [-1 / np.sqrt(2), 0, 1 / np.sqrt(2)],
        [1 / np.sqrt(6), -2 / np.sqrt(6), 1 / np.sqrt(6)],
        [1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)],
    ]
)  # shape (3, 3)

C = noise_model_t0(x0)  # reuse already-built model, (Nf, 3, 3)
C_aet = U_aet @ C @ U_aet.T  # broadcast over frequency axis
model_psd = {
    "X": np.real(C[:, 0, 0]),
    "Y": np.real(C[:, 1, 1]),
    "Z": np.real(C[:, 2, 2]),
    "A": np.real(C_aet[:, 0, 0]),
    "E": np.real(C_aet[:, 1, 1]),
    "T": np.real(C_aet[:, 2, 2]),
}

# ── Pre-compute masked null regions and per-region bin counts ────────────────
masked = ~likelihood_mask
null_regions = []  # list of (lo_idx, hi_idx, n_bins)
if masked.any():
    edges = np.where(np.diff(np.concatenate([[False], masked, [False]])))[0]
    for lo, hi in zip(edges[::2], edges[1::2]):
        hi_clamp = min(hi, len(freq_sci) - 1)
        null_regions.append((lo, hi_clamp, hi - lo))

n_null_bins = int(masked.sum())
print(f"Null regions   : {len(null_regions)}  ({n_null_bins} bins masked)")

# ── Plot (3 rows × 2 cols: XYZ left, AET right) ──────────────────────────────
channel_pairs = [("X", "A"), ("Y", "E"), ("Z", "T")]
fig, axes = plt.subplots(3, 2, figsize=(16, 10), sharex=True)
fig.suptitle(
    f"Periodogram vs model (seed params, load_days={LOAD_DAYS})\n"
    "Red shading = masked frequencies",
    fontsize=12,
)


def _plot_channel(ax, ch):
    ax.loglog(
        freq_sci,
        psd_data[ch][science_mask],
        color="0.6",
        lw=0.5,
        alpha=0.6,
        label="data periodogram",
    )
    ax.loglog(
        freq_sci,
        model_psd[ch],
        color="tab:blue",
        lw=1.8,
        label="model (t0 = seg start)",
    )
    # Shade masked null regions and annotate bin count
    # get_xaxis_transform(): x in data coords, y in axes fraction (0=bottom)
    trans = ax.get_xaxis_transform()
    for lo, hi, n_bins in null_regions:
        ax.axvspan(freq_sci[lo], freq_sci[hi], color="red", alpha=0.25, lw=0)
        f_centre = np.sqrt(freq_sci[lo] * freq_sci[hi])
        ax.text(
            f_centre,
            0.02,
            str(n_bins),
            transform=trans,
            color="red",
            fontsize=6,
            ha="center",
            va="bottom",
            clip_on=True,
        )
    ax.set_ylabel(f"TDI-{ch} PSD [Hz$^{{-1}}$]", fontsize=10)
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xlim(SCIENCE_BAND)


for row, (xyz_ch, aet_ch) in enumerate(channel_pairs):
    _plot_channel(axes[row, 0], xyz_ch)
    _plot_channel(axes[row, 1], aet_ch)

axes[0, 0].set_title("XYZ channels", fontsize=11)
axes[0, 1].set_title("AET channels", fontsize=11)
axes[0, 0].legend(fontsize=8, loc="upper right")
axes[-1, 0].set_xlabel("Frequency [Hz]", fontsize=11)
axes[-1, 1].set_xlabel("Frequency [Hz]", fontsize=11)

plt.tight_layout()
plt.savefig("data_vs_model.png", dpi=150, bbox_inches="tight")
print("Saved data_vs_model.png")
plt.show()
