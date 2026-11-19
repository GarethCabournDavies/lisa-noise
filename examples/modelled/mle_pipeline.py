"""
MLE pipeline for LISA noise knot estimation.

Runs L-BFGS-B optimisation (MLE) on a data segment and writes the results
to an HDF5 file that can be used directly by downstream analyses.

Usage
-----
    cd examples/modelled
    python mle_comparison.py

Outputs
-------
- Console: timing, convergence status, parameter table
- <OUTPUT_FILE>: HDF5 with MLE params, knot frequencies, and run metadata
"""

import os
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

# ── Make sure the examples/ dir is on the path for mojito_processing_config ─
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# eryn 1.2.6 uses np.in1d which was removed in NumPy 2.0; patch it back.
if not hasattr(np, "in1d"):
    np.in1d = lambda ar1, ar2, **kw: np.isin(ar1, ar2, **kw).ravel()  # type: ignore[attr-defined]

from MojitoProcessor.io.read import load_file  # noqa: E402
from MojitoProcessor.process.sigprocess import process_pipeline  # noqa: E402

from mojito_processing_config import processing_config  # noqa: E402
from lisa_noise.modelled.compute_covariance import (  # noqa: E402
    TDI2NoiseModel,
    ltts_at_epochs,
)
from lisa_noise.modelled.knots import build_knots  # noqa: E402
from lisa_noise.modelled.mask import build_likelihood_mask  # noqa: E402
from lisa_noise.sampler.mle import find_mle_zoom  # noqa: E402
from lisa_noise.modelled.prior import build_bounds  # noqa: E402 # noqa: E402
from lisa_noise.likelihood.likelihood import log_likelihood  # noqa: E402
from lisa_noise.io.write import write_mle  # noqa: E402
from lisa_noise.spline import eval_spline_from_basis  # noqa: E402
from scipy.constants import c as SPEED_OF_LIGHT  # noqa: E402

# ── Configuration ────────────────────────────────────────────────────────────
SCIENCE_BAND = (1e-4, 1e-1)
PRIOR_WIDTH = 20.0
OUTPUT_FILE = "mle_segment0.h5"

# ── Load and process data ────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
data_file = os.path.join(
    _REPO_ROOT,
    "mojito_data",
    "noise_data",
    "NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5",
)
print("Loading data…")
data = load_file(data_file, load_days=None)
cfg = processing_config()
processed_data = process_pipeline(data, **cfg)

noise_data = processed_data["segment0"]
freq, noise_data_fft = noise_data.fft()

science_mask = (freq >= SCIENCE_BAND[0]) & (freq <= SCIENCE_BAND[1])
freq_sci = freq[science_mask]

data_arr = np.column_stack(
    [
        noise_data_fft["X"][science_mask],
        noise_data_fft["Y"][science_mask],
        noise_data_fft["Z"][science_mask],
    ]
)

N = noise_data.N
delta_t = noise_data.dt
t0 = noise_data.t0

# ── Build noise model and knots ──────────────────────────────────────────────
knots = build_knots(freq_sci)
noise_model = TDI2NoiseModel(freq_sci, ltts_at_epochs(data, t0), knots, xp=jnp)

tma, oms = knots["tma"], knots["oms"]
x0_seed = np.concatenate(
    [
        tma["log10_value"][~tma["ghost_mask"]],
        oms["log10_value"][~oms["ghost_mask"]],
    ]
)
n_free_tma = int((~tma["ghost_mask"]).sum())
ndim = len(x0_seed)
print(f"Free parameters: {ndim}  ({n_free_tma} TMA + {ndim - n_free_tma} OMS)")

# ── Likelihood mask ──────────────────────────────────────────────────────────
# Build mask with numpy arrays (scipy internals); model accepts plain arrays
C_init = np.asarray(noise_model(freq_sci, x0_seed))
likelihood_mask = build_likelihood_mask(freq_sci, C_init)
n_masked = int(likelihood_mask.sum())
print(
    f"Frequency bins: {len(freq_sci)} total, {n_masked} active ({len(freq_sci) - n_masked} masked)"
)

# Pre-convert to JAX arrays for the hot loop
data_jax = jnp.asarray(data_arr)
mask_jax = jnp.asarray(likelihood_mask)
freq_jax = jnp.asarray(freq_sci)


@jax.jit
def logl(params):
    return log_likelihood(
        params,
        freq_jax,
        data_jax,
        noise_model,
        N,
        delta_t,
        mask=mask_jax,
        xp=jnp,
    )


ll_seed = float(logl(jnp.asarray(x0_seed)))
print(f"Log-likelihood at seed: {ll_seed:.4f}\n")

# ── Bounds + random prior draw ────────────────────────────────────────────────
bounds, x0_parametric = build_bounds(
    knots,
    prior_width_dominant=PRIOR_WIDTH,
    prior_width_subdominant=PRIOR_WIDTH,
)
lb, ub = bounds
rng = np.random.default_rng()
x_draw = rng.uniform(lb, ub)

# ── Shared spline infrastructure ──────────────────────────────────────────────
CENTRAL_FREQ = data["metadata"]["laser_frequency"]
ghost_tma = tma["ghost_mask"]
ghost_oms = oms["ghost_mask"]

tma_vals_parametric = tma["log10_value"].copy()
oms_vals_parametric = oms["log10_value"].copy()

tma_vals_draw = tma["log10_value"].copy()
tma_vals_draw[~ghost_tma] = x_draw[:n_free_tma]
oms_vals_draw = oms["log10_value"].copy()
oms_vals_draw[~ghost_oms] = x_draw[n_free_tma:]

B_free_tma = np.asarray(noise_model._B_free_tma)
b_ghost_tma = np.asarray(noise_model._b_ghost_tma)
B_free_oms = np.asarray(noise_model._B_free_oms)
b_ghost_oms = np.asarray(noise_model._b_ghost_oms)

log10_tma_param = eval_spline_from_basis(
    B_free_tma, b_ghost_tma, tma_vals_parametric[~ghost_tma]
)
log10_oms_param = eval_spline_from_basis(
    B_free_oms, b_ghost_oms, oms_vals_parametric[~ghost_oms]
)
log10_tma_draw = eval_spline_from_basis(
    B_free_tma, b_ghost_tma, tma_vals_draw[~ghost_tma]
)
log10_oms_draw = eval_spline_from_basis(
    B_free_oms, b_ghost_oms, oms_vals_draw[~ghost_oms]
)

omega_sci = 2 * np.pi * freq_sci
tma_conv = 1.0 / (omega_sci**2 * SPEED_OF_LIGHT**2)
oms_conv = (omega_sci / SPEED_OF_LIGHT) ** 2

S_tma_param = 10**log10_tma_param * tma_conv
S_oms_param = 10**log10_oms_param * oms_conv
S_tma_draw = 10**log10_tma_draw * tma_conv
S_oms_draw = 10**log10_oms_draw * oms_conv

omega_tma_knots = 2 * np.pi * tma["freq"]
omega_oms_knots = 2 * np.pi * oms["freq"]
S_tma_knots_param = 10**tma_vals_parametric / (omega_tma_knots**2 * SPEED_OF_LIGHT**2)
S_oms_knots_param = 10**oms_vals_parametric * (omega_oms_knots / SPEED_OF_LIGHT) ** 2
S_tma_knots_draw = 10**tma_vals_draw / (omega_tma_knots**2 * SPEED_OF_LIGHT**2)
S_oms_knots_draw = 10**oms_vals_draw * (omega_oms_knots / SPEED_OF_LIGHT) ** 2

# ── Plot 1: TMA and OMS spline PSDs — parametric seed vs prior draw ───────────
fig1, (ax_tma, ax_oms) = plt.subplots(1, 2, figsize=(13, 5))
fig1.suptitle("TMA and OMS spline PSDs: parametric seed vs prior draw", fontsize=12)

ax_tma.loglog(freq_sci, S_tma_param, color="C0", lw=2.0, label="Parametric seed")
ax_tma.loglog(freq_sci, S_tma_draw, color="C1", lw=2.0, ls="--", label="Prior draw")
ax_tma.scatter(
    tma["freq"][~ghost_tma], S_tma_knots_param[~ghost_tma], color="C0", s=40, zorder=5
)
ax_tma.scatter(
    tma["freq"][~ghost_tma],
    S_tma_knots_draw[~ghost_tma],
    color="C1",
    s=40,
    zorder=5,
    marker="D",
)
ax_tma.scatter(
    tma["freq"][ghost_tma],
    S_tma_knots_param[ghost_tma],
    color="C0",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (seed)",
)
ax_tma.scatter(
    tma["freq"][ghost_tma],
    S_tma_knots_draw[ghost_tma],
    color="C1",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (draw)",
)
ax_tma.set_xlabel("Frequency [Hz]")
ax_tma.set_ylabel(r"$S_\mathrm{TMA}$ [Hz$^2$ / Hz]")
ax_tma.set_title("Test-mass acceleration (TMA)")
ax_tma.set_xlim(SCIENCE_BAND[0] * 0.5, SCIENCE_BAND[1] * 2)
ax_tma.grid(True, which="both", alpha=0.3)
ax_tma.legend(fontsize=8)

ax_oms.loglog(freq_sci, S_oms_param, color="C0", lw=2.0, label="Parametric seed")
ax_oms.loglog(freq_sci, S_oms_draw, color="C1", lw=2.0, ls="--", label="Prior draw")
ax_oms.scatter(
    oms["freq"][~ghost_oms], S_oms_knots_param[~ghost_oms], color="C0", s=40, zorder=5
)
ax_oms.scatter(
    oms["freq"][~ghost_oms],
    S_oms_knots_draw[~ghost_oms],
    color="C1",
    s=40,
    zorder=5,
    marker="D",
)
ax_oms.scatter(
    oms["freq"][ghost_oms],
    S_oms_knots_param[ghost_oms],
    color="C0",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (seed)",
)
ax_oms.scatter(
    oms["freq"][ghost_oms],
    S_oms_knots_draw[ghost_oms],
    color="C1",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (draw)",
)
ax_oms.set_xlabel("Frequency [Hz]")
ax_oms.set_ylabel(r"$S_\mathrm{OMS}$ [Hz$^2$ / Hz]")
ax_oms.set_title("Optical metrology system (OMS)")
ax_oms.set_xlim(SCIENCE_BAND[0] * 0.5, SCIENCE_BAND[1] * 2)
ax_oms.grid(True, which="both", alpha=0.3)
ax_oms.legend(fontsize=8)

fig1.tight_layout()
_spline_prior_path = os.path.join(_SCRIPT_DIR, "spline_psds_prior.png")
fig1.savefig(_spline_prior_path, dpi=150, bbox_inches="tight")
plt.close(fig1)
print(f"Saved {_spline_prior_path}")

# ── MLE optimisation ─────────────────────────────────────────────────────────
print("Running MLE optimisation (L-BFGS-B + JAX gradients)…")

t_start = time.perf_counter()
result = find_mle_zoom(
    logl, bounds, n_rounds=3, n_starts=100, zoom_factor=0.5, top_k=3, tol=1e-12
)
t_mle = time.perf_counter() - t_start

x_mle = result.x
ll_mle = float(logl(jnp.asarray(x_mle)))

print(f"MLE converged: {result.converged}  ({result.nit} iterations, {t_mle:.1f} s)")
print(
    f"Log-likelihood at MLE: {ll_mle:.4f}  (seed: {ll_seed:.4f}, Δ={ll_mle - ll_seed:.4f})"
)

# ── Parameter table ──────────────────────────────────────────────────────────
print("\nParameter estimates (log₁₀ PSD values):")
labels = [f"TMA[{i}]" for i in range(n_free_tma)] + [
    f"OMS[{i}]" for i in range(ndim - n_free_tma)
]

header = f"{'Param':>8}  {'MLE':>10}"
print(header)
print("-" * len(header))
for i, label in enumerate(labels):
    print(f"{label:>8}  {x_mle[i]:>10.4f}")

# ── Write to file ─────────────────────────────────────────────────────────────
_output_path = os.path.join(_SCRIPT_DIR, OUTPUT_FILE)
write_mle(
    _output_path,
    x_mle,
    knots,
    converged=result.converged,
    n_iter=result.nit,
    segment="segment0",
    science_band=SCIENCE_BAND,
)
print(f"\nResults written to {_output_path}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n── Summary ─────────────────────────────────────────────────────────")
print(f"MLE wall time:  {t_mle:.2f} s  ({result.nit} iterations)")
print(f"MLE log-like:   {ll_mle:.4f}")
print("────────────────────────────────────────────────────────────────────")

# ── Plot 2: TMA and OMS spline PSDs — parametric seed vs MLE ─────────────────
tma_vals_mle = tma["log10_value"].copy()
tma_vals_mle[~ghost_tma] = x_mle[:n_free_tma]
oms_vals_mle = oms["log10_value"].copy()
oms_vals_mle[~ghost_oms] = x_mle[n_free_tma:]

log10_tma_mle = eval_spline_from_basis(
    B_free_tma, b_ghost_tma, tma_vals_mle[~ghost_tma]
)
log10_oms_mle = eval_spline_from_basis(
    B_free_oms, b_ghost_oms, oms_vals_mle[~ghost_oms]
)

S_tma_mle = 10**log10_tma_mle * tma_conv
S_oms_mle = 10**log10_oms_mle * oms_conv

S_tma_knots_mle = 10**tma_vals_mle / (omega_tma_knots**2 * SPEED_OF_LIGHT**2)
S_oms_knots_mle = 10**oms_vals_mle * (omega_oms_knots / SPEED_OF_LIGHT) ** 2

fig2, (ax_tma2, ax_oms2) = plt.subplots(1, 2, figsize=(13, 5))
fig2.suptitle("TMA and OMS spline PSDs: parametric seed vs MLE", fontsize=12)

ax_tma2.loglog(freq_sci, S_tma_param, color="C0", lw=2.0, label="Parametric seed")
ax_tma2.loglog(freq_sci, S_tma_mle, color="C1", lw=2.0, ls="--", label="MLE")
ax_tma2.scatter(
    tma["freq"][~ghost_tma], S_tma_knots_param[~ghost_tma], color="C0", s=40, zorder=5
)
ax_tma2.scatter(
    tma["freq"][~ghost_tma],
    S_tma_knots_mle[~ghost_tma],
    color="C1",
    s=40,
    zorder=5,
    marker="D",
)
ax_tma2.scatter(
    tma["freq"][ghost_tma],
    S_tma_knots_param[ghost_tma],
    color="C0",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (seed)",
)
ax_tma2.scatter(
    tma["freq"][ghost_tma],
    S_tma_knots_mle[ghost_tma],
    color="C1",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (MLE)",
)
ax_tma2.set_xlabel("Frequency [Hz]")
ax_tma2.set_ylabel(r"$S_\mathrm{TMA}$ [Hz$^2$ / Hz]")
ax_tma2.set_title("Test-mass acceleration (TMA)")
ax_tma2.set_xlim(SCIENCE_BAND[0] * 0.5, SCIENCE_BAND[1] * 2)
ax_tma2.grid(True, which="both", alpha=0.3)
ax_tma2.legend(fontsize=8)

ax_oms2.loglog(freq_sci, S_oms_param, color="C0", lw=2.0, label="Parametric seed")
ax_oms2.loglog(freq_sci, S_oms_mle, color="C1", lw=2.0, ls="--", label="MLE")
ax_oms2.scatter(
    oms["freq"][~ghost_oms], S_oms_knots_param[~ghost_oms], color="C0", s=40, zorder=5
)
ax_oms2.scatter(
    oms["freq"][~ghost_oms],
    S_oms_knots_mle[~ghost_oms],
    color="C1",
    s=40,
    zorder=5,
    marker="D",
)
ax_oms2.scatter(
    oms["freq"][ghost_oms],
    S_oms_knots_param[ghost_oms],
    color="C0",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (seed)",
)
ax_oms2.scatter(
    oms["freq"][ghost_oms],
    S_oms_knots_mle[ghost_oms],
    color="C1",
    s=80,
    zorder=6,
    marker="x",
    linewidths=2,
    label="Ghost knots (MLE)",
)
ax_oms2.set_xlabel("Frequency [Hz]")
ax_oms2.set_ylabel(r"$S_\mathrm{OMS}$ [Hz$^2$ / Hz]")
ax_oms2.set_title("Optical metrology system (OMS)")
ax_oms2.set_xlim(SCIENCE_BAND[0] * 0.5, SCIENCE_BAND[1] * 2)
ax_oms2.grid(True, which="both", alpha=0.3)
ax_oms2.legend(fontsize=8)

fig2.tight_layout()
_spline_mle_path = os.path.join(_SCRIPT_DIR, "spline_psds_mle.png")
fig2.savefig(_spline_mle_path, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"Saved {_spline_mle_path}")

# ── Plot 3: TDI-2 noise curves — parametric seed vs MLE ──────────────────────
channels = ["X", "Y", "Z"]
C_parametric = np.asarray(noise_model(freq_sci, x0_seed))
C_mle = np.asarray(noise_model(freq_sci, x_mle))

psd_fac = 2.0 * delta_t / N
periodogram = np.abs(data_arr) ** 2 * psd_fac  # (Nf, 3)

fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
fig.suptitle("TDI-2 noise curves: parametric seed vs MLE", fontsize=12)

for ch_idx, (ax, ch) in enumerate(zip(axes, channels)):
    ax.loglog(
        freq_sci, periodogram[:, ch_idx], color="0.75", lw=0.5, label="Periodogram"
    )
    ax.loglog(
        freq_sci,
        np.real(C_parametric[:, ch_idx, ch_idx]),
        color="C0",
        lw=1.8,
        label="Parametric seed",
    )
    ax.loglog(
        freq_sci,
        np.real(C_mle[:, ch_idx, ch_idx]),
        color="C1",
        lw=1.8,
        ls="--",
        label="MLE",
    )
    ax.set_ylabel(f"TDI-{ch} PSD [Hz$^{{-1}}$]")
    ax.set_xlim(SCIENCE_BAND)
    ax.grid(True, which="both", alpha=0.3)
    if ch_idx == 0:
        ax.legend(fontsize=9, loc="upper right")

axes[-1].set_xlabel("Frequency [Hz]")
fig.tight_layout()
_tdi_path = os.path.join(_SCRIPT_DIR, "tdi_noise_curves.png")
fig.savefig(_tdi_path, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {_tdi_path}")
