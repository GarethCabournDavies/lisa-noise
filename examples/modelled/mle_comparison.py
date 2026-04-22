"""
MLE vs MCMC comparison for LISA noise knot estimation.

Runs L-BFGS-B optimisation (MLE) on the same segment used by modelled.py
and, if a finished MCMC backend exists, overlays the posterior median and
90% credible interval for direct comparison.

Usage
-----
    cd examples/modelled
    python mle_comparison.py

Outputs
-------
- Console: MLE timing, convergence status, parameter comparison table
- mle_comparison.png: PSD curves (X, Y, Z channels) comparing MLE vs MCMC
"""

import os
import sys
import time
import numpy as np
import scipy.optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Make sure the examples/ dir is on the path for mojito_processing_config ─
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# eryn 1.2.6 uses np.in1d which was removed in NumPy 2.0; patch it back.
if not hasattr(np, "in1d"):
    np.in1d = lambda ar1, ar2, **kw: np.isin(ar1, ar2, **kw).ravel()  # type: ignore[attr-defined]

from MojitoProcessor.io.read import load_file
from MojitoProcessor.process.sigprocess import process_pipeline

from mojito_processing_config import processing_config
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.optimize import build_bounds, find_mle, compute_fisher
from lisa_noise.likelihood.likelihood import log_likelihood

# ── Configuration ────────────────────────────────────────────────────────────
SCIENCE_BAND = (1e-4, 1e-1)
PRIOR_WIDTH = 4.0
MCMC_BACKEND = "new_test.h5"   # set to None to skip MCMC comparison
MCMC_TAIL_FRAC = 0.5           # fraction of chain used for posterior stats
OUTPUT_PLOT = "mle_comparison.png"

# ── Load and process data ────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
data_file = os.path.join(
    _REPO_ROOT, "mojito_data", "noise_data",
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

data_arr = np.column_stack([
    noise_data_fft["X"][science_mask],
    noise_data_fft["Y"][science_mask],
    noise_data_fft["Z"][science_mask],
])

N = noise_data.N
delta_t = noise_data.dt
t0 = noise_data.t0

# ── Build noise model and knots ──────────────────────────────────────────────
knots = build_knots(freq_sci)
noise_model = TDI2NoiseModel(freq_sci, data, knots, t0=t0)

tma, oms = knots["tma"], knots["oms"]
x0_seed = np.concatenate([
    tma["log10_value"][~tma["ghost_mask"]],
    oms["log10_value"][~oms["ghost_mask"]],
])
n_free_tma = int((~tma["ghost_mask"]).sum())
ndim = len(x0_seed)
print(f"Free parameters: {ndim}  ({n_free_tma} TMA + {ndim - n_free_tma} OMS)")

# ── Likelihood mask ──────────────────────────────────────────────────────────
C_init = noise_model(freq_sci, x0_seed)
likelihood_mask = build_likelihood_mask(freq_sci, C_init)
n_masked = int(likelihood_mask.sum())
print(f"Frequency bins: {len(freq_sci)} total, {n_masked} active ({len(freq_sci) - n_masked} masked)")

# Scalar likelihood closure (numpy; JAX grad applied inside find_mle)
def logl(params):
    return log_likelihood(
        params, freq_sci, data_arr, noise_model, N, delta_t,
        mask=likelihood_mask,
    )

ll_seed = logl(x0_seed)
print(f"Log-likelihood at seed: {ll_seed:.4f}\n")

# ── MLE optimisation ─────────────────────────────────────────────────────────
print("Running MLE optimisation (L-BFGS-B + JAX gradients)…")
bounds, x0 = build_bounds(
    knots,
    prior_width_dominant=PRIOR_WIDTH,
    prior_width_subdominant=PRIOR_WIDTH,
)

t_start = time.perf_counter()
result = find_mle(logl, x0, bounds, verbose=False)
t_mle = time.perf_counter() - t_start

x_mle = result.x
ll_mle = logl(x_mle)

print(f"MLE converged: {result.success}  ({result.nit} iterations, {t_mle:.1f} s)")
print(f"Log-likelihood at MLE: {ll_mle:.4f}  (seed: {ll_seed:.4f}, Δ={ll_mle - ll_seed:.4f})")
if not result.success:
    print(f"  Optimiser message: {result.message}")

# ── Load MCMC results (if available) ────────────────────────────────────────
has_mcmc = False
x_mcmc_median = x_mcmc_lo = x_mcmc_hi = None
flat_tail = None
n_samples = 0
ll_mcmc = None

if MCMC_BACKEND is not None and os.path.exists(MCMC_BACKEND):
    try:
        from eryn.backends import HDFBackend  # noqa: PLC0415
        reader = HDFBackend(MCMC_BACKEND, read_only=True)
        chain = reader.get_chain()["model_0"]  # (nsteps, ntemps, nwalkers, ndim)
        chain_cold = chain[:, 0, :, :]         # coldest temperature, shape (nsteps, nwalkers, ndim)

        n_tail = max(1, int(chain_cold.shape[0] * MCMC_TAIL_FRAC))
        flat_tail = chain_cold[-n_tail:].reshape(-1, ndim)

        x_mcmc_median = np.median(flat_tail, axis=0)
        x_mcmc_lo = np.percentile(flat_tail, 5, axis=0)
        x_mcmc_hi = np.percentile(flat_tail, 95, axis=0)
        ll_mcmc = logl(x_mcmc_median)

        n_samples = flat_tail.shape[0]
        has_mcmc = True
        print(f"\nMCMC backend loaded: {n_samples} samples (last {MCMC_TAIL_FRAC:.0%} of chain)")
        print(f"Log-likelihood at MCMC median: {ll_mcmc:.4f}")
    except (OSError, KeyError, ValueError) as e:
        print(f"\nCould not load MCMC backend: {e}")
else:
    print(f"\nNo MCMC backend found at '{MCMC_BACKEND}' — showing MLE only.")

# ── Parameter comparison table ───────────────────────────────────────────────
print("\nParameter comparison (log₁₀ PSD values):")
labels = (
    [f"TMA[{i}]" for i in range(n_free_tma)]
    + [f"OMS[{i}]" for i in range(ndim - n_free_tma)]
)

header = f"{'Param':>8}  {'Seed':>10}  {'MLE':>10}  {'±σ_Fisher':>10}"
if has_mcmc:
    header += f"  {'MCMC med':>10}  {'5–95%':>14}"
print(header)
print("-" * len(header))

for i, label in enumerate(labels):
    row = (
        f"{label:>8}  {x0_seed[i]:>10.4f}  {x_mle[i]:>10.4f}  "
    )
    if has_mcmc:
        w = x_mcmc_hi[i] - x_mcmc_lo[i]
        row += f"  {x_mcmc_median[i]:>10.4f}  [{x_mcmc_lo[i]:.3f}, {x_mcmc_hi[i]:.3f}]"
    print(row)

# ── Evaluate PSD curves ──────────────────────────────────────────────────────
C_mle = noise_model(freq_sci, x_mle)   # (Nf, 3, 3)
psd_mle = np.real(np.diagonal(C_mle, axis1=1, axis2=2))  # (Nf, 3) auto-PSDs

if has_mcmc:
    C_mcmc_med = noise_model(freq_sci, x_mcmc_median)
    psd_mcmc_med = np.real(np.diagonal(C_mcmc_med, axis1=1, axis2=2))

    # Sample PSD credible intervals from the posterior tail
    n_plot_samples = min(200, n_samples)
    idx = np.random.default_rng(0).choice(n_samples, n_plot_samples, replace=False)
    psd_samples = np.stack([
        np.real(np.diagonal(noise_model(freq_sci, flat_tail[j]), axis1=1, axis2=2))
        for j in idx
    ])  # (n_plot_samples, Nf, 3)
    psd_lo = np.percentile(psd_samples, 5, axis=0)
    psd_hi = np.percentile(psd_samples, 95, axis=0)

# ── Plot ─────────────────────────────────────────────────────────────────────
channels = ["X", "Y", "Z"]
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
fig.suptitle("LISA noise PSD: MLE vs MCMC comparison", fontsize=13)

delta_f = freq_sci[1] - freq_sci[0]
for ch_idx, (ax, ch) in enumerate(zip(axes, channels)):
    # Raw periodogram
    periodogram = (2.0 / (N * delta_t)) * np.abs(data_arr[:, ch_idx]) ** 2
    ax.loglog(freq_sci, periodogram, color="lightgrey", lw=0.5, label="Periodogram")

    # MLE curve
    ax.loglog(freq_sci, psd_mle[:, ch_idx], color="C0", lw=1.8, label="MLE")

    # Fisher ±1σ band around MLE
    if has_mcmc:
        # MCMC 90% CI
        ax.fill_between(
            freq_sci, psd_lo[:, ch_idx], psd_hi[:, ch_idx],
            color="C1", alpha=0.25, label="MCMC 5–95%",
        )
        ax.loglog(freq_sci, psd_mcmc_med[:, ch_idx], color="C1", lw=1.8,
                  ls="--", label="MCMC median")

    ax.set_ylabel(f"PSD {ch} [1/Hz]")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, which="both", ls=":", alpha=0.4)

axes[-1].set_xlabel("Frequency [Hz]")
fig.tight_layout()
fig.savefig(OUTPUT_PLOT, dpi=150)
print(f"\nPlot saved to {OUTPUT_PLOT}")

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n── Summary ─────────────────────────────────────────────────────────")
print(f"MLE wall time:   {t_mle:.2f} s  ({result.nit} iterations)")
print(f"MLE log-like:    {ll_mle:.4f}")
if has_mcmc:
    print(f"MCMC log-like:   {ll_mcmc:.4f}  (Δ = {ll_mle - ll_mcmc:.4f})")
    diff = np.abs(x_mle - x_mcmc_median)
    print(f"Max |MLE − MCMC median|: {diff.max():.4f} log₁₀  (param {np.argmax(diff)})")
    print(f"Mean |MLE − MCMC median|: {diff.mean():.4f} log₁₀")
print("────────────────────────────────────────────────────────────────────")
