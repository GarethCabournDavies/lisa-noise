import numpy as np

from MojitoProcessor.io.read import load_file
from MojitoProcessor.process.sigprocess import process_pipeline

from lisa_noise.modelled.config import processing_config
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.likelihood.likelihood import log_likelihood

# ── Load and process data ───────────────────────────────────────────────────
data_file = (
    "../mojito_data/noise_data/NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
)
data = load_file(data_file, load_days=None)
cfg = processing_config()
processed_data = process_pipeline(data, **cfg)

noise_data = processed_data["segment0"]
freq, noise_data_fft = noise_data.fft()

# Crop to science band
science_mask = (freq >= 1e-4) & (freq <= 1e-1)
freq = freq[science_mask]

# Stack FFT data into (N_f, 3) array
data_arr = np.column_stack(
    [
        noise_data_fft["X"][science_mask],
        noise_data_fft["Y"][science_mask],
        noise_data_fft["Z"][science_mask],
    ]
)

# ── Build modelled noise covariance ─────────────────────────────────────────
knots = build_knots(freq)
noise_model = TDI2NoiseModel(freq, data, knots)

# Initial parameter vector from knot seed values
tma, oms = knots["tma"], knots["oms"]
x0 = np.concatenate(
    [
        tma["log10_value"][~tma["ghost_mask"]],
        oms["log10_value"][~oms["ghost_mask"]],
    ]
)

# Build likelihood mask from initial covariance
C_init = noise_model(x0)
likelihood_mask = build_likelihood_mask(freq, C_init)


# ── Define model callable for log_likelihood ────────────────────────────────
# log_likelihood calls model(frequency_array, parameters) -> (N_f, 3, 3)
def model(frequency_array, parameters):
    """Wrap TDI2NoiseModel to match the log_likelihood interface."""
    return noise_model(parameters["spline_params"])


# ── Evaluate likelihood at initial (seed) parameters ────────────────────────
parameters = {"spline_params": x0}

ll = log_likelihood(
    freq,
    data_arr,
    parameters,
    model,
    N=noise_data.N,
    delta_t=noise_data.dt,
    mask=likelihood_mask,
)

breakpoint()

print(f"n_free params:   {len(x0)}")
print(f"freq (science):  {len(freq)} bins")
print(f"freq (masked):   {int(likelihood_mask.sum())} bins")
print(f"data shape:      {data_arr.shape}")
print(f"Log-likelihood:  {ll:.4f}")

# --- MCMC SAMPLER CONFIGURATION ----------------------------------------------

ndim = len(x0)  # Only fitted parameters
nwalkers = int(2 * ndim)  # Number of MCMC walkers
ntemps = 3  # Number of temperature levels for parallel tempering

tempering_kwargs = dict(ntemps=ntemps)

nsteps = 6000  # Number of iterations per walker
burn = 0  # Burn-in steps to discard
thin_by = 1  # Thinning factor
