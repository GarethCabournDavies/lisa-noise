import numpy as np

from MojitoProcessor.io.read import load_file
from MojitoProcessor.process.sigprocess import process_pipeline

from lisa_noise.modelled.config import processing_config
from lisa_noise.modelled.gen_covariance import TDI2NoiseModel, psds_from_cfg
from lisa_noise.modelled.mask import build_likelihood_mask, apply_mask
from lisa_noise.modelled.spline_knots import build_spline_knots, params_to_psds
from lisa_noise.sampler.priors import build_priors
from lisa_noise.likelihood.whittle import whittle_log_likelihood

# Read and process the data stream
data_file = "../mojito_data/noise_data/NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
data = load_file(data_file, load_days=7.0)
cfg = processing_config()
processed_data = process_pipeline(data, **cfg)

noise_data = processed_data["segment0"]

freq, noise_data_fft = noise_data.fft()

# Crop to science band
science_mask = (freq >= 1e-4) & (freq <= 1e-1)
freq = freq[science_mask]

# Build covariance model (pre-computes mixing matrix M once)
model = TDI2NoiseModel(freq, data)

# Evaluate parametric PSDs at these frequencies
S_tma, S_oms = psds_from_cfg(freq)

# Build TDI-2 XYZ covariance — shape (N_freq, 3, 3)
C_XYZ = model.gen_covariance(S_tma, S_oms)

# Boolean mask excluding PSD/CSD nulls (same length as freq)
likelihood_mask = build_likelihood_mask(freq, C_XYZ)

# Initialise spline knots and priors
spline_knots = build_spline_knots(freq)
priors, ndim = build_priors(spline_knots)

# Mask the data: science band then nulls
data_fft_science = apply_mask(noise_data_fft, science_mask)
data_fft_masked = apply_mask(data_fft_science, likelihood_mask)
freq_masked = freq[likelihood_mask]

# Stack into (3, N_freq_masked) array for the likelihood
data_fft_arr = np.array([data_fft_masked["X"], data_fft_masked["Y"], data_fft_masked["Z"]])

# ── Demonstrate a single likelihood evaluation ──────────────────────────────

# Draw one sample from the prior as a test parameter vector
params = priors.rvs(size=1).flatten()

# Reconstruct S_tma(f) and S_oms(f) from the MCMC parameter vector
S_tma_prop, S_oms_prop = params_to_psds(params, spline_knots, freq)

# Build the proposed covariance and mask it
C_prop = model.gen_covariance(S_tma_prop, S_oms_prop)
C_prop_masked = C_prop[likelihood_mask]

# Evaluate the Whittle log-likelihood
ll = whittle_log_likelihood(data_fft_arr, C_prop_masked, noise_data.N, noise_data.dt)

print(f"ndim:            {ndim}")
print(f"freq_masked:     {len(freq_masked)} bins")
print(f"data_fft shape:  {data_fft_arr.shape}")
print(f"C_prop_masked:   {C_prop_masked.shape}")
print(f"Log-likelihood:  {ll:.4f}")