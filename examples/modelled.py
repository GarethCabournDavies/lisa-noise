import numpy as np
import matplotlib.pyplot as plt

from lisa_noise.io.read import read_mojito_data, process_mojito_data
from lisa_noise.modelled.gen_covariance import TDI2NoiseModel, psds_from_cfg
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.spline_knots import build_spline_knots
from lisa_noise.sampler.priors import build_priors
# Read and process the data stream
data_file = "../mojito_data/noise_data/NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
data = read_mojito_data(data_file, load_days=7.0)
processed_data = process_mojito_data(data)

noise_data = processed_data["segment0"]

# Frequency grid: 1e-4 to 1e-1 Hz, resolution given by sampling rate of the segment
dt = noise_data.dt
N = noise_data.N
freq = np.fft.rfftfreq(N, d=dt)
science_mask = (freq >= 1e-4) & (freq <= 1e-1)
freq = freq[science_mask]

# Build covariance model (pre-computes mixing matrix M once)
model = TDI2NoiseModel(freq, data)

# Evaluate parametric PSDs at these frequencies
S_tma, S_oms = psds_from_cfg(freq)

# Build TDI-2 XYZ covariance — shape (N_freq, 3, 3)
C_XYZ = model.gen_covariance(S_tma, S_oms)

# Build two arrays: (1) frequencies in the science band, and (2) boolean mask for likelihood
science_mask, likelihood_mask = build_likelihood_mask(freq, C_XYZ)

# Initialise location of the splines
spline_knots = build_spline_knots(freq)

# Build priors for the spline knots
priors, x0, ndim = build_priors(spline_knots)


breakpoint()
