import os
from multiprocessing import get_context, cpu_count
import numpy as np

# eryn 1.2.6 uses np.in1d which was removed in NumPy 2.0; patch it back.
if not hasattr(np, "in1d"):
    np.in1d = lambda ar1, ar2, **kw: np.isin(ar1, ar2, **kw).ravel()  # type: ignore[attr-defined]

from MojitoProcessor.io.read import load_file
from MojitoProcessor.process.sigprocess import process_pipeline

from eryn.ensemble import EnsembleSampler
from eryn.prior import ProbDistContainer, uniform_dist
from eryn.backends import HDFBackend

from mojito_processing_config import processing_config
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel, ltts_at_epochs
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.likelihood.likelihood import log_likelihood

from lisa_noise.config import load_config

INSTRUMENT = load_config()["modelled"]["instrument"]

# ── Configuration ───────────────────────────────────────────────────────────
SCIENCE_BAND = (1e-4, 1e-1)
PRIOR_WIDTH = 4.0  # log10 half-width for uniform priors
NWALKERS = 40  # walkers = nwalkers_per_dim * ndim
NTEMPS = 3
NSTEPS = 6000
SEED = 42
OUTPUT_FILE = "new_test.h5"

OVERWRITE = True  # True: delete existing backend and restart; False: resume if possible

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
science_mask = (freq >= SCIENCE_BAND[0]) & (freq <= SCIENCE_BAND[1])
freq_sci = freq[science_mask]

# Stack FFT data into (N_f, 3) array
data_arr = np.column_stack(
    [
        noise_data_fft["X"][science_mask],
        noise_data_fft["Y"][science_mask],
        noise_data_fft["Z"][science_mask],
    ]
)

N = noise_data.N
delta_t = noise_data.dt
t0 = noise_data.t0  # observation start time for this segment

# ── Build modelled noise covariance ─────────────────────────────────────────
knots = build_knots(freq_sci, INSTRUMENT)
noise_model = TDI2NoiseModel(freq_sci, ltts_at_epochs(data, t0), knots)

# Initial parameter vector from knot seed values
tma, oms = knots.tma, knots.oms
x0 = np.concatenate(
    [
        tma.log10_value[~tma.ghost_mask],
        oms.log10_value[~oms.ghost_mask],
    ]
)

# Build likelihood mask from initial covariance (excludes PSD/CSD nulls)
C_init = noise_model(freq_sci, x0)
likelihood_mask = build_likelihood_mask(freq_sci, C_init)

n_masked = int(likelihood_mask.sum())
ndim = len(x0)
n_free_tma = int((~tma.ghost_mask).sum())
print(f"n_free params:   {ndim} ({n_free_tma} TMA + {ndim - n_free_tma} OMS)")
print(f"freq (science):  {len(freq_sci)} bins")
print(f"freq (masked):   {n_masked} bins  ({len(freq_sci) - n_masked} excluded)")


# ── Log-likelihood for eryn ─────────────────────────────────────────────────
# Fixed objects are set as globals before the pool is forked so that worker
# processes inherit them directly without pickling.  Only the small parameter
# array is pickled per task.
_FREQ_SCI = freq_sci
_DATA_ARR = data_arr
_NOISE_MODEL = noise_model
_N = N
_DELTA_T = delta_t
_LIKELIHOOD_MASK = likelihood_mask


def log_like(params):
    return log_likelihood(
        params, _FREQ_SCI, _DATA_ARR, _NOISE_MODEL, _N, _DELTA_T, mask=_LIKELIHOOD_MASK
    )


# ── Sanity check at initial parameters ──────────────────────────────────────
ll_init = log_like(x0)
print(f"Log-likelihood at x0: {ll_init:.4f}")


# ── Priors ──────────────────────────────────────────────────────────────────
priors_dict = {}
for i, val in enumerate(x0):
    priors_dict[i] = uniform_dist(val - PRIOR_WIDTH / 2, val + PRIOR_WIDTH / 2)
priors = ProbDistContainer(priors_dict)


# ── Sampler setup ───────────────────────────────────────────────────────────

if OVERWRITE and os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)
backend = HDFBackend(OUTPUT_FILE)

if backend.initialized:
    print("Resuming from existing backend.")
    start_params = backend.get_last_sample()
else:
    start_params = np.tile(priors.rvs(size=NWALKERS), (NTEMPS, 1, 1))

# Pool is created after globals are set so forked workers inherit them.
pool = get_context("fork").Pool(cpu_count())

ensemble = EnsembleSampler(
    NWALKERS,
    ndim,
    log_like,
    priors,
    args=[],
    pool=pool,
    backend=backend,
    tempering_kwargs=dict(ntemps=NTEMPS),
)

# ── Run ─────────────────────────────────────────────────────────────────────
print(f"\nRunning MCMC: {NWALKERS} walkers × {NSTEPS} steps × {NTEMPS} temps")
ensemble.run_mcmc(start_params, NSTEPS, burn=0, progress=True)
pool.close()
pool.join()
print("Done.")
