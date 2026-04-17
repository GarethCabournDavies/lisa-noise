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

from lisa_noise.modelled.config import processing_config
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

# ── Configuration ───────────────────────────────────────────────────────────
SCIENCE_BAND = (1e-4, 1e-1)
PRIOR_WIDTH = 4.0           # log10 half-width for uniform priors
NWALKERS = 40        # walkers = nwalkers_per_dim * ndim
NTEMPS = 3
NSTEPS = 6000
SEED = 42
OUTPUT_FILE = "test.h5"
OVERWRITE = True  # True: delete existing backend and restart; False: resume if possible

# ── Load and process data ───────────────────────────────────────────────────
data_file = "../mojito_data/noise_data/NOISE_731d_0.25s_L1_source0_0_20251206T220508924302Z.h5"
data = load_file(data_file, load_days=None)
cfg = processing_config()
processed_data = process_pipeline(data, **cfg)

noise_data = processed_data["segment0"]
freq, noise_data_fft = noise_data.fft()

# Crop to science band
science_mask = (freq >= SCIENCE_BAND[0]) & (freq <= SCIENCE_BAND[1])
freq_sci = freq[science_mask]

# Stack FFT data into (N_f, 3) — expected by _log_likelihood_from_cov
data_arr = np.column_stack([
    noise_data_fft["X"][science_mask],
    noise_data_fft["Y"][science_mask],
    noise_data_fft["Z"][science_mask],
])

N = noise_data.N
delta_t = noise_data.dt
t0 = noise_data.t0  # observation start time for this segment

# ── Build modelled noise covariance ─────────────────────────────────────────
knots = build_knots(freq_sci)
noise_model = TDI2NoiseModel(freq_sci, data, knots, t0=t0)

# Initial parameter vector from knot seed values
tma, oms = knots["tma"], knots["oms"]
x0 = np.concatenate([
    tma["log10_value"][~tma["ghost_mask"]],
    oms["log10_value"][~oms["ghost_mask"]],
])
n_free_tma = int(np.sum(~tma["ghost_mask"]))
ndim = len(x0)

# Build likelihood mask from initial covariance (excludes PSD/CSD nulls)
C_init = noise_model(x0)
likelihood_mask = build_likelihood_mask(freq_sci, C_init)

n_masked = int(likelihood_mask.sum())
print(f"n_free params:   {ndim} ({n_free_tma} TMA + {ndim - n_free_tma} OMS)")
print(f"freq (science):  {len(freq_sci)} bins")
print(f"freq (masked):   {n_masked} bins  ({len(freq_sci) - n_masked} excluded)")


# ── Log-likelihood function for eryn ────────────────────────────────────────
# Globals are used instead of passing args through eryn so that pool.map does
# not need to pickle unpicklable objects (e.g. noise_model). With fork, workers
# inherit these from the parent before the pool is created.
_DATA_ARR: np.ndarray
_NOISE_MODEL: TDI2NoiseModel
_LIKELIHOOD_MASK: np.ndarray
_N: int
_DELTA_T: float


def log_like(params):
    """Whittle log-likelihood wrapper for the eryn sampler."""
    cov = _NOISE_MODEL(params)
    return _log_likelihood_from_cov(_DATA_ARR, cov, _N, _DELTA_T, mask=_LIKELIHOOD_MASK)


# ── Sanity check at initial parameters ──────────────────────────────────────
# Set globals before the pool is forked so workers inherit them.
_DATA_ARR = data_arr
_NOISE_MODEL = noise_model
_LIKELIHOOD_MASK = likelihood_mask
_N = N
_DELTA_T = delta_t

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
