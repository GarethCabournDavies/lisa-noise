"""Recompute the posterior spectral bands of ``mcmc_segment{k}.npz`` in double precision.

The bands written by ``run_mcmc.py`` were accumulated in single precision, which
quantises the covariance below 1e-38 Hz^-1 (the low-frequency edge and the
bottoms of the zeros). This script redraws the same number of posterior samples,
evaluates the data model and the instrument covariance in double precision and
overwrites the band arrays in place, leaving every other key untouched.

Usage: ``.venv/bin/python paper/bands.py [segment]``
"""

from __future__ import annotations

import sys
import time

import numpy as np
import jax.numpy as jnp

from common import OUT, PAIRS, SEED, setup

N_BAND_SAMPLES = 400


def main(segment: int = 0) -> None:
    path = OUT / f"mcmc_segment{segment}.npz"
    old = dict(np.load(path))
    samples, pct = old["samples"], old["percentiles"]
    S = setup(segment)
    rng = np.random.default_rng(SEED + 1)
    idx = rng.choice(
        samples.shape[0], size=min(N_BAND_SAMPLES, samples.shape[0]), replace=False
    )
    nf = S.freq.size
    diag_data = np.empty((idx.size, nf, 3))
    diag_inst = np.empty((idx.size, nf, 3))
    csd_data = np.empty((idx.size, nf, 3), dtype=complex)
    csd_inst = np.empty((idx.size, nf, 3), dtype=complex)
    t = time.perf_counter()
    for n, i in enumerate(idx):
        p = jnp.asarray(samples[i])
        Cd = np.asarray(S.model(S.freq, p))
        Ci = np.asarray(S.model.unwindowed(S.freq, p))
        diag_data[n] = np.real(np.diagonal(Cd, axis1=1, axis2=2))
        diag_inst[n] = np.real(np.diagonal(Ci, axis1=1, axis2=2))
        for m, (a, b, _) in enumerate(PAIRS):
            csd_data[n, :, m] = Cd[:, a, b]
            csd_inst[n, :, m] = Ci[:, a, b]
    print(f"bands from {idx.size} draws in {time.perf_counter() - t:.0f} s")
    old.update(
        diag_data=np.percentile(diag_data, pct, axis=0),
        diag_inst=np.percentile(diag_inst, pct, axis=0),
        csd_data_re=np.percentile(np.real(csd_data), pct, axis=0),
        csd_data_im=np.percentile(np.imag(csd_data), pct, axis=0),
        csd_inst_re=np.percentile(np.real(csd_inst), pct, axis=0),
        csd_inst_im=np.percentile(np.imag(csd_inst), pct, axis=0),
        csd_data_abs=np.percentile(np.abs(csd_data), pct, axis=0),
    )
    np.savez(path, **old)
    print("rewritten", path)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
