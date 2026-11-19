# Licensed under an apache style license -- see LICENSE.md
"""Likelihood mask around the nulls of the covariance."""

import numpy as np

from lisa_noise.modelled.mask import build_likelihood_mask

FREQ = np.linspace(1e-3, 0.1, 5000)


def _cov(psd, cross=None):
    """(Nf, 3, 3) covariance with the same PSD on the diagonal."""
    cov = psd[:, None, None] * np.eye(3, dtype=complex)
    if cross is not None:
        cov[:, 0, 1], cov[:, 1, 0] = cross, np.conj(cross)
    return cov


def _excluded_runs(mask):
    edges = np.flatnonzero(np.diff((~mask).astype(int), prepend=0, append=0))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def test_smooth_spectrum_is_not_masked():
    psd = 1e-40 * (FREQ / 1e-2) ** -4
    assert build_likelihood_mask(FREQ, _cov(psd)).all()
    # nor is a shallow, broad dip
    psd = psd * (1.0 - 0.9 * np.exp(-0.5 * ((np.arange(5000) - 2500) / 300.0) ** 2))
    assert build_likelihood_mask(FREQ, _cov(psd)).all()


def test_nulls_are_masked_with_the_buffer():
    psd = 1e-40 * (np.sin(np.pi * FREQ / 0.03) ** 2 + 1e-9)  # nulls at 30, 60, 90 mHz
    mask = build_likelihood_mask(FREQ, _cov(psd), n_buffer=50)
    runs = _excluded_runs(mask)
    assert len(runs) == 3
    for (a, b), f_null in zip(runs, (0.03, 0.06, 0.09)):
        centre = int(np.argmin(np.abs(FREQ - f_null)))
        assert b - a == 101 and abs((a + b - 1) // 2 - centre) <= 1


def test_depth_threshold_and_edges():
    psd = np.full(5000, 1e-40)
    psd[1000] = 1e-41  # a factor 10 down: not a null at the default depth of 100
    psd[3] = 1e-45  # a deep null next to the band edge
    mask = build_likelihood_mask(FREQ, _cov(psd), n_buffer=20)
    assert _excluded_runs(mask) == [(0, 24)]
    mask = build_likelihood_mask(FREQ, _cov(psd), n_buffer=20, min_null_depth=5.0)
    assert _excluded_runs(mask) == [(0, 24), (980, 1021)]


def test_cross_spectrum_nulls_use_their_own_depth():
    psd = np.full(5000, 1e-40)
    cross = np.full(5000, 5e-41, dtype=complex)
    cross[2000] = 2e-42  # a factor 25 down
    mask = build_likelihood_mask(FREQ, _cov(psd, cross), n_buffer=10)
    assert _excluded_runs(mask) == [(1990, 2011)]
    strict = build_likelihood_mask(
        FREQ, _cov(psd, cross), n_buffer=10, min_null_depth_cross=100.0
    )
    assert strict.all()
