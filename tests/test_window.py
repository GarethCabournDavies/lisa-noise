# Licensed under an apache style license -- see LICENSE.md
"""Tests for the spectral window kernel and the taper-convolved covariance."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.fft import next_fast_len
from scipy.signal.windows import tukey

from lisa_noise.modelled import window as W


def _hermitian_stack(n, rng, dynamic_range=1e3):
    """Random Hermitian positive-definite (n, 3, 3) stack, DC row zero."""
    A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    C = A @ np.conj(np.transpose(A, (0, 2, 1))) + 3.0 * np.eye(3)[None]
    scale = np.geomspace(1.0, dynamic_range, n)
    C = C * scale[:, None, None]
    C[0] = 0.0
    return C


def _two_sided(cov_half, n_fft):
    """Explicit two-sided DFT-grid embedding: −f_j at index n_fft − j."""
    n_pos = cov_half.shape[0]
    two = np.zeros((n_fft,) + cov_half.shape[1:], dtype=complex)
    two[:n_pos] = cov_half
    for j in range(1, n_pos):
        two[n_fft - j] = np.conj(cov_half[j])
    return two


def _brute_circular(two, kernel_lags):
    """out[i] = Σ_j k[(i − j) mod L] two[j] for every i (slow reference)."""
    L = two.shape[0]
    out = np.zeros_like(two)
    for i in range(L):
        for j in range(L):
            out[i] += kernel_lags[(i - j) % L] * two[j]
    return out


# ── kernel ───────────────────────────────────────────────────────────────────


class TestSpectralKernel:
    @pytest.mark.parametrize("n", [256, 257])
    def test_parseval_and_centre(self, n):
        w = tukey(n, 0.3)
        k = W.spectral_kernel(w)
        assert k.shape == (n // 2 + 1,)
        assert W.kernel_sum(k, n) == pytest.approx(np.mean(w**2), rel=1e-12)
        assert k[0] == pytest.approx(np.mean(w) ** 2, rel=1e-12)

    def test_rectangular_is_delta(self):
        n = 512
        k = W.spectral_kernel(np.ones(n))
        assert k[0] == pytest.approx(1.0)
        assert np.all(k[1:] < 1e-25)
        assert W.kernel_half_width(k) == 0

    def test_half_width_monotone_in_tol(self):
        k = W.spectral_kernel(tukey(4096, 0.1))
        widths = [W.kernel_half_width(k, tol) for tol in (1e-2, 1e-4, 1e-6, 1e-8)]
        assert widths == sorted(widths)
        assert widths[0] < widths[-1]
        # the tail beyond M really is below tol
        for tol, m in zip((1e-2, 1e-4, 1e-6, 1e-8), widths):
            tail = 2.0 * k[m + 1 :].sum() / (k[0] + 2.0 * k[1:].sum())
            assert tail < tol

    def test_kernel_at_lags_even_and_periodic(self):
        n = 200
        k = W.spectral_kernel(tukey(n, 0.5))
        lags = np.array([0, 3, -3, n - 3, n + 3, -n + 3])
        vals = W.kernel_at_lags(k, n, lags)
        assert np.allclose(vals[1:], vals[1])

    def test_build_window_matches_scipy_and_mojito(self):
        n = 1000
        np.testing.assert_allclose(W.build_window("tukey", n, 0.2), tukey(n, 0.2))
        np.testing.assert_allclose(W.build_window("TUKEY", n), tukey(n, 0.025))
        np.testing.assert_allclose(W.build_window("rectangular", n), np.ones(n))
        from MojitoProcessor.process.sigprocess import planck_window

        np.testing.assert_allclose(
            W.build_window("planck", n, 0.1), planck_window(n, 0.1)
        )
        with pytest.raises(ValueError):
            W.build_window("triangle", n)


# ── convolution helpers ──────────────────────────────────────────────────────


class TestWindowedCovariance:
    @pytest.mark.parametrize("n_fft_extra", [0, 40])
    def test_matches_brute_force_circular_convolution(self, n_fft_extra):
        rng = np.random.default_rng(0)
        n_samples = 4096
        P = 40
        C = _hermitian_stack(P + 1, rng)
        k = W.spectral_kernel(tukey(n_samples, 0.3))
        n_fft = 2 * (P + 1) + n_fft_extra
        kf = W.kernel_fft(k, n_samples, n_fft)

        out = W.windowed_covariance(C, kf, n_fft, 0, P, np)

        lags = np.arange(n_fft)
        lags = np.where(lags > n_fft // 2, lags - n_fft, lags)
        k_lag = W.kernel_at_lags(k, n_samples, lags)
        ref = _brute_circular(_two_sided(C, n_fft), k_lag)[: P + 1]
        np.testing.assert_allclose(out, ref, rtol=1e-11, atol=1e-11 * np.abs(ref).max())

    def test_hermitian_real_diagonal_and_psd(self):
        rng = np.random.default_rng(1)
        n_samples, P = 2048, 60
        C = _hermitian_stack(P + 1, rng)
        k = W.spectral_kernel(tukey(n_samples, 0.5))
        n_fft = W.fft_length(P + 1, n_samples)
        out = W.windowed_covariance(
            C, W.kernel_fft(k, n_samples, n_fft), n_fft, 1, P, np
        )
        assert np.array_equal(out, np.conj(np.transpose(out, (0, 2, 1))))
        assert np.all(np.diagonal(out, axis1=1, axis2=2).imag == 0)
        ev = np.linalg.eigvalsh(out)
        assert ev.min() >= -1e-12 * ev.max()

    def test_rectangular_window_is_identity(self):
        rng = np.random.default_rng(2)
        n_samples, P = 1024, 30
        C = _hermitian_stack(P + 1, rng)
        k = W.spectral_kernel(np.ones(n_samples))
        n_fft = W.fft_length(P + 1, n_samples)
        out = W.windowed_covariance(
            C, W.kernel_fft(k, n_samples, n_fft), n_fft, 0, P, np
        )
        np.testing.assert_allclose(out, C, rtol=1e-12, atol=1e-12 * np.abs(C).max())

    def test_linear_matches_dc_anchored_away_from_dc(self):
        """An interior patch reproduces the full convolution once it is more
        than the kernel half-width from DC and from the patch edges."""
        rng = np.random.default_rng(3)
        n_samples = 8192
        k = W.spectral_kernel(tukey(n_samples, 0.1))
        M = W.kernel_half_width(k, 1e-12)
        P = 3 * M + 200
        C = _hermitian_stack(P + 1, rng, dynamic_range=10.0)
        n_fft = W.fft_length(P + 1, n_samples)
        full = W.windowed_covariance(
            C, W.kernel_fft(k, n_samples, n_fft), n_fft, 0, P, np
        )

        a, b = 2 * M, 2 * M + 100  # output range, > M above DC
        e_lo, e_hi = a - M, b + M
        n_ext = e_hi - e_lo + 1
        L = int(next_fast_len(2 * n_ext, real=False))
        patch = W.linear_windowed_covariance(
            C[e_lo : e_hi + 1], W.kernel_fft(k, n_samples, L), L, a - e_lo, b - e_lo, np
        )
        np.testing.assert_allclose(patch, full[a : b + 1], rtol=1e-9)

    def test_jax_jit_and_grad(self):
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        rng = np.random.default_rng(4)
        n_samples, P = 2048, 50
        C = _hermitian_stack(P + 1, rng)
        k = W.spectral_kernel(tukey(n_samples, 0.4))
        n_fft = W.fft_length(P + 1, n_samples)
        kf = W.kernel_fft(k, n_samples, n_fft)
        ref = W.windowed_covariance(C, kf, n_fft, 2, P, np)

        f = jax.jit(
            lambda x: W.windowed_covariance(x, jnp.asarray(kf), n_fft, 2, P, jnp)
        )
        out = np.asarray(f(jnp.asarray(C)))
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())

        def loss(scale):
            return jnp.sum(
                jnp.real(jnp.diagonal(f(scale * jnp.asarray(C)), axis1=1, axis2=2))
            )

        g = jax.grad(loss)(1.0)
        assert np.isfinite(float(g))
        assert float(g) == pytest.approx(float(loss(1.0)), rel=1e-10)  # linear in scale


# ── leakage regions ──────────────────────────────────────────────────────────


class TestLeakageRegions:
    def test_relative_deviation_normalisation(self):
        rng = np.random.default_rng(5)
        C = _hermitian_stack(10, rng)[1:]
        assert np.all(W.relative_deviation(C, C) == 0.0)
        C2 = C.copy()
        C2[3, 0, 1] += 0.5 * np.sqrt(C[3, 0, 0].real * C[3, 1, 1].real)
        dev = W.relative_deviation(C2, C)
        assert dev[3] == pytest.approx(0.5)
        assert np.all(dev[np.arange(9) != 3] == 0.0)
        # Against the local maximum the same deviation is diluted by the
        # louder neighbours (the stack grows with index).
        dev_local = W.relative_deviation(C2, C, local_max_bins=2)
        assert 0.0 < dev_local[3] < dev[3]

    def test_runs_and_merging(self):
        dev = np.zeros(50)
        dev[[2, 3, 4, 10, 30, 31]] = 1.0
        assert W.leakage_regions(dev, 0.5) == [(2, 4), (10, 10), (30, 31)]
        assert W.leakage_regions(dev, 0.5, merge_gap=8) == [(2, 10), (30, 31)]
        assert W.leakage_regions(dev, 2.0) == []
