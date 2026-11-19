# Licensed under an apache style license -- see LICENSE.md
"""Tests for the spectral window kernel and the taper-convolved covariance."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal.windows import tukey

from lisa_noise.modelled import window as W

DT = 1.0


def _hermitian_stack(n, rng, dynamic_range=1e3):
    """Random Hermitian positive-definite (n, 3, 3) stack, DC row zero."""
    A = rng.normal(size=(n, 3, 3)) + 1j * rng.normal(size=(n, 3, 3))
    C = A @ np.conj(np.transpose(A, (0, 2, 1))) + 3.0 * np.eye(3)[None]
    scale = np.geomspace(1.0, dynamic_range, n)
    C = C * scale[:, None, None]
    C[0] = 0.0
    return C


def _lookup_model(C_half, n, xp=np):
    """``make_model`` for a covariance tabulated on ``rfftfreq(n, DT)``."""

    def make_model(freq):
        rows = xp.asarray(C_half[np.rint(np.asarray(freq) * n * DT).astype(int)])
        return lambda _, params: params[0] * rows

    return make_model


def _brute_force(C_half, window):
    """Circular convolution on the two-sided DFT grid; rows ``0 .. n//2``."""
    n = window.size
    k = W.spectral_kernel(window)
    two = np.concatenate([C_half, np.conj(C_half[-2 + n % 2 : 0 : -1])])
    lag = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    weights = k[np.minimum(lag, n - lag)]
    return np.einsum("ij,jab->iab", weights, two)[: n // 2 + 1]


# ── kernel ───────────────────────────────────────────────────────────────────


class TestSpectralKernel:
    @pytest.mark.parametrize("n", [256, 257])
    def test_parseval_and_centre(self, n):
        w = tukey(n, 0.3)
        k = W.spectral_kernel(w)
        assert k.shape == (n // 2 + 1,)
        two_sided = k[0] + 2.0 * k[1:].sum() - (k[-1] if n % 2 == 0 else 0.0)
        assert two_sided == pytest.approx(np.mean(w**2), rel=1e-12)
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

    def test_build_window_matches_scipy_and_mojito(self):
        from scipy.signal.windows import blackmanharris, hann

        n = 1000
        np.testing.assert_allclose(W.build_window("tukey", n, 0.2), tukey(n, 0.2))
        np.testing.assert_allclose(W.build_window("TUKEY", n), tukey(n, 0.025))
        np.testing.assert_allclose(W.build_window("hann", n), hann(n))
        np.testing.assert_allclose(
            W.build_window("blackmanharris", n), blackmanharris(n)
        )
        np.testing.assert_allclose(W.build_window("rectangular", n), np.ones(n))
        from MojitoProcessor.process.sigprocess import planck_window

        np.testing.assert_allclose(
            W.build_window("planck", n, 0.1), planck_window(n, 0.1)
        )
        with pytest.raises(ValueError):
            W.build_window("no-such-window", n)


# ── where to convolve ────────────────────────────────────────────────────────


class TestPatches:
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

    def test_bins_to_convolve_widens_by_half_the_kernel(self):
        dev = np.zeros(2000)
        dev[500] = 1.0
        mask = W.bins_to_convolve(dev, 0.5, half_width=200, i_lo=100)
        assert np.array_equal(np.flatnonzero(mask), np.arange(400, 601))
        assert not W.bins_to_convolve(dev, 2.0, half_width=200, i_lo=100).any()

    def test_bins_to_convolve_doubles_the_low_frequency_end(self):
        dev = np.zeros(2000)
        dev[:10] = 1.0
        mask = W.bins_to_convolve(dev, 0.5, half_width=100, i_lo=100)
        # bins 0..9 are rfft bins 100..109; doubled in frequency: up to bin 219
        assert np.array_equal(np.flatnonzero(mask), np.arange(0, 120))

    def test_mask_to_patches(self):
        mask = np.zeros(50, dtype=bool)
        mask[[2, 3, 4, 10, 30, 31]] = True
        assert W.mask_to_patches(mask, 100) == [(2, 5), (10, 11), (30, 32)]
        assert W.mask_to_patches(np.zeros(50, dtype=bool), 100) == []
        assert W.mask_to_patches(np.ones(50, dtype=bool), 100) == [(0, 50)]
        # long runs are cut into equal parts no longer than max_len
        parts = W.mask_to_patches(np.ones(1000, dtype=bool), 300)
        assert parts[0][0] == 0 and parts[-1][1] == 1000
        assert all(a2 == b for (_, b), (a2, _) in zip(parts, parts[1:]))
        assert {b - a for a, b in parts} == {250}


# ── windowed model ───────────────────────────────────────────────────────────


class TestWindowedModel:
    @pytest.mark.parametrize("n", [1024, 1001])
    @pytest.mark.parametrize("method", ["exact", "patches"])
    def test_matches_brute_force_circular_convolution(self, n, method):
        """Whole band, so the mirrors across DC and Nyquist are exercised."""
        rng = np.random.default_rng(0)
        C = _hermitian_stack(n // 2 + 1, rng)
        w = tukey(n, 0.5)
        freq = np.fft.rfftfreq(n, DT)[1:]
        model = W.WindowedModel(
            _lookup_model(C, n), freq, w, DT, [[1.0]], method=method, patch_tol=1e-9
        )
        expected = 2.5 * _brute_force(C, w)[1:]
        out = model(freq, [2.5])
        # the guard band neglects a fraction kernel_tol = 1e-10 of the kernel
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-8 * np.abs(C).max())

    def test_hermitian_real_diagonal_and_psd(self):
        rng = np.random.default_rng(1)
        n = 2048
        C = _hermitian_stack(n // 2 + 1, rng)
        freq = np.fft.rfftfreq(n, DT)[5:900]
        model = W.WindowedModel(
            _lookup_model(C, n), freq, tukey(n, 0.5), DT, [[1.0]], method="exact"
        )
        out = model(freq, [1.0])
        assert np.array_equal(out, np.conj(np.transpose(out, (0, 2, 1))))
        assert np.all(np.diagonal(out, axis1=1, axis2=2).imag == 0)
        ev = np.linalg.eigvalsh(out)
        assert ev.min() >= -1e-12 * ev.max()

    @pytest.mark.parametrize("method", ["exact", "patches"])
    def test_rectangular_window_is_identity(self, method):
        rng = np.random.default_rng(2)
        n = 1024
        C = _hermitian_stack(n // 2 + 1, rng)
        freq = np.fft.rfftfreq(n, DT)[1:400]
        model = W.WindowedModel(
            _lookup_model(C, n), freq, np.ones(n), DT, [[1.0]], method=method
        )
        assert model.info["half_width"] == 0
        np.testing.assert_allclose(model(freq, [1.0]), C[1:400], rtol=1e-12)

    def test_wraps_any_model(self):
        """The wrapper only needs ``make_model(freq) -> model(freq, params)``, and
        matches the exact convolution away from the seed."""
        n = 4096
        full = np.fft.rfftfreq(n, DT)
        freq = full[200:1500]
        w = tukey(n, 0.2)

        def make_model(f):
            shape = np.where(f > 0, np.sin(np.pi * f / 0.17) ** 2 + 1e-6, 0.0)
            return lambda _, p: p[0] * shape[:, None, None] * (np.eye(3) + p[1])

        seed, params = np.array([1.0, 0.2]), np.array([3.0, 0.4])
        expected = _brute_force(make_model(full)(None, params), w)[200:1500]
        scale = np.abs(expected).max()
        for method in ("patches", "exact"):
            model = W.WindowedModel(make_model, freq, w, DT, [seed], method=method)
            np.testing.assert_allclose(
                model(freq, params), expected, rtol=0, atol=1e-5 * scale
            )
        # a loose tolerance leaves scaled gaps between the patches
        loose = W.WindowedModel(make_model, freq, w, DT, [seed], patch_tol=1e-2)
        assert 0 < loose.info["patch_bins"] < freq.size
        np.testing.assert_allclose(
            loose(freq, params), expected, rtol=0, atol=2e-2 * scale
        )

    def test_rejects_a_grid_that_is_not_an_rfft_slice(self):
        n = 1024
        C = _hermitian_stack(n // 2 + 1, np.random.default_rng(3))
        full = np.fft.rfftfreq(n, DT)
        for freq in (full[:100], full[10:100:2], full[10:100] * 1.001):
            with pytest.raises(ValueError):
                W.WindowedModel(_lookup_model(C, n), freq, tukey(n, 0.5), DT, [[1.0]])
        with pytest.raises(ValueError):
            W.WindowedModel(
                _lookup_model(C, n),
                full[10:100],
                tukey(n, 0.5),
                DT,
                [[1.0]],
                method="x",
            )

    def test_jax_jit_and_grad(self):
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        rng = np.random.default_rng(4)
        n = 2048
        C = _hermitian_stack(n // 2 + 1, rng)
        w = tukey(n, 0.4)
        freq = np.fft.rfftfreq(n, DT)[2:700]
        ref = W.WindowedModel(_lookup_model(C, n), freq, w, DT, [[1.0]])(freq, [1.0])

        model = W.WindowedModel(_lookup_model(C, n, jnp), freq, w, DT, [[1.0]], jnp)
        f = jax.jit(lambda scale: model(None, [scale]))
        out = np.asarray(f(1.0))
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())

        def loss(scale):
            return jnp.sum(jnp.real(jnp.diagonal(f(scale), axis1=1, axis2=2)))

        g = jax.grad(loss)(1.0)
        assert float(g) == pytest.approx(float(loss(1.0)), rel=1e-10)  # linear in scale
