import pytest
import numpy as np

from lisa_noise.modelled.knots import build_knots, psds_from_cfg


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def freq():
    return np.geomspace(1e-5, 1.0, 500)


@pytest.fixture
def science_freq():
    return np.geomspace(1e-4, 1e-1, 200)


@pytest.fixture
def knots_dict(freq):
    return build_knots(freq)


@pytest.fixture
def mock_data():
    """Minimal data dict matching read_mojito_data structure."""
    t = np.linspace(0.0, 100.0, 10)
    ltt_val = 8.3  # seconds — approximate LISA light travel time
    return {
        "t_tdi": np.array([0.0]),
        "ltt_times": t,
        "ltts": {
            key: np.full_like(t, ltt_val)
            for key in ["12", "23", "31", "13", "32", "21"]
        },
    }


# ── psds_from_cfg ─────────────────────────────────────────────────────────────


class TestPsdsFromCfg:
    def test_output_shapes(self, science_freq):
        S_tma, S_oms = psds_from_cfg(science_freq)
        assert S_tma.shape == science_freq.shape
        assert S_oms.shape == science_freq.shape

    def test_values_positive(self, science_freq):
        S_tma, S_oms = psds_from_cfg(science_freq)
        assert np.all(S_tma > 0)
        assert np.all(S_oms > 0)

    def test_cfg_override(self, science_freq):
        S_tma_default, _ = psds_from_cfg(science_freq)
        S_tma_loud, _ = psds_from_cfg(science_freq, {"testmass_asds": 1e-14})
        assert np.all(S_tma_loud > S_tma_default)


# ── build_knots ───────────────────────────────────────────────────────────────


class TestBuildKnots:
    def test_output_keys(self, knots_dict):
        assert set(knots_dict.keys()) == {"tma", "oms"}
        for key in ("tma", "oms"):
            assert set(knots_dict[key].keys()) == {"freq", "log10_value", "ghost_mask"}

    def test_shapes_consistent(self, knots_dict):
        for key in ("tma", "oms"):
            d = knots_dict[key]
            n = len(d["freq"])
            assert d["log10_value"].shape == (n,)
            assert d["ghost_mask"].shape == (n,)

    def test_ghost_knots_exist(self, knots_dict):
        for key in ("tma", "oms"):
            assert knots_dict[key]["ghost_mask"].any(), f"{key}: no ghost knots found"

    def test_free_knots_exist(self, knots_dict):
        for key in ("tma", "oms"):
            assert (~knots_dict[key]["ghost_mask"]).any(), f"{key}: no free knots found"

    def test_ghost_knots_outside_science_band(self, knots_dict):
        f_lo, f_hi = 1e-4, 1e-1
        for key in ("tma", "oms"):
            d = knots_dict[key]
            ghost_freqs = d["freq"][d["ghost_mask"]]
            assert np.all((ghost_freqs < f_lo) | (ghost_freqs > f_hi))

    def test_n_oms_knots(self, freq):
        knots_dict = build_knots(freq, n_oms_knots=5)
        # 5 free OMS knots + 2 ghost = 7 total
        assert len(knots_dict["oms"]["freq"]) == 7


# ── XYZNoiseModel ─────────────────────────────────────────────────────────────


class TestTDI2NoiseModel:
    @pytest.fixture
    def model(self, science_freq, knots_dict, mock_data):
        from lisa_noise.modelled.compute_covariance import TDI2NoiseModel

        return TDI2NoiseModel(science_freq, mock_data, knots_dict)

    @pytest.fixture
    def x0(self, knots_dict):
        """Initial parameter vector from knot values."""
        tma, oms = knots_dict["tma"], knots_dict["oms"]
        return np.concatenate(
            [
                tma["log10_value"][~tma["ghost_mask"]],
                oms["log10_value"][~oms["ghost_mask"]],
            ]
        )

    def test_output_shape(self, model, x0, science_freq):
        C = model(science_freq, x0)
        assert C.shape == (len(science_freq), 3, 3)

    def test_output_hermitian(self, model, x0, science_freq):
        C = model(science_freq, x0)
        assert np.allclose(C, np.conj(np.transpose(C, (0, 2, 1))), atol=1e-10)

    def test_diagonal_real_positive(self, model, x0, science_freq):
        C = model(science_freq, x0)
        diag = np.diagonal(C, axis1=1, axis2=2)  # (Nf, 3)
        assert np.allclose(diag.imag, 0, atol=1e-10)
        assert np.all(diag.real > 0)

    def test_larger_params_give_larger_psds(self, model, x0, science_freq):
        C_low = model(science_freq, x0)
        C_high = model(science_freq, x0 + 2.0)
        diag_low = np.diagonal(C_low, axis1=1, axis2=2).real
        diag_high = np.diagonal(C_high, axis1=1, axis2=2).real
        assert np.all(diag_high > diag_low)


# ── Windowed (taper-convolved) covariance ─────────────────────────────────────


N_SAMPLES = 2**18
DELTA_T = 0.25
ALPHA = 0.05  # Tukey taper fraction used for the windowed-model tests


@pytest.fixture(scope="module")
def rfft_grid():
    """Science band as a contiguous slice of the record's rfft grid."""
    freq_full = np.fft.rfftfreq(N_SAMPLES, DELTA_T)
    sel = (freq_full >= 1e-3) & (freq_full <= 1e-1)  # bins 66 .. 6554
    return freq_full[sel]


@pytest.fixture(scope="module")
def rfft_knots(rfft_grid):
    return build_knots(rfft_grid, science_band=(1e-3, 1e-1))


@pytest.fixture(scope="module")
def rfft_x0(rfft_knots):
    tma, oms = rfft_knots["tma"], rfft_knots["oms"]
    return np.concatenate(
        [tma["log10_value"][~tma["ghost_mask"]], oms["log10_value"][~oms["ghost_mask"]]]
    )


@pytest.fixture(scope="module")
def const_ltts():
    t = np.linspace(0.0, 100.0, 10)
    return {
        "t_tdi": np.array([0.0]),
        "ltt_times": t,
        "ltts": {k: np.full_like(t, 8.3) for k in ["12", "23", "31", "13", "32", "21"]},
    }


def _tukey(alpha=ALPHA):
    from scipy.signal.windows import tukey

    return tukey(N_SAMPLES, alpha)


class TestWindowedTDI2NoiseModel:
    def _model(self, grid, ltts, knots, **kw):
        from lisa_noise.modelled.compute_covariance import TDI2NoiseModel

        return TDI2NoiseModel(grid, ltts, knots, delta_t=DELTA_T, **kw)

    @pytest.mark.parametrize("method", ["exact", "patches"])
    def test_rectangular_window_is_identity(
        self, method, rfft_grid, const_ltts, rfft_knots, rfft_x0
    ):
        plain = self._model(rfft_grid, const_ltts, rfft_knots)
        win = self._model(
            rfft_grid, const_ltts, rfft_knots, window=np.ones(N_SAMPLES), method=method
        )
        from lisa_noise.modelled.window import relative_deviation

        assert win.windowed and not plain.windowed
        assert win.window_info["half_width"] == 0
        assert win.window_info["kernel_sum"] == pytest.approx(1.0)
        # Identity up to FFT roundoff, which is set by the loudest bins of the
        # band (~1e-16 × dynamic range in amplitude × sqrt(Nf)).
        dev = relative_deviation(
            win(rfft_grid, rfft_x0), plain(rfft_grid, rfft_x0), local_max_bins=50
        )
        assert dev.max() < 1e-7

    @pytest.mark.parametrize("method", ["exact", "patches"])
    def test_unwindowed_matches_plain_model(
        self, method, rfft_grid, const_ltts, rfft_knots, rfft_x0
    ):
        plain = self._model(rfft_grid, const_ltts, rfft_knots)
        win = self._model(
            rfft_grid, const_ltts, rfft_knots, window=_tukey(), method=method
        )
        np.testing.assert_allclose(
            win.unwindowed(rfft_grid, rfft_x0), plain(rfft_grid, rfft_x0), rtol=1e-12
        )

    def test_tapered_scales_by_window_power_and_fills_nulls(
        self, rfft_grid, const_ltts, rfft_knots, rfft_x0
    ):
        plain = self._model(rfft_grid, const_ltts, rfft_knots)
        win = self._model(
            rfft_grid, const_ltts, rfft_knots, window=_tukey(), method="exact"
        )
        C0 = plain(rfft_grid, rfft_x0)
        Cw = win(rfft_grid, rfft_x0)
        d0 = np.real(np.diagonal(C0, axis1=1, axis2=2))
        dw = np.real(np.diagonal(Cw, axis1=1, axis2=2))
        ratio = dw / d0
        # Smooth interior away from the 30 mHz null: C_w = mean(w²) C.
        smooth = (rfft_grid > 1e-2) & (rfft_grid < 2.4e-2)
        np.testing.assert_allclose(
            ratio[smooth], win.window_info["kernel_sum"], rtol=1e-3
        )
        # At the TDI null the taper leaks power in: the floor rises.
        i_null = np.argmin(d0[:, 0])
        assert ratio[i_null, 0] > 10.0
        # Hermitian with real, positive diagonal.
        assert np.array_equal(Cw, np.conj(np.transpose(Cw, (0, 2, 1))))
        assert np.all(dw > 0)

    @pytest.mark.parametrize("patch_tol", [1e-3, 1e-6])
    def test_patches_match_exact(
        self, patch_tol, rfft_grid, const_ltts, rfft_knots, rfft_x0
    ):
        from lisa_noise.modelled.window import relative_deviation

        exact = self._model(
            rfft_grid, const_ltts, rfft_knots, window=_tukey(), method="exact"
        )
        patches = self._model(
            rfft_grid,
            const_ltts,
            rfft_knots,
            window=_tukey(),
            method="patches",
            patch_tol=patch_tol,
        )
        info = patches.window_info
        assert info["patches"]
        if patch_tol == 1e-3:
            # Loose tolerance: separate patches at the low edge and the nulls,
            # exercising the scaled gaps between them.
            assert len(info["patches"]) > 1 and info["patch_bins"] < len(rfft_grid)
        assert info["self_check"]["max_rel_dev"] < 2 * patch_tol
        rng = np.random.default_rng(0)
        for params in (rfft_x0, rfft_x0 + rng.normal(scale=0.3, size=rfft_x0.size)):
            dev = relative_deviation(
                patches(rfft_grid, params),
                exact(rfft_grid, params),
                local_max_bins=info["half_width"],
            )
            assert dev.max() < 5 * patch_tol

    @pytest.mark.parametrize("method", ["exact", "patches"])
    def test_interior_band_matches_brute_force_in_aet(self, method, const_ltts):
        """Every AET channel (including the small T channel) of the windowed
        model matches a direct local sum of the untapered covariance.

        The band starts far enough above DC for the mirror to be negligible
        and stays inside the ghost knots, so the untapered model evaluated on
        a wider grid provides the exact input of the convolution.
        """
        from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
        from lisa_noise.modelled.window import (
            U_AET,
            kernel_at_lags,
            kernel_half_width,
            rotate_basis,
            spectral_kernel,
        )

        band = (2e-2, 1e-1)
        freq_full = np.fft.rfftfreq(N_SAMPLES, DELTA_T)
        sel = (freq_full >= band[0]) & (freq_full <= band[1])
        grid = freq_full[sel]
        knots = build_knots(grid, science_band=band)
        tma, oms = knots["tma"], knots["oms"]
        params = np.concatenate(
            [
                tma["log10_value"][~tma["ghost_mask"]],
                oms["log10_value"][~oms["ghost_mask"]],
            ]
        )
        w = _tukey()
        k = spectral_kernel(w)
        M = kernel_half_width(k, 1e-10)
        i_lo = int(np.nonzero(sel)[0][0])
        assert i_lo > 2 * M
        wide = freq_full[i_lo - M : int(np.nonzero(sel)[0][-1]) + M + 1]
        assert wide[0] > tma["freq"].min() and wide[-1] < tma["freq"].max()
        C_wide = np.asarray(TDI2NoiseModel(wide, const_ltts, knots)(wide, params))

        model = TDI2NoiseModel(
            grid, const_ltts, knots, window=w, delta_t=DELTA_T, method=method
        )
        C_w = np.asarray(model(grid, params))
        # Probes at the band edges and in the interior, away from the TDI
        # nulls (there the reference sum, truncated at ±M, is the less accurate
        # side: the kernel tail matters relative to a null floor).
        d_xx = np.real(C_wide[M:-M, 0, 0])
        loud = d_xx > 0.3 * np.max(d_xx)
        probes = [0, 1, 50, len(grid) - 1] + [
            int(i) for i in np.linspace(100, len(grid) - 100, 7).astype(int) if loud[i]
        ]
        for i in probes:
            js = np.arange(i, i + 2 * M + 1)  # wide-grid indices within ±M of bin i+M
            lags = (i + M) - js
            ref = np.einsum("j,jab->ab", kernel_at_lags(k, N_SAMPLES, lags), C_wide[js])
            got = C_w[i]
            ref_aet = rotate_basis(ref[None], U_AET, np)[0]
            got_aet = rotate_basis(got[None], U_AET, np)[0]
            for ch in range(3):  # A, E, T auto-spectra, each to its own precision
                assert got_aet[ch, ch].real == pytest.approx(
                    ref_aet[ch, ch].real, rel=1e-9
                )
            np.testing.assert_allclose(
                got, ref, rtol=1e-9, atol=1e-12 * np.abs(ref).max()
            )

    def test_split_regions_bounds_dynamic_range(self):
        from lisa_noise.modelled.compute_covariance import _split_regions

        # Steep trace on the extended grid, tiny T at the low end.
        n_pos, i_lo, M = 2000, 100, 50
        trace = np.geomspace(1.0, 1e6, n_pos)
        t_min = np.geomspace(1e-5, 1e-1, n_pos - i_lo)  # science grid, in T units
        regions = [(0, 999)]
        out = _split_regions(regions, trace, t_min, i_lo, M, n_pos, max_ratio=1e6)
        assert out[0][0] == 0 and out[-1][1] == 999
        assert all(b >= a for a, b in out) and len(out) > 1
        for (a, b), (a2, _) in zip(out, out[1:]):
            assert a2 == b + 1
        # Loose ratio → single region; the bound is respected where it binds.
        assert _split_regions(regions, trace, t_min, i_lo, M, n_pos, 1e30) == regions
        cs = np.concatenate([[0.0], np.cumsum(trace)])
        for a, b in out:
            if b - a + 1 > 64:
                e_lo, e_hi = max(0, a + i_lo - M), min(b + i_lo + M, n_pos - 1)
                assert (cs[e_hi + 1] - cs[e_lo]) / t_min[a : b + 1].min() <= 1e6

    def test_ltt_epoch_averaging(self, rfft_grid, rfft_knots, rfft_x0):
        """Averaged geometry: identical to a single epoch for constant LTTs,
        different (and smeared at the nulls) for drifting LTTs, and equal to
        the mean of the single-epoch covariances."""
        from lisa_noise.modelled.compute_covariance import TDI2NoiseModel

        t = np.linspace(0.0, 1.0e6, 50)
        const = {
            "t_tdi": np.array([0.0]),
            "ltt_times": t,
            "ltts": {
                k: np.full_like(t, 8.3) for k in ["12", "23", "31", "13", "32", "21"]
            },
        }
        drift = {
            "t_tdi": np.array([0.0]),
            "ltt_times": t,
            "ltts": {
                k: 8.3 * (1.0 + 5e-3 * np.sin(2 * np.pi * t / 1.0e6 + i))
                for i, k in enumerate(["12", "23", "31", "13", "32", "21"])
            },
        }
        T = 6.0e5
        single = TDI2NoiseModel(rfft_grid, const, rfft_knots, t0=0.0)
        avg_const = TDI2NoiseModel(
            rfft_grid, const, rfft_knots, t0=0.0, duration=T, n_ltt_epochs=4
        )
        assert avg_const.ltts.shape == (4, 6) and single.ltts.shape == (6,)
        np.testing.assert_allclose(
            avg_const(rfft_grid, rfft_x0), single(rfft_grid, rfft_x0), rtol=1e-12
        )

        n_ep = 4
        avg = TDI2NoiseModel(
            rfft_grid, drift, rfft_knots, t0=0.0, duration=T, n_ltt_epochs=n_ep
        )
        epochs = (np.arange(n_ep) + 0.5) / n_ep * T
        np.testing.assert_allclose(avg.ltt_epochs, epochs)
        mean_of_singles = (
            sum(
                np.asarray(
                    TDI2NoiseModel(rfft_grid, drift, rfft_knots, t0=te)(
                        rfft_grid, rfft_x0
                    )
                )
                for te in epochs
            )
            / n_ep
        )
        np.testing.assert_allclose(avg(rfft_grid, rfft_x0), mean_of_singles, rtol=1e-10)
        # The nulls are smeared (a 5e-3 drift moves them by ~20 bins here): the
        # averaged trough is far shallower than the single-epoch one.
        d_avg = np.real(np.diagonal(avg(rfft_grid, rfft_x0), axis1=1, axis2=2))[:, 0]
        d_one = np.real(
            np.diagonal(
                TDI2NoiseModel(rfft_grid, drift, rfft_knots, t0=epochs[0])(
                    rfft_grid, rfft_x0
                ),
                axis1=1,
                axis2=2,
            )
        )[:, 0]
        assert d_avg.min() > 10 * d_one.min()
        with pytest.raises(ValueError, match="duration"):
            TDI2NoiseModel(rfft_grid, drift, rfft_knots, t0=0.0, n_ltt_epochs=4)

    def test_non_rfft_grid_raises(self, science_freq, const_ltts, knots_dict):
        with pytest.raises(ValueError, match="rfftfreq"):
            self._model(science_freq, const_ltts, knots_dict, window=_tukey())
        with pytest.raises(ValueError, match="delta_t"):
            from lisa_noise.modelled.compute_covariance import TDI2NoiseModel

            TDI2NoiseModel(science_freq, const_ltts, knots_dict, window=_tukey())

    @pytest.mark.parametrize("method", ["exact", "patches"])
    def test_jax_matches_numpy_under_jit_and_grad(
        self, method, rfft_grid, const_ltts, rfft_knots, rfft_x0
    ):
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp

        from lisa_noise.likelihood.likelihood import log_likelihood

        jax.config.update("jax_enable_x64", True)
        rng = np.random.default_rng(1)
        data = rng.normal(size=(len(rfft_grid), 3)) + 1j * rng.normal(
            size=(len(rfft_grid), 3)
        )
        m_np = self._model(
            rfft_grid, const_ltts, rfft_knots, window=_tukey(), method=method
        )
        m_jx = self._model(
            rfft_grid, const_ltts, rfft_knots, window=_tukey(), method=method, xp=jnp
        )
        ll_np = log_likelihood(rfft_x0, rfft_grid, data, m_np, N_SAMPLES, DELTA_T)
        ll_fn = jax.jit(
            lambda p: log_likelihood(
                p,
                jnp.asarray(rfft_grid),
                jnp.asarray(data),
                m_jx,
                N_SAMPLES,
                DELTA_T,
                xp=jnp,
            )
        )
        assert float(ll_fn(jnp.asarray(rfft_x0))) == pytest.approx(ll_np, rel=1e-6)
        grad = jax.grad(ll_fn)(jnp.asarray(rfft_x0))
        assert grad.shape == rfft_x0.shape and bool(jnp.all(jnp.isfinite(grad)))

    def test_monte_carlo_tapered_periodogram(
        self, rfft_grid, const_ltts, rfft_knots, rfft_x0
    ):
        """E[d d†] of simulated tapered noise equals (N/2Δt)·C_w, not (N/2Δt)·C.

        Independent check of the normalisation, the mirror across DC and the
        DC handling: draw circulant-stationary XYZ noise from the untapered
        model, taper, rfft, and average the outer products.
        """
        from scipy.signal.windows import tukey

        n, dt, alpha = 2048, 1.0, 0.5
        freq_full = np.fft.rfftfreq(n, dt)
        # Small synthetic covariance with a TDI-like null: cheap to simulate.
        f = freq_full[1:]
        base = 1e-3 * (1.0 + (2e-3 / f) ** 2) * (1.0 + (f / 0.2) ** 4)
        # A deep TDI-like null at 0.31 Hz (quadratic zero, floor 1e-7).
        null = np.sin(np.pi * f / 0.31) ** 2 + 1e-7
        C_half = np.zeros((n // 2 + 1, 3, 3), dtype=complex)
        rho = 0.4 * np.exp(1j * 2 * np.pi * f * 3.0)
        for a in range(3):
            C_half[1:, a, a] = base * null
        for a, b in ((0, 1), (0, 2), (1, 2)):
            C_half[1:, a, b] = base * null * rho
            C_half[1:, b, a] = np.conj(C_half[1:, a, b])
        # Make it safely positive definite.
        C_half[1:] += 0.3 * base[:, None, None] * null[:, None, None] * np.eye(3)[None]

        # Draw d = rfft(x) with E[d d†] = (n/2dt) C, x real: complex Gaussian
        # coefficients at 0 < f < f_nyq, real at DC (zero) and Nyquist.
        rng = np.random.default_rng(7)
        scale = n / (2.0 * dt)
        L = np.linalg.cholesky(scale * C_half[1:-1])  # (nb, 3, 3)
        n_draw = 3000
        z = (
            rng.normal(size=(n_draw, n // 2 - 1, 3))
            + 1j * rng.normal(size=(n_draw, n // 2 - 1, 3))
        ) / np.sqrt(2.0)
        coeff = np.einsum("fab,nfb->nfa", L, z)
        d_full = np.zeros((n_draw, n // 2 + 1, 3), dtype=complex)
        d_full[:, 1:-1] = coeff
        x = np.fft.irfft(d_full, n=n, axis=1)  # (n_draw, n, 3) real
        w = tukey(n, alpha)
        d_tap = np.fft.rfft(w[None, :, None] * x, axis=1)

        sel = slice(3, n // 2 - 3)
        avg = np.einsum("nfa,nfb->fab", d_tap[:, sel], np.conj(d_tap[:, sel])) / n_draw

        from lisa_noise.modelled.window import (
            fft_length,
            kernel_fft,
            spectral_kernel,
            windowed_covariance,
        )

        k = spectral_kernel(w)
        n_fft = fft_length(n // 2 + 1, n)
        C_w = windowed_covariance(
            C_half, kernel_fft(k, n, n_fft), n_fft, sel.start, sel.stop - 1, np
        )
        expected = scale * C_w
        untapered = scale * C_half[sel]

        # Per-bin Monte-Carlo error ≈ 1/sqrt(n_draw) ≈ 2 %: compare the diagonal
        # channels in the median sense and bin by bin within 6σ.
        dw = np.real(np.diagonal(avg, axis1=1, axis2=2))
        de = np.real(np.diagonal(expected, axis1=1, axis2=2))
        du = np.real(np.diagonal(untapered, axis1=1, axis2=2))
        assert np.median(dw / de) == pytest.approx(1.0, abs=0.01)
        assert np.all(np.abs(dw / de - 1.0) < 6.0 / np.sqrt(n_draw))
        # The untapered covariance is wrong by mean(w²) and by orders of
        # magnitude in the nulls.
        assert np.median(dw / du) == pytest.approx(np.mean(w**2), abs=0.01)
        i_null = np.argmin(du[:, 0])
        assert dw[i_null, 0] / du[i_null, 0] > 5.0
        # Cross terms agree as well.
        off = np.abs(avg[:, 0, 1] - expected[:, 0, 1]) / np.sqrt(de[:, 0] * de[:, 1])
        assert np.all(off < 6.0 / np.sqrt(n_draw))
