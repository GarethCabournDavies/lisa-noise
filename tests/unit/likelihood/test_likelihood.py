import numpy as np
import pytest


def _diagonal_cov(psd, N_f):
    """Build a diagonal (N_f, 3, 3) covariance with uniform PSD on all channels."""
    cov = np.zeros((N_f, 3, 3), dtype=complex)
    for i in range(3):
        cov[:, i, i] = psd
    return cov


def _make_data(N_f, seed=42):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((N_f, 3)) + 1j * rng.standard_normal((N_f, 3))


class TestInverseAndLogdet3x3:
    """Verify the analytic 3x3 helper against numpy reference."""

    def test_diagonal(self):
        from lisa_noise.likelihood.likelihood import _inverse_and_logdet_3x3

        N_f = 50
        diag_vals = np.array([2.0, 3.0, 4.0])
        cov = np.zeros((N_f, 3, 3), dtype=complex)
        for i, v in enumerate(diag_vals):
            cov[:, i, i] = v

        inv, log_det = _inverse_and_logdet_3x3(cov)

        np.testing.assert_allclose(log_det, np.log(np.prod(diag_vals)), rtol=1e-10)
        np.testing.assert_allclose(np.real(inv[:, 0, 0]), 1 / diag_vals[0], rtol=1e-10)
        np.testing.assert_allclose(np.real(inv[:, 1, 1]), 1 / diag_vals[1], rtol=1e-10)
        np.testing.assert_allclose(np.real(inv[:, 2, 2]), 1 / diag_vals[2], rtol=1e-10)

    def test_hermitian_agrees_with_numpy(self):
        from lisa_noise.likelihood.likelihood import _inverse_and_logdet_3x3

        rng = np.random.default_rng(0)
        N_f = 30
        A = rng.standard_normal((N_f, 3, 3)) + 1j * rng.standard_normal((N_f, 3, 3))
        # Make Hermitian positive-definite
        cov = A @ A.conj().swapaxes(-1, -2) + 3 * np.eye(3)

        inv, log_det = _inverse_and_logdet_3x3(cov)

        ref_inv = np.linalg.inv(cov)
        _, ref_log_det = np.linalg.slogdet(cov)

        np.testing.assert_allclose(np.real(log_det), np.real(ref_log_det), rtol=1e-8)
        np.testing.assert_allclose(inv, ref_inv, rtol=1e-8)


class TestLogLikelihoodFromCov:
    """Tests for the core _log_likelihood_from_cov function."""

    @pytest.fixture
    def setup(self):
        N, delta_t = 100, 1.0
        N_f = N // 2 + 1
        psd_true = 2.0
        return {
            "N": N,
            "delta_t": delta_t,
            "N_f": N_f,
            "data": _make_data(N_f),
            "cov": _diagonal_cov(psd_true, N_f),
            "psd_true": psd_true,
        }

    def test_returns_finite_real_scalar(self, setup):
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        logl = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"]
        )
        assert np.isfinite(logl)
        assert np.isreal(logl)
        assert np.ndim(logl) == 0

    def test_correct_psd_preferred(self, setup):
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        cov_wrong = _diagonal_cov(setup["psd_true"] * 10, setup["N_f"])

        logl_correct = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"]
        )
        logl_wrong = _log_likelihood_from_cov(
            setup["data"], cov_wrong, setup["N"], setup["delta_t"]
        )
        assert logl_correct > logl_wrong

    def test_masking_changes_result(self, setup):
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        mask = np.ones(setup["N_f"], dtype=bool)
        mask[: setup["N_f"] // 10] = False
        mask[-setup["N_f"] // 10 :] = False

        logl_full = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"]
        )
        logl_masked = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"], mask=mask
        )
        assert logl_masked != logl_full
        assert np.isfinite(logl_masked)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_singular_cov_returns_fallback(self, setup):
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        cov_zero = np.zeros((setup["N_f"], 3, 3), dtype=complex)
        logl = _log_likelihood_from_cov(
            setup["data"], cov_zero, setup["N"], setup["delta_t"]
        )
        assert np.isfinite(logl)
        assert logl < -1e100

    def test_deterministic(self, setup):
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        logl1 = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"]
        )
        logl2 = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"]
        )
        assert logl1 == logl2

    def test_off_diagonal_changes_result(self, setup):
        """Adding cross-channel correlations should change the likelihood."""
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        cov_cross = setup["cov"].copy()
        cov_cross[:, 0, 1] = 0.5 * setup["psd_true"]
        cov_cross[:, 1, 0] = 0.5 * setup["psd_true"]

        logl_diag = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"]
        )
        logl_cross = _log_likelihood_from_cov(
            setup["data"], cov_cross, setup["N"], setup["delta_t"]
        )
        assert logl_diag != logl_cross


class TestLogLikelihood:
    """Tests for the outer log_likelihood wrapper."""

    @pytest.fixture
    def setup(self):
        N, delta_t = 100, 1.0
        N_f = N // 2 + 1
        frequencies = np.fft.rfftfreq(N, delta_t)
        psd_true = 2.0

        def model(freqs, params):
            return _diagonal_cov(params["psd"], len(freqs))  # (N_f, 3, 3)

        return {
            "N": N,
            "delta_t": delta_t,
            "frequencies": frequencies,
            "data": _make_data(N_f),
            "model": model,
            "psd_true": psd_true,
        }

    def test_correct_psd_preferred(self, setup):
        from lisa_noise.likelihood.likelihood import log_likelihood

        logl_correct = log_likelihood(
            {"psd": setup["psd_true"]},
            setup["frequencies"],
            setup["data"],
            setup["model"],
            setup["N"],
            setup["delta_t"],
        )
        logl_wrong = log_likelihood(
            {"psd": setup["psd_true"] * 10},
            setup["frequencies"],
            setup["data"],
            setup["model"],
            setup["N"],
            setup["delta_t"],
        )
        assert logl_correct > logl_wrong

    def test_matches_core_function(self, setup):
        from lisa_noise.likelihood.likelihood import (
            log_likelihood,
            _log_likelihood_from_cov,
        )

        N_f = len(setup["frequencies"])
        cov = _diagonal_cov(setup["psd_true"], N_f)

        logl_wrapper = log_likelihood(
            {"psd": setup["psd_true"]},
            setup["frequencies"],
            setup["data"],
            setup["model"],
            setup["N"],
            setup["delta_t"],
        )
        logl_core = _log_likelihood_from_cov(
            setup["data"], cov, setup["N"], setup["delta_t"]
        )
        assert logl_wrapper == logl_core


class TestArrayAgnostic:
    """Verify the xp pattern works with JAX."""

    @pytest.fixture
    def setup(self):
        N, delta_t = 50, 1.0
        N_f = N // 2 + 1
        return {
            "N": N,
            "delta_t": delta_t,
            "data": _make_data(N_f),
            "cov": _diagonal_cov(2.0, N_f),
        }

    def test_numpy_backend(self, setup):
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        logl = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"], xp=np
        )
        assert np.isfinite(logl)

    def test_jax_backend_matches_numpy(self, setup):
        import jax
        import jax.numpy as jnp
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        jax.config.update("jax_enable_x64", True)
        data_jax = jnp.array(setup["data"])
        cov_jax = jnp.array(setup["cov"])

        logl_np = _log_likelihood_from_cov(
            setup["data"], setup["cov"], setup["N"], setup["delta_t"], xp=np
        )
        logl_jax = _log_likelihood_from_cov(
            data_jax, cov_jax, setup["N"], setup["delta_t"], xp=jnp
        )
        np.testing.assert_allclose(float(logl_jax), float(logl_np), rtol=1e-6)

    def test_jax_jit_compatible(self, setup):
        import jax
        import jax.numpy as jnp
        from lisa_noise.likelihood.likelihood import _log_likelihood_from_cov

        jax.config.update("jax_enable_x64", True)
        data_jax = jnp.array(setup["data"])
        cov_jax = jnp.array(setup["cov"])

        jitted = jax.jit(
            lambda d, c: _log_likelihood_from_cov(
                d, c, setup["N"], setup["delta_t"], xp=jnp
            )
        )
        logl_jit = jitted(data_jax, cov_jax)
        logl_ref = _log_likelihood_from_cov(
            data_jax, cov_jax, setup["N"], setup["delta_t"], xp=jnp
        )
        np.testing.assert_allclose(float(logl_jit), float(logl_ref), rtol=1e-6)
