
import pytest
import numpy as np


class TestLogLikelihood:
    """Test suite for log-likelihood function."""

    @pytest.fixture
    def simple_setup(self):
        """Create a simple test setup with known properties."""
        N = 100
        delta_t = 1.0
        frequencies = np.fft.rfftfreq(N, delta_t)

        # Simple constant PSD model
        def constant_psd_model(freqs, params):
            return np.ones_like(freqs) * params['amplitude']

        # Generate synthetic data with known PSD
        psd_true = 2.0
        # Real parts for frequency domain data
        np.random.seed(42)
        real_parts = np.random.normal(0, np.sqrt(psd_true * N / (2 * delta_t)), len(frequencies))
        data = real_parts.astype(complex)

        return {
            'frequencies': frequencies,
            'data': data,
            'N': N,
            'delta_t': delta_t,
            'model': constant_psd_model,
            'psd_true': psd_true
        }

    @pytest.fixture
    def masked_setup(self, simple_setup):
        """Setup with frequency masking."""
        setup = simple_setup.copy()
        # Mask out first and last 10% of frequencies
        n_freq = len(setup['frequencies'])
        mask = np.ones(n_freq, dtype=bool)
        mask[:n_freq//10] = False
        mask[-n_freq//10:] = False
        setup['mask'] = mask
        return setup

    def test_input_validation_frequency_shape(self, simple_setup):
        """Test that mismatched frequency and data shapes raise errors."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        wrong_freq = simple_setup['frequencies'][:-5]
        params = {'amplitude': simple_setup['psd_true']}

        with pytest.raises(ValueError, match="frequency_array and data must have the same shape"):
            log_likelihood(
                wrong_freq,
                simple_setup['data'],
                params,
                simple_setup['model'],
                simple_setup['N'],
                simple_setup['delta_t']
            )

    def test_input_validation_mask_shape(self, simple_setup):
        """Test that mismatched mask shape raises error."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        wrong_mask = np.ones(len(simple_setup['frequencies']) - 3, dtype=bool)
        params = {'amplitude': simple_setup['psd_true']}

        with pytest.raises(ValueError, match="mask must have the same shape"):
            log_likelihood(
                simple_setup['frequencies'],
                simple_setup['data'],
                params,
                simple_setup['model'],
                simple_setup['N'],
                simple_setup['delta_t'],
                mask=wrong_mask
            )

    def test_input_validation_positive_N(self, simple_setup):
        """Test that N must be positive."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        params = {'amplitude': simple_setup['psd_true']}

        with pytest.raises(ValueError, match="N must be positive"):
            log_likelihood(
                simple_setup['frequencies'],
                simple_setup['data'],
                params,
                simple_setup['model'],
                -10, # set N to negative
                simple_setup['delta_t']
            )

    def test_input_validation_positive_delta_t(self, simple_setup):
        """Test that delta_t must be positive."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        params = {'amplitude': simple_setup['psd_true']}

        with pytest.raises(ValueError, match="delta_t must be positive"):
            log_likelihood(
                simple_setup['frequencies'],
                simple_setup['data'],
                params,
                simple_setup['model'],
                simple_setup['N'],
                -1.0
            )

    def test_basic_computation(self, simple_setup):
        """Test basic likelihood computation runs without error."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        params = {'amplitude': simple_setup['psd_true']}

        logl = log_likelihood(
            simple_setup['frequencies'],
            simple_setup['data'],
            params,
            simple_setup['model'],
            simple_setup['N'],
            simple_setup['delta_t']
        )

        assert np.isfinite(logl), "Log likelihood should be finite"
        assert np.isreal(logl), "Log likelihood should be real"
        assert logl < 0, "Log likelihood should be negative for typical data"

    def test_correct_psd_gives_reasonable_likelihood(self, simple_setup):
        """Test that correct PSD gives reasonable likelihood value."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        # Correct PSD
        correct_params = {'amplitude': simple_setup['psd_true']}
        logl_correct = log_likelihood(
            simple_setup['frequencies'],
            simple_setup['data'],
            correct_params,
            simple_setup['model'],
            simple_setup['N'],
            simple_setup['delta_t']
        )

        # Very wrong PSD (10x off)
        wrong_params = {'amplitude': simple_setup['psd_true'] * 10}
        logl_wrong = log_likelihood(
            simple_setup['frequencies'],
            simple_setup['data'],
            wrong_params,
            simple_setup['model'],
            simple_setup['N'],
            simple_setup['delta_t']
        )

        assert logl_correct > logl_wrong, "Correct PSD should give higher likelihood"

    def test_masking_works(self, masked_setup):
        """Test that frequency masking works correctly."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        params = {'amplitude': masked_setup['psd_true']}

        # With mask
        logl_masked = log_likelihood(
            masked_setup['frequencies'],
            masked_setup['data'],
            params,
            masked_setup['model'],
            masked_setup['N'],
            masked_setup['delta_t'],
            mask=masked_setup['mask']
        )

        # Without mask
        logl_full = log_likelihood(
            masked_setup['frequencies'],
            masked_setup['data'],
            params,
            masked_setup['model'],
            masked_setup['N'],
            masked_setup['delta_t']
        )

        assert logl_masked != logl_full, "Masked likelihood should differ from unmasked"
        assert np.isfinite(logl_masked), "Masked likelihood should be finite"

    def test_zero_psd_handling(self, simple_setup):
        """Test handling of zero or negative PSD values."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        def bad_psd_model(freqs, params):
            return np.zeros_like(freqs)

        params = {'amplitude': 0.0}

        logl = log_likelihood(
            simple_setup['frequencies'],
            simple_setup['data'],
            params,
            bad_psd_model,
            simple_setup['N'],
            simple_setup['delta_t']
        )

        # Should return large negative value, not NaN or inf
        assert np.isfinite(logl), "Should handle zero PSD gracefully"
        assert logl < -1e100, "Should return very negative value for invalid PSD"

    def test_deterministic_computation(self, simple_setup):
        """Test that computation is deterministic (same inputs = same output)."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        params = {'amplitude': simple_setup['psd_true']}

        logl1 = log_likelihood(
            simple_setup['frequencies'],
            simple_setup['data'],
            params,
            simple_setup['model'],
            simple_setup['N'],
            simple_setup['delta_t']
        )

        logl2 = log_likelihood(
            simple_setup['frequencies'],
            simple_setup['data'],
            params,
            simple_setup['model'],
            simple_setup['N'],
            simple_setup['delta_t']
        )

        assert logl1 == logl2, "Computation should be deterministic"

    def test_complex_data_handling(self, simple_setup):
        """Test that complex data is handled correctly."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        # Add imaginary components
        data_complex = simple_setup['data'] + 1j * np.random.randn(len(simple_setup['data']))
        params = {'amplitude': simple_setup['psd_true']}

        logl = log_likelihood(
            simple_setup['frequencies'],
            data_complex,
            params,
            simple_setup['model'],
            simple_setup['N'],
            simple_setup['delta_t']
        )

        assert np.isfinite(logl), "Should handle complex data"
        assert np.isreal(logl), "Output should be real"


class TestArrayAgnostic:
    """Test that likelihood works with different array backends."""

    def test_numpy_backend(self):
        """Test with NumPy arrays."""
        from lisa_noise.likelihood.likelihood import log_likelihood

        N = 50
        delta_t = 1.0
        frequencies = np.fft.rfftfreq(N, delta_t)
        data = np.random.randn(len(frequencies)) + 0j

        def model(freqs, params):
            return np.ones_like(freqs) * params['psd']

        params = {'psd': 2.0}

        logl = log_likelihood(frequencies, data, params, model, N, delta_t)

        assert isinstance(logl, (float, np.floating)), "Should return scalar"
        assert np.isfinite(logl), "Should be finite"

    @pytest.mark.skipif(
        not pytest.importorskip("jax", reason="JAX not available"),
        reason="JAX not installed"
    )
    def test_jax_backend(self):
        """Test with JAX arrays."""
        jax = pytest.importorskip("jax")
        import jax.numpy as jnp
        from lisa_noise.likelihood.likelihood import log_likelihood

        N = 50
        delta_t = 1.0
        frequencies = jnp.array(np.fft.rfftfreq(N, delta_t))
        data = jnp.array(np.random.randn(len(frequencies)) + 0j)

        def model(freqs, params):
            return jnp.ones_like(freqs) * params['psd']

        params = {'psd': 2.0}

        logl = log_likelihood(frequencies, data, params, model, N, delta_t)

        # JAX should work and return a JAX array or scalar
        assert jnp.isfinite(logl), "Should be finite with JAX"

        # Test that it's JIT-able
        jitted_logl = jax.jit(
            lambda f, d, p: log_likelihood(f, d, p, model, N, delta_t)
        )
        logl_jitted = jitted_logl(frequencies, data, params)

        assert jnp.allclose(logl, logl_jitted), "JIT should give same result"
