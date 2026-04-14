import pytest
import numpy as np
from lisa_noise.unmodelled.lorentzian import (
    _gamma,
    _lorentzian_shape,
    _lorentzian_derivative,
    inverse_lorentzian
)


def test_gamma():
    """Test the _gamma function for valid and invalid inputs."""
    assert _gamma(10.0, 2.0) == 2.5
    with pytest.raises(ValueError, match="Quality factor Q must be non-zero."):
        _gamma(10.0, 0.0)


def test_lorentzian_shape():
    """Test the _lorentzian_shape function with scalar and array inputs."""
    assert _lorentzian_shape(12.5, 10.0, 2.0) == 2.0
    x = np.array([10.0, 12.5])
    expected = np.array([1.0, 2.0])
    np.testing.assert_array_almost_equal(_lorentzian_shape(x, 10.0, 2.0), expected)


def test_lorentzian_derivative():
    """Test the _lorentzian_derivative function."""
    assert _lorentzian_derivative(12.5, 10.0, 2.0, 5.0) == 1.0
    assert _lorentzian_derivative(10.0, 10.0, 2.0, 5.0) == 0.0


def test_inverse_lorentzian():
    """Test the inverse_lorentzian function with scalar and array inputs."""
    assert inverse_lorentzian(10.0, 10.0, 2.0, 2.0, 10.0) == 2.0
    x = np.array([10.0])
    expected = np.array([2.0])
    np.testing.assert_array_almost_equal(
        inverse_lorentzian(x, 10.0, 2.0, 2.0, 10.0), 
        expected
    )
