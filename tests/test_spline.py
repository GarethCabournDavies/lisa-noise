import pytest
import numpy as np
from lisa_noise.unmodelled.spline import knots, spline, spline_plus_inverse_lorentzian

def test_knots_linear():
    res = knots(1.0, 10.0, 10, log_knots=False, ghost_knots=None)
    print(res)
    assert len(res) == 10
    assert np.allclose(res, np.linspace(1.0, 10.0, 10))

def test_knots_log():
    res = knots(1.0, 10.0, 10, log_knots=True, ghost_knots=None)
    assert len(res) == 10
    assert np.allclose(res, np.geomspace(1.0, 10.0, 10))

def test_knots_ghost_linear():
    res = knots(1.0, 10.0, 10, log_knots=False, ghost_knots=4, ghost_minimum=0.0, ghost_maximum=11.0)
    assert len(res) == 14
    assert res[0] == 0.0
    assert res[1] == 0.5
    assert res[-2] == 10.5
    assert res[-1] == 11.0
    
def test_knots_ghost_defaults():
    res = knots(1.0, 10.0, 10, ghost_knots=4)
    assert len(res) == 14

def test_spline_cubic():
    f = np.linspace(1, 10, 100)
    k = np.linspace(1, 10, 5)
    data = k**2
    res = spline(f, data, k, kind="cubic")
    assert len(res) == 100
    assert np.allclose(res, f**2)

def test_spline_linear():
    f = np.linspace(1, 10, 100)
    k = np.linspace(1, 10, 5)
    data = 2*k
    res = spline(f, data, k, kind="linear")
    assert len(res) == 100
    assert np.allclose(res, 2*f)

def test_spline_invalid_kind():
    f = np.linspace(1, 10, 10)
    k = np.linspace(1, 10, 5)
    with pytest.raises(ValueError):
         spline(f, k, k, kind="invalid_kind")

def test_spline_bounds():
    f = np.linspace(1, 10, 100)
    k = np.linspace(1, 10, 5)
    data = k**2
    bounds = (f >= 3) & (f <= 7)
    res = spline(f, data, k, bounds=bounds)
    assert len(res) == bounds.sum()
    assert np.allclose(res, f[bounds]**2)

def test_spline_plus_inverse_lorentzian_zero_lorentz():
    f = np.linspace(1, 10, 100)
    k = np.linspace(1, 10, 5)
    data = k**2
    res = spline_plus_inverse_lorentzian(f, data, k, n_lorentz=0, kind="cubic", smoothing_window=None)
    assert len(res) == 100

def test_spline_plus_inverse_lorentzian_with_lorentz():
    f = np.linspace(1, 10, 100)
    k = np.linspace(1, 10, 5)
    spline_data = k**2
    lorentz_params = [5.0, 10.0, 4.0, 6.0]
    data = np.concatenate([spline_data, lorentz_params])
    
    res = spline_plus_inverse_lorentzian(
        f, data, k, n_lorentz=1, kind="cubic", smoothing_window=None, log=False
    )
    assert len(res) == 100
