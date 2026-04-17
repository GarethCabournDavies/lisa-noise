import pytest
import numpy as np
from lisa_noise.spline import (
    knots,
    spline,
    spline_plus_inverse_lorentzian,
    spline_basis,
    eval_spline_from_basis,
)


def test_knots_linear():
    res = knots(1.0, 10.0, 10, log_knots=False, ghost_knots=None)
    assert len(res) == 10
    assert np.allclose(res, np.linspace(1.0, 10.0, 10))


def test_knots_log():
    res = knots(1.0, 10.0, 10, log_knots=True, ghost_knots=None)
    assert len(res) == 10
    assert np.allclose(res, np.geomspace(1.0, 10.0, 10))


def test_knots_ghost_linear():
    res = knots(
        1.0,
        10.0,
        10,
        log_knots=False,
        ghost_knots=4,
        ghost_minimum=0.0,
        ghost_maximum=11.0,
    )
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
    data = 2 * k
    res = spline(f, data, k, kind="linear")
    assert len(res) == 100
    assert np.allclose(res, 2 * f)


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
    assert np.allclose(res, f[bounds] ** 2)


def test_spline_plus_inverse_lorentzian_zero_lorentz():
    f = np.linspace(1, 10, 100)
    k = np.linspace(1, 10, 5)
    data = k**2
    res = spline_plus_inverse_lorentzian(
        f, data, k, n_lorentz=0, kind="cubic", smoothing_window=None
    )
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


class TestSplineBasis:
    def test_basis_shape(self):
        knot_x = np.linspace(1, 10, 6)
        eval_x = np.linspace(1, 10, 50)
        B = spline_basis(knot_x, eval_x, log=False)
        assert B.shape == (50, 6)

    def test_linear_matches_spline(self):
        """B @ y_knots should equal spline() in linear space."""
        knot_x = np.linspace(1.0, 10.0, 6)
        eval_x = np.linspace(1.0, 10.0, 50)
        y_knots = knot_x**2

        B = spline_basis(knot_x, eval_x, log=False)
        result_basis = B @ y_knots
        result_spline = spline(eval_x, y_knots, knot_x)

        assert np.allclose(result_basis, result_spline, rtol=1e-10)

    def test_log_matches_spline_in_log_space(self):
        """B @ y_knots should equal spline() called with log10 coords."""
        knot_x = np.geomspace(1e-4, 1e-1, 8)
        eval_x = np.geomspace(1e-4, 1e-1, 100)
        y_knots = -2.0 * np.log10(knot_x)  # some log10-valued data

        B = spline_basis(knot_x, eval_x, log=True)
        result_basis = B @ y_knots
        result_spline = spline(np.log10(eval_x), y_knots, np.log10(knot_x))

        assert np.allclose(result_basis, result_spline, rtol=1e-10)

    def test_basis_rows_sum_to_one(self):
        """Rows of B must sum to 1 — spline of a constant gives that constant."""
        knot_x = np.geomspace(1e-4, 1e-1, 8)
        eval_x = np.geomspace(1e-4, 1e-1, 50)
        B = spline_basis(knot_x, eval_x, log=True)
        assert np.allclose(B.sum(axis=1), 1.0, atol=1e-10)


class TestEvalSplineFromBasis:
    def _setup(self, n_knots=10, n_eval=100):
        """Knots with 2 ghost points (first and last), 8 free."""
        knot_x = np.geomspace(5e-5, 3e-1, n_knots)
        eval_x = np.geomspace(1e-4, 1e-1, n_eval)
        ghost_mask = np.zeros(n_knots, dtype=bool)
        ghost_mask[0] = True
        ghost_mask[-1] = True
        y_all = np.random.default_rng(42).standard_normal(n_knots)
        B = spline_basis(knot_x, eval_x, log=True)
        return knot_x, eval_x, ghost_mask, y_all, B

    def test_matches_full_spline(self):
        """eval_spline_from_basis with ghost split must equal spline() on all knots."""
        knot_x, eval_x, ghost_mask, y_all, B = self._setup()

        B_free = B[:, ~ghost_mask]
        b_ghost = B[:, ghost_mask] @ y_all[ghost_mask]

        result_basis = eval_spline_from_basis(B_free, b_ghost, y_all[~ghost_mask])
        result_spline = spline(np.log10(eval_x), y_all, np.log10(knot_x))

        assert np.allclose(result_basis, result_spline, rtol=1e-10)

    def test_output_shape(self):
        knot_x, eval_x, ghost_mask, y_all, B = self._setup(n_knots=10, n_eval=80)
        B_free = B[:, ~ghost_mask]
        b_ghost = B[:, ghost_mask] @ y_all[ghost_mask]
        result = eval_spline_from_basis(B_free, b_ghost, y_all[~ghost_mask])
        assert result.shape == (80,)
