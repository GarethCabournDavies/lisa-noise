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
