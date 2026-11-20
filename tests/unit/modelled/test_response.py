"""Conditioning response (filter + decimation) and aliased power."""

import time
from functools import partial

import numpy as np
import pytest
import scipy.signal as sg

from lisa_noise.modelled.compute_covariance import (
    TDI2NoiseModel,
    build_data_model,
    ltts_at_epochs,
)
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.response import (
    ConditionedModel,
    alias_offsets,
    conditioning_response,
    decimation_taps,
)

from lisa_noise.config import load_config

INSTRUMENT = load_config()["modelled"]["instrument"]

FS_IN, FS_OUT = 4.0, 0.5  # decimate by 8
N_OUT, DT_OUT = 2**14, 1.0 / FS_OUT  # one segment on the decimated grid
# The band reaches Nyquist (as with MojitoProcessor's defaults), so the k = −1
# alias of its top lands inside the knot range and is fitted, and the taper
# convolution has to mirror the grid about Nyquist.
BAND = (2e-3, 0.25)
TAPER = {"window": "tukey", "alpha": 0.1}


@pytest.fixture
def ltt_data():
    t = np.linspace(0.0, 1.0e5, 10)
    return {
        "t_tdi": np.array([0.0]),
        "ltt_times": t,
        "ltts": {
            k: np.full_like(t, 8.3 + 0.01 * i)
            for i, k in enumerate(["12", "23", "31", "13", "32", "21"])
        },
    }


@pytest.fixture
def grid():
    freq_full = np.fft.rfftfreq(N_OUT, DT_OUT)
    sel = (freq_full >= BAND[0]) & (freq_full <= BAND[1])
    return freq_full[sel]


def _processing(filter_kwargs=None, downsample=True):
    return {
        "fs_in": FS_IN,
        "fs_out": FS_OUT if downsample else FS_IN,
        "filter": filter_kwargs,
        "downsample": {"target_fs": FS_OUT, "kaiser_window": 5.0}
        if downsample
        else None,
        "zero_phase": True,
    }


def _free_params(knots):
    return knots.free_values


def test_response_is_identity_without_conditioning(grid):
    proc = _processing(None, downsample=False)
    np.testing.assert_allclose(conditioning_response(grid, proc), 1.0)
    assert alias_offsets(proc) == []


def test_filter_response_matches_scipy(grid):
    proc = _processing({"highpass_cutoff": 1e-3, "lowpass_cutoff": 0.15, "order": 2})
    sos = sg.butter(2, [1e-3, 0.15], btype="bandpass", fs=FS_IN, output="sos")
    h_bw = np.abs(sg.sosfreqz(sos, worN=grid, fs=FS_IN)[1]) ** 4  # forward–backward
    taps, up, down = decimation_taps(FS_IN, FS_OUT, 5.0)
    assert (up, down) == (1, 8) and taps.size == 2 * 10 * 8 + 1
    h_fir = np.abs(sg.freqz(taps, worN=grid, fs=FS_IN)[1]) ** 2
    np.testing.assert_allclose(
        conditioning_response(grid, proc), h_bw * h_fir, rtol=1e-12
    )


def test_model_without_response_is_unchanged(grid, ltt_data):
    knots = build_knots(grid, INSTRUMENT, science_band=BAND)
    p = _free_params(knots)
    ltts = ltts_at_epochs(ltt_data, 0.0)
    plain = TDI2NoiseModel(grid, ltts, knots)
    with_resp = build_data_model(grid, ltts, knots, processing=None)
    np.testing.assert_array_equal(plain(grid, p), with_resp(grid, p))
    assert isinstance(with_resp, TDI2NoiseModel)


def test_alias_fold_matches_brute_force(grid, ltt_data):
    """``conditioned`` equals ``R C`` plus the fold of the full-rate covariance.

    The brute force builds the instrument covariance on the full Level-1 rfft
    grid (same Δf) and folds it by index: ``A[j] = Σ_k R C[|j + k N_out|]``,
    with the conjugate where the alias came from a negative frequency.
    """
    proc = _processing({"highpass_cutoff": 1e-3, "order": 2})
    knots = build_knots(grid, INSTRUMENT, science_band=BAND)
    p = _free_params(knots)
    p = p + np.linspace(-0.3, 0.3, p.size)  # off the seed
    ltts = ltts_at_epochs(ltt_data, 0.0)
    model = build_data_model(grid, ltts, knots, processing=proc)
    C_cond = model(grid, p)
    C_inst = model.inner(grid, p)

    def C_at(g):
        """Instrument covariance at positive frequencies ``g`` (any order)."""
        order = np.argsort(g)
        out = np.empty((g.size, 3, 3), dtype=complex)
        if g.size:
            out[order] = TDI2NoiseModel(g[order], ltts, knots)(None, p)
        return out

    n_full = int(round(N_OUT * FS_IN / FS_OUT))  # samples at the Level-1 rate
    df = FS_IN / n_full
    j = np.rint(grid / df).astype(int)
    expected = conditioning_response(grid, proc)[:, None, None] * C_at(grid)
    for k in alias_offsets(proc):
        g = j + k * N_OUT  # alias source bins on the common Δf grid
        ok = np.abs(g) <= n_full // 2
        src = np.abs(g[ok]) * df
        term = conditioning_response(src, proc)[:, None, None] * C_at(src)
        term[g[ok] < 0] = np.conj(term[g[ok] < 0])
        expected[ok] += term
    np.testing.assert_allclose(C_cond, expected, rtol=1e-9, atol=0)
    # the instrument covariance is untouched by the response
    np.testing.assert_allclose(C_inst, C_at(grid), rtol=1e-12)


def test_negligible_alias_orders_are_dropped(grid, ltt_data):
    """With MojitoProcessor's anti-alias filter only the first fold is evaluated."""
    proc = _processing({"highpass_cutoff": 1e-3, "order": 2})
    proc["downsample"]["kaiser_window"] = 31.0
    knots = build_knots(grid, INSTRUMENT, science_band=BAND)
    ltts = ltts_at_epochs(ltt_data, 0.0)
    pruned = build_data_model(grid, ltts, knots, processing=proc)
    assert pruned.info["alias_orders"] == [-1]

    every_order = ConditionedModel(
        partial(TDI2NoiseModel, ltts=ltts, knots=knots), grid, proc
    )
    assert len(every_order.info["alias_orders"]) > 1
    p = _free_params(knots) + np.linspace(-0.3, 0.3, knots.free_values.size)
    np.testing.assert_allclose(pruned(grid, p), every_order(grid, p), rtol=1e-12)


def _call_time(model, params, repeats=20):
    """Fastest of ``repeats`` calls, in seconds."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(None, params)
        times.append(time.perf_counter() - start)
    return min(times)


def test_decimation_does_not_slow_the_model(grid, ltt_data):
    """A decimated model costs one extra fold, not one per alias order.

    Here the instrument model takes about three times longer with the fold
    and thirteen times longer with every order evaluated.
    """
    proc = _processing({"highpass_cutoff": 1e-3, "order": 2})
    proc["downsample"]["kaiser_window"] = 31.0
    knots = build_knots(grid, INSTRUMENT, science_band=BAND)
    ltts = ltts_at_epochs(ltt_data, 0.0)
    p = _free_params(knots)
    plain = _call_time(TDI2NoiseModel(grid, ltts, knots), p)
    decimated = _call_time(build_data_model(grid, ltts, knots, processing=proc), p)
    assert decimated < 6.0 * plain


def test_windowed_with_response_self_check(grid, ltt_data):
    """Patches agree with the exact convolution of ``R C + A`` at the seed."""
    proc = _processing({"highpass_cutoff": 1e-3, "lowpass_cutoff": 0.2, "order": 2})
    knots = build_knots(grid, INSTRUMENT, science_band=BAND)
    p = _free_params(knots)
    ltts = ltts_at_epochs(ltt_data, 0.0)
    kw = dict(taper=TAPER, n_samples=N_OUT, delta_t=DT_OUT, processing=proc)
    model = build_data_model(grid, ltts, knots, **kw)
    exact = build_data_model(grid, ltts, knots, method="exact", **kw)
    assert model.info["self_check"]["max_rel_dev"] < 1e-3
    a, b = model(grid, p), exact(grid, p)
    scale = np.abs(b).max(axis=(1, 2))[:, None, None]
    np.testing.assert_allclose(a, b, atol=1e-3 * scale.max(), rtol=0)
    # Hermitian with real diagonal
    np.testing.assert_allclose(
        a, np.conj(np.swapaxes(a, 1, 2)), rtol=0, atol=1e-12 * scale.max()
    )
    # the response scales the smooth interior (away from the nulls at 30, 60 mHz):
    # C_w ≈ mean(w²) (R C + A) there
    interior = (grid > 0.01) & (grid < 0.02)
    conditioned = model.inner(None, p)[model.info["i_lo"] : model.info["i_hi"] + 1]
    ratio = np.real(a[interior, 0, 0]) / np.real(conditioned[interior, 0, 0])
    np.testing.assert_allclose(ratio, model.info["kernel_sum"], rtol=2e-3)


def test_jax_parity_with_response(grid, ltt_data):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    proc = _processing({"highpass_cutoff": 1e-3, "order": 2})
    knots = build_knots(grid, INSTRUMENT, science_band=BAND)
    p = _free_params(knots)
    kw = dict(taper=TAPER, n_samples=N_OUT, delta_t=DT_OUT, processing=proc)
    ltts = ltts_at_epochs(ltt_data, 0.0)
    m_np = build_data_model(grid, ltts, knots, **kw)
    m_jx = build_data_model(grid, ltts, knots, jnp, **kw)
    a = m_np(grid, p)
    b = np.asarray(jax.jit(lambda q: m_jx(grid, q))(jnp.asarray(p)))
    np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-12 * np.abs(a).max())
    g = jax.grad(lambda q: jnp.sum(jnp.real(m_jx(grid, q)[:, 0, 0])))(jnp.asarray(p))
    assert np.all(np.isfinite(np.asarray(g)))
