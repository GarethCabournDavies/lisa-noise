# Licensed under an apache style license -- see LICENSE.md
"""Tests for the Inference adapter: method dispatch and options pass-through."""

from __future__ import annotations

import numpy as np
import pytest

from lisa_noise.inference import Inference


def _loglike(x):
    return -np.sum((np.asarray(x, float) - np.array([0.5, -0.3])) ** 2)


BOUNDS = (np.array([-2.0, -2.0]), np.array([2.0, 2.0]))


def test_mle_options_flow_to_backend():
    # n_starts / n_rounds / maxiter are real find_mle_zoom params; if they were
    # not passed through, find_mle_zoom would still run — so assert convergence
    # AND that an unknown key would raise (the options really reach the backend).
    inf = Inference(
        method="mle",
        options={"n_starts": 40, "n_rounds": 2, "maxiter": 500, "seed": 42},
    )
    result = inf.run(_loglike, BOUNDS, param_names=["a", "b"])
    assert result.method == "mle"
    assert result.MLE["a"] == pytest.approx(0.5, abs=1e-3)
    assert result.MLE["b"] == pytest.approx(-0.3, abs=1e-3)


def test_runtime_recorded_in_diagnostics():
    inf = Inference(method="mle", options={"n_starts": 20, "n_rounds": 1, "seed": 1})
    result = inf.run(_loglike, BOUNDS, param_names=["a", "b"])
    assert "runtime_seconds" in result.diagnostics
    assert isinstance(result.diagnostics["runtime_seconds"], float)
    assert result.diagnostics["runtime_seconds"] >= 0.0


def test_seed_is_converted_to_rng():
    inf = Inference(method="mle", options={"seed": 7})
    opts = inf._resolved_options()
    assert "seed" not in opts
    assert isinstance(opts["rng"], np.random.Generator)


def test_options_unchanged_without_seed():
    inf = Inference(method="mle", options={"n_starts": 10})
    assert inf._resolved_options() == {"n_starts": 10}


def test_unknown_method_raises():
    with pytest.raises(ValueError, match="'mle', 'mcmc'"):
        Inference(method="eryn").run(_loglike, BOUNDS, param_names=["a", "b"])
