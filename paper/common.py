"""Shared set-up for the paper scripts (modelled route, lisa-noise).

Every script in this directory builds the same objects through :func:`setup`:
the conditioned segment, the knots and prior box, the full data model of the
paper (taper convolution, filter/decimation response, aliased power, geometry
averaged over eight epochs, no mask) and the compiled JAX likelihood with its
gradient. Results go to ``paper/output``, figures to ``paper/figures``.

Run from the repository root with the project's virtual environment, e.g.

    .venv/bin/python paper/run_mle.py
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from lisa_noise.io.read import load_segment  # noqa: E402
from lisa_noise.likelihood.likelihood import log_likelihood  # noqa: E402
from lisa_noise.linalg import _inverse_and_logdet_3x3  # noqa: E402
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel  # noqa: E402
from lisa_noise.modelled.knots import build_knots  # noqa: E402
from lisa_noise.modelled.prior import build_bounds  # noqa: E402
from lisa_noise.modelled.window import U_AET, build_window, rotate_basis  # noqa: E402
from lisa_noise.spline import spline_basis  # noqa: E402

logging.getLogger().setLevel(logging.WARNING)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_FILE = ROOT / "lisa_data" / "processed_L1_30d_0p2Hz_hp5e-5_trim1d.h5"
OUT = HERE / "output"
FIG = HERE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SCIENCE_BAND = (1e-4, 1e-1)  # Hz
N_LTT_EPOCHS = 8  # geometry averaged over the segment
PRIOR_DEX = 20.0  # full width of the uniform prior box per knot (±10 dex)
SEED = 11_07_1993

XYZ = ("X", "Y", "Z")
PAIRS = ((0, 1, "XY"), (1, 2, "YZ"), (2, 0, "ZX"))
BAND_EDGES = np.array([1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2, 0.1])


@dataclass
class Setup:
    """Everything the scripts share for one segment."""

    segment: int
    freq: np.ndarray
    data: np.ndarray  # (Nf, 3) complex, conditioned & tapered rfft
    N: int
    dt: float
    t0: float
    knots: dict
    names: list[str]
    knot_f: np.ndarray
    n_free_tma: int
    bounds: tuple[np.ndarray, np.ndarray]
    x0: np.ndarray  # parametric seed (= injected spectra here)
    model: TDI2NoiseModel
    logl: Callable[[Any], Any]  # jitted, params -> scalar
    logl_batch: Callable[[Any], Any]  # jitted vmap, (n, ndim) -> (n,)
    grad: Callable[[Any], Any]  # jitted gradient
    t_setup: float
    info: dict = field(default_factory=dict)

    # ── convenience ────────────────────────────────────────────────────────
    @property
    def ndim(self) -> int:
        return int(self.x0.size)

    def periodogram(self) -> np.ndarray:
        """One-sided periodogram (2Δt/N)|d|², shape (Nf, 3)."""
        return (2.0 * self.dt / self.N) * np.abs(self.data) ** 2

    def cross_periodogram(self, i: int, k: int) -> np.ndarray:
        return (2.0 * self.dt / self.N) * self.data[:, i] * np.conj(self.data[:, k])

    def whitened(self, C: Any) -> np.ndarray:
        """Per-bin whitened residual q_j = (2Δt/N) d† C⁻¹ d (mean 3 if correct)."""
        inv, _ = _inverse_and_logdet_3x3(np.asarray(C), np)
        return (2.0 * self.dt / self.N) * np.real(
            np.einsum("fi,fij,fj->f", np.conj(self.data), inv, self.data)
        )

    def null_centres(self, C: Any) -> list[int]:
        """Bin indices of the three zeros of the X transfer in the instrument covariance."""
        Cxx = np.real(np.asarray(C)[:, 0, 0])
        out = []
        for f0 in (0.03, 0.06, 0.09):
            sel = (self.freq > 0.97 * f0) & (self.freq < 1.03 * f0)
            out.append(int(np.flatnonzero(sel)[np.argmin(Cxx[sel])]))
        return out

    def spectrum(self, comp: str, x_free: np.ndarray, fgrid: np.ndarray) -> np.ndarray:
        """Spline spectrum of one component (requirement units) on ``fgrid``."""
        kd = self.knots[comp]
        vals = kd["log10_value"].copy()
        vals[~kd["ghost_mask"]] = x_free
        return 10.0 ** (spline_basis(kd["freq"], fgrid) @ vals)

    def split(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return x[: self.n_free_tma], x[self.n_free_tma :]

    def band_means(self, q: np.ndarray, edges: np.ndarray = BAND_EDGES) -> list[dict]:
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (self.freq >= a) & (self.freq < b)
            rows.append(
                dict(
                    lo=float(a),
                    hi=float(b),
                    mean=float(q[s].mean()),
                    sigma=float(np.sqrt(3.0 / s.sum())),
                    n=int(s.sum()),
                )
            )
        return rows


def to_aet(C: np.ndarray) -> np.ndarray:
    return rotate_basis(np.asarray(C), np.asarray(U_AET), np)


def setup(
    segment: int = 0,
    prior_dex: float = PRIOR_DEX,
    response: bool = True,
    n_ltt_epochs: int = N_LTT_EPOCHS,
    n_oms_knots: int = 8,
    knots: dict | None = None,
) -> Setup:
    """Load a segment and build the paper's data model and compiled likelihood.

    ``knots`` overrides the default placement (used by the knot study); otherwise
    ``build_knots`` is called with ``n_oms_knots`` readout knots.
    """
    t_start = time.perf_counter()
    seg = load_segment(str(DATA_FILE), segment, SCIENCE_BAND)
    freq, data, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
    if knots is None:
        knots = build_knots(freq, science_band=SCIENCE_BAND, n_oms_knots=n_oms_knots)
    bounds, x0 = build_bounds(
        knots, prior_width_dominant=prior_dex, prior_width_subdominant=prior_dex
    )
    tma, oms = knots["tma"], knots["oms"]
    n_free_tma = int((~tma["ghost_mask"]).sum())
    names = [f"tma_{i}" for i in range(n_free_tma)] + [
        f"oms_{i}" for i in range(x0.size - n_free_tma)
    ]
    knot_f = np.concatenate(
        [tma["freq"][~tma["ghost_mask"]], oms["freq"][~oms["ghost_mask"]]]
    )

    window = build_window(
        seg.window_kwargs["window"], N, seg.window_kwargs.get("alpha")
    )
    kw: dict[str, Any] = dict(
        t0=t0,
        xp=jnp,
        window=window,
        delta_t=dt,
        duration=N * dt,
        n_ltt_epochs=n_ltt_epochs,
    )
    if response:
        kw["response"] = seg.processing_kwargs
    model = TDI2NoiseModel(freq, seg.ltts, knots, **kw)

    data_j, freq_j = jnp.asarray(data), jnp.asarray(freq)

    def _logl(p):
        return log_likelihood(p, freq_j, data_j, model, N, dt, mask=None, xp=jnp)

    logl = jax.jit(_logl)
    logl_batch = jax.jit(jax.vmap(_logl))
    grad = jax.jit(jax.grad(_logl))
    logl(jnp.asarray(x0)).block_until_ready()
    grad(jnp.asarray(x0)).block_until_ready()
    t_setup = time.perf_counter() - t_start

    info = dict(
        window=dict(seg.window_kwargs),
        processing=dict(seg.processing_kwargs or {}),
        window_info={k: v for k, v in (model.window_info or {}).items()},
        response_info=dict(model.response_info or {}),
        n_bins=int(freq.size),
        N=int(N),
        dt=float(dt),
        t0=float(t0),
        n_ltt_epochs=int(n_ltt_epochs),
        prior_dex=float(prior_dex),
    )
    return Setup(
        segment,
        freq,
        data,
        int(N),
        float(dt),
        float(t0),
        knots,
        names,
        knot_f,
        n_free_tma,
        bounds,
        x0,
        model,
        logl,
        logl_batch,
        grad,
        t_setup,
        info,
    )


# ── Laplace approximation from finite differences of the AD gradient ─────────


def hessian_fd(grad: Callable, x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Hessian of the log-likelihood by central differences of the AD gradient."""
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        gp = np.asarray(grad(jnp.asarray(x + e)))
        gm = np.asarray(grad(jnp.asarray(x - e)))
        H[:, j] = (gp - gm) / (2.0 * h)
    return 0.5 * (H + H.T)


def laplace(grad: Callable, x: np.ndarray, h: float = 1e-4) -> dict:
    """Observed information Γ = −H, its eigenvalues and (if PD) the covariance."""
    H = hessian_fd(grad, x, h)
    gamma = -H
    evals, evecs = np.linalg.eigh(gamma)
    out = dict(
        gamma=gamma,
        eigenvalues=evals,
        eigenvectors=evecs,
        positive_definite=bool(evals.min() > 0),
    )
    if out["positive_definite"]:
        cov = np.linalg.inv(gamma)
        out["cov"] = cov
        out["sigma"] = np.sqrt(np.diag(cov))
    else:
        # Widths from the positive eigen-directions only (pseudo-inverse); the
        # negative/near-zero directions are reported separately.
        pos = evals > 1e-6 * evals.max()
        cov = (evecs[:, pos] / evals[pos]) @ evecs[:, pos].T
        out["cov_pseudo"] = cov
        out["sigma"] = np.sqrt(np.maximum(np.diag(cov), 0.0))
        out["n_nonpositive"] = int((~pos).sum())
    return out


# ── small I/O helpers ─────────────────────────────────────────────────────────


def save_json(path: Path, obj: dict) -> None:
    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=default))


def timer() -> Callable[[], float]:
    t = time.perf_counter()
    return lambda: time.perf_counter() - t
