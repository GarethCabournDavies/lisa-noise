"""Generate conditioned_mle.ipynb.

Usage (from this directory):
    python make_conditioned_nb.py [DATA_FILE] [TAG] [DESCRIPTION] [SEGMENT]
then execute the notebook, e.g.
    jupyter nbconvert --to notebook --execute --inplace <notebook>.ipynb
DATA_FILE is relative to this directory; TAG is appended to the notebook (and figure
directory / results file) name; SEGMENT is the segment index. Defaults reproduce the
Mojito-brick notebooks; the _L1 notebooks were made with
    ../../../lisa_data/processed_L1_30d_0p2Hz_hp5e-5_trim1d.h5 _L1 "<description>" 0
"""

import os
import sys
import nbformat as nbf

DATA = (
    sys.argv[1]
    if len(sys.argv) > 1
    else os.path.join(
        "..",
        "..",
        "..",
        "mojito_data",
        "processed_data",
        "processed_segments_w_downsampling.h5",
    )
)
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
SEG = int(sys.argv[4]) if len(sys.argv) > 4 else 0
DESC = sys.argv[3] if len(sys.argv) > 3 else "the Mojito noise brick"

nb = nbf.v4.new_notebook()
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s))


def code(s):
    cells.append(nbf.v4.new_code_cell(s))


md(r"""# MLE on decimated Mojito data with the conditioning response

The data are the Mojito noise brick processed with `MojitoProcessor` at its default settings
(`Example_Notebooks/gw_processing_pipeline.ipynb`): zero-phase Butterworth band-pass
(5 µHz – 0.16 Hz, order 2), polyphase decimation 4 Hz → 0.2 Hz (Kaiser β = 5 anti-alias FIR),
2 % trim, 7-day segments, Tukey α = 0.05 taper. Nyquist of the decimated data is 0.1 Hz, the
top of the science band.

Every step is linear, so the covariance the likelihood must use is

$$
\mathbf{C}_{\rm data}(f_j) = \sum_p k[j-p]\,\Big[\,R(f_p)\,\mathbf{C}(f_p;\boldsymbol\lambda)
 + \sum_{k\neq 0} R(|f_p + k f_{\rm s}|)\,\mathbf{C}(|f_p + k f_{\rm s}|;\boldsymbol\lambda)\Big],
\qquad R = |H_{\rm bw}|^4\,|H_{\rm fir}|^2 ,
$$

with $k$ the squared spectral window of the taper on the decimated grid, $f_{\rm s} = 0.2$ Hz,
and $\mathbf{C}(-f) = \mathbf{C}(f)^*$. `TDI2NoiseModel` reads the filter and decimation
settings from `/pipeline_params` of the processed file (`response=`), folds $R$ and the aliased
power into its frozen kernels at set-up, and convolves with the taper as before. Nothing is
fitted about the conditioning.

This notebook fits segment 0 with that model and, for comparison, with the taper-only model,
and shows that the fitted spectrum follows the leakage across the three TDI dips.""")

md("## 1. Setup")
code(r"""import logging
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.getcwd(), "..", ".."))
logging.getLogger().setLevel(logging.WARNING)

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from lisa_noise.io.read import load_segment
from lisa_noise.modelled.knots import build_knots
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.modelled.compute_covariance import TDI2NoiseModel
from lisa_noise.modelled.window import build_window, U_AET, rotate_basis
from lisa_noise.modelled.response import conditioning_response, alias_offsets
from lisa_noise.likelihood.likelihood import log_likelihood
from lisa_noise.inference.mle import find_mle_zoom
from lisa_noise.linalg import _inverse_and_logdet_3x3
from lisa_noise.spline import eval_spline_from_basis, spline_basis""")

code(r"""DATA_FILE = os.path.join("..", "..", "..", "mojito_data", "processed_data",
                         "processed_segments_w_downsampling.h5")
SEGMENT = 0
SCIENCE_BAND = (1e-4, 1e-1)  # Hz
N_LTT_EPOCHS = 8             # geometry averaged over the segment
PRIOR_DEX = 20.0             # ±10 dex per knot
N_STARTS, N_ROUNDS = 100, 3  # multi-start MLE
SEED = 11_07_1993
OUTPUT_FILE = f"conditioned_mle_segment_{SEGMENT}.npz"
print("Data file:", os.path.abspath(DATA_FILE), os.path.exists(DATA_FILE))""")

md("## 2. Load the segment and what the conditioning did to it")
code(r"""seg = load_segment(DATA_FILE, SEGMENT, SCIENCE_BAND)
freq, data_arr, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
proc, win_kw = seg.processing_kwargs, seg.window_kwargs
print(f"N = {N}, Δt = {dt} s, T = {N*dt/86400:.2f} d, bins in band: {len(freq)}, "
      f"f_max = {freq[-1]} Hz (= Nyquist)")
print("taper:     ", win_kw)
print("conditioning:", proc)

R = conditioning_response(freq, proc)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].semilogx(freq, R); ax[0].set_ylabel("R(f)"); ax[0].set_xlabel("f [Hz]")
ax[0].set_title("response of the conditioning (PSD units)")
ax[1].loglog(freq, R); ax[1].set_xlabel("f [Hz]"); ax[1].set_ylabel("R(f)")
ax[1].set_title("same, log scale")
for a in ax:
    a.axvline(0.1, color="k", ls=":", lw=0.8)
plt.tight_layout(); plt.show()
print("R at 0.05, 0.07, 0.09, 0.1 Hz:",
      [f"{np.interp(x, freq, R):.3f}" for x in (0.05, 0.07, 0.09, 0.1)])
print("alias orders k folded into the band:", alias_offsets(proc))""")

md(r"""## 3. Models

Both models use the taper-convolved covariance with the geometry averaged over 8 epochs and
no null mask. `model_full` adds the conditioning response and the aliased power;
`model_taper` ignores them (the taper-only model of the previous notebooks).""")
code(r"""knots = build_knots(freq, science_band=SCIENCE_BAND)
bounds, x0 = build_bounds(knots, prior_width_dominant=PRIOR_DEX, prior_width_subdominant=PRIOR_DEX)
tma, oms = knots["tma"], knots["oms"]
n_free_tma = int((~tma["ghost_mask"]).sum())
names = [f"tma_{i}" for i in range(n_free_tma)] + [f"oms_{i}" for i in range(len(x0) - n_free_tma)]
knot_f = np.concatenate([tma["freq"][~tma["ghost_mask"]], oms["freq"][~oms["ghost_mask"]]])

window = build_window(win_kw["window"], N, win_kw.get("alpha"))
model_kw = dict(t0=t0, xp=jnp, window=window, delta_t=dt, duration=N * dt, n_ltt_epochs=N_LTT_EPOCHS)

t_set = time.perf_counter()
model_full = TDI2NoiseModel(freq, seg.ltts, knots, response=proc, **model_kw)
print(f"model_full set-up: {time.perf_counter() - t_set:.0f} s")
model_taper = TDI2NoiseModel(freq, seg.ltts, knots, **model_kw)
for name, m in (("full", model_full), ("taper-only", model_taper)):
    wi = m.window_info
    print(f"{name:11s} patches {wi['patches']} ({wi['patch_bins']} bins), "
          f"self-check {wi['self_check']['max_rel_dev']:.1e} at {wi['self_check']['argmax_freq']:.3g} Hz")
print("response:", model_full.response_info)""")

code(r"""# Whitened residual q_j = (2Δt/N) d† C⁻¹ d, mean 3 for a correct covariance.
def whitened(C):
    inv, _ = _inverse_and_logdet_3x3(np.asarray(C))
    return (2 * dt / N) * np.real(np.einsum("fi,fij,fj->f", np.conj(data_arr), inv, data_arr))

def null_centres(C):
    Cxx = np.real(np.asarray(C)[:, 0, 0]); out = []
    for f0 in (0.03, 0.06, 0.09):
        sel = (freq > 0.97 * f0) & (freq < 1.03 * f0)
        out.append(int(np.flatnonzero(sel)[np.argmin(Cxx[sel])]))
    return out

edges = np.array([1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2, 0.1])
def residual_table(models, params_list, labels):
    q = [whitened(m(freq, p)) for m, p in zip(models, params_list)]
    print("band [Hz]        " + "".join(f"{l:>14s}" for l in labels) + "     1σ")
    for a, b in zip(edges[:-1], edges[1:]):
        s = (freq >= a) & (freq < b)
        print(f"{a:7.4f}-{b:7.4f}  " + "".join(f"{qi[s].mean():14.3f}" for qi in q) + f"   {np.sqrt(3 / s.sum()):.3f}")
    for j in null_centres(models[0].unwindowed(freq, params_list[0])):
        print(f"null {freq[j]:.4f} Hz ±20  " + "".join(f"{qi[j-20:j+21].mean():14.3f}" for qi in q) + "   0.27")

print("At the seed (injected spectra):")
residual_table([model_full, model_taper], [x0, x0], ["full", "taper-only"])""")

md("## 4. Multi-start MLE with both models")
code(r"""data_jax, freq_jax = jnp.asarray(data_arr), jnp.asarray(freq)

def make_logl(model):
    return jax.jit(lambda p: log_likelihood(p, freq_jax, data_jax, model, N, dt, mask=None, xp=jnp))

logl_full, logl_taper = make_logl(model_full), make_logl(model_taper)
for f_ in (logl_full, logl_taper):
    f_(jnp.asarray(x0)).block_until_ready()
t = time.perf_counter(); [logl_full(jnp.asarray(x0)).block_until_ready() for _ in range(20)]
print(f"log-likelihood (full model): {(time.perf_counter() - t) / 20 * 1e3:.1f} ms per call")

fits = {}
for label, logl in (("full", logl_full), ("taper-only", logl_taper)):
    t = time.perf_counter()
    res = find_mle_zoom(logl, bounds, n_starts=N_STARTS, n_rounds=N_ROUNDS, use_jax=True,
                        rng=np.random.default_rng(SEED))
    fits[label] = res
    print(f"{label:11s} logL = {res.log_likelihood:.2f}, converged = {res.converged}, "
          f"{time.perf_counter() - t:.0f} s")
x_full, x_taper = fits["full"].x, fits["taper-only"].x
np.savez(OUTPUT_FILE, x_full=x_full, x_taper=x_taper, x0=x0, knot_f=knot_f, names=names,
         logL_full=fits["full"].log_likelihood, logL_taper=fits["taper-only"].log_likelihood)
print("ΔlogL (full − taper-only) =", fits["full"].log_likelihood - fits["taper-only"].log_likelihood)""")

md("## 5. Whitened residuals at the two maxima")
code(
    r"""residual_table([model_full, model_taper], [x_full, x_taper], ["full", "taper-only"])"""
)

md(r"""## 6. The fitted spectrum through the dips

Grey: periodogram $2\Delta t\,|\tilde d|^2/N$ of the conditioned, tapered data. Red: the
fitted data model $\mathbf{C}_{\rm data}$ (taper + response + aliasing). Blue: the fitted
instrument covariance $\mathbf{C}$ of the same fit, i.e. what the instrument does before
any conditioning. Green dashed: the taper-only fit's data model.""")
code(r"""P = (2 * dt / N) * np.abs(data_arr) ** 2
C_data_full = np.asarray(model_full(freq, x_full))
C_inst_full = np.asarray(model_full.unwindowed(freq, x_full))
C_data_taper = np.asarray(model_taper(freq, x_taper))

fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
for i, ch in enumerate("XYZ"):
    ax = axes[i]
    ax.loglog(freq, P[:, i], color="0.75", lw=0.4, label="periodogram")
    ax.loglog(freq, np.real(C_data_full[:, i, i]), color="C3", lw=1.0, label="fit: taper + response + alias")
    ax.loglog(freq, np.real(C_inst_full[:, i, i]), color="C0", lw=0.8, label="same fit: instrument C")
    ax.loglog(freq, np.real(C_data_taper[:, i, i]), color="C2", lw=0.8, ls="--", label="taper-only fit")
    ax.set_ylabel(f"S_{ch} [1/Hz]"); ax.set_ylim(1e-46, 1e-36)
axes[0].legend(fontsize=8, loc="upper left"); axes[-1].set_xlabel("f [Hz]")
plt.tight_layout(); plt.show()""")

code(r"""# AET versions of the data and the models
U = np.asarray(U_AET)
data_aet = data_arr @ U.T
P_aet = (2 * dt / N) * np.abs(data_aet) ** 2
aet = lambda C: rotate_basis(C, U, np)
Cd_full_aet, Ci_full_aet, Cd_taper_aet = aet(C_data_full), aet(C_inst_full), aet(C_data_taper)

centres = null_centres(C_inst_full)
half = 0.004  # Hz either side of each dip
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for col, j in enumerate(centres):
    s = (freq > freq[j] - half) & (freq < freq[j] + half)
    for row, (lab, Pd, Cd, Ci, Ct, k) in enumerate((
            ("X", P, C_data_full, C_inst_full, C_data_taper, 0),
            ("T", P_aet, Cd_full_aet, Ci_full_aet, Cd_taper_aet, 2))):
        ax = axes[row, col]
        ax.semilogy(freq[s], Pd[s, k], color="0.75", lw=0.5)
        ax.semilogy(freq[s], np.real(Cd[s, k, k]), color="C3", lw=1.2, label="fit: taper + response + alias")
        ax.semilogy(freq[s], np.real(Ci[s, k, k]), color="C0", lw=0.8, label="same fit: instrument C")
        ax.semilogy(freq[s], np.real(Ct[s, k, k]), color="C2", lw=0.9, ls="--", label="taper-only fit")
        ax.set_title(f"{lab}: dip at {freq[j]*1e3:.1f} mHz"); ax.set_xlabel("f [Hz]")
axes[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.show()""")

code(r"""# Whitened residual versus frequency (log-spaced band means) for the two fits
q_full, q_taper = whitened(C_data_full), whitened(C_data_taper)
e = np.geomspace(1e-4, 0.1, 41); fc = np.sqrt(e[:-1] * e[1:])
mean_in = lambda q: [q[(freq >= a) & (freq < b)].mean() for a, b in zip(e[:-1], e[1:])]
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.semilogx(fc, mean_in(q_full), "o-", ms=3, color="C3", label="fit: taper + response + alias")
ax.semilogx(fc, mean_in(q_taper), "s--", ms=3, color="C2", label="taper-only fit")
ax.axhline(3, color="k", lw=0.8); ax.set_ylim(0, 8)
ax.set_xlabel("f [Hz]"); ax.set_ylabel("mean whitened residual (expect 3)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()""")

md("## 7. Recovered secondary-noise spectra")
code(r"""fgrid = np.geomspace(SCIENCE_BAND[0], SCIENCE_BAND[1], 800)
def spectrum(comp, x_free):
    kd = knots[comp]; ghost = kd["ghost_mask"]
    full_vals = kd["log10_value"].copy(); full_vals[~ghost] = x_free
    B = spline_basis(kd["freq"], fgrid)
    return 10 ** (B @ full_vals)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for c, (comp, unit) in enumerate((("tma", "m² s⁻⁴ Hz⁻¹"), ("oms", "m² Hz⁻¹"))):
    sl = slice(0, n_free_tma) if comp == "tma" else slice(n_free_tma, None)
    S0 = spectrum(comp, x0[sl]); Sf = spectrum(comp, x_full[sl]); St = spectrum(comp, x_taper[sl])
    ax = axes[0, c]
    ax.loglog(fgrid, S0, "k", lw=1.5, label="injected (seed)")
    ax.loglog(fgrid, Sf, color="C3", lw=1.0, label="fit: taper + response + alias")
    ax.loglog(fgrid, St, color="C2", lw=1.0, ls="--", label="taper-only fit")
    ax.plot(knot_f[sl], 10 ** x0[sl], "ko", ms=4)
    ax.set_ylabel(f"S_{comp} [{unit}]"); ax.legend(fontsize=8); ax.set_title(comp.upper())
    axr = axes[1, c]
    axr.semilogx(fgrid, Sf / S0 - 1, color="C3", lw=1.0)
    axr.semilogx(fgrid, St / S0 - 1, color="C2", lw=1.0, ls="--")
    axr.axhline(0, color="k", lw=0.8); axr.set_ylim(-0.5, 0.5)
    axr.set_ylabel("S / S_inj − 1"); axr.set_xlabel("f [Hz]")
plt.tight_layout(); plt.show()

print("knot        f [Hz]      seed    full−seed   taper−seed   (dex)")
for i, n in enumerate(names):
    print(f"{n:8s} {knot_f[i]:10.4g} {x0[i]:9.3f}   {x_full[i]-x0[i]:+9.4f}   {x_taper[i]-x0[i]:+9.4f}")""")

md(r"""## Summary

- With the conditioning response and the aliased power in the model, the fit follows the
  periodogram through the three dips, including the aliased floor around 60 mHz and the
  mirrored transition band above 85 mHz, and the whitened residual is consistent with 3
  across the band and through the dips.
- The instrument covariance of the same fit (blue) is what downstream analyses want:
  `get_XYZ_cov` returns it, not the data model.
- The taper-only fit has to absorb the filter roll-off and the aliased power into the
  splines and mis-describes the dips; its residuals and its recovered spectra show it.
- The response and the aliased power are read from the processed file and folded into the
  frozen kernels at set-up (about 40 s for the 20 alias orders of a 4 Hz → 0.2 Hz
  decimation); the per-call cost of the likelihood is unchanged.""")


subs = [
    (
        'os.path.join("..", "..", "..", "mojito_data", "processed_data",\n                         "processed_segments_w_downsampling.h5")',
        repr(DATA),
    ),
    ("SEGMENT = 0", f"SEGMENT = {SEG}"),
    (
        'f"conditioned_mle_segment_{SEGMENT}.npz"',
        f'f"conditioned_mle{TAG}_segment_{{SEGMENT}}.npz"',
    ),
    (
        'os.path.join("figures", "conditioning_tutorial")',
        f'os.path.join("figures", "conditioning_tutorial{TAG}")',
    ),
    ("figures/conditioning_tutorial/", f"figures/conditioning_tutorial{TAG}/"),
    (
        "`conditioned_mle.ipynb` (saved in `conditioned_mle_segment_0.npz`)",
        f"`conditioned_mle{TAG}.ipynb` (saved in `conditioned_mle{TAG}_segment_{SEG}.npz`)",
    ),
    ("segment 0 of the Mojito noise brick", f"segment {SEG} of {DESC}"),
    ("the Mojito noise brick", DESC),
    (
        "MLE on decimated Mojito data with the conditioning response",
        f"MLE on decimated data with the conditioning response: {DESC}",
    ),
    ("This notebook fits segment 0", f"This notebook fits segment {SEG}"),
]
for c in cells:
    for a, b in subs:
        c.source = c.source.replace(a, b)
nb["cells"] = cells
nb.metadata["kernelspec"] = {
    "name": "python3",
    "display_name": "Python 3",
    "language": "python",
}
out = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), f"conditioned_mle{TAG}.ipynb"
)
nbf.write(nb, out)
print("written", out)
