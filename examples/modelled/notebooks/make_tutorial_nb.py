"""Generate conditioning_tutorial.ipynb.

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


md(r"""# From conditioned data to a fitted PSD: a walk through every ingredient

This notebook demonstrates, one ingredient at a time, how the noise covariance used by the
likelihood is built for data that MojitoProcessor has filtered, decimated, cut and tapered, and
ends with the fitted XYZ spectrum zoomed into the three TDI dips against the data. Every figure
is also written to `figures/conditioning_tutorial/`.

The data are segment 0 of the Mojito noise brick processed with MojitoProcessor's defaults:
zero-phase Butterworth band-pass 5 µHz – 0.16 Hz (order 2), `resample_poly` 4 Hz → 0.2 Hz with a
Kaiser β = 5 anti-alias FIR, 2 % trim, 7-day segments, Tukey α = 0.05 taper. The fit itself
comes from `conditioned_mle.ipynb` (saved in `conditioned_mle_segment_0.npz`).

The covariance the likelihood needs is

$$
\mathbf C_{\rm data}(f_j)=\sum_p k[j-p]\Big[\underbrace{R(f_p)\,\mathbf C(f_p)}_{\text{filtered}}
+\underbrace{\textstyle\sum_{k\ne0}R(|f_p+kf_{\rm s}|)\,\mathbf C(|f_p+kf_{\rm s}|)}_{\text{aliased}}\Big],
\qquad R=|H_{\rm bw}|^4|H_{\rm fir}|^2,
$$

with $\mathbf C(f)$ the instrument covariance (splines through the TDI kernels, averaged over the
drifting geometry), $f_{\rm s}=0.2$ Hz, $\mathbf C(-f)=\mathbf C(f)^*$, and $k[m]$ the squared
spectral window of the taper on the decimated grid.

| Section | What is shown | How it is computed |
|---|---|---|
| 1 | The conditioning response $R(f)$ and where the aliased power comes from | `conditioning_response`, `alias_offsets` from the file's `/pipeline_params` |
| 2 | The taper and its spectral kernel $k[m]$ | `build_window`, `spectral_kernel` |
| 3 | Geometry drift within the segment and the averaged TDI kernels | `_frozen_kernels` at 8 epochs |
| 4 | The data model at the injected spectra, built up stage by stage at each dip | `unwindowed`, `conditioned`, `__call__` |
| 5 | Monte Carlo check of $R$ through MojitoProcessor's own code | `SignalProcessor.filter`, `.downsample` on white noise |
| 6 | Whitened residuals of the fit across the band and through the dips | $q_j = (2\Delta t/N)\,\tilde{\mathbf d}_j^\dagger\mathbf C_{\rm data}^{-1}\tilde{\mathbf d}_j$ |
| 7 | **The fitted XYZ spectra and cross-spectra zoomed into the dips** | fitted model against the periodogram |
| 8 | Recovered test-mass and readout spectra against the injected ones | the fitted knots |""")

md("## 0. Setup")
code(r"""import logging
import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.getcwd(), "..", ".."))
logging.getLogger().setLevel(logging.WARNING)

from lisa_noise.io.read import load_segment
from lisa_noise.modelled.knots import build_knots, psds_from_cfg
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.modelled.compute_covariance import (
    TDI2NoiseModel, _frozen_kernels, _interpolate_ltts, _unit_conversions,
)
from lisa_noise.modelled.window import (
    build_window, spectral_kernel, kernel_half_width, kernel_sum, U_AET, rotate_basis,
)
from lisa_noise.modelled.response import (
    conditioning_response, filter_response, decimation_response, alias_offsets, decimation_taps,
)
from lisa_noise.linalg import _inverse_and_logdet_3x3
from lisa_noise.spline import spline_basis

DATA_FILE = os.path.join("..", "..", "..", "mojito_data", "processed_data",
                         "processed_segments_w_downsampling.h5")
SEGMENT = 0
SCIENCE_BAND = (1e-4, 1e-1)
N_LTT_EPOCHS = 8
MLE_FILE = f"conditioned_mle_segment_{SEGMENT}.npz"
FIG_DIR = os.path.join("figures", "conditioning_tutorial")
os.makedirs(FIG_DIR, exist_ok=True)

def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print("saved", path)

XYZ = ["X", "Y", "Z"]""")

md(r"""## 1. The conditioning response and the aliased power

`load_segment` returns, besides the FFT of the tapered segment, the taper record and the filter
and decimation settings MojitoProcessor stored in `/pipeline_params`. From those,
`conditioning_response` rebuilds exactly the filters that were applied:

- the Butterworth second-order sections of `SignalProcessor.filter` at the Level-1 rate, applied
  forwards and backwards (`sosfiltfilt`), hence $|H_{\rm bw}|^4$ in PSD units;
- the FIR that `scipy.signal.resample_poly` designs internally,
  `firwin(2·10·20+1, 1/20, ("kaiser", 5))`, hence $|H_{\rm fir}|^2$.

The decimation to $f_{\rm s}=0.2$ Hz keeps the samples but folds every frequency $|f+kf_{\rm s}|$
up to the Level-1 Nyquist (2 Hz) onto $f$. The lower panel shows how much of the model at the
injected spectra is aliased power: it dominates around the 60 mHz dip and above 85 mHz, where the
band top (0.1 Hz, the new Nyquist) mirrors the anti-alias filter's transition band onto itself.""")
code(r"""seg = load_segment(DATA_FILE, SEGMENT, SCIENCE_BAND)
freq, data_arr, N, dt, t0 = seg.freq, seg.data_xyz, seg.n_samples, seg.delta_t, seg.t0
proc, win_kw = seg.processing_kwargs, seg.window_kwargs
P = (2 * dt / N) * np.abs(data_arr) ** 2                      # one-sided periodogram
print(f"N = {N}, Δt = {dt} s, {len(freq)} bins in [{freq[0]:.3g}, {freq[-1]:.3g}] Hz")
print("taper:", win_kw); print("conditioning:", proc)

knots = build_knots(freq, science_band=SCIENCE_BAND)
_, x0 = build_bounds(knots, prior_width_dominant=20, prior_width_subdominant=20)
window = build_window(win_kw["window"], N, win_kw.get("alpha"))
model_kw = dict(t0=t0, window=window, delta_t=dt, duration=N * dt, n_ltt_epochs=N_LTT_EPOCHS)
t_set = time.perf_counter()
model_full = TDI2NoiseModel(freq, seg.ltts, knots, response=proc, **model_kw)
model_taper = TDI2NoiseModel(freq, seg.ltts, knots, **model_kw)
print(f"models built in {time.perf_counter() - t_set:.0f} s; response: {model_full.response_info}")

f_wide = np.geomspace(1e-5, 2.0, 4000)
R_bw = filter_response(f_wide, proc["fs_in"], proc["filter"])
R_fir = decimation_response(f_wide, proc["fs_in"], proc["downsample"])
R = conditioning_response(freq, proc)
C_inst0 = model_full.unwindowed(freq, x0)
A0 = model_full.conditioned(freq, x0) - R[:, None, None] * C_inst0   # aliased power at the seed

fig, ax = plt.subplots(2, 1, figsize=(10, 7.5))
ax[0].loglog(f_wide, R_bw, label=r"$|H_{\rm bw}|^4$ (band-pass, zero phase)")
ax[0].loglog(f_wide, R_fir, label=r"$|H_{\rm fir}|^2$ (Kaiser β=5 anti-alias FIR)")
ax[0].loglog(f_wide, R_bw * R_fir, "k", lw=1.5, label=r"$R(f)$")
ax[0].axvspan(*SCIENCE_BAND, color="0.92", label="science band")
ax[0].axvline(proc["fs_out"] / 2, color="C3", ls=":", label="new Nyquist 0.1 Hz")
ax[0].set_ylim(1e-14, 3); ax[0].set_xlabel("f [Hz]"); ax[0].legend(fontsize=8, loc="lower left")
ax[0].set_title("response of the conditioning in PSD units, at the Level-1 rate")
ax[1].loglog(freq, np.real(A0[:, 0, 0]) / np.real(R * C_inst0[:, 0, 0]), lw=0.6)
ax[1].axhline(1, color="k", ls="--", lw=0.8)
ax[1].set_xlabel("f [Hz]"); ax[1].set_ylabel(r"$A_{XX}\,/\,R\,C_{XX}$")
ax[1].set_title("aliased power relative to the filtered direct term (X, injected spectra)")
plt.tight_layout(); save(fig, "fig01_response_and_aliasing.png"); plt.show()
print("R at 0.03, 0.06, 0.09, 0.1 Hz:", [f"{np.interp(x, freq, R):.3f}" for x in (0.03, 0.06, 0.09, 0.1)])
print("alias orders:", alias_offsets(proc))""")

md(r"""## 2. The taper and its spectral kernel

The segment is multiplied by a Tukey window $w$ (α = 0.05, so the first and last 8.4 h are rolled
off) before the FFT. The exact variance of every bin of the tapered data is the circular
convolution of the covariance with $k[m]=|\tilde w_m|^2/N^2$ (Burke et al., Eq. 91), which sums to
$\overline{w^2}$ and is concentrated within a few tens of bins, so it only reshapes the covariance
where it changes over that scale: at the dips and at the low band edge. The model convolves
exactly there (the *patches*) and scales by $\overline{w^2}$ elsewhere.""")
code(r"""kern = spectral_kernel(window)
hw = kernel_half_width(kern, 1e-10)
t_h = np.arange(N) * dt / 3600.0
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(t_h, window); ax[0].set_xlim(0, 24); ax[0].set_xlabel("time from segment start [h]")
ax[0].set_ylabel("w(t)"); ax[0].set_title(f"Tukey α = {win_kw['alpha']} on a 7-day segment (first day)")
m = np.arange(0, 3000)
ax[1].semilogy(m, kern[m] / kern[0], lw=0.8); ax[1].axvline(hw, color="C3", ls=":", label=f"guard half-width {hw} bins (tail mass < 1e-10)")
ax[1].set_xlabel("lag m [bins]"); ax[1].set_ylabel("k[m] / k[0]"); ax[1].set_ylim(1e-14, 2); ax[1].legend(fontsize=8)
ax[1].set_title(f"spectral kernel, Σk = {kernel_sum(kern, N):.4f}, k[0] = {kern[0]:.4f}")
plt.tight_layout(); save(fig, "fig02_taper_kernel.png"); plt.show()
wi = model_full.window_info
print("patches (rfft bins):", wi["patches"], f"→ {wi['patch_bins']} of {len(freq)} bins convolved exactly;",
      f"set-up self-check vs the exact convolution: {wi['self_check']['max_rel_dev']:.1e}")""")

md(r"""## 3. Geometry drift and the averaged kernels

The TDI transfer, and hence the frozen kernels $\mathbf K_{\rm tm}$, $\mathbf K_{\rm oms}$ of the
covariance, depends on the six light travel times, which drift by a few $10^{-4}$ within a 7-day
segment. That moves the dips by tens of bins. The periodogram of a slowly drifting process is the
time average of the instantaneous spectrum, so the model averages the kernels over 8 epochs spread
across the segment; the averaged dip is wider and shallower than any instantaneous one.""")
code(r"""epochs = model_full.ltt_epochs
ltts = np.atleast_2d(model_full.ltts)
print("LTT drift over the segment per link [ms]:", np.round(1e3 * (ltts[-1] - ltts[0]), 2))
sel = (freq > 0.0885) & (freq < 0.0922)
fg = freq[sel]
fig, ax = plt.subplots(figsize=(9, 4))
for e in range(len(epochs)):
    _, Kt, _ = _frozen_kernels(fg, ltts[e:e + 1])
    ax.semilogy(fg, np.real(Kt[:, 0, 0]), lw=0.7, color=plt.cm.viridis(e / 7), label=f"epoch {e} ({(epochs[e]-t0)/86400:.1f} d)")
_, Kt_avg, _ = _frozen_kernels(fg, ltts[:1])
Kavg = np.mean([np.real(_frozen_kernels(fg, ltts[e:e + 1])[1][:, 0, 0]) for e in range(len(epochs))], axis=0)
ax.semilogy(fg, Kavg, "k", lw=1.8, label="average over the 8 epochs (used by the model)")
ax.set_xlabel("f [Hz]"); ax.set_ylabel(r"$[K_{\rm tm}]_{XX}$"); ax.legend(fontsize=7, ncol=2)
ax.set_title("test-mass kernel around the 90 mHz dip at the 8 epochs of the segment")
plt.tight_layout(); save(fig, "fig03_geometry_drift.png"); plt.show()""")

md(r"""## 4. The data model at the injected spectra, stage by stage

At each dip, for the X channel: the instrument covariance $\mathbf C$ (deep dip), the filtered
$R\,\mathbf C$ (a scale, visible only above 50 mHz), the filtered plus aliased $R\mathbf C+\mathbf A$
(the aliased power fills the 60 and 90 mHz dips), and finally the taper-convolved
$k\ast(R\mathbf C+\mathbf A)$, which also fills the 30 mHz dip with leakage from its shoulders. The
table gives the whitened residual $q_j$ (mean 3 for a correct covariance) at each stage: only the
last stage is consistent everywhere.""")
code(r"""C_taper0 = model_taper(freq, x0)                     # k ⊛ C
C_cond0 = model_full.conditioned(freq, x0)            # R C + A (no taper)
C_full0 = model_full(freq, x0)                        # k ⊛ (R C + A)
wc = wi["kernel_sum"]
stages = {
    r"$C$ (instrument)": C_inst0,
    r"$R\,C$": R[:, None, None] * C_inst0,
    r"$R\,C + A$": C_cond0,
    r"$k \ast (R\,C + A)$ (data model)": C_full0,
}
def dip_centres(C):
    Cxx = np.real(C[:, 0, 0]); out = []
    for f0 in (0.03, 0.06, 0.09):
        s = (freq > 0.97 * f0) & (freq < 1.03 * f0); out.append(int(np.flatnonzero(s)[np.argmin(Cxx[s])]))
    return out
centres = dip_centres(C_inst0)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, j in zip(axes, centres):
    s = (freq > freq[j] - 0.003) & (freq < freq[j] + 0.003)
    ax.semilogy(freq[s], P[s, 0], color="0.8", lw=0.5, label="periodogram X")
    for (lab, C), col in zip(stages.items(), ("C0", "C1", "C2", "C3")):
        ax.semilogy(freq[s], np.real(C[s, 0, 0]), color=col, lw=1.2 if col == "C3" else 0.9, label=lab)
    ax.set_title(f"dip at {freq[j]*1e3:.1f} mHz"); ax.set_xlabel("f [Hz]")
axes[0].set_ylabel("S_X [1/Hz]"); axes[0].legend(fontsize=7)
plt.tight_layout(); save(fig, "fig04_model_stages_at_dips.png"); plt.show()

def whitened(C):
    inv, _ = _inverse_and_logdet_3x3(np.asarray(C))
    return (2 * dt / N) * np.real(np.einsum("fi,fij,fj->f", np.conj(data_arr), inv, data_arr))
edges = np.array([1e-4, 1e-3, 1e-2, 3e-2, 5e-2, 6e-2, 7e-2, 8e-2, 9e-2, 0.1])
stage_q = {"taper only k⊛C": whitened(C_taper0), "R·(k⊛C)": whitened(R[:, None, None] * C_taper0),
           "R·(k⊛C) + Σk·A": whitened(R[:, None, None] * C_taper0 + wc * A0), "full k⊛(RC+A)": whitened(C_full0)}
print("mean whitened residual at the injected spectra (expect 3):")
print("band [Hz]        " + "".join(f"{k:>18s}" for k in stage_q) + "      1σ")
for a, b in zip(edges[:-1], edges[1:]):
    s = (freq >= a) & (freq < b)
    print(f"{a:7.4f}-{b:7.4f}  " + "".join(f"{q[s].mean():18.2f}" for q in stage_q.values()) + f"   {np.sqrt(3/s.sum()):.3f}")
for j in centres:
    print(f"dip {freq[j]:.4f} Hz ±20  " + "".join(f"{q[j-20:j+21].mean():18.2f}" for q in stage_q.values()) + "   0.27")""")

md(r"""## 5. Monte Carlo check of $R$ through MojitoProcessor's own code

Unit-variance white noise at 4 Hz (one-sided PSD $2\Delta t$ = 0.5 Hz⁻¹) is pushed through
`SignalProcessor.filter` and `SignalProcessor.downsample` with the recorded settings, and the
averaged periodogram of the output is compared with $\sum_k R(f+kf_{\rm s})\times 0.5$. This checks
the $|H|^4$ of the zero-phase filter, the FIR design, the absence of any $1/D$ factor, and the alias
fold, independently of the noise model. Each 6-day chunk is trimmed by a quarter at both ends and
lightly tapered, as the pipeline does, because the 5 µHz high-pass rings for about a day at the
edges; the lowest band still carries a percent-level residual of that transient.""")
code(r"""from MojitoProcessor.process.sigprocess import SignalProcessor
from scipy.signal.windows import tukey
rng = np.random.default_rng(1)
n_chunks, n_in = 12, 2**21
fs_in, fs_out = proc["fs_in"], proc["fs_out"]
acc = None
t_mc = time.perf_counter()
for _ in range(n_chunks):
    sp = SignalProcessor({"X": rng.standard_normal(n_in)}, fs=fs_in)
    sp.filter(low=proc["filter"]["highpass_cutoff"], high=proc["filter"]["lowpass_cutoff"], order=proc["filter"]["order"])
    sp.downsample(target_fs=fs_out, window=("kaiser", proc["downsample"]["kaiser_window"]))
    y = sp.data["X"]; y = y[len(y) // 4: -len(y) // 4]          # drop the edge transients
    w = tukey(len(y), 0.1)
    f_mc = np.fft.rfftfreq(len(y), 1 / fs_out)
    P_mc = 2 * (1 / fs_out) / len(y) * np.abs(np.fft.rfft(y * w)) ** 2 / np.mean(w**2)
    acc = P_mc if acc is None else acc + P_mc
P_mc = acc / n_chunks
pred = sum(conditioning_response(np.abs(f_mc + k * fs_out), proc) for k in [0] + alias_offsets(proc)) * 2 / fs_in
pred_noalias = conditioning_response(f_mc, proc) * 2 / fs_in
print(f"{n_chunks} chunks of {n_in} samples in {time.perf_counter() - t_mc:.0f} s")
e_mc = np.geomspace(3e-4, fs_out / 2, 25)
ratio = [P_mc[(f_mc >= a) & (f_mc < b)].mean() / pred[(f_mc >= a) & (f_mc < b)].mean() for a, b in zip(e_mc[:-1], e_mc[1:])]
ratio_na = [P_mc[(f_mc >= a) & (f_mc < b)].mean() / pred_noalias[(f_mc >= a) & (f_mc < b)].mean() for a, b in zip(e_mc[:-1], e_mc[1:])]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].loglog(f_mc[1:], P_mc[1:], color="0.7", lw=0.5, label="averaged periodogram (MojitoProcessor)")
ax[0].loglog(f_mc[1:], pred[1:], "C3", lw=1.2, label=r"$\sum_k R(f+kf_s)\cdot 2\Delta t$")
ax[0].loglog(f_mc[1:], pred_noalias[1:], "C0", lw=0.8, ls="--", label="without the aliased terms")
ax[0].set_xlabel("f [Hz]"); ax[0].set_ylabel("PSD [1/Hz]"); ax[0].legend(fontsize=7); ax[0].set_title("white noise through filter + decimation")
fc = np.sqrt(e_mc[:-1] * e_mc[1:])
ax[1].semilogx(fc, ratio, "o-", ms=3, color="C3", label="measured / predicted (with aliases)")
ax[1].semilogx(fc, ratio_na, "s--", ms=3, color="C0", label="measured / predicted (no aliases)")
ax[1].axhline(1, color="k", lw=0.8); ax[1].set_ylim(0.9, 1.6); ax[1].set_xlabel("f [Hz]"); ax[1].legend(fontsize=7)
ax[1].set_title("band ratios (1σ from 0.07 at 0.3 mHz to 0.01 at 0.1 Hz)")
print("measured / predicted per band:", " ".join(f"{a:.1e}:{r:.3f}" for a, r in zip(e_mc[:-1], ratio)))
plt.tight_layout(); save(fig, "fig05_response_monte_carlo.png"); plt.show()""")

md(r"""## 6. The fit and its whitened residuals

The maximum-likelihood knot values come from `conditioned_mle.ipynb` (multi-start L-BFGS-B on the
full data model, geometry averaged, no null mask). A correct covariance gives $q_j$ with mean 3 at
every bin; the plot shows its mean in 40 log-spaced bands and the table its mean within ±20 bins
of each dip, for the fit with the full model and, for contrast, the fit with the taper-only model.""")
code(r"""z = np.load(MLE_FILE)
x_full, x_taper = z["x_full"], z["x_taper"]
names, knot_f = list(z["names"]), z["knot_f"]
C_data = model_full(freq, x_full)                    # fitted data model
C_inst = model_full.unwindowed(freq, x_full)         # fitted instrument covariance
C_data_taper = model_taper(freq, x_taper)
q_full, q_taper = whitened(C_data), whitened(C_data_taper)
e = np.geomspace(1e-4, 0.1, 41); fc = np.sqrt(e[:-1] * e[1:])
mean_in = lambda q: np.array([q[(freq >= a) & (freq < b)].mean() for a, b in zip(e[:-1], e[1:])])
sig_in = np.array([np.sqrt(3 / ((freq >= a) & (freq < b)).sum()) for a, b in zip(e[:-1], e[1:])])
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.errorbar(fc, mean_in(q_full), yerr=sig_in, fmt="o-", ms=3, color="C3", label="fit: taper + response + alias")
ax.semilogx(fc, mean_in(q_taper), "s--", ms=3, color="C2", label="taper-only fit")
ax.axhline(3, color="k", lw=0.8); ax.set_xscale("log"); ax.set_ylim(0, 8)
ax.set_xlabel("f [Hz]"); ax.set_ylabel("mean whitened residual"); ax.legend(fontsize=8)
ax.set_title("whitened residual of the fits (expect 3)")
plt.tight_layout(); save(fig, "fig06_whitened_residuals.png"); plt.show()
centres = dip_centres(C_inst)
for j in centres:
    print(f"dip {freq[j]:.4f} Hz ±20 bins: full {q_full[j-20:j+21].mean():.2f}   taper-only {q_taper[j-20:j+21].mean():.2f}   (1σ 0.27)")
print(f"whole band: full {q_full.mean():.4f}  taper-only {q_taper.mean():.4f}  (1σ {np.sqrt(3/len(freq)):.4f})")""")

md(r"""## 7. The fitted XYZ spectra and cross-spectra through the dips

Grey: periodogram of the conditioned, tapered data. Red: the fitted data model
$k\ast(R\mathbf C+\mathbf A)$ at the maximum-likelihood knots. Blue: the instrument covariance
$\mathbf C$ of the same fit, i.e. the noise of the instrument before any conditioning, which is
what `get_XYZ_cov` returns for downstream analyses. The zooms are ±4 mHz around each dip for X, Y
and Z.

The second figure does the same for the cross-spectra. The cross-periodogram
$2\Delta t\,\tilde d_i\tilde d_j^*/N$ is an unbiased estimate of $C_{ij}$ bin by bin, but its
magnitude is not: where the coherence is low, as at the dips, $|\tilde d_i\tilde d_j^*|$ scatters at
the level of $\sqrt{S_iS_j}$ however small $|C_{ij}|$ is. The comparison is therefore made on the
real part, averaged over 41 bins, against the real part of the fitted model, with the ±1σ band of
that average, $\sqrt{S_iS_j/2}/\sqrt{41}$, drawn around the model.""")
code(r"""fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
for i, ch in enumerate(XYZ):
    ax = axes[i]
    ax.loglog(freq, P[:, i], color="0.75", lw=0.4, label="periodogram")
    ax.loglog(freq, np.real(C_data[:, i, i]), color="C3", lw=1.0, label="fitted data model  k⊛(RC + A)")
    ax.loglog(freq, np.real(C_inst[:, i, i]), color="C0", lw=0.8, label="fitted instrument covariance C")
    ax.set_ylabel(f"S_{ch} [1/Hz]"); ax.set_ylim(1e-46, 1e-36)
axes[0].legend(fontsize=8, loc="upper left"); axes[-1].set_xlabel("f [Hz]")
axes[0].set_title("segment 0: fitted XYZ spectra over the science band")
plt.tight_layout(); save(fig, "fig07a_fit_full_band.png"); plt.show()

half = 0.004
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for col, j in enumerate(centres):
    s = (freq > freq[j] - half) & (freq < freq[j] + half)
    for row, ch in enumerate(XYZ):
        ax = axes[row, col]
        ax.semilogy(freq[s], P[s, row], color="0.75", lw=0.5)
        ax.semilogy(freq[s], np.real(C_data[s, row, row]), color="C3", lw=1.3, label="fitted data model")
        ax.semilogy(freq[s], np.real(C_inst[s, row, row]), color="C0", lw=0.9, label="fitted instrument C")
        ax.set_title(f"{ch}: dip at {freq[j]*1e3:.1f} mHz", fontsize=10)
        if row == 2: ax.set_xlabel("f [Hz]")
        if col == 0: ax.set_ylabel(f"S_{ch} [1/Hz]")
axes[0, 0].legend(fontsize=8)
fig.suptitle("fitted XYZ spectra zoomed into the three TDI dips", y=1.0)
plt.tight_layout(); save(fig, "fig07b_fit_zoom_dips_xyz.png"); plt.show()""")

code(r"""pairs = [(0, 1, "XY"), (1, 2, "YZ"), (2, 0, "ZX")]
n_avg = 41
box = np.ones(n_avg) / n_avg
P_cross = {lab: (2 * dt / N) * data_arr[:, i] * np.conj(data_arr[:, k]) for i, k, lab in pairs}
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for col, j in enumerate(centres):
    s = (freq > freq[j] - half) & (freq < freq[j] + half)
    for row, (i, k, lab) in enumerate(pairs):
        ax = axes[row, col]
        re_model = np.real(C_data[s, i, k])
        sigma = np.sqrt(np.real(C_data[s, i, i]) * np.real(C_data[s, k, k]) / 2) / np.sqrt(n_avg)
        re_avg = np.convolve(np.real(P_cross[lab]), box, mode="same")[s]
        ax.fill_between(freq[s], re_model - sigma, re_model + sigma, color="C3", alpha=0.2, lw=0, label="model ± 1σ of the average")
        ax.plot(freq[s], re_avg, ".", color="0.4", ms=2, label=f"Re cross-periodogram, {n_avg}-bin average")
        ax.plot(freq[s], re_model, color="C3", lw=1.3, label="Re fitted data model")
        ax.plot(freq[s], np.real(C_inst[s, i, k]), color="C0", lw=0.9, label="Re fitted instrument C")
        scale = np.abs(re_model).max()
        ax.set_yscale("symlog", linthresh=1e-3 * scale)
        ax.set_title(f"Re {lab}: dip at {freq[j]*1e3:.1f} mHz", fontsize=10)
        if row == 2: ax.set_xlabel("f [Hz]")
        if col == 0: ax.set_ylabel(f"Re S_{lab} [1/Hz]")
axes[0, 0].legend(fontsize=7)
fig.suptitle("fitted cross-spectra (real part) zoomed into the three TDI dips", y=1.0)
plt.tight_layout(); save(fig, "fig07c_fit_zoom_dips_csd.png"); plt.show()
# pull of the averaged real part against the model over the whole band (expect mean 0, std 1)
for i, k, lab in pairs:
    re_avg = np.convolve(np.real(P_cross[lab]), box, mode="same")[n_avg:-n_avg:n_avg]
    sig = (np.sqrt(np.real(C_data[:, i, i]) * np.real(C_data[:, k, k]) / 2) / np.sqrt(n_avg))[n_avg:-n_avg:n_avg]
    pull = (re_avg - np.real(C_data[:, i, k])[n_avg:-n_avg:n_avg]) / sig
    print(f"{lab}: pull of the {n_avg}-bin averaged Re cross-periodogram: mean {pull.mean():+.3f}, std {pull.std():.3f}  ({pull.size} independent averages)")""")

code(r"""# The same three dips in the A, E, T combinations (T is the most sensitive to any mismodelling)
U = np.asarray(U_AET)
P_aet = (2 * dt / N) * np.abs(data_arr @ U.T) ** 2
Cd_aet, Ci_aet = rotate_basis(C_data, U, np), rotate_basis(C_inst, U, np)
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for col, j in enumerate(centres):
    s = (freq > freq[j] - half) & (freq < freq[j] + half)
    for row, ch in enumerate("AET"):
        ax = axes[row, col]
        ax.semilogy(freq[s], P_aet[s, row], color="0.75", lw=0.5)
        ax.semilogy(freq[s], np.real(Cd_aet[s, row, row]), color="C3", lw=1.3, label="fitted data model")
        ax.semilogy(freq[s], np.real(Ci_aet[s, row, row]), color="C0", lw=0.9, label="fitted instrument C")
        ax.set_title(f"{ch}: dip at {freq[j]*1e3:.1f} mHz", fontsize=10)
        if row == 2: ax.set_xlabel("f [Hz]")
        if col == 0: ax.set_ylabel(f"S_{ch} [1/Hz]")
axes[0, 0].legend(fontsize=8)
fig.suptitle("the same fit in the A, E, T combinations", y=1.0)
plt.tight_layout(); save(fig, "fig07d_fit_zoom_dips_aet.png"); plt.show()""")

md(r"""## 8. Recovered secondary-noise spectra

The fitted test-mass and readout spectra (the two splines) against the injected requirement
curves, with the free knots marked. The readout knots above 5 mHz, which the data constrain
best, are within 0.01 dex of the injection; the test-mass knots where that component is
subdominant are less constrained and the likelihood is flat along them.""")
code(r"""fgrid = np.geomspace(*SCIENCE_BAND, 800)
n_free_tma = int((~knots["tma"]["ghost_mask"]).sum())
def spectrum(comp, x_free):
    kd = knots[comp]; vals = kd["log10_value"].copy(); vals[~kd["ghost_mask"]] = x_free
    return 10 ** (spline_basis(kd["freq"], fgrid) @ vals)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for c, (comp, unit) in enumerate((("tma", "m² s⁻⁴ Hz⁻¹"), ("oms", "m² Hz⁻¹"))):
    sl = slice(0, n_free_tma) if comp == "tma" else slice(n_free_tma, None)
    S0, Sf = spectrum(comp, z["x0"][sl]), spectrum(comp, x_full[sl])
    axes[0, c].loglog(fgrid, S0, "k", lw=1.5, label="injected"); axes[0, c].loglog(fgrid, Sf, "C3", lw=1.0, label="fit")
    axes[0, c].plot(knot_f[sl], 10 ** x_full[sl], "o", color="C3", ms=4); axes[0, c].plot(knot_f[sl], 10 ** z["x0"][sl], "k.", ms=6)
    axes[0, c].set_ylabel(f"S_{comp} [{unit}]"); axes[0, c].legend(fontsize=8); axes[0, c].set_title(comp.upper())
    axes[1, c].semilogx(fgrid, Sf / S0 - 1, "C3"); axes[1, c].axhline(0, color="k", lw=0.8); axes[1, c].set_ylim(-0.5, 0.5)
    axes[1, c].set_ylabel("S / S_inj − 1"); axes[1, c].set_xlabel("f [Hz]")
plt.tight_layout(); save(fig, "fig08_recovered_spectra.png"); plt.show()
print("knot        f [Hz]     injected   fit − injected [dex]")
for i, n in enumerate(names):
    print(f"{n:8s} {knot_f[i]:10.4g} {z['x0'][i]:10.3f}   {x_full[i]-z['x0'][i]:+9.4f}")""")

md(r"""## Summary

1. `R(f)` and the alias fold are rebuilt from the file's own processing record and verified by
   Monte Carlo through MojitoProcessor's code (Sec. 5).
2. At the injected spectra the covariance is consistent with the data only when all four
   ingredients are in: taper leakage, filter response, aliased power and the averaged geometry
   (Sec. 4 table).
3. The fit reproduces the data through the three dips in X, Y, Z, in the cross-spectra and in
   A, E, T, with whitened residuals consistent with 3 across the band (Secs. 6–7), and the
   recovered spectra match the injected ones where the data constrain them (Sec. 8).

Figures written to `figures/conditioning_tutorial/`:
`fig01_response_and_aliasing.png`, `fig02_taper_kernel.png`, `fig03_geometry_drift.png`,
`fig04_model_stages_at_dips.png`, `fig05_response_monte_carlo.png`,
`fig06_whitened_residuals.png`, `fig07a_fit_full_band.png`, `fig07b_fit_zoom_dips_xyz.png`,
`fig07c_fit_zoom_dips_csd.png`, `fig07d_fit_zoom_dips_aet.png`, `fig08_recovered_spectra.png`.""")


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
    os.path.dirname(os.path.abspath(__file__)), f"conditioning_tutorial{TAG}.ipynb"
)
nbf.write(nb, out)
print("written", out)
