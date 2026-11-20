# Running the pipeline

## Overview

`lisa-noise` takes the processed file written by MojitoProcessor and a YAML
configuration, fits the two single-link noise spectra of every segment, and
returns a file from which the XYZ noise covariance can be rebuilt on any
frequency grid. One job per segment; `collect` merges them.

![Inputs, stages and outputs of lisa-noise](pipeline.svg)


## Submit to HTCondor

```bash
lisa-noise-pipe submit --config conf.yaml --scheduler condor
```

then submit with

```bash
condor_submit_dag pipeline.submit
```

## Run a single segment directly

```bash
lisa-noise-pipe run --config conf.yaml --segment 0
```

## Windowed (taper-convolved) covariance

The processed segments are tapered (Tukey, α = 0.025 by default) before the FFT.
The exact variance of each frequency bin of tapered data is the circular
convolution of the model covariance with the squared spectral window
(Burke et al., "Zurückbleiben bitte", Eq. 91), applied entry-wise to the
3×3 XYZ cross-spectral matrix. This is what the likelihood uses when

```yaml
modelled:
  windowed_covariance:
    enabled: true          # default
    method: "patches"      # or "exact"
    patch_tol: 1.0e-5
    kernel_tol: 1.0e-10
    window_kwargs: null    # read from /pipeline_params/window in the data file
```

`method: exact` convolves the whole band by FFT on every likelihood call.
`method: patches` (default) does so only on the regions where leakage reshapes
the covariance — the TDI transfer nulls and the steep low-frequency band edge,
located at set-up from the exact convolution of the seed model — and scales
the covariance by `mean(w²)` elsewhere, where the two agree to better than
`patch_tol`. The pipeline logs the patches and the maximum deviation from the
exact convolution at the seed.

The null mask is built from the untapered covariance in both modes. The
covariance returned by `get_XYZ_cov` (the model from `model_from_result`)
remains the untapered instrument covariance; `get_XYZ_data_cov` (the model
from `data_model_from_result`) gives the conditioned, taper-convolved one a
result was fit with (`lisa-noise-verify` overlays it automatically). Fitted PSDs are higher
by `mean(w²)` (≈ 1.6 % for α = 0.025) than fits made without the window,
which absorbed the taper's power loss into the spectrum.

## Geometry drift and the null mask

The arm lengths change by a few 1e-4 over a 7-day segment, which moves the
TDI transfer nulls by tens of frequency bins. A geometry frozen at the segment
start therefore mis-places the nulls even with the windowed covariance. With

```yaml
modelled:
  geometry:
    n_ltt_epochs: 8
```

(the default) the frozen TDI kernels are averaged over that many epochs
spread across the segment, i.e. the model is the time-averaged spectrum of the
drifting geometry. The averaging is parameter-independent, so it costs nothing
per likelihood call; `n_ltt_epochs: 1` recovers the geometry at the segment
start only. With the windowed covariance and the averaged geometry the whitened
residuals are statistically consistent through the nulls, and the null mask can
be switched off with `modelled.mask.enabled: false`: the bins around the nulls
carry about 1 % of the information on any knot, so masking them changes no
inferred parameter beyond its uncertainty, and leaving them in removes a
threshold-dependent step. The mask remains essential for the untapered
covariance or a geometry frozen at the segment start.

## Filter and decimation response

MojitoProcessor high-passes (or band-passes) the record with a zero-phase
Butterworth filter and, optionally, decimates it with a Kaiser-windowed FIR
(`scipy.signal.resample_poly`) before cutting and tapering the segments. Both
are linear and time invariant, so on a stationary process they multiply the
covariance by a known, channel-independent factor
`R(f) = |H_bw(f)|⁴ |H_fir(f)|²` (the fourth power because the Butterworth is
applied forwards and backwards), and the decimation to `fs_out` folds the power
above `fs_out / 2` back into the band:

```
C_data(f) = k ⊛ [ R(f) C(f) + Σ_{k≠0} R(|f + k fs_out|) C(|f + k fs_out|) ]
```

With

```yaml
modelled:
  conditioning_response:
    enabled: true
```

(the default) the filter and decimation settings are read from
`/pipeline_params` of the processed file (the Level-1 rate is inferred from the
raw light-travel-time samples stored alongside) and both effects are folded
into the frozen TDI kernels at set-up; the per-call cost of the likelihood is
unchanged. The aliased power is evaluated with the fitted splines where its
source frequency lies inside the knot range and with the parametric seed shape
beyond the upper ghost knot. `unwindowed()` and `get_XYZ_cov` still return the
instrument covariance; `conditioned()` returns `R C + A` before the taper.

Two things to keep in mind with MojitoProcessor's defaults (4 Hz → 0.2 Hz,
Kaiser β = 5, low-pass at 0.16 Hz): Nyquist of the decimated data coincides
with the top of the science band, so 85–100 mHz is the anti-alias filter's
transition band mirrored onto itself (`R(0.1 Hz) ≈ 0.19`), and the aliased
power dominates the region around the 60 mHz null. Both are modelled, but the
second means the fit relies on the spectrum above the band being close to the
seed's parametric shape; with data whose spectrum above the band is not known,
use a longer anti-alias FIR (a 120–140 dB Kaiser design of 1600–2400 taps
passed to `resample_poly` as an explicit window) so that the aliased power is
negligible everywhere but the very bottom of the nulls.
