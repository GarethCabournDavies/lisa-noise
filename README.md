# lisa-noise

[![Coverage report](https://uk-lisa-gs.github.io/lisa-noise/coverage-badge.svg)](https://uk-lisa-gs.github.io/lisa-noise/coverage.xml) [![Pipeline Status](https://github.com/uk-lisa-gs/lisa-noise/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/uk-lisa-gs/lisa-noise/actions/workflows/test.yml) [![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://uk-lisa-gs.github.io/lisa-noise/) [![arXiv](https://img.shields.io/badge/arXiv-2610.28726-b31b1b)](https://arxiv.org/abs/2610.28726)

`lisa-noise` is a Python package that estimates the instrumental noise of the
Laser Interferometer Space Antenna (LISA) from the Michelson-like TDI
observables X, Y and Z. It is described in
[Noisy Pipelines I](https://arxiv.org/abs/2610.28726).

[What it does](#what-it-does) ·
[Installation](#installation) ·
[Quick start](#quick-start) ·
[Output](#output) ·
[Documentation](#documentation) ·
[Development](#development) ·
[Citation](#citation)

## What it does

`lisa-noise` takes TDI data that
[MojitoProcessor](https://github.com/OllieBurke/MojitoProcessor) has filtered,
cut into segments and tapered. It fits the noise of each segment in the
frequency domain, treating the noise as stationary within a segment, and writes
one HDF5 file from which the 3×3 XYZ noise covariance can be rebuilt on any
frequency grid.

```
processed file ─┐
                ├─► lisa-noise-pipe run ─► segment_N.h5 ─► collect ─► combined_results.h5
config.yaml ────┘      (one job per segment)                              │
                                                                          ▼
                                                            get_XYZ_cov / get_XYZ_inst_cov
```

For every segment the pipeline:

- fits two single-link noise spectra, the test-mass acceleration noise (TMA)
  and the optical metrology noise (OMS), each a cubic spline in log PSD against
  log frequency;
- propagates them through the TDI-2 transfer functions to the XYZ covariance,
  cross-spectra included;
- models what the conditioning did to the data: the filter and decimation
  response, the aliased power and the taper;
- averages the TDI geometry over the segment, so the drift of the arm lengths
  is accounted for;
- infers the spline knots with the Whittle likelihood, by maximum likelihood
  (`mle`) or with the [eryn](https://github.com/mikekatz04/Eryn)
  parallel-tempered sampler (`mcmc`).

There are three ways to use it:

- [fit the noise](https://uk-lisa-gs.github.io/lisa-noise/fitting.html) of a
  processed data file from the command line;
- [read a fitted covariance](https://uk-lisa-gs.github.io/lisa-noise/covariance.html)
  into another analysis;
- [use the likelihood](https://uk-lisa-gs.github.io/lisa-noise/likelihood.html)
  to fit the noise together with other parameters, for example those of a
  signal.

## Installation

`lisa-noise` needs Python 3.12 or later and is installed with
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/uk-lisa-gs/lisa-noise.git
cd lisa-noise
uv venv
source .venv/bin/activate
uv pip install ".[modelled]"
```

The `modelled` extra adds `segwo` and `jax`, which the pipeline needs.
MojitoProcessor is installed as a dependency. The install provides two
commands, `lisa-noise-pipe` and `lisa-noise-verify`.

## Quick start

You need a processed data file written by
[MojitoProcessor](https://github.com/OllieBurke/MojitoProcessor)
([documentation](https://ollieburke.github.io/MojitoProcessor/)): the TDI data
filtered, optionally decimated, cut into segments and tapered. The settings
used are recorded in that file and `lisa-noise` reads them back, so they are
not repeated here.

### 1. Write a configuration

Only the input and the output are required. Everything else has a default,
listed in the
[configuration reference](https://uk-lisa-gs.github.io/lisa-noise/config.html).

```yaml
# conf.yaml
general:
  input_file: "processed_segments.h5"
  output_directory: "results/"
  use_jax: true

inference:
  method: "mle"   # or "mcmc"
```

Relative paths are taken relative to the configuration file.

### 2. Fit the segments

```bash
lisa-noise-pipe run --config conf.yaml       # every segment in turn
lisa-noise-pipe collect --config conf.yaml   # merge the results
```

`run` writes one `segment_N.h5` per segment to the output directory and
`collect` merges them into `combined_results.h5`. Add `--segment 0` to `run`
to fit a single segment. A segment whose file already exists is skipped, so an
interrupted run can be restarted with the same command.

On an HTCondor cluster, run one job per segment, followed by `collect`:

```bash
lisa-noise-pipe submit --config conf.yaml --scheduler condor --submit
```

### 3. Check the fit

```bash
lisa-noise-verify --config conf.yaml --segment 0 --output segment0.png
```

This plots the fitted XYZ and AET spectra over the periodogram of the segment
and prints a whiteness test: under a correct covariance the whitened residual
of each frequency bin follows a Gamma(3, 1) law, with mean 3.

### 4. Use the covariance

```python
import numpy as np
from lisa_noise import get_XYZ_cov, get_XYZ_inst_cov

# Covariance of the conditioned data, on the segment's own frequency grid
freq, cov = get_XYZ_cov("results/combined_results.h5", time=1.245e8)

# Covariance of the instrument noise alone, on any frequency grid
frequency = np.geomspace(1e-4, 1e-1, 1000)
inst_cov = get_XYZ_inst_cov("results/combined_results.h5", frequency, time=1.245e8)
```

Both have shape `(Nf, 3, 3)`: the one-sided XYZ PSDs on the diagonal and the
cross-spectra off it. `time` is a TCB epoch in seconds; the fit of the segment
that contains it is used, or of the nearest one if none does.

- `get_XYZ_cov` is the covariance of the data the fit was made on, with the
  filter, decimation and taper included. Use it to analyse data conditioned in
  the same way.
- `get_XYZ_inst_cov` is the covariance of the instrument noise itself, free of
  the conditioning.

## Output

`combined_results.h5` holds one group per segment (`segment_0`, `segment_1`,
…), each a copy of that segment's `segment_N.h5`. A group stores the fit, not a
covariance: the best-fit value of every spline knot, the posterior samples of
an `mcmc` run, the light travel times, and the knot and conditioning settings
needed to rebuild the covariance. The layout is described in the
[result file reference](https://uk-lisa-gs.github.io/lisa-noise/results.html).

```python
from lisa_noise import read_inference_result

result = read_inference_result("results/segment_0.h5")
result.mle       # {"tma_0": ..., "oms_0": ..., ...}
result.samples   # None for an "mle" run
```

## Documentation

The full documentation is at <https://uk-lisa-gs.github.io/lisa-noise/>.

| Page | Covers |
|------|--------|
| [Fitting the noise](https://uk-lisa-gs.github.io/lisa-noise/fitting.html) | the command-line workflow, step by step |
| [Using a fitted covariance](https://uk-lisa-gs.github.io/lisa-noise/covariance.html) | reading the covariance into another analysis |
| [Using the likelihood](https://uk-lisa-gs.github.io/lisa-noise/likelihood.html) | fitting the noise together with other parameters |
| [The modelled pipeline](https://uk-lisa-gs.github.io/lisa-noise/pipeline.html) | the noise model and how the conditioning enters it |
| [Configuration reference](https://uk-lisa-gs.github.io/lisa-noise/config.html) | every option and its default |
| [Result files](https://uk-lisa-gs.github.io/lisa-noise/results.html) | the layout of the output files |

## Development

```bash
git clone https://github.com/uk-lisa-gs/lisa-noise.git
cd lisa-noise
make dev
```

`make dev` installs the package in editable mode with the `dev` extra and sets
up the pre-commit hooks, which then run on every `git commit`.

| Command | What it does |
|---------|--------------|
| `make dev` | editable install with the `dev` extra, and the pre-commit hooks |
| `make test` | the test suite, with a coverage report |
| `make lint` | the pre-commit hooks on every file: `ruff`, `ruff-format`, `nbstripout`, `uv-lock` |
| `make docs` | the HTML documentation, written to `docs/_build/html/` |

Each target first syncs `.venv` to exactly the extra it needs and uninstalls
everything else. `make docs` therefore removes the `dev` tools, including the
`pre-commit` that `git commit` calls, and `make test` and `make lint` remove
Sphinx. To keep both sets of tools installed, add them together, which removes
nothing, and call the tools through `uv run`:

```bash
uv sync --extra dev --extra docs --inexact
uv run pytest                           # tests
uv run pre-commit run --all-files       # hooks
uv run --extra docs make -C docs html   # documentation
```

The documentation build treats warnings as errors, so a broken link or
cross-reference fails it. Open `docs/_build/html/index.html` to read the
result.

To contribute:

- open an issue to discuss the change before starting work;
- work on a branch named after the issue, e.g. `45-build-io-for-samples`;
- open a pull request against `main`, which is protected.

See the
[contributing guide](https://uk-lisa-gs.github.io/lisa-noise/contributing.html)
for more.

## Citation

If you use `lisa-noise` in your work, please cite the paper that describes it,
[Noisy Pipelines I](https://arxiv.org/abs/2610.28726):

```bibtex
@misc{burke2026noisypipelinesiendtoend,
  title         = {Noisy Pipelines I: An end-to-end pipeline to perform multivariate noise inference for LISA},
  author        = {Ollie Burke and Joseph Bayley and Charlie Hoy and Laura Nuttall},
  year          = {2026},
  eprint        = {2610.28726},
  archivePrefix = {arXiv},
  primaryClass  = {gr-qc},
  url           = {https://arxiv.org/abs/2610.28726},
}
```

Please also cite
[MojitoProcessor](https://doi.org/10.5281/zenodo.19881845), which prepares the
data that `lisa-noise` fits:

```bibtex
@software{mojitoprocessor,
  author    = {Burke, Ollie},
  title     = {MojitoProcessor},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.19881845},
  url       = {https://doi.org/10.5281/zenodo.19881845}
}
```

## Getting help

Questions and bug reports go to the
[issue tracker](https://github.com/uk-lisa-gs/lisa-noise/issues).

## License

`lisa-noise` is released under the Apache License 2.0; see [LICENSE](LICENSE).
