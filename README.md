# lisa-noise

[![Coverage report](https://uk-lisa-gs.github.io/lisa-noise/coverage-badge.svg)](https://uk-lisa-gs.github.io/lisa-noise/coverage.xml) [![Pipeline Status](https://github.com/uk-lisa-gs/lisa-noise/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/uk-lisa-gs/lisa-noise/actions/workflows/test.yml) [![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://uk-lisa-gs.github.io/lisa-noise/) [![arXiv](https://img.shields.io/badge/arXiv-2610.28726-b31b1b)](https://arxiv.org/abs/2610.28726)

`lisa-noise` is a Python package that estimates the instrumental noise of the
Laser Interferometer Space Antenna (LISA) from the Michelson-like TDI
observables X, Y and Z. It is described in
[Noisy Pipelines I](https://arxiv.org/abs/2610.28726).

**Documentation: <https://uk-lisa-gs.github.io/lisa-noise/>**

## What it does

`lisa-noise` takes TDI data that
[MojitoProcessor](https://github.com/OllieBurke/MojitoProcessor) has filtered,
cut into segments and tapered. It fits the noise of each segment in the
frequency domain and writes one HDF5 file from which the 3×3 XYZ noise
covariance can be rebuilt on any frequency grid.

![Data flow of the modelled lisa-noise pipeline](https://raw.githubusercontent.com/uk-lisa-gs/lisa-noise/main/docs/pipeline.svg)

The documentation shows how to
[fit the noise](https://uk-lisa-gs.github.io/lisa-noise/fitting.html),
[read a fitted covariance](https://uk-lisa-gs.github.io/lisa-noise/covariance.html)
into another analysis, and
[use the likelihood](https://uk-lisa-gs.github.io/lisa-noise/likelihood.html)
to fit the noise together with other parameters.

## Installation

### Pip

```bash
pip install lisa-noise
```

### Dev

`lisa-noise` needs Python 3.12 or later and
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/uk-lisa-gs/lisa-noise.git
cd lisa-noise
uv venv
source .venv/bin/activate
uv pip install .
```

See the
[installation page](https://uk-lisa-gs.github.io/lisa-noise/installation.html)
for the other extras.

## Development

`make dev` sets up an editable install with the pre-commit hooks; `make test`,
`make lint` and `make docs` run the tests, the hooks and the documentation
build. Each target re-syncs `.venv` to its own extra, so `make docs` removes
the `dev` tools and `make test` and `make lint` remove Sphinx. See the
[contributing guide](https://uk-lisa-gs.github.io/lisa-noise/contributing.html).

## Citation

If you use `lisa-noise`, please cite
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

Please also cite MojitoProcessor; its entry is on the
[citation page](https://uk-lisa-gs.github.io/lisa-noise/citation.html).

## License

Apache License 2.0; see [LICENSE](LICENSE).
