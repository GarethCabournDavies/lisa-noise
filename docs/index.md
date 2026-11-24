# lisa-noise

`lisa-noise` is a Python package that estimates the instrumental noise process of the Laser Interferometer Space Antenna (LISA) from Michelson-like TDI observables $\{X,Y,Z\}$. The python package is described in the manuscript [Noisy Pipelines I](https://arxiv.org/abs/2610.28726). By design, it receives a processed data file written by [MojitoProcessor](https://github.com/OllieBurke/MojitoProcessor) and a YAML configuration. MojitoProcessor will segment the data
into chunks and, assuming local stationarity, `lisa-noise` uses a frequency domain approach to fit the noise process of each individual segment. The output file is written as a HDF5
file as dictionary of segments results, for which the XYZ noise covariance can be rebuilt on any frequency grid. The output file can be read into another analysis, or used to fit the noise together with other parameters in a likelihood.

```
processed file ─┐
                ├─► lisa-noise-pipe run ─► segment_N.h5 ─► collect ─► combined_results.h5
config.yaml ────┘      (one job per segment)                              │
                                                                          ▼
                                                            get_XYZ_inst_cov(path, frequency, time)
```

There are three ways to use it:

- [fit the noise](fitting.md) of a processed data file with the command line;
- [read a fitted covariance](covariance.md) into another analysis;
- [use the likelihood](likelihood.md) to fit the noise together with other
  parameters.

```{toctree}
:maxdepth: 2
:caption: Getting started

installation
```

```{toctree}
:maxdepth: 2
:caption: Usage

fitting
covariance
likelihood
```

```{toctree}
:maxdepth: 2
:caption: Reference

pipeline
config
results
contributing
citation
```
