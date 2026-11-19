# lisa-noise

`lisa-noise` estimates the instrument noise of the Laser Interferometer Space
Antenna (LISA) from TDI XYZ data. It takes the processed file written by
[MojitoProcessor](https://github.com/OllieBurke/MojitoProcessor) and a YAML
configuration, fits the noise of every segment, and writes a file from which
the XYZ noise covariance can be rebuilt on any frequency grid.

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
```
