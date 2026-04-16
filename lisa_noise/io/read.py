"""
Read and process LISA TDI data from Mojito L1 HDF5 files.

This module provides two functions for ingesting raw LISA data products:

- `read_mojito_data`: Loads TDI observables, light travel times, spacecraft
  orbits, and noise estimates from a Mojito pipeline output file.
- `process_mojito_data`: Applies a configurable processing pipeline to the
  loaded data, including downsampling, bandpass filtering, edge trimming,
  temporal segmentation, and windowing.

EMPTY FOR NOW
"""
