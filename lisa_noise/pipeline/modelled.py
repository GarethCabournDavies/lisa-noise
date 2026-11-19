# Licensed under an apache style license -- see LICENSE.md
"""The modelled pipeline: spline PSDs propagated through the TDI transfer functions."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from lisa_noise.modelled.compute_covariance import (
    TDI2NoiseModel,
    build_data_model,
    describe,
    ltts_at_epochs,
)
from lisa_noise.modelled.knots import build_knots, free_param_names, knots_record
from lisa_noise.modelled.mask import build_likelihood_mask
from lisa_noise.modelled.prior import build_bounds
from lisa_noise.pipeline.pipeline import _PIPELINE_TYPES, Pipeline, SetupData
from lisa_noise.types import SegmentData

logger = logging.getLogger(__name__)


class ModelledPipeline(Pipeline):
    """Fit TMA and OMS spline PSDs to one segment through the XYZ covariance."""

    def setup_model(self, segment: SegmentData, xp: Any) -> SetupData:
        """Knots → data model → prior bounds → null mask."""
        cfg = self.config["modelled"]
        science_band = self._science_band()
        duration = float(segment.n_samples * segment.delta_t)
        n_ltt_epochs = int(cfg["geometry"]["n_ltt_epochs"])

        knots = build_knots(
            segment.freq,
            science_band=science_band,
            instru_cfg=cfg["instrument"],
            n_oms_knots=int(cfg["knots"]["n_oms_knots"]),
        )
        ltts = ltts_at_epochs(segment.ltts, segment.t0, duration, n_ltt_epochs)

        # The settings the model is built from are stored with the result.
        settings = data_model_settings(cfg, segment)
        model = build_data_model(segment.freq, ltts, knots, xp, **settings)
        for line in describe(model):
            logger.info("[segment %d] %s", self.segment_idx, line)

        width = float(self.config["prior"]["width_dex"])
        bounds, x0 = build_bounds(
            knots, prior_width_dominant=width, prior_width_subdominant=width
        )
        mask = self._null_mask(
            cfg, segment, ltts, knots, x0, tapered=bool(settings["taper"])
        )

        return SetupData(
            model_name="modelled",
            science_band=science_band,
            model_callable=model,
            x0=x0,
            bounds=bounds,
            param_names=free_param_names(knots),
            mask=mask,
            geometry={
                "t0": float(segment.t0),
                "ltts": ltts[0] if n_ltt_epochs == 1 else ltts,
                "duration": duration,
                "n_ltt_epochs": n_ltt_epochs,
            },
            output_extras={"knots": knots_record(knots), "data_model": settings},
        )

    def _null_mask(self, cfg, segment, ltts, knots, x0, tapered) -> np.ndarray | None:
        """Mask of the bins to keep, found on the untapered instrument covariance
        so it does not depend on the taper (leakage fills the nulls)."""
        options = dict(cfg["mask"])
        if not options.pop("enabled"):
            if not tapered:
                logger.warning(
                    "[segment %d] Null mask disabled with the untapered covariance: "
                    "the model is singular at the TDI nulls where the data have a "
                    "leaked floor, and the fit will be badly biased. Enable "
                    "modelled.windowed_covariance or re-enable the mask.",
                    self.segment_idx,
                )
            return None
        instrument = TDI2NoiseModel(segment.freq, ltts, knots)
        mask = build_likelihood_mask(
            segment.freq, instrument(segment.freq, x0), **options
        )
        logger.info(
            "[segment %d] Null mask excludes %d of %d bins",
            self.segment_idx,
            int((~mask).sum()),
            int(mask.size),
        )
        return mask


def data_model_settings(cfg: dict, segment: SegmentData) -> dict[str, Any]:
    """Keyword arguments of ``build_data_model``: the options from the config,
    the taper and conditioning from what the data file records."""
    window, response = cfg["windowed_covariance"], cfg["conditioning_response"]
    if response["enabled"] and segment.processing_kwargs is None:
        logger.warning(
            "conditioning_response is enabled but the data file carries no "
            "/pipeline_params record; the filter and decimation are not modelled."
        )
    # The file records the taper that was applied; the config entry is for
    # files without a record and must otherwise be identical to it.
    in_file, in_config = segment.window_kwargs, window["window_kwargs"]
    taper = in_file or in_config
    if window["enabled"] and not taper:
        raise ValueError(
            "windowed_covariance is enabled but the data file records no taper. "
            "Set modelled.windowed_covariance.window_kwargs "
            "(e.g. {window: tukey, alpha: 0.025}) or disable it."
        )
    if window["enabled"] and in_file and in_config and dict(in_file) != dict(in_config):
        raise ValueError(
            "windowed_covariance.window_kwargs disagrees with the taper recorded "
            f"in the data file: config {dict(in_config)}, file {dict(in_file)}."
        )
    return {
        "instru_cfg": dict(cfg["instrument"]),
        "processing": segment.processing_kwargs if response["enabled"] else None,
        "taper": dict(taper) if window["enabled"] else None,
        "n_samples": int(segment.n_samples),
        "delta_t": float(segment.delta_t),
        "method": window["method"],
        "patch_tol": window["patch_tol"],
        "kernel_tol": window["kernel_tol"],
    }


_PIPELINE_TYPES["modelled"] = ModelledPipeline
