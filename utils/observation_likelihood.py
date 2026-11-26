"""Canonical observation-likelihood configuration for production entry points."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

import numpy as np
import torch

from forward_operator.likelihoods import infer_fixed_variance, reference_variance_like
from utils.pixel_validity import attach_measurement_context


_ALLOWED_OBSERVATION_LIKELIHOODS = {
    "gaussian_varmap",
    "poisson_gaussian_model_var",
}


def _cfg_get(config, key, default=None):
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    getter = getattr(config, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    return getattr(config, key, default)


def _is_null(value) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in {"", "none", "null", "~"}


def _per_band_values(value, bands, *, name: str):
    if _is_null(value):
        return None
    if isinstance(value, Mapping):
        missing = [band for band in bands if band not in value]
        if missing:
            raise ValueError(f"{name} is missing band(s) {missing}; bands={bands}")
        return [value[band] for band in bands]
    if isinstance(value, (list, tuple)):
        if len(value) == 1 and len(bands) > 1:
            return list(value) * len(bands)
        if len(value) != len(bands):
            raise ValueError(f"{name} has length {len(value)} but bands has length {len(bands)}")
        return list(value)
    return [value for _ in bands]


def _band_tensor(values, measurement: torch.Tensor, *, name: str) -> torch.Tensor:
    vals = torch.as_tensor(values, dtype=measurement.dtype, device=measurement.device)
    if vals.ndim != 1 or int(vals.numel()) != int(measurement.shape[1]):
        raise ValueError(
            f"{name} must resolve to one value per measurement band; got {tuple(vals.shape)} "
            f"for C={int(measurement.shape[1])}"
        )
    return vals.view(1, int(measurement.shape[1]), 1, 1)


def _fits_calibration_values(observation_meta, section: str, key: str, bands):
    calibration = _cfg_get(observation_meta, "fits_calibration", None)
    if not isinstance(calibration, Mapping):
        return None
    entries = calibration.get(section)
    if not isinstance(entries, (list, tuple)) or len(entries) != len(bands):
        return None
    values = []
    for band, entry in zip(bands, entries):
        if not isinstance(entry, Mapping):
            return None
        entry_band = str(entry.get("band", band))
        if entry_band != str(band):
            raise ValueError(
                f"FITS calibration band ordering mismatch: expected {band!r}, got {entry_band!r}"
            )
        values.append(entry.get(key))
    return values


def _require_finite_positive(values, *, name: str):
    out = []
    for value in values:
        try:
            scalar = float(value)
        except Exception as exc:
            raise ValueError(f"{name} must contain finite positive values, got {value!r}") from exc
        if not np.isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"{name} must contain finite positive values, got {value!r}")
        out.append(scalar)
    return out


def _validate_electron_rate_units(values, bands):
    if values is None or len(values) != len(bands):
        raise ValueError(
            "poisson_gaussian_model_var requires BUNIT metadata for every observation band"
        )
    allowed = {
        "ELECTRONS/S",
        "ELECTRON/S",
        "E-/S",
        "ELECTRONS/S/PIXEL",
        "ELECTRON/S/PIXEL",
    }
    for band, value in zip(bands, values):
        token = str(value or "").upper().replace(" ", "")
        if token not in allowed:
            raise ValueError(
                "poisson_gaussian_model_var currently requires electron-rate science units; "
                f"band={band!r} has BUNIT={value!r}"
            )


def _explicit_fixed_variance(
    *,
    dataset,
    configured_value,
    measurement: torch.Tensor,
    bands,
):
    dataset_map = getattr(dataset, "fixed_variance", None)
    has_dataset_map = torch.is_tensor(dataset_map)
    has_value = not _is_null(configured_value)
    if has_dataset_map == has_value:
        raise ValueError(
            "fixed_variance_source='explicit' requires exactly one of "
            "data.fixed_variance_paths or observation_likelihood.model_variance.fixed_variance_value"
        )
    if has_dataset_map:
        fixed = dataset_map.to(dtype=measurement.dtype, device=measurement.device)
        if fixed.ndim != 3 or tuple(fixed.shape) != tuple(measurement.shape[1:]):
            raise ValueError(
                f"Dataset fixed variance has shape {tuple(fixed.shape)}, expected {tuple(measurement.shape[1:])}"
            )
        return fixed.unsqueeze(0).expand(int(measurement.shape[0]), *fixed.shape)
    values = _per_band_values(configured_value, bands, name="fixed_variance_value")
    fixed = _band_tensor(values, measurement, name="fixed_variance_value")
    if not bool(torch.isfinite(fixed).all()) or bool((fixed < 0).any()):
        raise ValueError("fixed_variance_value must be finite and non-negative")
    return fixed


def configure_observation_likelihood(
    *,
    operator,
    config,
    dataset,
    measurement: torch.Tensor,
    sigma: torch.Tensor,
    valid_pixel_mask,
    observation_meta,
):
    """Attach one authoritative observation-likelihood context to ``operator``.

    The default remains ``gaussian_varmap``.  The model-dependent variance mode
    requires explicit FITS calibration (or explicit scalar overrides) and never
    falls back to the fixed Gaussian likelihood on validation failure.
    """
    mode = str(_cfg_get(config, "mode", "gaussian_varmap") or "gaussian_varmap").strip().lower()
    if mode not in _ALLOWED_OBSERVATION_LIKELIHOODS:
        raise ValueError(
            f"observation_likelihood.mode must be one of {sorted(_ALLOWED_OBSERVATION_LIKELIHOODS)}, "
            f"got {mode!r}"
        )

    noise_err_is_variance = bool(getattr(dataset, "noise_err_is_variance", False))

    # Detector/display context is distinct from scientific likelihood support.
    # Source-plane observations intentionally zero the likelihood measurement and
    # sanitize its sigma outside the active ring masks, but foreground-amplitude
    # setup and full-measurement diagnostics still need the authoritative detector
    # science/noise/validity arrays. Attach that context independently of the
    # selected likelihood mode so Gaussian and model-variance observations obey
    # the same ownership contract.
    display_valid = getattr(dataset, "display_valid_pixel_mask", None)
    if display_valid is not None:
        operator.detector_valid_pixel_mask = torch.as_tensor(
            display_valid, device=operator.device, dtype=torch.bool
        )
    display_measurement = getattr(dataset, "display_y_obs_raw", None)
    if display_measurement is not None:
        operator.display_observation = torch.as_tensor(
            display_measurement, device=operator.device, dtype=measurement.dtype
        )
    display_sigma = getattr(dataset, "display_sigma_obs", None)
    if display_sigma is not None:
        operator.detector_noise_err = torch.as_tensor(
            display_sigma, device=operator.device, dtype=sigma.dtype
        )

    if mode == "gaussian_varmap":
        attach_measurement_context(
            operator,
            noise_err=sigma,
            noise_err_is_variance=noise_err_is_variance,
            valid_pixel_mask=valid_pixel_mask,
        )
        # set_measurement_context defaults detector validity/noise to likelihood
        # context, so restore the broader display context after attachment.
        if display_valid is not None:
            operator.detector_valid_pixel_mask = torch.as_tensor(
                display_valid, device=operator.device, dtype=torch.bool
            )
        if display_sigma is not None:
            operator.detector_noise_err = torch.as_tensor(
                display_sigma, device=operator.device, dtype=sigma.dtype
            )
        operator.noise_type = mode
        return {"mode": mode}

    model_cfg = _cfg_get(config, "model_variance", None)
    fixed_source = str(
        _cfg_get(model_cfg, "fixed_variance_source", "infer_from_total") or "infer_from_total"
    ).strip().lower()
    if fixed_source not in {"infer_from_total", "explicit"}:
        raise ValueError(
            "observation_likelihood.model_variance.fixed_variance_source must be "
            "'infer_from_total' or 'explicit'"
        )

    bands = [str(b) for b in getattr(dataset, "bands", [f"band{i}" for i in range(measurement.shape[1])])]
    if len(bands) != int(measurement.shape[1]):
        raise ValueError(
            f"Dataset bands={bands} do not match measurement channels C={int(measurement.shape[1])}"
        )

    bunit_values = _fits_calibration_values(observation_meta, "image", "BUNIT", bands)
    _validate_electron_rate_units(bunit_values, bands)

    exposure_values = _per_band_values(
        _cfg_get(model_cfg, "exposure_time_s", None),
        bands,
        name="exposure_time_s",
    )
    if exposure_values is None:
        exposure_values = _fits_calibration_values(observation_meta, "image", "EXPTIME", bands)
        if exposure_values is None or any(value is None for value in exposure_values):
            raise ValueError(
                "poisson_gaussian_model_var requires EXPTIME for every band; provide FITS metadata "
                "or observation_likelihood.model_variance.exposure_time_s"
            )
    exposure_values = _require_finite_positive(exposure_values, name="exposure_time_s")

    corr_values = _per_band_values(
        _cfg_get(model_cfg, "noise_correlation_factor", None),
        bands,
        name="noise_correlation_factor",
    )
    if corr_values is None:
        corr_values = _fits_calibration_values(observation_meta, "noise", "NOISECOR", bands)
        if corr_values is None or any(value is None for value in corr_values):
            raise ValueError(
                "poisson_gaussian_model_var requires NOISECOR for every band; provide noise FITS metadata "
                "or observation_likelihood.model_variance.noise_correlation_factor"
            )
    corr_values = _require_finite_positive(corr_values, name="noise_correlation_factor")

    variance_floor = float(_cfg_get(model_cfg, "variance_floor", 1.0e-12))
    if not np.isfinite(variance_floor) or variance_floor <= 0.0:
        raise ValueError("model_variance.variance_floor must be finite and positive")
    negative_tolerance = float(
        _cfg_get(model_cfg, "negative_fixed_variance_tolerance", 1.0e-12)
    )
    if not np.isfinite(negative_tolerance) or negative_tolerance < 0.0:
        raise ValueError(
            "model_variance.negative_fixed_variance_tolerance must be finite and non-negative"
        )

    exposure = _band_tensor(exposure_values, measurement, name="exposure_time_s")
    corr = _band_tensor(corr_values, measurement, name="noise_correlation_factor")
    reference_variance = reference_variance_like(
        sigma,
        measurement,
        noise_err_is_variance=noise_err_is_variance,
        variance_floor=variance_floor,
    )

    if fixed_source == "infer_from_total":
        if torch.is_tensor(getattr(dataset, "fixed_variance", None)):
            raise ValueError(
                "data.fixed_variance_paths is configured but fixed_variance_source='infer_from_total'; "
                "select fixed_variance_source='explicit' to use that map"
            )
        fixed_variance = infer_fixed_variance(
            measurement,
            reference_variance,
            exposure_time=exposure,
            noise_correlation_factor=corr,
            valid_pixel_mask=valid_pixel_mask,
            negative_tolerance=negative_tolerance,
        )
    else:
        fixed_variance = _explicit_fixed_variance(
            dataset=dataset,
            configured_value=_cfg_get(model_cfg, "fixed_variance_value", None),
            measurement=measurement,
            bands=bands,
        )

    attach_measurement_context(
        operator,
        noise_err=sigma,
        noise_err_is_variance=noise_err_is_variance,
        valid_pixel_mask=valid_pixel_mask,
        model_variance_exposure_time=exposure,
        model_variance_noise_correlation_factor=corr,
        model_variance_fixed_variance=fixed_variance,
        model_variance_variance_floor=variance_floor,
    )
    if display_valid is not None:
        operator.detector_valid_pixel_mask = torch.as_tensor(
            display_valid, device=operator.device, dtype=torch.bool
        )
    if display_sigma is not None:
        operator.detector_noise_err = torch.as_tensor(
            display_sigma, device=operator.device, dtype=sigma.dtype
        )
    operator.noise_type = mode
    return {
        "mode": mode,
        "fixed_variance_source": fixed_source,
        "exposure_time_s": list(exposure_values),
        "noise_correlation_factor": list(corr_values),
        "variance_floor": variance_floor,
        "negative_fixed_variance_tolerance": negative_tolerance,
    }
