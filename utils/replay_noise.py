"""Scientific measurement-noise models for reconstruction replay.

The empirical replay model is calibrated once from the original observation and
reference sigma map, then evaluated on the clean replay measurement.  It does
not own Gaussian realization RNG or likelihood semantics; those remain in
``utils.reconstruction_replay`` and the operator respectively.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import torch
from scipy.optimize import least_squares

from forward_operator.likelihoods import fixed_plus_signal_variance


EMPIRICAL_SIGNAL_GAUSSIAN = "empirical_signal_gaussian"
REFERENCE_FIXED = "reference_fixed"
REPLAY_NOISE_MODELS = frozenset({REFERENCE_FIXED, EMPIRICAL_SIGNAL_GAUSSIAN})
DEFAULT_REPLAY_VARIANCE_FLOOR = 1.0e-12


@dataclass(frozen=True)
class EmpiricalReplayNoiseCalibration:
    """Per-band coefficients for ``V = V0 + alpha * max(I, 0)``."""

    fixed_variance_by_band: torch.Tensor
    signal_variance_coefficient_by_band: torch.Tensor
    valid_pixel_count_by_band: Tuple[int, ...]
    signal_dynamic_range_by_band: Tuple[float, ...]
    intensity_variance_correlation_by_band: Tuple[float | None, ...]
    median_absolute_variance_residual_by_band: Tuple[float, ...]
    variance_floor: float = DEFAULT_REPLAY_VARIANCE_FLOOR
    fit_kind: str = "bounded_soft_l1_fixed_plus_signal_variance"

    def __post_init__(self) -> None:
        fixed = torch.as_tensor(self.fixed_variance_by_band, dtype=torch.float64).reshape(-1).cpu()
        coeff = torch.as_tensor(
            self.signal_variance_coefficient_by_band, dtype=torch.float64
        ).reshape(-1).cpu()
        if fixed.shape != coeff.shape or fixed.numel() < 1:
            raise ValueError("Replay-noise calibration requires matching non-empty per-band coefficients.")
        if not bool(torch.isfinite(fixed).all()) or bool((fixed < 0).any()):
            raise ValueError("Replay-noise fixed variance must be finite and non-negative.")
        if not bool(torch.isfinite(coeff).all()) or bool((coeff < 0).any()):
            raise ValueError("Replay-noise signal variance coefficient must be finite and non-negative.")
        floor = float(self.variance_floor)
        if not np.isfinite(floor) or floor <= 0.0:
            raise ValueError("Replay-noise variance_floor must be finite and positive.")
        band_count = int(fixed.numel())
        for name, values in (
            ("valid_pixel_count_by_band", self.valid_pixel_count_by_band),
            ("signal_dynamic_range_by_band", self.signal_dynamic_range_by_band),
            ("intensity_variance_correlation_by_band", self.intensity_variance_correlation_by_band),
            ("median_absolute_variance_residual_by_band", self.median_absolute_variance_residual_by_band),
        ):
            if len(values) != band_count:
                raise ValueError(
                    f"Replay-noise calibration {name} has {len(values)} entries, expected {band_count}."
                )
        object.__setattr__(self, "fixed_variance_by_band", fixed)
        object.__setattr__(self, "signal_variance_coefficient_by_band", coeff)
        object.__setattr__(self, "variance_floor", floor)

    @property
    def num_bands(self) -> int:
        return int(self.fixed_variance_by_band.numel())

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "fit_kind": self.fit_kind,
            "variance_model": "V = V0 + alpha * max(I_clean, 0)",
            "fixed_variance_by_band": [float(v) for v in self.fixed_variance_by_band.tolist()],
            "background_sigma_by_band": [
                float(np.sqrt(max(float(v), 0.0))) for v in self.fixed_variance_by_band.tolist()
            ],
            "signal_variance_coefficient_by_band": [
                float(v) for v in self.signal_variance_coefficient_by_band.tolist()
            ],
            "valid_pixel_count_by_band": [int(v) for v in self.valid_pixel_count_by_band],
            "signal_dynamic_range_by_band": [float(v) for v in self.signal_dynamic_range_by_band],
            "intensity_variance_correlation_by_band": [
                None if v is None else float(v) for v in self.intensity_variance_correlation_by_band
            ],
            "median_absolute_variance_residual_by_band": [
                float(v) for v in self.median_absolute_variance_residual_by_band
            ],
            "variance_floor": float(self.variance_floor),
        }


def _require_chw(name: str, value) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float64).detach().cpu()
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have CHW shape, got {tuple(tensor.shape)}.")
    return tensor


def _robust_band_fit(signal: np.ndarray, variance: np.ndarray, *, band_index: int):
    if signal.size < 32:
        raise ValueError(
            f"Empirical replay-noise calibration band {band_index} has only {signal.size} valid pixels; "
            "at least 32 are required."
        )
    if not np.isfinite(signal).all() or not np.isfinite(variance).all():
        raise ValueError(f"Empirical replay-noise calibration band {band_index} contains non-finite data.")
    if np.any(variance <= 0.0):
        raise ValueError(f"Empirical replay-noise calibration band {band_index} requires positive variance.")

    p01, p99 = np.percentile(signal, [1.0, 99.0])
    dynamic_range = float(p99 - p01)
    scale_ref = max(abs(float(p01)), abs(float(p99)), 1.0e-12)
    if not np.isfinite(dynamic_range) or dynamic_range <= 1.0e-8 * scale_ref:
        raise ValueError(
            f"Empirical replay-noise calibration band {band_index} has insufficient signal dynamic range "
            f"({dynamic_range:.6g})."
        )

    design = np.column_stack([np.ones_like(signal), signal])
    initial = np.linalg.lstsq(design, variance, rcond=None)[0]
    initial = np.maximum(initial, 0.0)
    if not np.isfinite(initial).all():
        raise ValueError(f"Empirical replay-noise calibration band {band_index} has a non-finite initial fit.")

    initial_residual = design @ initial - variance
    residual_center = np.median(initial_residual)
    robust_scale = float(np.median(np.abs(initial_residual - residual_center)))
    robust_scale = max(
        robust_scale,
        1.0e-8 * max(float(np.median(variance)), float(np.max(variance)), 1.0e-12),
        1.0e-12,
    )

    fit = least_squares(
        lambda params: params[0] + params[1] * signal - variance,
        x0=initial,
        bounds=(0.0, np.inf),
        loss="soft_l1",
        f_scale=robust_scale,
    )
    if not bool(fit.success):
        raise RuntimeError(
            f"Empirical replay-noise calibration band {band_index} failed: {fit.message}"
        )
    fixed_variance, coefficient = map(float, fit.x)
    if not np.isfinite(fixed_variance) or not np.isfinite(coefficient):
        raise ValueError(f"Empirical replay-noise calibration band {band_index} returned non-finite coefficients.")
    if fixed_variance < 0.0 or coefficient < 0.0:
        raise ValueError(f"Empirical replay-noise calibration band {band_index} returned negative coefficients.")

    fitted = fixed_variance + coefficient * signal
    median_abs_residual = float(np.median(np.abs(fitted - variance)))
    if np.std(signal) > 0.0 and np.std(variance) > 0.0:
        correlation = float(np.corrcoef(signal, variance)[0, 1])
        if not np.isfinite(correlation):
            correlation = None
    else:
        correlation = None
    return fixed_variance, coefficient, dynamic_range, correlation, median_abs_residual


def calibrate_empirical_signal_gaussian(
    observation,
    reference_sigma,
    valid_pixel_mask,
    *,
    variance_floor: float = DEFAULT_REPLAY_VARIANCE_FLOOR,
) -> EmpiricalReplayNoiseCalibration:
    """Fit one non-negative fixed-plus-signal variance relation per observation band."""

    image = _require_chw("observation", observation)
    sigma = _require_chw("reference_sigma", reference_sigma)
    valid = _require_chw("valid_pixel_mask", valid_pixel_mask) > 0
    if image.shape != sigma.shape or image.shape != valid.shape:
        raise ValueError(
            "Empirical replay-noise calibration requires observation, sigma, and valid mask "
            f"to share CHW shape; got {tuple(image.shape)}, {tuple(sigma.shape)}, {tuple(valid.shape)}."
        )
    floor = float(variance_floor)
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError("Empirical replay-noise variance_floor must be finite and positive.")

    fixed_values = []
    coefficient_values = []
    counts = []
    dynamic_ranges = []
    correlations = []
    median_abs_residuals = []
    for band_index in range(int(image.shape[0])):
        band_valid = valid[band_index] & torch.isfinite(image[band_index]) & torch.isfinite(sigma[band_index])
        band_valid &= sigma[band_index] > 0
        if not bool(band_valid.any()):
            raise ValueError(f"Empirical replay-noise calibration band {band_index} has no valid pixels.")
        signal_np = torch.clamp(image[band_index][band_valid], min=0.0).numpy()
        variance_np = sigma[band_index][band_valid].square().numpy()
        result = _robust_band_fit(signal_np, variance_np, band_index=band_index)
        fixed_variance, coefficient, dynamic_range, correlation, median_abs_residual = result
        fixed_values.append(fixed_variance)
        coefficient_values.append(coefficient)
        counts.append(int(signal_np.size))
        dynamic_ranges.append(dynamic_range)
        correlations.append(correlation)
        median_abs_residuals.append(median_abs_residual)

    return EmpiricalReplayNoiseCalibration(
        fixed_variance_by_band=torch.tensor(fixed_values, dtype=torch.float64),
        signal_variance_coefficient_by_band=torch.tensor(coefficient_values, dtype=torch.float64),
        valid_pixel_count_by_band=tuple(counts),
        signal_dynamic_range_by_band=tuple(dynamic_ranges),
        intensity_variance_correlation_by_band=tuple(correlations),
        median_absolute_variance_residual_by_band=tuple(median_abs_residuals),
        variance_floor=floor,
    )


def build_empirical_replay_sigma(
    clean_measurement: torch.Tensor,
    calibration: EmpiricalReplayNoiseCalibration,
    *,
    noise_sigma_scale: float,
) -> torch.Tensor:
    """Evaluate calibrated replay variance on one clean NCHW measurement."""

    if not torch.is_tensor(clean_measurement) or clean_measurement.ndim != 4:
        raise ValueError(
            "clean_measurement must be an NCHW tensor for empirical replay-noise evaluation."
        )
    if int(clean_measurement.shape[1]) != calibration.num_bands:
        raise ValueError(
            f"Replay measurement has {clean_measurement.shape[1]} band(s), but calibration has "
            f"{calibration.num_bands}."
        )
    scale = float(noise_sigma_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("noise_sigma_scale must be finite and positive.")
    fixed = calibration.fixed_variance_by_band.to(
        device=clean_measurement.device, dtype=clean_measurement.dtype
    ).view(1, -1, 1, 1)
    coefficient = calibration.signal_variance_coefficient_by_band.to(
        device=clean_measurement.device, dtype=clean_measurement.dtype
    ).view(1, -1, 1, 1)
    variance = fixed_plus_signal_variance(
        clean_measurement,
        fixed_variance=fixed,
        signal_variance_coefficient=coefficient,
        variance_floor=calibration.variance_floor,
    )
    return torch.sqrt(variance) * scale


def sigma_summary_by_band(sigma: torch.Tensor, valid_pixel_mask: torch.Tensor) -> Dict[str, Any]:
    """Return small JSON-safe per-band summaries for replay provenance."""

    if sigma.ndim != 4 or valid_pixel_mask.ndim != 4 or sigma.shape != valid_pixel_mask.shape:
        raise ValueError("sigma_summary_by_band requires matching NCHW sigma and valid mask tensors.")
    rows = []
    for band_index in range(int(sigma.shape[1])):
        selected = sigma[:, band_index][valid_pixel_mask[:, band_index] > 0]
        if selected.numel() < 1:
            raise ValueError(f"Replay sigma summary band {band_index} has no valid pixels.")
        if not bool(torch.isfinite(selected).all()) or bool((selected <= 0).any()):
            raise ValueError(f"Replay sigma summary band {band_index} is non-finite or non-positive.")
        rows.append(
            {
                "min": float(selected.min().detach().cpu()),
                "median": float(selected.median().detach().cpu()),
                "max": float(selected.max().detach().cpu()),
                "mean": float(selected.mean().detach().cpu()),
            }
        )
    return {"by_band": rows}
