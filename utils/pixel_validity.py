"""Canonical observation-space pixel validity helpers.

External observation masks may use either polarity, but every downstream
consumer receives one invariant boolean convention: ``True`` means that the
pixel is valid for measurement-derived calculations.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch


_MASK_SEMANTIC_ALIASES = {
    "invalid_is_nonzero": "invalid_is_nonzero",
    "nonzero_is_invalid": "invalid_is_nonzero",
    "true_is_invalid": "invalid_is_nonzero",
    "invalid_true": "invalid_is_nonzero",
    "valid_is_nonzero": "valid_is_nonzero",
    "nonzero_is_valid": "valid_is_nonzero",
    "true_is_valid": "valid_is_nonzero",
    "valid_true": "valid_is_nonzero",
}


@dataclass(frozen=True)
class ObservationValidityResult:
    measurement: torch.Tensor
    sigma: torch.Tensor
    valid_pixel_mask: torch.Tensor
    diagnostics: Dict[str, Any]


def normalize_pixel_mask_semantics(value: Optional[str]) -> str:
    token = str(value or "invalid_is_nonzero").strip().lower()
    resolved = _MASK_SEMANTIC_ALIASES.get(token)
    if resolved is None:
        raise ValueError(
            "pixel_mask_semantics must be one of invalid_is_nonzero or "
            "valid_is_nonzero (aliases true_is_invalid/true_is_valid are also accepted); "
            f"got {value!r}."
        )
    return resolved


def external_mask_to_valid(mask, semantics: str) -> torch.Tensor:
    mask_t = torch.as_tensor(mask)
    if not bool(torch.isfinite(mask_t).all()):
        raise ValueError("Observation pixel mask contains non-finite values.")
    semantics = normalize_pixel_mask_semantics(semantics)
    nonzero = mask_t != 0
    return ~nonzero if semantics == "invalid_is_nonzero" else nonzero


def _resolve_noise_sigma(noise_raw: Optional[torch.Tensor], measurement: torch.Tensor, noise_kind: str, default_sigma: float):
    if noise_raw is None:
        default_sigma = float(default_sigma)
        if not torch.isfinite(torch.tensor(default_sigma)) or default_sigma <= 0.0:
            raise ValueError(f"default_sigma must be finite and positive, got {default_sigma}.")
        sigma = torch.full_like(measurement, default_sigma, dtype=torch.float32)
        noise_valid = torch.ones_like(measurement, dtype=torch.bool)
        return sigma, noise_valid, "default_sigma"

    raw = torch.as_tensor(noise_raw, dtype=torch.float32)
    if raw.shape != measurement.shape:
        raise ValueError(
            f"Noise shape {tuple(raw.shape)} does not match measurement shape {tuple(measurement.shape)}."
        )
    noise_valid = torch.isfinite(raw) & (raw > 0)
    safe_raw = torch.where(noise_valid, raw, torch.ones_like(raw))
    kind = str(noise_kind or "std").strip().lower()
    if kind == "std":
        sigma = safe_raw
    elif kind == "variance":
        sigma = torch.sqrt(safe_raw)
    elif kind == "ivar":
        sigma = torch.rsqrt(safe_raw)
    else:
        raise ValueError(f"Unknown noise_kind={noise_kind!r}; use std, variance, or ivar.")
    return sigma, noise_valid, kind


def resolve_observation_validity(
    measurement,
    *,
    noise_raw=None,
    noise_kind: str = "std",
    default_sigma: float = 0.01,
    external_mask=None,
    external_mask_semantics: str = "invalid_is_nonzero",
) -> ObservationValidityResult:
    """Resolve finite computational arrays and one canonical valid mask.

    Invalid values are replaced only after their invalidity has been recorded.
    The returned sigma is finite and positive everywhere, but masked pixels are
    excluded downstream by ``valid_pixel_mask`` rather than by the placeholder.
    """
    measurement_raw = torch.as_tensor(measurement, dtype=torch.float32)
    sigma, noise_valid, noise_kind_used = _resolve_noise_sigma(
        noise_raw,
        measurement_raw,
        noise_kind,
        default_sigma,
    )
    finite_measurement = torch.isfinite(measurement_raw)

    if external_mask is None:
        external_valid = torch.ones_like(measurement_raw, dtype=torch.bool)
        semantics_used = None
    else:
        external_valid = external_mask_to_valid(external_mask, external_mask_semantics)
        if external_valid.shape != measurement_raw.shape:
            raise ValueError(
                f"Pixel mask shape {tuple(external_valid.shape)} does not match measurement "
                f"shape {tuple(measurement_raw.shape)}."
            )
        semantics_used = normalize_pixel_mask_semantics(external_mask_semantics)

    valid = finite_measurement & noise_valid & external_valid
    if not bool(valid.any()):
        raise ValueError("Observation validity rules removed all pixels; no valid likelihood pixels remain.")

    measurement_safe = torch.where(valid, measurement_raw, torch.zeros_like(measurement_raw))
    sigma_safe = torch.where(valid, sigma, torch.ones_like(sigma))

    if noise_raw is None:
        nonfinite_noise_count = 0
        nonpositive_noise_count = 0
    else:
        noise_raw_t = torch.as_tensor(noise_raw)
        finite_noise = torch.isfinite(noise_raw_t)
        nonfinite_noise_count = int((~finite_noise).sum().item())
        nonpositive_noise_count = int((finite_noise & (noise_raw_t <= 0)).sum().item())

    diagnostics = {
        "noise_kind_in": noise_kind_used,
        "pixel_mask_semantics": semantics_used,
        "nonfinite_measurement_count": int((~finite_measurement).sum().item()),
        "nonfinite_noise_count": nonfinite_noise_count,
        "nonpositive_noise_count": nonpositive_noise_count,
        "external_invalid_count": int((~external_valid).sum().item()),
        "combined_invalid_count": int((~valid).sum().item()),
        "valid_count": int(valid.sum().item()),
        "total_count": int(valid.numel()),
        "valid_fraction": float(valid.float().mean().item()),
    }
    return ObservationValidityResult(
        measurement=measurement_safe.float(),
        sigma=sigma_safe.float(),
        valid_pixel_mask=valid.bool(),
        diagnostics=diagnostics,
    )


def broadcast_valid_pixel_mask(mask, reference: torch.Tensor, *, name: str = "valid_pixel_mask") -> torch.Tensor:
    """Broadcast a hard validity mask to NCHW without channel averaging."""
    ref = torch.as_tensor(reference)
    if ref.ndim != 4:
        raise ValueError(f"reference must be NCHW, got {tuple(ref.shape)}.")
    if mask is None:
        return torch.ones_like(ref, dtype=torch.bool)
    out = torch.as_tensor(mask, device=ref.device)
    if out.ndim == 2:
        out = out.view(1, 1, *out.shape)
    elif out.ndim == 3:
        if tuple(out.shape[-2:]) != tuple(ref.shape[-2:]):
            raise ValueError(f"{name} spatial shape {tuple(out.shape[-2:])} does not match {tuple(ref.shape[-2:])}.")
        if int(out.shape[0]) in {1, int(ref.shape[1])}:
            out = out.unsqueeze(0)
        elif int(out.shape[0]) == int(ref.shape[0]) and int(ref.shape[1]) == 1:
            out = out.unsqueeze(1)
        else:
            raise ValueError(f"Ambiguous 3D {name} shape {tuple(out.shape)} for reference {tuple(ref.shape)}.")
    elif out.ndim != 4:
        raise ValueError(f"{name} must have rank 2-4, got shape {tuple(out.shape)}.")

    if tuple(out.shape[-2:]) != tuple(ref.shape[-2:]):
        raise ValueError(f"{name} spatial shape {tuple(out.shape[-2:])} does not match {tuple(ref.shape[-2:])}.")
    if int(out.shape[0]) == 1 and int(ref.shape[0]) > 1:
        out = out.expand(int(ref.shape[0]), *out.shape[1:])
    elif int(out.shape[0]) != int(ref.shape[0]):
        raise ValueError(f"{name} batch size {int(out.shape[0])} does not match B={int(ref.shape[0])}.")
    if int(out.shape[1]) == 1 and int(ref.shape[1]) > 1:
        out = out.expand(int(out.shape[0]), int(ref.shape[1]), *out.shape[-2:])
    elif int(out.shape[1]) != int(ref.shape[1]):
        raise ValueError(f"{name} channel size {int(out.shape[1])} does not match C={int(ref.shape[1])}.")
    return out.to(device=ref.device, dtype=torch.bool)


def attach_measurement_context(
    operator,
    *,
    noise_err,
    noise_err_is_variance: bool,
    valid_pixel_mask,
    model_variance_exposure_time=None,
    model_variance_noise_correlation_factor=None,
    model_variance_fixed_variance=None,
    model_variance_variance_floor: float = 1.0e-12,
):
    """Attach measurement validity through the native interface or legacy fields.

    The compatibility branch is intentionally isolated here.  New operators use
    ``set_measurement_context``; older lightweight/test operators retain their
    historical ``gradient_mask`` behavior while also receiving the canonical
    ``valid_pixel_mask`` attribute.
    """
    setter = getattr(operator, "set_measurement_context", None)
    if callable(setter):
        setter(
            noise_err=noise_err,
            noise_err_is_variance=noise_err_is_variance,
            valid_pixel_mask=valid_pixel_mask,
            model_variance_exposure_time=model_variance_exposure_time,
            model_variance_noise_correlation_factor=model_variance_noise_correlation_factor,
            model_variance_fixed_variance=model_variance_fixed_variance,
            model_variance_variance_floor=model_variance_variance_floor,
        )
        return
    operator.noise_err = noise_err
    operator.noise_err_is_variance = bool(noise_err_is_variance)
    operator.valid_pixel_mask = None if valid_pixel_mask is None else torch.as_tensor(
        valid_pixel_mask,
        device=getattr(operator, "device", None),
        dtype=torch.bool,
    )
    operator.model_variance_exposure_time = model_variance_exposure_time
    operator.model_variance_noise_correlation_factor = model_variance_noise_correlation_factor
    operator.model_variance_fixed_variance = model_variance_fixed_variance
    operator.model_variance_variance_floor = float(model_variance_variance_floor)
    # Legacy operators only know gradient_mask, so preserve exact exclusion.
    operator.gradient_mask = valid_pixel_mask
