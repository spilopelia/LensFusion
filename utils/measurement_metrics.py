"""Shared measurement-space chi-square utilities.

The helpers in this module intentionally report ``chi2_per_valid_pixel`` rather
than a formal reduced chi-square.  Pixelated latent models do not have a simple
finite parameter count, but the per-valid-pixel statistic remains useful for
comparing reconstructions produced from the same measurement and noise model.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


def _torch_broadcast_like(value, reference: torch.Tensor, *, name: str) -> torch.Tensor:
    out = value if torch.is_tensor(value) else torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    out = out.to(device=reference.device, dtype=reference.dtype)
    while out.ndim < reference.ndim:
        out = out.unsqueeze(0)
    try:
        return torch.broadcast_to(out, reference.shape)
    except RuntimeError as exc:
        raise ValueError(f"{name} with shape {tuple(out.shape)} is not broadcastable to {tuple(reference.shape)}") from exc


def measurement_chi2_torch(
    prediction: torch.Tensor,
    measurement: torch.Tensor,
    sigma,
    mask: Optional[torch.Tensor] = None,
    *,
    eps: float = 1.0e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-sample chi2, valid-pixel count, and chi2/valid-pixel.

    Inputs may have any number of leading batch dimensions followed by image
    dimensions.  Reduction is over the last three dimensions when a channel
    dimension is present, otherwise over the last two dimensions.
    """
    prediction = torch.as_tensor(prediction)
    measurement = torch.as_tensor(measurement, device=prediction.device, dtype=prediction.dtype)
    try:
        measurement = torch.broadcast_to(measurement, prediction.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"measurement shape {tuple(measurement.shape)} is not broadcastable to prediction {tuple(prediction.shape)}"
        ) from exc
    sigma_t = _torch_broadcast_like(sigma, prediction, name="sigma")
    valid = torch.isfinite(prediction) & torch.isfinite(measurement) & torch.isfinite(sigma_t) & (sigma_t > float(eps))
    if mask is not None:
        mask_t = _torch_broadcast_like(mask, prediction, name="mask")
        valid = valid & (mask_t > 0)
    normalized_sq = torch.where(
        valid,
        ((prediction - measurement) / torch.clamp(sigma_t, min=float(eps))) ** 2,
        torch.zeros_like(prediction),
    )
    reduce_dims = tuple(range(max(0, prediction.ndim - 3), prediction.ndim))
    chi2 = normalized_sq.sum(dim=reduce_dims)
    n_valid = valid.sum(dim=reduce_dims)
    chi2_per_valid = chi2 / n_valid.clamp_min(1).to(dtype=chi2.dtype)
    chi2_per_valid = torch.where(n_valid > 0, chi2_per_valid, torch.full_like(chi2_per_valid, float("nan")))
    return chi2, n_valid, chi2_per_valid



def measurement_chi2_batched(prediction, measurement, sigma, mask=None, *,
                             chunk_size=100, eps=1.0e-12):
    """Identical per-image chi-square reduction, bounded along system axis.

    The per-batch calculation delegates to measurement_chi2_torch, preserving
    its finite-pixel, mask, and sigma semantics. No [R,B,C,H,W] residual is
    allocated across the entire mock population.
    """
    prediction = torch.as_tensor(prediction)
    if prediction.ndim != 5:
        raise ValueError('Batched chi-square expects [R,B,C,H,W] predictions')
    systems = int(prediction.shape[1])
    if int(measurement.shape[0]) != systems:
        raise ValueError('Prediction/measurement sample count mismatch')

    def slice_systems(value, start, stop):
        if value is None or not torch.is_tensor(value):
            return value
        if value.ndim == 5 and value.shape[1] == systems:
            return value[:, start:stop]
        if value.ndim >= 1 and value.shape[0] == systems:
            return value[start:stop]
        return value

    segments = [[], [], []]
    for start in range(0, systems, max(1, int(chunk_size))):
        stop = min(systems, start + max(1, int(chunk_size)))
        result = measurement_chi2_torch(
            prediction[:, start:stop], measurement[start:stop],
            slice_systems(sigma, start, stop),
            mask=slice_systems(mask, start, stop), eps=eps)
        for sequence, part in zip(segments, result):
            sequence.append(part)
    return tuple(torch.cat(sequence, dim=1) for sequence in segments)

def measurement_chi2_numpy(prediction, measurement, sigma, mask=None, *, eps: float = 1.0e-12):
    prediction = np.asarray(prediction, dtype=np.float64)
    measurement = np.broadcast_to(np.asarray(measurement, dtype=np.float64), prediction.shape)
    sigma_arr = np.asarray(sigma, dtype=np.float64)
    while sigma_arr.ndim < prediction.ndim:
        sigma_arr = np.expand_dims(sigma_arr, axis=0)
    sigma_arr = np.broadcast_to(sigma_arr, prediction.shape)
    valid = np.isfinite(prediction) & np.isfinite(measurement) & np.isfinite(sigma_arr) & (sigma_arr > eps)
    if mask is not None:
        mask_arr = np.asarray(mask)
        while mask_arr.ndim < prediction.ndim:
            mask_arr = np.expand_dims(mask_arr, axis=0)
        valid &= np.broadcast_to(mask_arr, prediction.shape) > 0
    normalized_sq = np.zeros_like(prediction, dtype=np.float64)
    normalized_sq[valid] = ((prediction[valid] - measurement[valid]) / np.maximum(sigma_arr[valid], eps)) ** 2
    reduce_axes = tuple(range(max(0, prediction.ndim - 3), prediction.ndim))
    chi2 = normalized_sq.sum(axis=reduce_axes)
    n_valid = valid.sum(axis=reduce_axes)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_valid = np.where(n_valid > 0, chi2 / n_valid, np.nan)
    return chi2, n_valid, per_valid
