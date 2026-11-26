"""Deterministic scoring and percentile assignment for ranked subhalo placement.

This module owns *placement scoring only*.  It does not inject subhalos, alter
scientific tensors, build inference masks, or participate in DAPS/PnP-DM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence
import warnings

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RankedSelection:
    indices: tuple[int, ...]
    target_percentiles: tuple[float, ...]
    achieved_percentiles: tuple[float, ...]
    selected_scores: tuple[float, ...]
    percentile_windows_used: tuple[float, ...]
    cross_batch_nearest_distance_pixels: tuple[Optional[float], ...]


def percentile_targets(batch_size: int, percentile_min: float, percentile_max: float) -> np.ndarray:
    """Return deterministic inclusive percentile targets for one replay batch."""

    batch_size = int(batch_size)
    lo = float(percentile_min)
    hi = float(percentile_max)
    if batch_size < 1:
        raise ValueError("batch_size must be positive for ranked placement")
    if not np.isfinite(lo) or not np.isfinite(hi) or not (0.0 <= lo < hi <= 100.0):
        raise ValueError(
            "Ranked placement percentiles must satisfy 0 <= percentile_min < percentile_max <= 100"
        )
    if batch_size == 1:
        return np.asarray([(lo + hi) / 2.0], dtype=np.float64)
    return np.linspace(lo, hi, batch_size, dtype=np.float64)


def score_summary(scores: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Ranked placement has no finite candidate scores")
    quantiles = np.percentile(values, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    return {
        "candidate_count": int(values.size),
        "minimum": float(values.min()),
        "p01": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "p10": float(quantiles[2]),
        "p25": float(quantiles[3]),
        "median": float(quantiles[4]),
        "p75": float(quantiles[5]),
        "p90": float(quantiles[6]),
        "p95": float(quantiles[7]),
        "p99": float(quantiles[8]),
        "maximum": float(values.max()),
    }


def _broadcast_sigma_like(sigma, ref: torch.Tensor) -> torch.Tensor:
    sigma_t = torch.as_tensor(sigma, device=ref.device, dtype=ref.dtype)
    if sigma_t.numel() == 1:
        return torch.full_like(ref, float(sigma_t.reshape(-1)[0]))
    try:
        return torch.broadcast_to(sigma_t, ref.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"sigma shape {tuple(sigma_t.shape)} is not broadcastable to {tuple(ref.shape)}"
        ) from exc


def _broadcast_valid_like(eval_mask, ref: torch.Tensor) -> torch.Tensor:
    valid = torch.ones_like(ref, dtype=torch.bool)
    if eval_mask is None:
        return valid
    mask_t = torch.as_tensor(eval_mask, device=ref.device)
    try:
        return torch.broadcast_to(mask_t > 0, ref.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"eval_mask shape {tuple(mask_t.shape)} is not broadcastable to {tuple(ref.shape)}"
        ) from exc


def local_response_snr_map(
    signal_image: torch.Tensor,
    sigma,
    eval_mask=None,
    *,
    radius_pixels: float,
) -> torch.Tensor:
    """Return local quadrature S/N in a circular image-plane aperture.

    ``signal_image`` may be any deterministic clean signal or clean response.
    The returned map is ``sqrt(sum((signal/sigma)^2))`` in the requested
    aperture, evaluated at every image pixel.
    """

    signal = torch.as_tensor(signal_image)
    if signal.ndim != 4:
        raise ValueError(f"signal_image must be NCHW, got {tuple(signal.shape)}")
    radius = float(radius_pixels)
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("local response radius_pixels must be positive and finite")
    sigma_t = _broadcast_sigma_like(sigma, signal)
    valid = (
        torch.isfinite(signal)
        & torch.isfinite(sigma_t)
        & (sigma_t > 0)
        & _broadcast_valid_like(eval_mask, signal)
    )
    normalized_sq = torch.where(valid, (signal / sigma_t) ** 2, torch.zeros_like(signal))
    normalized_sq = normalized_sq.sum(dim=1, keepdim=True)

    r_int = int(np.ceil(radius))
    yy, xx = torch.meshgrid(
        torch.arange(-r_int, r_int + 1, device=signal.device, dtype=signal.dtype),
        torch.arange(-r_int, r_int + 1, device=signal.device, dtype=signal.dtype),
        indexing="ij",
    )
    kernel = ((yy**2 + xx**2) <= radius**2).to(signal.dtype).view(1, 1, 2 * r_int + 1, 2 * r_int + 1)
    summed = F.conv2d(normalized_sq, kernel, padding=r_int)
    return torch.sqrt(torch.clamp_min(summed, 0.0))


def source_only_local_snr_map(
    source_only_image: torch.Tensor,
    sigma,
    eval_mask=None,
    *,
    radius_pixels: float,
) -> torch.Tensor:
    """Return local source-only S/N integrated in a circular image-plane aperture.

    The numerator contains only lensed-source flux.  ``sigma`` may still include
    foreground lens-light shot noise, so bright lens light cannot inflate the
    placement score while its noise penalty remains represented.
    """

    return local_response_snr_map(
        source_only_image,
        sigma,
        eval_mask,
        radius_pixels=radius_pixels,
    )


def sample_map_bilinear(score_map: torch.Tensor, candidate_yx: np.ndarray) -> np.ndarray:
    """Sample one ``[H,W]`` score map at fractional ``(y,x)`` pixel positions."""

    score = torch.as_tensor(score_map)
    if score.ndim != 2:
        raise ValueError(f"score_map must be 2D, got {tuple(score.shape)}")
    coords = np.asarray(candidate_yx, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("candidate_yx must have shape [N,2]")
    if coords.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    h, w = map(int, score.shape)
    if h < 2 or w < 2:
        raise ValueError("score_map must be at least 2x2 for bilinear sampling")
    y = torch.as_tensor(coords[:, 0], device=score.device, dtype=score.dtype)
    x = torch.as_tensor(coords[:, 1], device=score.device, dtype=score.dtype)
    grid_x = 2.0 * x / float(w - 1) - 1.0
    grid_y = 2.0 * y / float(h - 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).view(1, 1, -1, 2)
    sampled = F.grid_sample(
        score.view(1, 1, h, w),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).view(-1)
    return sampled.detach().cpu().numpy().astype(np.float64, copy=False)


def masked_response_snr(delta_y: torch.Tensor, sigma, support_mask, eval_mask=None) -> torch.Tensor:
    """Return sqrt(Asimov delta-chi2) on one fixed pre-injection support."""

    delta = torch.as_tensor(delta_y)
    if delta.ndim != 4:
        raise ValueError(f"delta_y must be NCHW, got {tuple(delta.shape)}")
    sigma_t = _broadcast_sigma_like(sigma, delta)
    support = torch.as_tensor(support_mask, device=delta.device)
    try:
        support = torch.broadcast_to(support > 0, delta.shape)
    except RuntimeError as exc:
        raise ValueError("support_mask is not broadcastable to delta_y") from exc
    valid = (
        torch.isfinite(delta)
        & torch.isfinite(sigma_t)
        & (sigma_t > 0)
        & support
        & _broadcast_valid_like(eval_mask, delta)
    )
    normalized = torch.where(valid, delta / sigma_t, torch.zeros_like(delta))
    return torch.sqrt(torch.sum(normalized.flatten(1) ** 2, dim=1))


def empirical_percentile(score: float, scores: np.ndarray) -> float:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Cannot compute an empirical percentile without finite scores")
    less = float(np.count_nonzero(values < score))
    equal = float(np.count_nonzero(values == score))
    return 100.0 * (less + 0.5 * equal) / float(values.size)


def _candidate_pool(scores: np.ndarray, target: float, window: float) -> tuple[np.ndarray, float]:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    finite = np.isfinite(values)
    if not np.any(finite):
        raise ValueError("Ranked placement has no finite candidate scores")
    finite_values = values[finite]
    lo = max(0.0, float(target) - float(window)) / 100.0
    hi = min(100.0, float(target) + float(window)) / 100.0
    target_q = float(np.quantile(finite_values, float(target) / 100.0))
    lo_score = float(np.quantile(finite_values, lo))
    hi_score = float(np.quantile(finite_values, hi))
    eps = max(1.0e-12, 1.0e-10 * max(abs(lo_score), abs(hi_score), abs(target_q), 1.0))
    pool = np.flatnonzero(finite & (values >= lo_score - eps) & (values <= hi_score + eps))
    return pool, target_q


def select_diverse_percentile_candidates(
    *,
    candidate_xy_arcsec_by_sample: Sequence[np.ndarray],
    scores_by_sample: Sequence[np.ndarray],
    target_percentiles: Sequence[float],
    percentile_window_schedule: Iterable[float],
    image_pixel_scale: float,
    cross_batch_min_separation_pixels: float,
    occupied_xy_arcsec_by_sample: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    within_sample_min_separation_pixels: float = 0.0,
) -> RankedSelection:
    """Select one percentile-ranked, spatially diversified position per sample.

    Score percentile is a constraint; within each acceptable percentile window,
    the selector maximizes the minimum separation from already selected batch
    positions.  Existing component positions can additionally be supplied per
    sample to enforce within-realization separation for multi-subhalo layouts.
    """

    batch_size = len(candidate_xy_arcsec_by_sample)
    if len(scores_by_sample) != batch_size or len(target_percentiles) != batch_size:
        raise ValueError("Ranked placement inputs must contain one candidate/score/target set per sample")
    pixel_scale = float(image_pixel_scale)
    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError("image_pixel_scale must be positive and finite")
    cross_min = float(cross_batch_min_separation_pixels)
    within_min = float(within_sample_min_separation_pixels)
    if not np.isfinite(cross_min) or cross_min < 0 or not np.isfinite(within_min) or within_min < 0:
        raise ValueError("Ranked placement separation limits must be finite and non-negative")
    windows = [float(v) for v in percentile_window_schedule]
    if not windows or any((not np.isfinite(v) or v < 0.0) for v in windows):
        raise ValueError("percentile_window_schedule must contain finite non-negative values")
    if windows != sorted(windows):
        raise ValueError("percentile_window_schedule must be sorted in ascending order")

    if occupied_xy_arcsec_by_sample is None:
        occupied = [[] for _ in range(batch_size)]
    else:
        if len(occupied_xy_arcsec_by_sample) != batch_size:
            raise ValueError("occupied_xy_arcsec_by_sample must match the replay batch size")
        occupied = [list(rows) for rows in occupied_xy_arcsec_by_sample]

    selected_indices: list[int] = []
    selected_xy: list[np.ndarray] = []
    achieved: list[float] = []
    selected_scores: list[float] = []
    used_windows: list[float] = []
    nearest_cross: list[Optional[float]] = []

    for sample_index in range(batch_size):
        xy = np.asarray(candidate_xy_arcsec_by_sample[sample_index], dtype=np.float64)
        scores = np.asarray(scores_by_sample[sample_index], dtype=np.float64).reshape(-1)
        if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] != scores.size:
            raise ValueError(f"Invalid candidate geometry for sample {sample_index}")
        target = float(target_percentiles[sample_index])
        chosen = None
        chosen_window = None
        chosen_cross_distance = None
        for window in windows:
            pool, target_score = _candidate_pool(scores, target, window)
            feasible = []
            for idx in pool.tolist():
                point = xy[idx]
                if occupied[sample_index]:
                    within_distance = min(
                        float(np.hypot(*(point - np.asarray(existing, dtype=np.float64)))) / pixel_scale
                        for existing in occupied[sample_index]
                    )
                    if within_distance <= within_min:
                        continue
                if selected_xy:
                    cross_distance = min(
                        float(np.hypot(*(point - existing))) / pixel_scale
                        for existing in selected_xy
                    )
                    if cross_distance <= cross_min:
                        continue
                else:
                    cross_distance = float("inf")
                feasible.append((idx, cross_distance, abs(float(scores[idx]) - target_score)))
            if not feasible:
                continue
            if selected_xy:
                # Farthest point first; score proximity and stable candidate index
                # are deterministic tie-breakers.
                feasible.sort(key=lambda row: (-row[1], row[2], row[0]))
            else:
                feasible.sort(key=lambda row: (row[2], row[0]))
            chosen, chosen_cross_distance, _ = feasible[0]
            chosen_window = window
            break
        if chosen is None:
            raise ValueError(
                "Could not assign ranked subhalo position for sample "
                f"{sample_index} at target percentile {target:g} after windows {windows}; "
                "relax the explicit spatial-diversity constraint or percentile windows."
            )
        point = xy[chosen]
        selected_indices.append(int(chosen))
        selected_xy.append(point.copy())
        score = float(scores[chosen])
        selected_scores.append(score)
        achieved.append(empirical_percentile(score, scores))
        used_windows.append(float(chosen_window))
        nearest_cross.append(None if not np.isfinite(chosen_cross_distance) else float(chosen_cross_distance))

    if all(value == 0.0 for value in selected_scores):
        warnings.warn(
            "All selected ranked-placement scores are zero; percentile ordering is tied and only spatial diversification is meaningful.",
            RuntimeWarning,
        )

    return RankedSelection(
        indices=tuple(selected_indices),
        target_percentiles=tuple(float(v) for v in target_percentiles),
        achieved_percentiles=tuple(achieved),
        selected_scores=tuple(selected_scores),
        percentile_windows_used=tuple(used_windows),
        cross_batch_nearest_distance_pixels=tuple(nearest_cross),
    )
