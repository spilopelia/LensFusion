"""Reviewed clean-lens-light centre and companion-mask resolution for mock campaigns.

The light centre is a foreground-light concept, deliberately independent of the
kappa/mass centre used for Einstein-radius and other mass-domain geometry.  Human
review may exclude ranked bright companions before selecting the main-host peak.
Family curation transfers only peak-ranking/exclusion policy; literal pixel
coordinates are exact-row only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

LIGHT_CENTER_SEARCH_RADIUS_PIXELS = 16.0
LIGHT_CENTER_SMOOTH_SIGMA_PIXELS = 1.0


@dataclass(frozen=True)
class MockLightCenterConfig:
    search_radius_pixels: float = LIGHT_CENTER_SEARCH_RADIUS_PIXELS
    smoothing_sigma_pixels: float = LIGHT_CENTER_SMOOTH_SIGMA_PIXELS


def resolve_mock_light_center_config(value: Any = None) -> MockLightCenterConfig:
    raw = {} if value is None else value
    if hasattr(raw, "items"):
        raw = dict(raw)
    else:
        raise ValueError("mock_light_center must be a mapping")
    radius = float(raw.get("search_radius_pixels", LIGHT_CENTER_SEARCH_RADIUS_PIXELS))
    sigma = float(raw.get("smoothing_sigma_pixels", LIGHT_CENTER_SMOOTH_SIGMA_PIXELS))
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("mock_light_center.search_radius_pixels must be finite and positive")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("mock_light_center.smoothing_sigma_pixels must be finite and non-negative")
    unknown = sorted(set(raw) - {"search_radius_pixels", "smoothing_sigma_pixels"})
    if unknown:
        raise ValueError(f"mock_light_center has unsupported fields {unknown}")
    return MockLightCenterConfig(
        search_radius_pixels=radius, smoothing_sigma_pixels=sigma
    )


@dataclass(frozen=True)
class LightCenterResolution:
    center_yx: torch.Tensor
    exclusion_mask: torch.Tensor
    metadata: list[dict[str, Any]]


def _as_light_batch(light: Any) -> torch.Tensor:
    tensor = torch.as_tensor(light)
    if tensor.ndim == 3:
        tensor = tensor[:, None]
    if tensor.ndim != 4:
        raise ValueError(
            "clean GT lens light must have shape [B,C,H,W] or [B,H,W], "
            f"got {tuple(tensor.shape)}"
        )
    if bool((~torch.isfinite(tensor)).any()):
        raise ValueError("clean GT lens light contains non-finite values")
    return tensor


def _as_valid_batch(valid_mask: Optional[Any], *, like: torch.Tensor) -> torch.Tensor:
    if valid_mask is None:
        return torch.ones(
            (like.shape[0], 1, like.shape[-2], like.shape[-1]),
            dtype=torch.bool,
            device=like.device,
        )
    valid = torch.as_tensor(valid_mask, device=like.device, dtype=torch.bool)
    if valid.ndim == 3:
        valid = valid[:, None]
    if valid.ndim != 4 or valid.shape[0] != like.shape[0] or valid.shape[-2:] != like.shape[-2:]:
        raise ValueError(
            "light-centre valid mask must match lens-light batch/spatial shape: "
            f"valid={tuple(valid.shape)} light={tuple(like.shape)}"
        )
    if valid.shape[1] != 1:
        valid = valid.all(dim=1, keepdim=True)
    return valid


def _ranked_smoothed_peaks(
    image: np.ndarray,
    *,
    valid_mask: np.ndarray,
    exclusion_radius_pixels: float,
    n_candidates: int,
    search_radius_pixels: float,
    smoothing_sigma_pixels: float,
) -> list[tuple[float, float]]:
    if image.ndim != 2 or valid_mask.shape != image.shape:
        raise ValueError("ranked light-peak search requires matching 2D image/mask")
    h, w = image.shape
    yy, xx = np.indices(image.shape, dtype=np.float64)
    cy0, cx0 = (h - 1.0) / 2.0, (w - 1.0) / 2.0
    search = valid_mask & (
        np.hypot(yy - cy0, xx - cx0) <= float(search_radius_pixels)
    )
    if not bool(search.any()):
        raise ValueError("light-centre search has no valid pixels")
    smooth = gaussian_filter(image, sigma=max(0.0, float(smoothing_sigma_pixels)))
    available = search.copy()
    peaks: list[tuple[float, float]] = []
    for _ in range(max(1, int(n_candidates))):
        if not bool(available.any()):
            break
        selected = np.where(available, smooth, -np.inf)
        flat = int(np.argmax(selected))
        y, x = np.unravel_index(flat, image.shape)
        peaks.append((float(y), float(x)))
        available &= np.hypot(yy - float(y), xx - float(x)) > float(exclusion_radius_pixels)
    return peaks


def resolve_mock_light_centers(
    *,
    clean_lens_light: Any,
    curation_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    valid_mask: Optional[Any] = None,
    search_radius_pixels: float = LIGHT_CENTER_SEARCH_RADIUS_PIXELS,
    smoothing_sigma_pixels: float = LIGHT_CENTER_SMOOTH_SIGMA_PIXELS,
) -> LightCenterResolution:
    """Resolve one reviewed light centre and companion exclusion mask per sample."""

    light = _as_light_batch(clean_lens_light)
    valid = _as_valid_batch(valid_mask, like=light)
    rows = list(curation_rows or [])
    if rows and len(rows) != int(light.shape[0]):
        raise ValueError(
            "mock light-centre curation row count does not match lens-light batch: "
            f"rows={len(rows)} batch={int(light.shape[0])}"
        )

    score = light.max(dim=1, keepdim=True).values if light.shape[1] != 1 else light
    centers: list[list[float]] = []
    masks: list[torch.Tensor] = []
    metadata: list[dict[str, Any]] = []

    for index in range(int(light.shape[0])):
        entry = dict(rows[index].get("light_center", {}) or {}) if rows else {}
        action = str(entry.get("action", "default")).strip().lower()
        reviewed = bool(entry.get("reviewed", False))
        if action not in {"default", "no_repair", "exclude_ranked_peaks", "explicit_center"}:
            raise ValueError(f"unsupported reviewed light-centre action {action!r}")

        image_np = score[index, 0].detach().cpu().numpy().astype(np.float64, copy=False)
        valid_np = valid[index, 0].detach().cpu().numpy().astype(bool, copy=False)
        h, w = image_np.shape
        yy, xx = np.indices(image_np.shape, dtype=np.float64)
        exclusion = np.zeros(image_np.shape, dtype=bool)
        # Independently reviewed companion geometry can lie outside the bounded
        # GT peak ranking. Literal coordinates are exact-row curation only.
        regions = list(entry.get("excluded_regions", []) or [])
        if regions and entry.get("scope") != "lens_light_stream":
            raise ValueError("literal companion geometry requires exact lens_light_stream scope")
        if regions and list(entry.get("image_shape_hw", [])) != [h, w]:
            raise ValueError("reviewed companion geometry belongs to a different light image shape")
        for region in regions:
            py, px = map(float, region["center_yx"])
            radius = float(region["radius_pixels"])
            if not np.isfinite([py, px, radius]).all() or radius <= 0 or not (0 <= py < h and 0 <= px < w):
                raise ValueError("reviewed companion region is invalid or outside the light image")
            exclusion |= np.hypot(yy - py, xx - px) <= radius
        peak_ranks: list[int] = []
        exclusion_radius = float(entry.get("exclusion_radius_pixels", 0.0) or 0.0)
        if action == "exclude_ranked_peaks":
            peak_ranks = sorted({int(value) for value in (entry.get("peak_ranks", []) or [])})
            if not peak_ranks or peak_ranks[0] < 0:
                raise ValueError("exclude_ranked_peaks requires non-negative peak_ranks")
            if not np.isfinite(exclusion_radius) or exclusion_radius <= 0.0:
                raise ValueError("exclude_ranked_peaks requires positive exclusion_radius_pixels")

        # Candidate ranking uses the same non-maximum-suppression radius as the
        # reviewed companion mask.  For default/no-repair, one central candidate
        # is sufficient and no exclusion is introduced.
        ranking_radius = exclusion_radius if exclusion_radius > 0.0 else 1.0
        max_rank = max(peak_ranks, default=-1)
        candidates = _ranked_smoothed_peaks(
            image_np,
            valid_mask=valid_np & ~exclusion,
            exclusion_radius_pixels=ranking_radius,
            n_candidates=max(1, max_rank + 2),
            search_radius_pixels=float(search_radius_pixels),
            smoothing_sigma_pixels=float(smoothing_sigma_pixels),
        )

        excluded_peaks: list[tuple[float, float]] = []
        if action == "exclude_ranked_peaks":
            for rank in peak_ranks:
                if rank >= len(candidates):
                    raise ValueError(
                        f"reviewed light peak rank {rank} is unavailable; only {len(candidates)} candidates found"
                    )
                py, px = candidates[rank]
                exclusion |= np.hypot(yy - py, xx - px) <= exclusion_radius
                excluded_peaks.append((py, px))

        if action == "explicit_center":
            center = entry.get("center_yx")
            if not isinstance(center, Sequence) or len(center) != 2:
                raise ValueError("explicit_center requires center_yx=[y,x]")
            selected = (float(center[0]), float(center[1]))
            sy, sx = selected
            if not (0.0 <= sy < h and 0.0 <= sx < w):
                raise ValueError(f"reviewed explicit light centre {selected} is outside image shape {(h, w)}")
            if not bool(valid_np[int(round(sy)), int(round(sx))]):
                raise ValueError(f"reviewed explicit light centre {selected} is outside valid support")
            if bool(exclusion[int(round(sy)), int(round(sx))]):
                raise ValueError("reviewed explicit light centre is inside a companion exclusion")
        else:
            # Re-search after applying reviewed exclusions.  This is the actual
            # centre-selection step and therefore works identically for exact-row
            # and transformed family policies without transferring coordinates.
            remaining_valid = valid_np & (~exclusion)
            selected_candidates = _ranked_smoothed_peaks(
                image_np,
                valid_mask=remaining_valid,
                exclusion_radius_pixels=1.0,
                n_candidates=1,
                search_radius_pixels=float(search_radius_pixels),
                smoothing_sigma_pixels=float(smoothing_sigma_pixels),
            )
            selected = selected_candidates[0]

        centers.append([float(selected[0]), float(selected[1])])
        masks.append(torch.as_tensor(exclusion, dtype=torch.bool, device=light.device)[None])
        metadata.append(
            {
                "reviewed": reviewed,
                "action": action,
                "scope": entry.get("scope"),
                "search_radius_pixels": float(search_radius_pixels),
                "smoothing_sigma_pixels": float(smoothing_sigma_pixels),
                "candidate_peaks_yx": [[float(y), float(x)] for y, x in candidates],
                "excluded_peak_ranks": list(peak_ranks),
                "excluded_peaks_yx": [[float(y), float(x)] for y, x in excluded_peaks],
                "exclusion_radius_pixels": exclusion_radius if exclusion_radius > 0.0 else None,
                "selected_light_center_yx": [float(selected[0]), float(selected[1])],
                "excluded_pixel_count": int(np.count_nonzero(exclusion)),
                "excluded_regions": regions,
            }
        )

    return LightCenterResolution(
        center_yx=torch.as_tensor(centers, dtype=light.dtype, device=light.device),
        exclusion_mask=torch.stack(masks, dim=0),
        metadata=metadata,
    )
