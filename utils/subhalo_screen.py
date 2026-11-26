"""Automated post-production screening for localized convergence excesses.

This module is deliberately diagnostic: it searches reviewed Einstein-radius
mode ensembles for persistent positive ``kappa - screening_EPL`` structure.
The smooth null is validated before a residual is promoted: macro-EPL quality,
lens-light/source ownership, localization and observational support are stored
as separate QC/support fields. It does not alter production mode membership,
inference outputs, or human review state, and its heuristic thresholds are not
calibrated detection significances.

Arc support is not a hard requirement. By default candidate centres are limited
to ER-extended support and receive one qualitative
support tier: ``arc_supported``, ``er_core`` or ``er_extended``. These tiers describe
where the reconstruction is supported; they are not posterior probabilities.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import csv
import json
import shutil

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    label as connected_components,
    map_coordinates,
    maximum_filter,
    zoom,
)
from scipy.stats import spearmanr

from utils.effective_epl import (
    MASS_SCALAR_VERSION,
    effective_epl_einstein_radius_arcsec,
    evaluate_effective_epl_map,
    fit_effective_epl,
    radial_profile,
)
from utils.physical_lensing import critical_surface_density_msun_kpc2, kpc_per_arcsec


@dataclass(frozen=True)
class SubhaloScreenConfig:
    min_mode_samples: int = 10
    epl_fit_radius_re: Tuple[float, float] = (0.5, 1.5)
    epl_center_free: bool = False
    # Screening residuals use an R_E-matched EPL null. The historical
    # literature-facing effective-EPL compression remains free-normalization.
    epl_screen_match_einstein_radius: bool = True
    epl_success_fraction_review: float = 0.90
    epl_mismatch_log_rms_review: float = 0.18
    epl_mismatch_log_rms_fail: float = 0.30
    epl_er_fractional_mismatch_review: float = 0.08
    epl_er_fractional_mismatch_fail: float = 0.15
    low_order_angular_max_m: int = 4
    low_order_angular_power_review: float = 0.55
    low_order_angular_power_fail: float = 0.75
    smooth_sigma_pix: float = 1.0
    maximum_filter_size_pix: int = 5
    candidate_min_separation_pix: float = 4.0
    max_candidates_per_mode: int = 3
    aperture_radius_pix: float = 3.0
    local_peak_search_radius_pix: float = 5.0
    localization_r68_pix_review: float = 2.5
    localization_r68_pix_fail: float = 4.0
    local_component_threshold_fraction: float = 0.50
    component_equivalent_radius_pix_review: float = 4.0
    component_equivalent_radius_pix_fail: float = 6.0
    component_elongation_review: float = 3.0
    component_elongation_fail: float = 5.0
    arc_dilation_pix: int = 3
    er_core_range: Tuple[float, float] = (0.7, 1.3)
    er_extended_range: Tuple[float, float] = (0.5, 1.5)
    search_r_over_re_range: Tuple[float, float] = (0.25, 2.0)
    # Restrict candidate centres to ER extended; arcs only classify support.
    candidate_search_requires_extended_support: bool = True
    positive_fraction_possible: float = 0.80
    positive_fraction_borderline: float = 0.65
    same_radius_percentile_possible: float = 0.95
    same_radius_percentile_borderline: float = 0.85
    robust_spatial_score_possible: float = 2.0
    robust_spatial_score_borderline: float = 1.0
    local_peak_presence_possible: float = 0.70
    light_positive_fraction_flag: float = 0.75
    light_same_radius_percentile_flag: float = 0.90
    light_peak_offset_pix_flag: float = 2.0
    lens_light_source_stealing_review: float = 0.15
    lens_light_source_stealing_fail: float = 0.35
    light_source_corr_review: float = 0.60
    # Candidate-local source/lens ownership diagnostics. These are provisional
    # QC thresholds to calibrate on smooth/null and injected-subhalo ensembles.
    light_local_stealing_review: float = 0.35
    light_local_stealing_fail: float = 0.60
    light_data_ownership_review: float = 0.35
    light_data_ownership_fail: float = 0.60
    light_source_deficit_corr_review: float = 0.60
    light_source_deficit_corr_fail: float = 0.85
    light_arc_elongation_review: float = 2.0
    light_tangential_alignment_deg_review: float = 30.0
    kappa_light_spearman_review: float = 0.45
    kappa_light_spearman_fail: float = 0.70
    kappa_light_joint_positive_review: float = 0.75
    kappa_light_joint_positive_fail: float = 0.90
    n_same_radius_controls: int = 96

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


REGION_PRIORITY = {
    "arc_supported": 3,
    "er_core": 2,
    "er_extended": 1,
    "outside_search_support": 0,
    # Historical alias retained when reading older candidate rows.
    "outside_er": 0,
}


def robust_mad(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    med = float(np.median(arr))
    return float(np.median(np.abs(arr - med)))


def percentile3(values: Iterable[float]) -> Tuple[float, float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    q = np.percentile(arr, [16.0, 50.0, 84.0])
    return float(q[0]), float(q[1]), float(q[2])


def coordinate_grid(
    shape: Tuple[int, int],
    *,
    center_yx: Tuple[float, float],
    pixel_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = map(int, shape)
    yy, xx = np.mgrid[:h, :w]
    cy, cx = map(float, center_yx)
    x = (xx - cx) * float(pixel_scale)
    y = (yy - cy) * float(pixel_scale)
    return x, y


def fit_epl_residual_stack(
    convergence_maps: np.ndarray,
    *,
    einstein_radii_arcsec: Sequence[float],
    center_yx: Sequence[Tuple[float, float]],
    pixel_scale: float,
    fit_radius_re: Sequence[float] = (0.5, 1.5),
    center_free: bool = False,
    match_einstein_radius: bool = True,
) -> Dict[str, object]:
    """Fit the screening EPL null independently to every sample.

    The screening residual uses an Einstein-radius-matched EPL by default so a
    local excess is not manufactured by allowing the smooth null to drift in
    enclosed mass. A second historical/free-normalization effective EPL is fit
    only for QC; the Einstein radius implied by that free fit measures whether
    the reconstruction is asking the EPL compression to change mass scale.
    """
    maps = np.asarray(convergence_maps, dtype=float)
    if maps.ndim != 3:
        raise ValueError(f"convergence_maps must be [N,H,W], got {maps.shape}")
    radii = np.asarray(einstein_radii_arcsec, dtype=float)
    centres = np.asarray(center_yx, dtype=float)
    if radii.shape != (maps.shape[0],):
        raise ValueError("einstein_radii_arcsec length does not match convergence maps")
    if centres.shape != (maps.shape[0], 2):
        raise ValueError("center_yx must have shape [N,2]")

    residuals: List[np.ndarray] = []
    epl_models: List[np.ndarray] = []
    success_indices: List[int] = []
    failed_indices: List[int] = []
    screening_fits = []
    free_fits = []
    free_re = np.full(maps.shape[0], np.nan, dtype=float)
    free_re_fractional_difference = np.full(maps.shape[0], np.nan, dtype=float)

    for i in range(maps.shape[0]):
        common = dict(
            pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(radii[i]),
            center_yx=(float(centres[i, 0]), float(centres[i, 1])),
            center_free=bool(center_free),
            fit_radius_factors=tuple(float(v) for v in fit_radius_re),
        )
        screen_fit = fit_effective_epl(
            maps[i],
            **common,
            einstein_radius_matched=bool(match_einstein_radius),
        )
        if match_einstein_radius:
            free_fit = fit_effective_epl(maps[i], **common, einstein_radius_matched=False)
        else:
            free_fit = screen_fit
        screening_fits.append(screen_fit)
        free_fits.append(free_fit)

        free_re_i = effective_epl_einstein_radius_arcsec(
            free_fit, reference_einstein_radius_arcsec=float(radii[i])
        )
        free_re[i] = free_re_i
        if np.isfinite(free_re_i) and np.isfinite(radii[i]) and radii[i] > 0.0:
            free_re_fractional_difference[i] = (free_re_i - float(radii[i])) / float(radii[i])

        model = evaluate_effective_epl_map(
            maps[i].shape,
            fit=screen_fit,
            pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(radii[i]),
        )
        if not screen_fit.success or not np.all(np.isfinite(model)):
            failed_indices.append(i)
            continue
        success_indices.append(i)
        epl_models.append(model)
        residuals.append(maps[i] - model)

    if residuals:
        residual_stack = np.stack(residuals, axis=0)
        epl_stack = np.stack(epl_models, axis=0)
    else:
        residual_stack = np.empty((0,) + maps.shape[1:], dtype=float)
        epl_stack = np.empty((0,) + maps.shape[1:], dtype=float)

    return {
        "residual_stack": residual_stack,
        "epl_stack": epl_stack,
        "success_indices": np.asarray(success_indices, dtype=int),
        "failed_indices": np.asarray(failed_indices, dtype=int),
        "fits": screening_fits,
        "free_fits": free_fits,
        "free_einstein_radii_arcsec": free_re,
        "free_einstein_radius_fractional_difference": free_re_fractional_difference,
        "match_einstein_radius": bool(match_einstein_radius),
    }


def _aperture_mask(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x0: float,
    y0: float,
    radius_arcsec: float,
) -> np.ndarray:
    return np.hypot(x_grid - float(x0), y_grid - float(y0)) <= float(radius_arcsec)


def _mean_inside(arr: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(arr)
    if not np.any(valid):
        return float("nan")
    return float(np.mean(np.asarray(arr, dtype=float)[valid]))


def _sum_area_inside(
    arr: np.ndarray,
    mask: np.ndarray,
    *,
    pixel_scale: float,
) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(arr)
    if not np.any(valid):
        return float("nan")
    return float(np.sum(np.asarray(arr, dtype=float)[valid]) * float(pixel_scale) ** 2)


def _arc_qc(
    x0: float,
    y0: float,
    *,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    arc_mask: Optional[np.ndarray],
    radius_arcsec: float,
    dilation_pix: int,
) -> Dict[str, object]:
    if arc_mask is None:
        return {
            "arc_mask_available": False,
            "arc_supported": False,
            "arc_overlap_fraction": float("nan"),
        }
    arc = np.asarray(arc_mask, dtype=bool)
    if arc.shape != x_grid.shape:
        raise ValueError(f"arc_mask shape {arc.shape} does not match grid {x_grid.shape}")
    dilation = max(0, int(dilation_pix))
    # scipy.ndimage.binary_dilation(iterations=0) means "iterate until
    # convergence", not "no dilation". Preserve the configured zero-dilation
    # semantics explicitly.
    dilated = arc if dilation == 0 else binary_dilation(arc, iterations=dilation)
    aperture = _aperture_mask(x_grid, y_grid, x0, y0, radius_arcsec)
    overlap = float(np.mean(arc[aperture])) if np.any(aperture) else 0.0
    # Treat a candidate as arc-supported if its nearest pixel lies in the
    # dilated mask. This is confidence/QC only and never removes candidates.
    dist2 = (x_grid - float(x0)) ** 2 + (y_grid - float(y0)) ** 2
    row, col = np.unravel_index(np.argmin(dist2), dist2.shape)
    return {
        "arc_mask_available": True,
        "arc_supported": bool(dilated[row, col]),
        "arc_overlap_fraction": overlap,
    }


def confidence_region(
    x0: float,
    y0: float,
    *,
    lens_center_xy: Tuple[float, float],
    einstein_radius_arcsec: float,
    arc_supported: bool,
    config: SubhaloScreenConfig,
) -> Tuple[str, float]:
    lx, ly = map(float, lens_center_xy)
    radius = float(np.hypot(float(x0) - lx, float(y0) - ly))
    re = float(einstein_radius_arcsec)
    r_over_re = radius / re if np.isfinite(re) and re > 0.0 else float("nan")
    if bool(arc_supported):
        return "arc_supported", r_over_re
    if np.isfinite(r_over_re):
        if config.er_core_range[0] <= r_over_re <= config.er_core_range[1]:
            return "er_core", r_over_re
        if config.er_extended_range[0] <= r_over_re <= config.er_extended_range[1]:
            return "er_extended", r_over_re
    return "outside_search_support", r_over_re


def screening_region_mask(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    *,
    lens_center_xy: Tuple[float, float],
    einstein_radius_arcsec: float,
    config: SubhaloScreenConfig,
) -> np.ndarray:
    """Shared radial candidate/display support; arcs never expand the region.

    Defaults restrict screening to 0.5--1.5 R_E. The explicit broader-search
    configuration remains available; the EPL fitting window is unchanged.
    """
    lx, ly = map(float, lens_center_xy)
    re = float(einstein_radius_arcsec)
    finite = np.isfinite(x_grid) & np.isfinite(y_grid)
    if np.isfinite(re) and re > 0.0:
        ratio = np.hypot(x_grid - lx, y_grid - ly) / re
        radial = (ratio >= config.search_r_over_re_range[0]) & (ratio <= config.search_r_over_re_range[1])
        if config.candidate_search_requires_extended_support:
            radial &= (ratio >= config.er_extended_range[0]) & (ratio <= config.er_extended_range[1])
    else:
        radial = finite.copy()
    return radial & finite


def propose_candidates(
    residual_stack: np.ndarray,
    *,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    lens_center_xy: Tuple[float, float],
    median_einstein_radius_arcsec: float,
    pixel_scale: float,
    arc_mask: Optional[np.ndarray],
    config: SubhaloScreenConfig,
) -> List[Dict[str, object]]:
    """Propose deterministic peaks from the ensemble-median EPL residual.

    Candidate centres use the same radial mask as the residual displays.
    Screening defaults to ER extended; disabling that restriction retains the
    broader configured radial search. Arcs classify support without expanding it.
    """
    stack = np.asarray(residual_stack, dtype=float)
    if stack.ndim != 3 or stack.shape[0] == 0:
        return []
    median = np.nanmedian(stack, axis=0)
    mad = np.nanmedian(np.abs(stack - median[None, ...]), axis=0)
    coherence = median / np.maximum(1.4826 * mad, 1.0e-6)
    smooth = gaussian_filter(median, float(config.smooth_sigma_pix))

    local_max = smooth == maximum_filter(
        smooth,
        size=max(3, int(config.maximum_filter_size_pix)),
        mode="nearest",
    )
    finite_positive = np.isfinite(smooth) & (smooth > 0.0)

    re = float(median_einstein_radius_arcsec)
    search_geom = screening_region_mask(
        x_grid, y_grid, lens_center_xy=lens_center_xy,
        einstein_radius_arcsec=re, config=config,
    )

    candidate_pixels = np.argwhere(local_max & finite_positive & search_geom)
    aperture_radius = float(config.aperture_radius_pix) * float(pixel_scale)
    raw: List[Dict[str, object]] = []
    for row, col in candidate_pixels:
        x0 = float(x_grid[row, col])
        y0 = float(y_grid[row, col])
        arc_info = _arc_qc(
            x0,
            y0,
            x_grid=x_grid,
            y_grid=y_grid,
            arc_mask=arc_mask,
            radius_arcsec=aperture_radius,
            dilation_pix=config.arc_dilation_pix,
        )
        region, ratio = confidence_region(
            x0,
            y0,
            lens_center_xy=lens_center_xy,
            einstein_radius_arcsec=re,
            arc_supported=bool(arc_info["arc_supported"]),
            config=config,
        )
        raw.append(
            {
                "row": int(row),
                "col": int(col),
                "x_arcsec": x0,
                "y_arcsec": y0,
                "median_delta_kappa": float(median[row, col]),
                "smoothed_median_delta_kappa": float(smooth[row, col]),
                "coherence_at_peak": float(coherence[row, col]),
                "support_region": region,
                # Historical alias retained in persisted TSVs for old notebooks.
                "region_confidence": region,
                "region_priority": int(REGION_PRIORITY[region]),
                "r_over_re_median": float(ratio),
                **arc_info,
            }
        )

    raw.sort(
        key=lambda item: (
            float(item["coherence_at_peak"]),
            float(item["smoothed_median_delta_kappa"]),
        ),
        reverse=True,
    )

    accepted: List[Dict[str, object]] = []
    min_sep = float(config.candidate_min_separation_pix) * float(pixel_scale)
    for item in raw:
        if any(
            np.hypot(
                float(item["x_arcsec"]) - float(prev["x_arcsec"]),
                float(item["y_arcsec"]) - float(prev["y_arcsec"]),
            )
            < min_sep
            for prev in accepted
        ):
            continue
        accepted.append(item)
        if len(accepted) >= int(config.max_candidates_per_mode):
            break

    for rank, item in enumerate(accepted):
        item["candidate_rank"] = int(rank)
    return accepted


def aperture_distribution(
    residual_stack: np.ndarray,
    *,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x0: float,
    y0: float,
    pixel_scale: float,
    radius_pix: float,
) -> Dict[str, object]:
    stack = np.asarray(residual_stack, dtype=float)
    radius = float(radius_pix) * float(pixel_scale)
    aperture = _aperture_mask(x_grid, y_grid, x0, y0, radius)
    values = np.asarray(
        [_sum_area_inside(sample, aperture, pixel_scale=pixel_scale) for sample in stack],
        dtype=float,
    )
    finite = values[np.isfinite(values)]
    p16, p50, p84 = percentile3(finite)
    return {
        "aperture_radius_arcsec": radius,
        "aperture_excess_p16": p16,
        "aperture_excess_p50": p50,
        "aperture_excess_p84": p84,
        "positive_aperture_fraction": (
            float(np.mean(finite > 0.0)) if finite.size else float("nan")
        ),
        "aperture_excess_values": values,
    }


def local_peak_distribution(
    residual_stack: np.ndarray,
    *,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x0: float,
    y0: float,
    pixel_scale: float,
    search_radius_pix: float,
    smooth_sigma_pix: float,
) -> Dict[str, object]:
    radius = float(search_radius_pix) * float(pixel_scale)
    search = np.hypot(x_grid - float(x0), y_grid - float(y0)) <= radius
    offsets: List[float] = []
    peak_x: List[float] = []
    peak_y: List[float] = []
    positive_present = 0
    for sample in np.asarray(residual_stack, dtype=float):
        smooth = gaussian_filter(sample, float(smooth_sigma_pix))
        score = np.where(search & np.isfinite(smooth), smooth, -np.inf)
        maximum = float(np.max(score))
        if not np.isfinite(maximum) or maximum <= 0.0:
            offsets.append(float("nan"))
            peak_x.append(float("nan"))
            peak_y.append(float("nan"))
            continue
        row, col = np.unravel_index(np.argmax(score), score.shape)
        px = float(x_grid[row, col])
        py = float(y_grid[row, col])
        positive_present += 1
        peak_x.append(px)
        peak_y.append(py)
        offsets.append(float(np.hypot(px - float(x0), py - float(y0))))
    arr = np.asarray(offsets, dtype=float)
    xs = np.asarray(peak_x, dtype=float)
    ys = np.asarray(peak_y, dtype=float)
    p16, p50, p84 = percentile3(arr)
    finite_offsets = arr[np.isfinite(arr)]
    r68 = float(np.percentile(finite_offsets, 68.0)) if finite_offsets.size else float("nan")
    valid_xy = np.isfinite(xs) & np.isfinite(ys)
    if np.count_nonzero(valid_xy) >= 2:
        cov = np.cov(np.column_stack([xs[valid_xy], ys[valid_xy]]), rowvar=False)
        eig = np.linalg.eigvalsh(np.asarray(cov, dtype=float))
        eig = np.maximum(eig, 0.0)
        major_sigma = float(np.sqrt(eig[-1]))
        minor_sigma = float(np.sqrt(eig[0]))
    else:
        major_sigma = minor_sigma = float("nan")
    return {
        "local_peak_presence_fraction": float(positive_present / max(1, len(offsets))),
        "local_peak_offset_p16_arcsec": p16,
        "local_peak_offset_p50_arcsec": p50,
        "local_peak_offset_p84_arcsec": p84,
        "local_peak_position_r68_arcsec": r68,
        "local_peak_position_major_sigma_arcsec": major_sigma,
        "local_peak_position_minor_sigma_arcsec": minor_sigma,
        "local_peak_offsets_arcsec": arr,
        "local_peak_x_arcsec": xs,
        "local_peak_y_arcsec": ys,
    }


def radial_distribution(
    *,
    x0: float,
    y0: float,
    lens_centers_xy: np.ndarray,
    einstein_radii_arcsec: np.ndarray,
    config: SubhaloScreenConfig,
) -> Dict[str, object]:
    centres = np.asarray(lens_centers_xy, dtype=float)
    re = np.asarray(einstein_radii_arcsec, dtype=float)
    radii = np.hypot(float(x0) - centres[:, 0], float(y0) - centres[:, 1])
    ratio = np.divide(
        radii,
        re,
        out=np.full_like(radii, np.nan, dtype=float),
        where=np.isfinite(re) & (re > 0.0),
    )
    p16, p50, p84 = percentile3(ratio)
    finite = ratio[np.isfinite(ratio)]
    return {
        "r_over_re_p16": p16,
        "r_over_re_p50": p50,
        "r_over_re_p84": p84,
        "fraction_in_er_core": (
            float(np.mean((finite >= config.er_core_range[0]) & (finite <= config.er_core_range[1])))
            if finite.size else float("nan")
        ),
        "fraction_in_er_extended": (
            float(np.mean((finite >= config.er_extended_range[0]) & (finite <= config.er_extended_range[1])))
            if finite.size else float("nan")
        ),
    }




def annulus_mask(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    *,
    lens_center_xy: Tuple[float, float],
    einstein_radius_arcsec: float,
    r_over_re_range: Sequence[float],
) -> np.ndarray:
    lx, ly = map(float, lens_center_xy)
    rr = np.hypot(x_grid - lx, y_grid - ly)
    re = float(einstein_radius_arcsec)
    if not np.isfinite(re) or re <= 0.0:
        return np.ones_like(rr, dtype=bool)
    rmin, rmax = map(float, r_over_re_range)
    return (rr >= rmin * re) & (rr <= rmax * re)


def masked_copy(arr: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    out = np.asarray(arr, dtype=float).copy()
    if mask is not None:
        out[~np.asarray(mask, dtype=bool)] = np.nan
    return out



def _candidate_component_metrics(
    median_residual: np.ndarray,
    *,
    row: int,
    col: int,
    smooth_sigma_pix: float,
    threshold_fraction: float,
) -> Dict[str, object]:
    """Describe the positive connected component containing a candidate peak."""
    arr = gaussian_filter(np.asarray(median_residual, dtype=float), float(smooth_sigma_pix))
    if not (0 <= int(row) < arr.shape[0] and 0 <= int(col) < arr.shape[1]):
        return {}
    peak = float(arr[int(row), int(col)])
    if not np.isfinite(peak) or peak <= 0.0:
        return {
            "component_area_pix": 0,
            "component_equivalent_radius_pix": float("nan"),
            "component_elongation": float("nan"),
        }
    threshold = max(0.0, float(threshold_fraction) * peak)
    binary = np.isfinite(arr) & (arr >= threshold)
    labels, _ = connected_components(binary)
    component_id = int(labels[int(row), int(col)])
    if component_id <= 0:
        return {
            "component_area_pix": 0,
            "component_equivalent_radius_pix": float("nan"),
            "component_elongation": float("nan"),
        }
    component = labels == component_id
    yy, xx = np.nonzero(component)
    area = int(len(xx))
    equivalent_radius = float(np.sqrt(area / np.pi)) if area else float("nan")
    weights = np.clip(arr[component] - threshold, 0.0, None)
    if not np.any(weights > 0.0):
        weights = np.ones(area, dtype=float)
    if area >= 3:
        weights = weights / np.sum(weights)
        mx = float(np.sum(weights * xx))
        my = float(np.sum(weights * yy))
        dx = xx - mx
        dy = yy - my
        cov = np.asarray(
            [
                [np.sum(weights * dx * dx), np.sum(weights * dx * dy)],
                [np.sum(weights * dx * dy), np.sum(weights * dy * dy)],
            ],
            dtype=float,
        )
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1.0e-12)
        major_index = int(np.argmax(eigvals))
        major_vec = np.asarray(eigvecs[:, major_index], dtype=float)
        elongation = float(np.sqrt(eigvals[-1] / eigvals[0]))
        major_sigma = float(np.sqrt(eigvals[-1]))
        minor_sigma = float(np.sqrt(eigvals[0]))
        component_pa_image_deg = float(np.degrees(np.arctan2(major_vec[1], major_vec[0])) % 180.0)
        centroid_x_pix = mx
        centroid_y_pix = my
    else:
        elongation = major_sigma = minor_sigma = component_pa_image_deg = float("nan")
        centroid_x_pix = centroid_y_pix = float("nan")
    return {
        "component_area_pix": area,
        "component_equivalent_radius_pix": equivalent_radius,
        "component_elongation": elongation,
        "component_major_sigma_pix": major_sigma,
        "component_minor_sigma_pix": minor_sigma,
        "component_pa_image_deg": component_pa_image_deg,
        "component_centroid_x_pix": centroid_x_pix,
        "component_centroid_y_pix": centroid_y_pix,
        "component_threshold_fraction_of_peak": float(threshold_fraction),
    }


def _low_order_angular_structure(
    residual_map: np.ndarray,
    *,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    lens_center_xy: Tuple[float, float],
    einstein_radius_arcsec: float,
    r_over_re_range: Sequence[float],
    max_m: int,
) -> Dict[str, object]:
    """Measure broad low-order azimuthal structure in the EPL residual.

    The statistic is an R^2-like fraction of robustly clipped residual power
    described by global m=1..max_m sine/cosine modes in the screening annulus.
    It is a macro-complexity QC diagnostic, not a significance estimate.
    """
    mask = annulus_mask(
        x_grid,
        y_grid,
        lens_center_xy=lens_center_xy,
        einstein_radius_arcsec=einstein_radius_arcsec,
        r_over_re_range=r_over_re_range,
    )
    arr = np.asarray(residual_map, dtype=float)
    valid = mask & np.isfinite(arr)
    if np.count_nonzero(valid) < max(32, 4 * int(max_m) + 4):
        return {"low_order_angular_power_fraction": float("nan")}
    lx, ly = map(float, lens_center_xy)
    theta = np.arctan2(y_grid[valid] - ly, x_grid[valid] - lx)
    values = arr[valid]
    values = values - float(np.median(values))
    scale = 1.4826 * robust_mad(values)
    if np.isfinite(scale) and scale > 0.0:
        values = np.clip(values, -4.0 * scale, 4.0 * scale)
    columns = []
    for m in range(1, int(max_m) + 1):
        columns.extend([np.cos(m * theta), np.sin(m * theta)])
    design = np.column_stack(columns)
    coeff, *_ = np.linalg.lstsq(design, values, rcond=None)
    model = design @ coeff
    denom = float(np.sum(values * values))
    fraction = float(np.sum(model * model) / denom) if denom > 0.0 else float("nan")
    out: Dict[str, object] = {
        "low_order_angular_power_fraction": float(np.clip(fraction, 0.0, 1.0)) if np.isfinite(fraction) else float("nan"),
        "low_order_angular_max_m": int(max_m),
    }
    for m in range(1, int(max_m) + 1):
        a = float(coeff[2 * (m - 1)])
        b = float(coeff[2 * (m - 1) + 1])
        out[f"low_order_m{m}_amplitude"] = float(np.hypot(a, b))
    return out


def _mode_macro_qc(
    *,
    fit_result: Mapping[str, object],
    local_success: np.ndarray,
    residual_stack: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    median_center_xy: Tuple[float, float],
    median_einstein_radius_arcsec: float,
    median_screen_fit: Any,
    median_free_fit: Any,
    config: SubhaloScreenConfig,
) -> Dict[str, object]:
    screen_fits = list(fit_result.get("fits", []))
    free_fits = list(fit_result.get("free_fits", screen_fits))
    success = np.asarray(local_success, dtype=int)
    screen_mismatch = [
        float(screen_fits[int(i)].mismatch_log_rms)
        for i in success
        if int(i) < len(screen_fits) and getattr(screen_fits[int(i)], "success", False)
    ]
    free_mismatch = [
        float(free_fits[int(i)].mismatch_log_rms)
        for i in success
        if int(i) < len(free_fits) and getattr(free_fits[int(i)], "success", False)
    ]
    free_frac = np.asarray(
        fit_result.get("free_einstein_radius_fractional_difference", np.asarray([], dtype=float)),
        dtype=float,
    )
    free_frac = free_frac[success] if free_frac.size else np.asarray([], dtype=float)
    free_abs = np.abs(free_frac[np.isfinite(free_frac)])
    sm16, sm50, sm84 = percentile3(screen_mismatch)
    fm16, fm50, fm84 = percentile3(free_mismatch)
    er16, er50, er84 = percentile3(free_abs)
    success_fraction = float(len(success) / max(1, len(screen_fits)))

    median_residual = np.nanmedian(np.asarray(residual_stack, dtype=float), axis=0)
    angular = _low_order_angular_structure(
        median_residual,
        x_grid=x_grid,
        y_grid=y_grid,
        lens_center_xy=median_center_xy,
        einstein_radius_arcsec=median_einstein_radius_arcsec,
        r_over_re_range=config.er_extended_range,
        max_m=int(config.low_order_angular_max_m),
    )
    median_screen_mismatch = (
        float(median_screen_fit.mismatch_log_rms)
        if getattr(median_screen_fit, "success", False)
        else float("nan")
    )
    median_free_re = effective_epl_einstein_radius_arcsec(
        median_free_fit,
        reference_einstein_radius_arcsec=float(median_einstein_radius_arcsec),
    )
    median_free_er_frac = (
        (median_free_re - float(median_einstein_radius_arcsec)) / float(median_einstein_radius_arcsec)
        if np.isfinite(median_free_re) and np.isfinite(median_einstein_radius_arcsec) and median_einstein_radius_arcsec > 0.0
        else float("nan")
    )

    flags: List[str] = []
    fail_flags: List[str] = []

    if not getattr(median_screen_fit, "success", False):
        flags.append("median_screen_epl_fit_failed")
        fail_flags.append("median_screen_epl_fit_failed")
    if not getattr(median_free_fit, "success", False):
        flags.append("median_free_epl_fit_failed")

    if success_fraction < float(config.epl_success_fraction_review):
        flags.append("low_epl_fit_success_fraction")

    mismatch_indicator = np.nanmax(
        np.asarray([sm50, median_screen_mismatch], dtype=float)
    ) if np.any(np.isfinite([sm50, median_screen_mismatch])) else float("nan")
    if np.isfinite(mismatch_indicator):
        if mismatch_indicator >= float(config.epl_mismatch_log_rms_fail):
            flags.append("epl_high_residual")
            fail_flags.append("epl_high_residual")
        elif mismatch_indicator >= float(config.epl_mismatch_log_rms_review):
            flags.append("epl_high_residual")

    er_indicator = np.nanmax(
        np.asarray([er50, abs(median_free_er_frac)], dtype=float)
    ) if np.any(np.isfinite([er50, median_free_er_frac])) else float("nan")
    if np.isfinite(er_indicator):
        if er_indicator >= float(config.epl_er_fractional_mismatch_fail):
            flags.append("epl_er_mismatch")
            fail_flags.append("epl_er_mismatch")
        elif er_indicator >= float(config.epl_er_fractional_mismatch_review):
            flags.append("epl_er_mismatch")

    angular_fraction = float(angular.get("low_order_angular_power_fraction", np.nan))
    if np.isfinite(angular_fraction):
        if angular_fraction >= float(config.low_order_angular_power_fail):
            flags.append("broad_low_order_angular_structure")
            fail_flags.append("broad_low_order_angular_structure")
        elif angular_fraction >= float(config.low_order_angular_power_review):
            flags.append("broad_low_order_angular_structure")

    flags = list(dict.fromkeys(flags))
    fail_flags = list(dict.fromkeys(fail_flags))
    status = "fail" if fail_flags else ("review" if flags else "pass")
    return {
        "mode_qc_status": status,
        "mode_qc_flags": flags,
        "epl_fit_success_fraction": success_fraction,
        "screen_epl_mismatch_p16": sm16,
        "screen_epl_mismatch_p50": sm50,
        "screen_epl_mismatch_p84": sm84,
        "free_epl_mismatch_p16": fm16,
        "free_epl_mismatch_p50": fm50,
        "free_epl_mismatch_p84": fm84,
        "free_epl_er_abs_fractional_difference_p16": er16,
        "free_epl_er_abs_fractional_difference_p50": er50,
        "free_epl_er_abs_fractional_difference_p84": er84,
        "median_screen_epl_mismatch": median_screen_mismatch,
        "median_free_epl_einstein_radius_arcsec": median_free_re,
        "median_free_epl_er_fractional_difference": median_free_er_frac,
        **angular,
    }


def _localization_qc(metrics: Mapping[str, object], *, pixel_scale: float, config: SubhaloScreenConfig) -> Dict[str, object]:
    def value(name: str) -> float:
        try:
            return float(metrics.get(name, np.nan))
        except (TypeError, ValueError):
            return float("nan")

    r68_pix = value("local_peak_position_r68_arcsec") / float(pixel_scale)
    equivalent_radius = value("component_equivalent_radius_pix")
    elongation = value("component_elongation")
    flags: List[str] = []
    fail_flags: List[str] = []

    if np.isfinite(r68_pix):
        if r68_pix >= float(config.localization_r68_pix_fail):
            flags.append("poor_peak_localization")
            fail_flags.append("poor_peak_localization")
        elif r68_pix >= float(config.localization_r68_pix_review):
            flags.append("poor_peak_localization")
    if np.isfinite(equivalent_radius):
        if equivalent_radius >= float(config.component_equivalent_radius_pix_fail):
            flags.append("broad_local_residual")
            fail_flags.append("broad_local_residual")
        elif equivalent_radius >= float(config.component_equivalent_radius_pix_review):
            flags.append("broad_local_residual")
    if np.isfinite(elongation):
        if elongation >= float(config.component_elongation_fail):
            flags.append("elongated_local_residual")
            fail_flags.append("elongated_local_residual")
        elif elongation >= float(config.component_elongation_review):
            flags.append("elongated_local_residual")

    flags = list(dict.fromkeys(flags))
    status = "fail" if fail_flags else ("review" if flags else "pass")
    return {
        "localization_qc_status": status,
        "localization_qc_flags": flags,
        "local_peak_position_r68_pix": r68_pix,
    }


def _radial_profile_bundle(
    raw_stack: np.ndarray,
    epl_stack: np.ndarray,
    *,
    center_pixels_yx: np.ndarray,
    einstein_radii_arcsec: np.ndarray,
    representative_local: int,
    median_kappa: np.ndarray,
    median_epl: np.ndarray,
    median_center_yx: Tuple[float, float],
    median_einstein_radius_arcsec: float,
    mean_kappa: np.ndarray,
    mean_epl: np.ndarray,
    mean_center_yx: Tuple[float, float],
    mean_einstein_radius_arcsec: float,
    pixel_scale: float,
    rmax_re: float = 2.0,
) -> Dict[str, np.ndarray]:
    grid = np.linspace(0.08, max(float(rmax_re), 1.6), 96)

    def one(image: np.ndarray, center_yx: Tuple[float, float], re: float) -> np.ndarray:
        r, prof = radial_profile(image, center_yx=center_yx, pixel_scale=float(pixel_scale))
        valid = np.isfinite(r) & np.isfinite(prof) & (r > 0.0) & np.isfinite(re) & (re > 0.0)
        if np.count_nonzero(valid) < 2:
            return np.full(grid.shape, np.nan, dtype=float)
        xr = r[valid] / float(re)
        order = np.argsort(xr)
        return np.interp(grid, xr[order], prof[valid][order], left=np.nan, right=np.nan)

    raw_profiles = []
    epl_profiles = []
    for i in range(len(raw_stack)):
        center = (float(center_pixels_yx[i, 0]), float(center_pixels_yx[i, 1]))
        re = float(einstein_radii_arcsec[i])
        raw_profiles.append(one(np.asarray(raw_stack[i], float), center, re))
        epl_profiles.append(one(np.asarray(epl_stack[i], float), center, re))
    raw_profiles = np.asarray(raw_profiles, dtype=float)
    epl_profiles = np.asarray(epl_profiles, dtype=float)
    p16 = np.full(grid.shape, np.nan, dtype=float)
    p50 = np.full(grid.shape, np.nan, dtype=float)
    p84 = np.full(grid.shape, np.nan, dtype=float)
    supported = np.any(np.isfinite(raw_profiles), axis=0)
    if np.any(supported):
        percentiles = np.nanpercentile(
            raw_profiles[:, supported], [16.0, 50.0, 84.0], axis=0
        )
        p16[supported], p50[supported], p84[supported] = percentiles
    finite_count = np.sum(np.isfinite(raw_profiles), axis=0)
    profile_mean = np.divide(
        np.nansum(raw_profiles, axis=0),
        finite_count,
        out=np.full(raw_profiles.shape[1:], np.nan, dtype=float),
        where=finite_count > 0,
    )
    rep = int(representative_local)
    return {
        "radial_r_over_re": grid,
        "radial_kappa_p16": p16,
        "radial_kappa_p50": p50,
        "radial_kappa_p84": p84,
        "radial_kappa_mean": profile_mean,
        "radial_representative_kappa": raw_profiles[rep],
        "radial_representative_screen_epl": epl_profiles[rep],
        "radial_median_map_kappa": one(median_kappa, median_center_yx, median_einstein_radius_arcsec),
        "radial_median_map_screen_epl": one(median_epl, median_center_yx, median_einstein_radius_arcsec),
        "radial_mean_map_kappa": one(mean_kappa, mean_center_yx, mean_einstein_radius_arcsec),
        "radial_mean_map_screen_epl": one(mean_epl, mean_center_yx, mean_einstein_radius_arcsec),
    }

def mass_distribution(
    raw_stack: np.ndarray,
    residual_stack: np.ndarray,
    *,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x0: float,
    y0: float,
    pixel_scale_arcsec: float,
    radius_pix: float,
    sigma_crit_msun_kpc2: Optional[float],
    kpc_per_arcsec_lens: Optional[float],
) -> Dict[str, object]:
    radius_arcsec = float(radius_pix) * float(pixel_scale_arcsec)
    aperture = _aperture_mask(x_grid, y_grid, x0, y0, radius_arcsec)
    raw_values = np.asarray([
        _sum_area_inside(sample, aperture, pixel_scale=pixel_scale_arcsec)
        for sample in np.asarray(raw_stack, dtype=float)
    ], dtype=float)
    excess_values = np.asarray([
        _sum_area_inside(sample, aperture, pixel_scale=pixel_scale_arcsec)
        for sample in np.asarray(residual_stack, dtype=float)
    ], dtype=float)
    if sigma_crit_msun_kpc2 is None or kpc_per_arcsec_lens is None:
        raw_mass = np.full_like(raw_values, np.nan, dtype=float)
        excess_mass = np.full_like(excess_values, np.nan, dtype=float)
        factor = None
    else:
        factor = float(sigma_crit_msun_kpc2) * float(kpc_per_arcsec_lens) ** 2
        raw_mass = raw_values * factor
        excess_mass = excess_values * factor
    rp16, rp50, rp84 = percentile3(raw_mass)
    ep16, ep50, ep84 = percentile3(excess_mass)
    return {
        'raw_enclosed_mass_p16_msun': rp16,
        'raw_enclosed_mass_p50_msun': rp50,
        'raw_enclosed_mass_p84_msun': rp84,
        'epl_excess_mass_p16_msun': ep16,
        'epl_excess_mass_p50_msun': ep50,
        'epl_excess_mass_p84_msun': ep84,
        '_raw_enclosed_mass_values_msun': raw_mass,
        '_epl_excess_mass_values_msun': excess_mass,
        'mass_conversion_factor_msun_per_kappa_arcsec2': factor,
    }



def subhalo_screen_config_from_mapping(mapping: Optional[Mapping[str, object]]) -> SubhaloScreenConfig:
    """Parse the production wrapper mapping into the scientific screen config.

    ``enabled``, ``mode_scope`` and ``save_figures`` are orchestration controls
    owned by ``production_report`` and are intentionally ignored here. Unknown
    scientific keys are rejected so a misspelled threshold cannot be silently
    ignored during a historical rebuild.
    """
    payload = dict(mapping or {})
    wrapper_keys = {"enabled", "mode_scope", "save_figures"}
    allowed = {item.name for item in fields(SubhaloScreenConfig)}
    unknown = sorted(set(payload) - allowed - wrapper_keys)
    if unknown:
        raise ValueError(f"Unknown production.subhalo_screen keys: {unknown}")

    tuple_keys = {"epl_fit_radius_re", "er_core_range", "er_extended_range", "search_r_over_re_range"}
    kwargs: Dict[str, object] = {}
    for key in allowed:
        if key not in payload:
            continue
        value = payload[key]
        if key in tuple_keys:
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"production.subhalo_screen.{key} must contain exactly two values")
            value = tuple(float(v) for v in value)
        kwargs[key] = value
    cfg = SubhaloScreenConfig(**kwargs)
    _validate_subhalo_screen_config(cfg)
    return cfg


def _validate_subhalo_screen_config(cfg: SubhaloScreenConfig) -> None:
    if int(cfg.min_mode_samples) < 1:
        raise ValueError("subhalo screen min_mode_samples must be >= 1")
    for name in (
        "maximum_filter_size_pix",
        "max_candidates_per_mode",
        "n_same_radius_controls",
        "low_order_angular_max_m",
    ):
        if int(getattr(cfg, name)) < 1:
            raise ValueError(f"subhalo screen {name} must be >= 1")
    for name in (
        "smooth_sigma_pix",
        "candidate_min_separation_pix",
        "aperture_radius_pix",
        "local_peak_search_radius_pix",
        "light_peak_offset_pix_flag",
        "localization_r68_pix_review",
        "localization_r68_pix_fail",
        "component_equivalent_radius_pix_review",
        "component_equivalent_radius_pix_fail",
        "component_elongation_review",
        "component_elongation_fail",
        "light_arc_elongation_review",
        "light_tangential_alignment_deg_review",
    ):
        value = float(getattr(cfg, name))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"subhalo screen {name} must be finite and non-negative")
    if float(cfg.aperture_radius_pix) <= 0.0:
        raise ValueError("subhalo screen aperture_radius_pix must be positive")
    if float(cfg.light_tangential_alignment_deg_review) > 90.0:
        raise ValueError("subhalo screen light_tangential_alignment_deg_review must be <= 90 deg")
    for name in (
        "positive_fraction_possible",
        "positive_fraction_borderline",
        "same_radius_percentile_possible",
        "same_radius_percentile_borderline",
        "local_peak_presence_possible",
        "light_positive_fraction_flag",
        "light_same_radius_percentile_flag",
        "epl_success_fraction_review",
        "low_order_angular_power_review",
        "low_order_angular_power_fail",
        "local_component_threshold_fraction",
        "lens_light_source_stealing_review",
        "lens_light_source_stealing_fail",
        "light_source_corr_review",
        "light_local_stealing_review",
        "light_local_stealing_fail",
        "light_data_ownership_review",
        "light_data_ownership_fail",
        "light_source_deficit_corr_review",
        "light_source_deficit_corr_fail",
        "kappa_light_spearman_review",
        "kappa_light_spearman_fail",
        "kappa_light_joint_positive_review",
        "kappa_light_joint_positive_fail",
    ):
        value = float(getattr(cfg, name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"subhalo screen {name} must lie in [0,1]")
    for name in (
        "epl_mismatch_log_rms_review",
        "epl_mismatch_log_rms_fail",
        "epl_er_fractional_mismatch_review",
        "epl_er_fractional_mismatch_fail",
        "robust_spatial_score_possible",
        "robust_spatial_score_borderline",
    ):
        value = float(getattr(cfg, name))
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"subhalo screen {name} must be finite and non-negative")
    ordered_pairs = (
        ("positive_fraction_borderline", "positive_fraction_possible"),
        ("same_radius_percentile_borderline", "same_radius_percentile_possible"),
        ("robust_spatial_score_borderline", "robust_spatial_score_possible"),
        ("epl_mismatch_log_rms_review", "epl_mismatch_log_rms_fail"),
        ("epl_er_fractional_mismatch_review", "epl_er_fractional_mismatch_fail"),
        ("low_order_angular_power_review", "low_order_angular_power_fail"),
        ("lens_light_source_stealing_review", "lens_light_source_stealing_fail"),
        ("light_local_stealing_review", "light_local_stealing_fail"),
        ("light_data_ownership_review", "light_data_ownership_fail"),
        ("light_source_deficit_corr_review", "light_source_deficit_corr_fail"),
        ("kappa_light_spearman_review", "kappa_light_spearman_fail"),
        ("kappa_light_joint_positive_review", "kappa_light_joint_positive_fail"),
        ("localization_r68_pix_review", "localization_r68_pix_fail"),
        ("component_equivalent_radius_pix_review", "component_equivalent_radius_pix_fail"),
        ("component_elongation_review", "component_elongation_fail"),
    )
    for low_name, high_name in ordered_pairs:
        if float(getattr(cfg, low_name)) > float(getattr(cfg, high_name)):
            raise ValueError(f"{low_name} cannot exceed {high_name}")
    for name in ("epl_fit_radius_re", "er_core_range", "er_extended_range", "search_r_over_re_range"):
        lo, hi = map(float, getattr(cfg, name))
        if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 <= lo < hi):
            raise ValueError(f"subhalo screen {name} must be finite and increasing")
    if not (
        float(cfg.er_extended_range[0]) <= float(cfg.er_core_range[0])
        < float(cfg.er_core_range[1]) <= float(cfg.er_extended_range[1])
    ):
        raise ValueError("subhalo screen er_core_range must lie inside er_extended_range")


def classify_candidate(metrics: Mapping[str, object], *, config: SubhaloScreenConfig) -> Dict[str, object]:
    """Assign residual-evidence class and independent QC state.

    ``screen_class`` answers whether the localized EPL residual itself passes
    the persistence/contrast thresholds. ``qc_status`` answers whether the
    smooth macro representation, lens-light/source ownership and localization
    are trustworthy enough to promote that residual. Keeping them separate
    avoids encoding support region or a luminous counterpart into the detection
    label itself.
    """
    def val(name: str) -> float:
        try:
            return float(metrics.get(name, np.nan))
        except (TypeError, ValueError):
            return float("nan")

    positive = val("positive_aperture_fraction")
    percentile = val("same_radius_all_percentile")
    robust_score = val("same_radius_all_robust_score")
    peak_presence = val("local_peak_presence_fraction")
    possible = (
        np.isfinite(positive) and positive >= float(config.positive_fraction_possible)
        and np.isfinite(percentile) and percentile >= float(config.same_radius_percentile_possible)
        and np.isfinite(robust_score) and robust_score >= float(config.robust_spatial_score_possible)
        and np.isfinite(peak_presence) and peak_presence >= float(config.local_peak_presence_possible)
    )
    borderline = (
        np.isfinite(positive) and positive >= float(config.positive_fraction_borderline)
        and np.isfinite(percentile) and percentile >= float(config.same_radius_percentile_borderline)
        and np.isfinite(robust_score) and robust_score >= float(config.robust_spatial_score_borderline)
        and np.isfinite(peak_presence) and peak_presence >= min(
            float(config.local_peak_presence_possible), float(config.positive_fraction_borderline)
        )
    )
    screen_class = "possible" if possible else ("borderline" if borderline else "weak")

    qc_flags: List[str] = []
    for key in ("mode_qc_flags", "localization_qc_flags"):
        value = metrics.get(key, [])
        if isinstance(value, str):
            value = [item for item in value.split(",") if item]
        if isinstance(value, (list, tuple)):
            qc_flags.extend(str(item) for item in value if str(item))

    severity_order = {"pass": 0, "review": 1, "fail": 2}
    severities = [
        str(metrics.get("mode_qc_status", "pass") or "pass"),
        str(metrics.get("localization_qc_status", "pass") or "pass"),
        str(metrics.get("light_qc_severity", "pass") or "pass"),
        str(metrics.get("coupling_qc_severity", "pass") or "pass"),
    ]
    light_status = str(metrics.get("light_qc_status", ""))
    if light_status == "lens_light_arc_absorption":
        qc_flags.append("lens_light_arc_absorption")
    elif light_status == "possible_luminous_counterpart":
        qc_flags.append("possible_luminous_counterpart")
    coupling_status = str(metrics.get("coupling_qc_status", ""))
    if coupling_status == "coupled_prior_arc_leakage":
        qc_flags.append("coupled_prior_arc_leakage")

    qc_status = max(severities, key=lambda item: severity_order.get(item, 1))
    qc_flags = list(dict.fromkeys(qc_flags))
    support = str(metrics.get("support_region", metrics.get("region_confidence", "outside_search_support")))

    if screen_class == "weak":
        candidate_status = "weak"
        reason = "does_not_pass_borderline_residual_thresholds"
    elif qc_status == "fail":
        candidate_status = "qc_fail"
        reason = "residual_candidate_blocked_by_qc"
    elif qc_status == "review":
        candidate_status = "qc_review"
        reason = "residual_candidate_requires_qc_review"
    else:
        candidate_status = screen_class
        reason = f"passes_{screen_class}_residual_thresholds_and_qc"

    confidence = {
        "arc_supported": "high",
        "er_core": "medium",
        "er_extended": "low",
        "outside_search_support": "low",
        "outside_er": "low",
    }.get(support, "low")
    if qc_status != "pass" and confidence == "high":
        confidence = "medium"
    if qc_status == "fail":
        confidence = "low"

    return {
        "screen_class": screen_class,
        "candidate_status": candidate_status,
        "candidate_confidence": confidence,
        "qc_status": qc_status,
        "qc_flags": qc_flags,
        "classification_reason": reason,
        "light_association_flag": light_status == "possible_luminous_counterpart",
    }


def candidate_sort_key(row: Mapping[str, object]):
    screen_order = {"possible": 0, "borderline": 1, "weak": 2}
    qc_order = {"pass": 0, "review": 1, "fail": 2}
    screen = str(row.get("screen_class", row.get("candidate_status", "weak")))
    qc = str(row.get("qc_status", "pass"))
    return (
        screen_order.get(screen, 3),
        qc_order.get(qc, 3),
        -int(row.get("region_priority", 0) or 0),
        -_finite_sort_value(row.get("same_radius_all_percentile")),
        -_finite_sort_value(row.get("same_radius_all_robust_score")),
        -_finite_sort_value(row.get("positive_aperture_fraction")),
        str(row.get("mode_id", "")),
        int(row.get("candidate_rank", 0) or 0),
    )


def _finite_sort_value(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return -1.0e100
    return out if np.isfinite(out) else -1.0e100


def _numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _stack_nhw(value: Any, *, expected_n: int, name: str, allow_none: bool = False) -> Optional[np.ndarray]:
    arr = _numpy(value)
    if arr is None:
        if allow_none:
            return None
        raise ValueError(f"{name} is required")
    if arr.ndim == 4:
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        else:
            arr = np.nanmean(arr, axis=1)
    elif arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"{name} must resolve to [N,H,W], got {arr.shape}")
    if arr.shape[0] == 1 and expected_n > 1:
        arr = np.broadcast_to(arr, (expected_n,) + arr.shape[1:]).copy()
    if arr.shape[0] != expected_n:
        raise ValueError(f"{name} batch {arr.shape[0]} does not match sample_rows {expected_n}")
    return np.asarray(arr, dtype=float)



def _stack_nhw_repeatable(value: Any, *, expected_n: int, name: str) -> Optional[np.ndarray]:
    """Resolve an image tensor and repeat a per-batch reference across runs.

    Production caches flatten run x batch samples, while smooth lens-light
    references are often stored once per batch item. This helper preserves that
    deterministic ordering instead of declaring the reference unavailable.
    """
    arr = _numpy(value)
    if arr is None:
        return None
    if arr.ndim == 4:
        arr = arr[:, 0] if arr.shape[1] == 1 else np.nanmean(arr, axis=1)
    elif arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"{name} must resolve to [N,H,W], got {arr.shape}")
    if arr.shape[0] == expected_n:
        return np.asarray(arr, dtype=float)
    if arr.shape[0] == 1:
        return np.broadcast_to(arr, (expected_n,) + arr.shape[1:]).copy().astype(float)
    if expected_n % arr.shape[0] == 0:
        repeats = expected_n // arr.shape[0]
        return np.tile(np.asarray(arr, dtype=float), (repeats, 1, 1))
    raise ValueError(f"{name} batch {arr.shape[0]} cannot be repeated to sample count {expected_n}")


def _measurement_lens_excess_stack(
    *,
    full_y_flat: Any,
    source_only_flat: Any,
    lens_light_reference_measurement: Any,
    expected_n: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if full_y_flat is None or source_only_flat is None or lens_light_reference_measurement is None:
        return None, None
    full = _stack_nhw_repeatable(full_y_flat, expected_n=expected_n, name="full_y_flat")
    source = _stack_nhw_repeatable(source_only_flat, expected_n=expected_n, name="source_only_flat")
    ref = _stack_nhw_repeatable(
        lens_light_reference_measurement,
        expected_n=expected_n,
        name="lens_light_reference_measurement",
    )
    if full is None or source is None or ref is None:
        return None, source
    if ref.shape[-2:] != full.shape[-2:]:
        ref = _resample_image_stack(ref, full.shape[-2:])
    if source.shape[-2:] != full.shape[-2:]:
        source = _resample_image_stack(source, full.shape[-2:])
    return np.asarray(full - source - ref, dtype=float), np.asarray(source, dtype=float)


def _measurement_ownership_stacks(
    *,
    full_y_flat: Any,
    source_only_flat: Any,
    lens_light_reference_measurement: Any,
    y_target_flat: Any,
    expected_n: int,
) -> Dict[str, Optional[np.ndarray]]:
    """Build aligned image-plane ownership diagnostics for candidate QC."""
    source = _stack_nhw_repeatable(source_only_flat, expected_n=expected_n, name="source_only_flat") if source_only_flat is not None else None
    ref = _stack_nhw_repeatable(
        lens_light_reference_measurement,
        expected_n=expected_n,
        name="lens_light_reference_measurement",
    ) if lens_light_reference_measurement is not None else None
    target = _stack_nhw_repeatable(y_target_flat, expected_n=expected_n, name="y_target_flat") if y_target_flat is not None else None
    full = _stack_nhw_repeatable(full_y_flat, expected_n=expected_n, name="full_y_flat") if full_y_flat is not None else None

    reference_shape = None
    for arr in (full, target, source, ref):
        if arr is not None:
            reference_shape = tuple(arr.shape[-2:])
            break
    if reference_shape is None:
        return {
            "lens_excess": None,
            "source": None,
            "arc_demand": None,
            "source_deficit": None,
        }

    def align(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        return np.asarray(arr, dtype=float) if tuple(arr.shape[-2:]) == reference_shape else _resample_image_stack(arr, reference_shape)

    full = align(full); target = align(target); source = align(source); ref = align(ref)
    lens_excess = None
    if full is not None and source is not None and ref is not None:
        lens_excess = np.asarray(full - source - ref, dtype=float)
    arc_demand = None
    if target is not None and ref is not None:
        arc_demand = np.asarray(target - ref, dtype=float)
    source_deficit = None
    if arc_demand is not None and source is not None:
        source_deficit = np.asarray(arc_demand - source, dtype=float)
    return {
        "lens_excess": lens_excess,
        "source": source,
        "arc_demand": arc_demand,
        "source_deficit": source_deficit,
    }


def _finite_pearson(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    valid = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[valid]; bb = bb[valid]
    if aa.size < 6 or float(np.std(aa)) <= 0.0 or float(np.std(bb)) <= 0.0:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def _finite_spearman(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    valid = np.isfinite(aa) & np.isfinite(bb)
    aa = aa[valid]; bb = bb[valid]
    if aa.size < 4 or float(np.std(aa)) <= 0.0 or float(np.std(bb)) <= 0.0:
        return float("nan")
    result = spearmanr(aa, bb)
    return float(result.statistic if hasattr(result, "statistic") else result[0])


def _axial_difference_deg(a: float, b: float) -> float:
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return float(abs(((float(a) - float(b) + 90.0) % 180.0) - 90.0))

def _common_mask2d(value: Any) -> Optional[np.ndarray]:
    arr = _numpy(value)
    if arr is None:
        return None
    arr = np.asarray(arr)
    while arr.ndim > 2 and 1 in arr.shape[:-2]:
        axis = next(i for i, size in enumerate(arr.shape[:-2]) if size == 1)
        arr = np.squeeze(arr, axis=axis)
    if arr.ndim > 2:
        arr = np.any(arr.astype(bool), axis=tuple(range(arr.ndim - 2)))
    if arr.ndim != 2:
        raise ValueError(f"arc_mask must resolve to 2D, got {arr.shape}")
    return np.asarray(arr, dtype=bool)


def _resample_mask_to_kappa(
    mask: Optional[np.ndarray], *, kappa_shape: Tuple[int, int], convergence_pixel_scale: float,
    measurement_pixel_scale: float, measurement_center_yx: Optional[Tuple[float, float]],
) -> Optional[np.ndarray]:
    if mask is None:
        return None
    if tuple(mask.shape) == tuple(kappa_shape):
        return np.asarray(mask, dtype=bool)
    mh, mw = mask.shape
    cy, cx = measurement_center_yx or (0.5 * (mh - 1), 0.5 * (mw - 1))
    kh, kw = map(int, kappa_shape)
    kyy, kxx = np.mgrid[:kh, :kw]
    x_arcsec = (kxx - 0.5 * (kw - 1)) * float(convergence_pixel_scale)
    y_arcsec = (kyy - 0.5 * (kh - 1)) * float(convergence_pixel_scale)
    rows = y_arcsec / float(measurement_pixel_scale) + float(cy)
    cols = x_arcsec / float(measurement_pixel_scale) + float(cx)
    mapped = map_coordinates(mask.astype(float), [rows, cols], order=0, mode="constant", cval=0.0)
    return mapped > 0.5


def _resample_image_stack(stack: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    if tuple(stack.shape[-2:]) == tuple(target_shape):
        return np.asarray(stack, dtype=float)
    factors = (1.0, target_shape[0] / stack.shape[-2], target_shape[1] / stack.shape[-1])
    return zoom(np.asarray(stack, dtype=float), factors, order=1)


def _same_radius_controls(
    residual_stack: np.ndarray, *, x_grid: np.ndarray, y_grid: np.ndarray, x0: float, y0: float,
    lens_center_xy: Tuple[float, float], pixel_scale: float, radius_pix: float,
    arc_mask: Optional[np.ndarray], arc_supported: bool, n_controls: int,
) -> Dict[str, object]:
    lx, ly = map(float, lens_center_xy)
    radius = float(np.hypot(float(x0) - lx, float(y0) - ly))
    candidate = aperture_distribution(
        residual_stack, x_grid=x_grid, y_grid=y_grid, x0=x0, y0=y0,
        pixel_scale=pixel_scale, radius_pix=radius_pix,
    )
    candidate_value = float(candidate["aperture_excess_p50"])
    angles = np.linspace(0.0, 2.0 * np.pi, int(n_controls), endpoint=False)
    controls: List[float] = []
    matched: List[float] = []
    aperture_radius = float(radius_pix) * float(pixel_scale)
    xmin, xmax = float(np.nanmin(x_grid)), float(np.nanmax(x_grid))
    ymin, ymax = float(np.nanmin(y_grid)), float(np.nanmax(y_grid))
    for theta in angles:
        cx = lx + radius * float(np.cos(theta))
        cy = ly + radius * float(np.sin(theta))
        if not (xmin <= cx <= xmax and ymin <= cy <= ymax):
            continue
        dist = aperture_distribution(
            residual_stack, x_grid=x_grid, y_grid=y_grid, x0=cx, y0=cy,
            pixel_scale=pixel_scale, radius_pix=radius_pix,
        )
        value = float(dist["aperture_excess_p50"])
        if not np.isfinite(value):
            continue
        controls.append(value)
        qc = _arc_qc(
            cx, cy, x_grid=x_grid, y_grid=y_grid, arc_mask=arc_mask,
            radius_arcsec=aperture_radius, dilation_pix=0,
        )
        if bool(qc["arc_supported"]) == bool(arc_supported):
            matched.append(value)

    def stats(values: Sequence[float], prefix: str) -> Dict[str, object]:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if not arr.size or not np.isfinite(candidate_value):
            return {f"{prefix}_percentile": float("nan"), f"{prefix}_robust_score": float("nan"), f"{prefix}_n": int(arr.size)}
        percentile = (np.count_nonzero(arr < candidate_value) + 0.5 * np.count_nonzero(arr == candidate_value)) / float(arr.size)
        med = float(np.median(arr)); mad = robust_mad(arr)
        denom = max(1.4826 * mad, 1.0e-8)
        return {
            f"{prefix}_percentile": float(percentile),
            f"{prefix}_robust_score": float((candidate_value - med) / denom),
            f"{prefix}_n": int(arr.size),
        }

    return {
        **stats(controls, "same_radius_all"),
        **stats(matched, "same_radius_arc_matched"),
    }


def _light_qc(
    light_residual_stack: Optional[np.ndarray],
    *,
    x0: float,
    y0: float,
    lens_center_xy: Tuple[float, float],
    pixel_scale: float,
    config: SubhaloScreenConfig,
    arc_mask_light: Optional[np.ndarray] = None,
    source_stealing_values: Optional[np.ndarray] = None,
    measurement_lens_excess_stack: Optional[np.ndarray] = None,
    source_only_stack: Optional[np.ndarray] = None,
    observed_arc_demand_stack: Optional[np.ndarray] = None,
    source_deficit_stack: Optional[np.ndarray] = None,
    kappa_aperture_values: Optional[np.ndarray] = None,
    measurement_pixel_scale: Optional[float] = None,
    measurement_center_yx: Optional[Tuple[float, float]] = None,
    arc_mask_measurement: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """QC foreground-light/source ownership around one convergence candidate.

    The key distinction is between a compact luminous counterpart and an
    arc-like lens-light excess that fills observed arc demand left underfit by
    the reconstructed source. A separate same-sample kappa/light coupling test
    asks whether stronger light leakage accompanies stronger mass excess.
    """
    stealing = np.asarray([] if source_stealing_values is None else source_stealing_values, dtype=float)
    steal16, steal50, steal84 = percentile3(stealing)
    base = {
        "lens_light_source_stealing_p16": steal16,
        "lens_light_source_stealing_p50": steal50,
        "lens_light_source_stealing_p84": steal84,
    }
    if light_residual_stack is None or light_residual_stack.shape[0] == 0:
        severity = "review" if np.isfinite(steal50) and steal50 >= float(config.lens_light_source_stealing_review) else "pass"
        return {
            "light_qc_status": "unavailable",
            "light_qc_severity": severity,
            "coupling_qc_status": "unavailable",
            "coupling_qc_severity": "pass",
            **base,
        }

    light_residual_stack = np.asarray(light_residual_stack, dtype=float)
    h, w = light_residual_stack.shape[-2:]
    lx_grid, ly_grid = coordinate_grid(
        (h, w), center_yx=(0.5 * (h - 1), 0.5 * (w - 1)), pixel_scale=pixel_scale
    )
    aperture = aperture_distribution(
        light_residual_stack, x_grid=lx_grid, y_grid=ly_grid, x0=x0, y0=y0,
        pixel_scale=pixel_scale, radius_pix=config.aperture_radius_pix,
    )
    light_aperture_values = np.asarray(aperture.get("aperture_excess_values", []), dtype=float)
    controls = _same_radius_controls(
        light_residual_stack, x_grid=lx_grid, y_grid=ly_grid, x0=x0, y0=y0,
        lens_center_xy=lens_center_xy, pixel_scale=pixel_scale,
        radius_pix=config.aperture_radius_pix, arc_mask=arc_mask_light, arc_supported=False,
        n_controls=config.n_same_radius_controls,
    )
    peaks = local_peak_distribution(
        light_residual_stack, x_grid=lx_grid, y_grid=ly_grid, x0=x0, y0=y0,
        pixel_scale=pixel_scale, search_radius_pix=config.local_peak_search_radius_pix,
        smooth_sigma_pix=config.smooth_sigma_pix,
    )
    arc_info = _arc_qc(
        x0, y0, x_grid=lx_grid, y_grid=ly_grid, arc_mask=arc_mask_light,
        radius_arcsec=float(config.aperture_radius_pix) * float(pixel_scale),
        dilation_pix=config.arc_dilation_pix,
    )
    nearest = np.unravel_index(
        np.argmin((lx_grid - float(x0)) ** 2 + (ly_grid - float(y0)) ** 2), lx_grid.shape,
    )
    light_component = _candidate_component_metrics(
        np.nanmedian(light_residual_stack, axis=0),
        row=int(nearest[0]), col=int(nearest[1]),
        smooth_sigma_pix=float(config.smooth_sigma_pix),
        threshold_fraction=float(config.local_component_threshold_fraction),
    )
    component_pa = float(light_component.get("component_pa_image_deg", np.nan))
    polar_pa = float(np.degrees(np.arctan2(float(y0) - float(lens_center_xy[1]), float(x0) - float(lens_center_xy[0]))) % 180.0)
    tangent_pa = float((polar_pa + 90.0) % 180.0)
    tangential_offset = _axial_difference_deg(component_pa, tangent_pa)

    corr_values: List[float] = []
    deficit_corr_values: List[float] = []
    arc_flux_values: List[float] = []
    local_steal_values: List[float] = []
    data_ownership_values: List[float] = []
    if measurement_lens_excess_stack is not None and measurement_pixel_scale is not None:
        mstack = np.asarray(measurement_lens_excess_stack, dtype=float)
        sstack = None if source_only_stack is None else np.asarray(source_only_stack, dtype=float)
        dstack = None if observed_arc_demand_stack is None else np.asarray(observed_arc_demand_stack, dtype=float)
        deficit_stack = None if source_deficit_stack is None else np.asarray(source_deficit_stack, dtype=float)
        mh, mw = mstack.shape[-2:]
        mcenter = measurement_center_yx or (0.5 * (mh - 1), 0.5 * (mw - 1))
        mx, my = coordinate_grid((mh, mw), center_yx=mcenter, pixel_scale=float(measurement_pixel_scale))
        maperture = _aperture_mask(
            mx, my, x0, y0,
            max(float(config.aperture_radius_pix) * float(pixel_scale), 1.5 * float(measurement_pixel_scale)),
        )
        mmask = None
        if arc_mask_measurement is not None:
            mmask = np.asarray(arc_mask_measurement, dtype=bool)
            if mmask.shape != (mh, mw):
                mmask = None
        local_mask = maperture if mmask is None else (maperture & mmask)
        for sample_index, lens_excess in enumerate(mstack):
            le = np.clip(np.asarray(lens_excess, dtype=float), 0.0, None)
            src = None if sstack is None else np.clip(np.asarray(sstack[sample_index], dtype=float), 0.0, None)
            demand = None if dstack is None else np.clip(np.asarray(dstack[sample_index], dtype=float), 0.0, None)
            deficit = None if deficit_stack is None else np.clip(np.asarray(deficit_stack[sample_index], dtype=float), 0.0, None)
            finite = local_mask & np.isfinite(le)
            if src is not None:
                valid = finite & np.isfinite(src)
                corr = _finite_pearson(le[valid], src[valid])
                if np.isfinite(corr):
                    corr_values.append(corr)
                num = float(np.sum(le[valid])); den = num + float(np.sum(src[valid]))
                if den > 0.0:
                    local_steal_values.append(num / den)
            if demand is not None:
                valid = finite & np.isfinite(demand)
                den = float(np.sum(demand[valid]))
                if den > 0.0:
                    data_ownership_values.append(float(np.sum(le[valid])) / den)
            if deficit is not None:
                valid = finite & np.isfinite(deficit)
                corr = _finite_pearson(le[valid], deficit[valid])
                if np.isfinite(corr):
                    deficit_corr_values.append(corr)
            positive_flux = float(np.sum(le[maperture]))
            if mmask is not None and positive_flux > 0.0:
                arc_flux_values.append(float(np.sum(le[maperture & mmask]) / positive_flux))

    corr16, corr50, corr84 = percentile3(corr_values)
    dc16, dc50, dc84 = percentile3(deficit_corr_values)
    af16, af50, af84 = percentile3(arc_flux_values)
    ls16, ls50, ls84 = percentile3(local_steal_values)
    do16, do50, do84 = percentile3(data_ownership_values)
    positive_fraction = float(aperture["positive_aperture_fraction"])
    same_radius_percentile = float(controls["same_radius_all_percentile"])
    peak_offset = float(peaks["local_peak_offset_p50_arcsec"])
    persistent = (
        np.isfinite(positive_fraction)
        and positive_fraction >= float(config.light_positive_fraction_flag)
        and np.isfinite(same_radius_percentile)
        and same_radius_percentile >= float(config.light_same_radius_percentile_flag)
        and np.isfinite(peak_offset)
        and peak_offset <= float(config.light_peak_offset_pix_flag) * float(pixel_scale)
    )
    arc_context = bool(arc_info.get("arc_supported", False)) or (np.isfinite(af50) and af50 >= 0.5)
    elongation = float(light_component.get("component_elongation", np.nan))
    arc_like_morphology = (
        arc_context
        and np.isfinite(elongation) and elongation >= float(config.light_arc_elongation_review)
        and np.isfinite(tangential_offset) and tangential_offset <= float(config.light_tangential_alignment_deg_review)
    )
    leakage_evidence = arc_context and (
        (np.isfinite(ls50) and ls50 >= float(config.light_local_stealing_review))
        or (np.isfinite(do50) and do50 >= float(config.light_data_ownership_review))
        or (np.isfinite(dc50) and dc50 >= float(config.light_source_deficit_corr_review))
        or (
            np.isfinite(corr50) and corr50 >= float(config.light_source_corr_review)
        )
        or arc_like_morphology
    )
    severe_leakage = arc_context and (
        (np.isfinite(steal50) and steal50 >= float(config.lens_light_source_stealing_fail))
        or (np.isfinite(ls50) and ls50 >= float(config.light_local_stealing_fail))
        or (np.isfinite(do50) and do50 >= float(config.light_data_ownership_fail))
        or (np.isfinite(dc50) and dc50 >= float(config.light_source_deficit_corr_fail))
    )

    if persistent and leakage_evidence:
        light_status = "lens_light_arc_absorption"
        light_severity = "fail" if severe_leakage else "review"
    elif persistent:
        light_status = "possible_luminous_counterpart"
        light_severity = (
            "review" if np.isfinite(steal50) and steal50 >= float(config.lens_light_source_stealing_review) else "pass"
        )
    else:
        light_status = "no_persistent_light_residual"
        light_severity = (
            "review" if np.isfinite(steal50) and steal50 >= float(config.lens_light_source_stealing_review) else "pass"
        )

    kappa_values = np.asarray([] if kappa_aperture_values is None else kappa_aperture_values, dtype=float)
    coupling_spearman = _finite_spearman(kappa_values, light_aperture_values)
    n_joint = min(kappa_values.size, light_aperture_values.size)
    if n_joint:
        kk = kappa_values[:n_joint]; ll = light_aperture_values[:n_joint]
        valid = np.isfinite(kk) & np.isfinite(ll)
        joint_positive = float(np.mean((kk[valid] > 0.0) & (ll[valid] > 0.0))) if np.any(valid) else float("nan")
    else:
        joint_positive = float("nan")
    coupling_review = (
        (np.isfinite(coupling_spearman) and coupling_spearman >= float(config.kappa_light_spearman_review))
        or (np.isfinite(joint_positive) and joint_positive >= float(config.kappa_light_joint_positive_review))
    )
    coupling_fail = (
        np.isfinite(coupling_spearman) and coupling_spearman >= float(config.kappa_light_spearman_fail)
        and np.isfinite(joint_positive) and joint_positive >= float(config.kappa_light_joint_positive_fail)
    )
    if light_status == "lens_light_arc_absorption" and coupling_review:
        coupling_status = "coupled_prior_arc_leakage"
        coupling_severity = "fail" if coupling_fail or severe_leakage else "review"
    elif coupling_review:
        coupling_status = "mass_light_coupling_not_arc_like"
        coupling_severity = "pass"
    elif np.isfinite(coupling_spearman) or np.isfinite(joint_positive):
        coupling_status = "no_strong_mass_light_coupling"
        coupling_severity = "pass"
    else:
        coupling_status = "unavailable"
        coupling_severity = "pass"

    return {
        "light_qc_status": light_status,
        "light_qc_severity": light_severity,
        "coupling_qc_status": coupling_status,
        "coupling_qc_severity": coupling_severity,
        "light_positive_aperture_fraction": positive_fraction,
        "light_same_radius_percentile": same_radius_percentile,
        "light_same_radius_robust_score": float(controls["same_radius_all_robust_score"]),
        "light_peak_presence_fraction": float(peaks["local_peak_presence_fraction"]),
        "light_peak_offset_p50_arcsec": peak_offset,
        "light_arc_supported": bool(arc_info.get("arc_supported", False)),
        "light_arc_overlap_fraction": float(arc_info.get("arc_overlap_fraction", np.nan)),
        "light_component_equivalent_radius_pix": float(light_component.get("component_equivalent_radius_pix", np.nan)),
        "light_component_elongation": elongation,
        "light_component_pa_image_deg": component_pa,
        "light_tangential_alignment_offset_deg": tangential_offset,
        "light_arc_like_morphology": bool(arc_like_morphology),
        "light_source_local_corr_p16": corr16,
        "light_source_local_corr_p50": corr50,
        "light_source_local_corr_p84": corr84,
        "light_source_deficit_corr_p16": dc16,
        "light_source_deficit_corr_p50": dc50,
        "light_source_deficit_corr_p84": dc84,
        "light_local_source_stealing_p16": ls16,
        "light_local_source_stealing_p50": ls50,
        "light_local_source_stealing_p84": ls84,
        "light_data_ownership_fraction_p16": do16,
        "light_data_ownership_fraction_p50": do50,
        "light_data_ownership_fraction_p84": do84,
        "light_excess_arc_flux_fraction_p16": af16,
        "light_excess_arc_flux_fraction_p50": af50,
        "light_excess_arc_flux_fraction_p84": af84,
        "kappa_light_aperture_spearman": coupling_spearman,
        "kappa_light_joint_positive_fraction": joint_positive,
        "_light_aperture_excess_values": light_aperture_values,
        **base,
    }

def _screen_clean_value(value: object):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_screen_clean_value(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _screen_clean_value(v) for k, v in value.items() if not str(k).startswith("_")}
    return str(value)


def _screen_clean_row(row: Mapping[str, object]) -> Dict[str, object]:
    return {
        str(key): _screen_clean_value(value)
        for key, value in row.items()
        if not str(key).startswith("_") and not isinstance(value, np.ndarray)
    }


def _write_screen_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = [_screen_clean_row(row) for row in rows]
    fieldnames: List[str] = []
    for row in clean:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        if not fieldnames:
            handle.write("\n")
            return
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in clean:
            flat = {
                key: (json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else ("" if value is None else value))
                for key, value in row.items()
            }
            writer.writerow(flat)


def _row_mode_candidate(row: Mapping[str, object]) -> bool:
    if "mode_candidate" in row:
        return bool(row.get("mode_candidate"))
    if "effective_selected" in row:
        return bool(row.get("effective_selected"))
    return bool(row.get("hard_valid", True))


def _mode_groups(sample_rows: Sequence[Mapping[str, object]], mode_scope: str) -> Dict[str, np.ndarray]:
    scope = str(mode_scope).strip().lower()
    if scope not in {"reviewed_primary", "all_er_modes"}:
        raise ValueError("subhalo screen mode_scope must be 'reviewed_primary' or 'all_er_modes'")
    groups: Dict[str, List[int]] = {}
    for index, row in enumerate(sample_rows):
        if not _row_mode_candidate(row):
            continue
        mode = str(row.get("er_mode", "") or "")
        if not mode:
            continue
        if scope == "reviewed_primary":
            selected = bool(row.get("reviewed_primary_selected", row.get("primary_selected", False)))
            if not selected:
                continue
        groups.setdefault(mode, []).append(index)
    # Minimal/non-production callers may not yet carry reviewed-primary flags.
    if scope == "reviewed_primary" and not groups:
        for index, row in enumerate(sample_rows):
            if _row_mode_candidate(row) and str(row.get("er_mode", "") or ""):
                groups.setdefault(str(row["er_mode"]), []).append(index)
    return {key: np.asarray(value, dtype=int) for key, value in sorted(groups.items())}


def _reference_light_stack(
    lens_light_flat: Any, lens_light_reference: Any, *, expected_n: int,
) -> Optional[np.ndarray]:
    light = _stack_nhw(lens_light_flat, expected_n=expected_n, name="lens_light_flat", allow_none=True)
    if light is None or lens_light_reference is None:
        return None
    try:
        ref = _stack_nhw_repeatable(
            lens_light_reference,
            expected_n=expected_n,
            name="lens_light_reference",
        )
    except ValueError:
        return None
    if ref is None:
        return None
    ref = _resample_image_stack(np.asarray(ref, dtype=float), light.shape[-2:])
    return np.asarray(light, dtype=float) - ref


def _candidate_lens_centers(sample_rows: Sequence[Mapping[str, object]], indices: np.ndarray) -> np.ndarray:
    out = np.zeros((len(indices), 2), dtype=float)
    for j, index in enumerate(indices):
        row = sample_rows[int(index)]
        x = float(row.get("lens_light_center_x_arcsec", 0.0) or 0.0)
        y = float(row.get("lens_light_center_y_arcsec", 0.0) or 0.0)
        out[j] = (x if np.isfinite(x) else 0.0, y if np.isfinite(y) else 0.0)
    return out


def _save_screen_figures(
    *,
    output_dir: Path,
    mode_results: Mapping[str, Mapping[str, object]],
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    convergence_pixel_scale: float,
    lens_light_pixel_scale: float,
    arc_on_kappa: Optional[np.ndarray],
    arc_on_light: Optional[np.ndarray],
    mode_scope: str,
    config: SubhaloScreenConfig,
) -> None:
    if not mode_results:
        return
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm
    from matplotlib.lines import Line2D
    from utils.plot_orientation import imshow_tensor

    extent = (
        float(x_grid[0, 0] - 0.5 * convergence_pixel_scale),
        float(x_grid[0, -1] + 0.5 * convergence_pixel_scale),
        float(y_grid[0, 0] - 0.5 * convergence_pixel_scale),
        float(y_grid[-1, 0] + 0.5 * convergence_pixel_scale),
    )

    def physical_grid(shape, pixel_scale):
        h, w = map(int, shape)
        return coordinate_grid(
            (h, w),
            center_yx=(0.5 * (h - 1), 0.5 * (w - 1)),
            pixel_scale=float(pixel_scale),
        )

    def physical_extent(grid_x, grid_y, pixel_scale):
        return (
            float(grid_x[0, 0] - 0.5 * pixel_scale),
            float(grid_x[0, -1] + 0.5 * pixel_scale),
            float(grid_y[0, 0] - 0.5 * pixel_scale),
            float(grid_y[-1, 0] + 0.5 * pixel_scale),
        )

    def residual_lim(*arrays):
        vals = []
        for arr in arrays:
            if arr is None:
                continue
            finite = np.abs(np.asarray(arr, dtype=float)[np.isfinite(arr)])
            if finite.size:
                vals.append(finite)
        if not vals:
            return 1.0
        joined = np.concatenate(vals)
        return max(float(np.percentile(joined, 99.0)), 1.0e-6)

    def kappa_norm(*arrays):
        vals = []
        for arr in arrays:
            values = np.asarray(arr, dtype=float)
            pos = values[np.isfinite(values) & (values > 0)]
            if pos.size:
                vals.append(pos)
        if not vals:
            return None
        joined = np.concatenate(vals)
        lo = max(float(np.percentile(joined, 1.0)), 1.0e-6)
        hi = max(float(np.percentile(joined, 99.5)), lo * 10.0)
        return LogNorm(vmin=lo, vmax=hi)

    def candidate_label(candidate):
        cid = str(candidate.get("candidate_id", "C?"))
        screen = str(candidate.get("screen_class", "weak")).replace("_", " ")
        support = str(candidate.get("support_region", "unknown")).replace("_", " ")
        qc = str(candidate.get("qc_status", "pass"))
        return f"{cid} — {screen} · {support} · QC {qc}"

    def support_masks(grid_x, grid_y, result, arc_mask):
        center = tuple(result["median_center_xy"])
        re = float(result["median_einstein_radius_arcsec"])
        core = annulus_mask(
            grid_x,
            grid_y,
            lens_center_xy=center,
            einstein_radius_arcsec=re,
            r_over_re_range=config.er_core_range,
        )
        extended = screening_region_mask(
            grid_x, grid_y, lens_center_xy=center,
            einstein_radius_arcsec=re, config=config,
        )
        return core, extended

    def decorate(ax, *, grid_x, grid_y, result, arc_mask, candidates, show_apertures=False):
        core, _ = support_masks(grid_x, grid_y, result, arc_mask)
        if np.any(core):
            ax.contour(
                grid_x,
                grid_y,
                core.astype(float),
                levels=[0.5],
                colors=["0.35"],
                linewidths=0.7,
                linestyles=":",
            )
        if arc_mask is not None and tuple(np.asarray(arc_mask).shape) == tuple(grid_x.shape) and np.any(arc_mask):
            ax.contour(
                grid_x,
                grid_y,
                np.asarray(arc_mask, dtype=float),
                levels=[0.5],
                colors=["#6a3d9a"],
                linewidths=0.75,
                linestyles="-",
            )
        for candidate in candidates:
            x0 = float(candidate["x_arcsec"])
            y0 = float(candidate["y_arcsec"])
            cid = str(candidate.get("candidate_id", "C?"))
            ax.scatter([x0], [y0], marker="+", s=62, linewidths=1.0, color="black", zorder=8)
            ax.text(x0, y0, f" {cid}", fontsize=7.5, ha="left", va="bottom", color="black", zorder=9)
            if show_apertures:
                radius = float(candidate.get("aperture_radius_arcsec", 0.0))
                if radius > 0.0:
                    ax.add_patch(plt.Circle((x0, y0), radius, fill=False, linewidth=0.6, edgecolor="black"))
        ax.set_xlabel("x [arcsec]")
        ax.set_ylabel("y [arcsec; +row]")

    for mode, result in mode_results.items():
        candidates = list(result.get("candidates", []))
        prefix = "" if mode_scope == "reviewed_primary" and len(mode_results) == 1 else f"{mode}_"
        _, extended = support_masks(x_grid, y_grid, result, arc_on_kappa)
        rep_kappa = np.asarray(result["representative_kappa"], float)
        rep_epl = np.asarray(result["representative_epl"], float)
        rep_residual = masked_copy(np.asarray(result["representative_residual"], float), extended)
        median_kappa = np.asarray(result["median_kappa"], float)
        median_map_epl = np.asarray(result["median_map_epl"], float)
        median_residual = masked_copy(np.asarray(result["median_residual"], float), extended)
        mean_kappa = np.asarray(result["mean_kappa"], float)
        mean_map_epl = np.asarray(result["mean_map_epl"], float)
        mean_residual = masked_copy(np.asarray(result["mean_residual"], float), extended)
        positive_fraction = masked_copy(np.asarray(result["positive_fraction_map"], float), extended)
        coherence = masked_copy(np.asarray(result["coherence_map"], float), extended)
        shared_kappa_norm = kappa_norm(rep_kappa, rep_epl, median_kappa, median_map_epl, mean_kappa, mean_map_epl)
        shared_residual_lim = residual_lim(rep_residual, median_residual, mean_residual)

        rep_light = result.get("representative_light_residual")
        med_light = result.get("median_light_residual")
        mean_light = result.get("mean_light_residual")
        if rep_light is not None:
            light_x, light_y = physical_grid(np.asarray(rep_light).shape[-2:], lens_light_pixel_scale)
            light_extent = physical_extent(light_x, light_y, lens_light_pixel_scale)
            _, light_extended = support_masks(light_x, light_y, result, arc_on_light)
        elif med_light is not None:
            light_x, light_y = physical_grid(np.asarray(med_light).shape[-2:], lens_light_pixel_scale)
            light_extent = physical_extent(light_x, light_y, lens_light_pixel_scale)
            _, light_extended = support_masks(light_x, light_y, result, arc_on_light)
        elif mean_light is not None:
            light_x, light_y = physical_grid(np.asarray(mean_light).shape[-2:], lens_light_pixel_scale)
            light_extent = physical_extent(light_x, light_y, lens_light_pixel_scale)
            _, light_extended = support_masks(light_x, light_y, result, arc_on_light)
        else:
            light_x = light_y = light_extent = light_extended = None
        light_lim = residual_lim(rep_light, med_light, mean_light)

        fig, axes = plt.subplots(4, 4, figsize=(20, 20.7))
        spatial_specs = [
            (axes[0, 0], "Representative κ", rep_kappa, "hot", shared_kappa_norm, extent, x_grid, y_grid, arc_on_kappa, False),
            (axes[0, 1], r"Representative $\theta_{\rm E}$-matched EPL", rep_epl, "hot", shared_kappa_norm, extent, x_grid, y_grid, arc_on_kappa, False),
            (axes[0, 2], "Representative κ − screening EPL", rep_residual, "bwr", TwoSlopeNorm(vmin=-shared_residual_lim, vcenter=0.0, vmax=shared_residual_lim), extent, x_grid, y_grid, arc_on_kappa, True),
            (axes[1, 0], "Pixelwise median κ", median_kappa, "hot", shared_kappa_norm, extent, x_grid, y_grid, arc_on_kappa, False),
            (axes[1, 1], r"$\theta_{\rm E}$-matched EPL fit to median κ", median_map_epl, "hot", shared_kappa_norm, extent, x_grid, y_grid, arc_on_kappa, False),
            (axes[1, 2], "Medianᵢ(κᵢ − screening EPLᵢ)", median_residual, "bwr", TwoSlopeNorm(vmin=-shared_residual_lim, vcenter=0.0, vmax=shared_residual_lim), extent, x_grid, y_grid, arc_on_kappa, True),
            (axes[2, 0], "Pixelwise mean κ", mean_kappa, "hot", shared_kappa_norm, extent, x_grid, y_grid, arc_on_kappa, False),
            (axes[2, 1], r"$\theta_{\rm E}$-matched EPL fit to mean κ", mean_map_epl, "hot", shared_kappa_norm, extent, x_grid, y_grid, arc_on_kappa, False),
            (axes[2, 2], "Meanᵢ(κᵢ − screening EPLᵢ)", mean_residual, "bwr", TwoSlopeNorm(vmin=-shared_residual_lim, vcenter=0.0, vmax=shared_residual_lim), extent, x_grid, y_grid, arc_on_kappa, True),
            (axes[3, 0], "P(Δκ > 0)", positive_fraction, "viridis", None, extent, x_grid, y_grid, arc_on_kappa, True),
        ]
        for ax, title, arr, cmap, norm, panel_extent, gx, gy, amask, apertures in spatial_specs:
            kwargs = {"cmap": cmap}
            if title.startswith("P("):
                kwargs.update(vmin=0.0, vmax=1.0)
            elif norm is not None:
                kwargs["norm"] = norm
            im = imshow_tensor(ax, arr, physical_extent=panel_extent, **kwargs)
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
            decorate(ax, grid_x=gx, grid_y=gy, result=result, arc_mask=amask, candidates=candidates, show_apertures=apertures)

        for ax, title, arr in (
            (axes[0, 3], "Representative lens-light residual", rep_light),
            (axes[1, 3], "Pixelwise median lens-light residual", med_light),
            (axes[2, 3], "Pixelwise mean lens-light residual", mean_light),
        ):
            if arr is None or light_x is None:
                ax.axis("off")
                ax.text(0.5, 0.5, "Lens-light smooth reference unavailable", ha="center", va="center")
                ax.set_title(title)
                continue
            shown = masked_copy(np.asarray(arr, float), light_extended)
            im = imshow_tensor(
                ax,
                shown,
                physical_extent=light_extent,
                cmap="bwr",
                norm=TwoSlopeNorm(vmin=-light_lim, vcenter=0.0, vmax=light_lim),
            )
            ax.set_title(title)
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
            decorate(
                ax,
                grid_x=light_x,
                grid_y=light_y,
                result=result,
                arc_mask=arc_on_light,
                candidates=candidates,
                show_apertures=False,
            )

        coh_lim = residual_lim(coherence)
        im = imshow_tensor(
            axes[3, 1],
            coherence,
            physical_extent=extent,
            cmap="bwr",
            norm=TwoSlopeNorm(vmin=-coh_lim, vcenter=0.0, vmax=coh_lim),
        )
        axes[3, 1].set_title("Median Δκ / (1.4826 MAD)")
        fig.colorbar(im, ax=axes[3, 1], fraction=0.045, pad=0.025)
        decorate(
            axes[3, 1],
            grid_x=x_grid,
            grid_y=y_grid,
            result=result,
            arc_mask=arc_on_kappa,
            candidates=candidates,
            show_apertures=True,
        )

        radial = result["radial_profiles"]
        r = np.asarray(radial["radial_r_over_re"], float)
        axes[3, 2].fill_between(
            r,
            np.asarray(radial["radial_kappa_p16"], float),
            np.asarray(radial["radial_kappa_p84"], float),
            alpha=0.2,
            label="ensemble κ p16–p84",
        )
        axes[3, 2].plot(r, radial["radial_kappa_p50"], label="ensemble κ p50")
        axes[3, 2].plot(r, radial["radial_kappa_mean"], linestyle="--", linewidth=1.0, label="ensemble κ mean")
        axes[3, 2].plot(r, radial["radial_representative_kappa"], label="representative κ", linewidth=1.0)
        axes[3, 2].plot(r, radial["radial_representative_screen_epl"], label="representative screening EPL", linewidth=1.0)
        axes[3, 2].plot(r, radial["radial_median_map_kappa"], label="median-map κ", linewidth=1.0)
        axes[3, 2].plot(r, radial["radial_median_map_screen_epl"], label="median-map screening EPL", linewidth=1.0)
        axes[3, 2].plot(r, radial["radial_mean_map_kappa"], label="mean-map κ", linewidth=1.0)
        axes[3, 2].plot(r, radial["radial_mean_map_screen_epl"], label="mean-map screening EPL", linewidth=1.0)
        axes[3, 2].axvspan(float(config.epl_fit_radius_re[0]), float(config.epl_fit_radius_re[1]), alpha=0.08, label="EPL fit range")
        axes[3, 2].axvline(1.0, linestyle="--", linewidth=0.8, label=r"reconstruction $\theta_{\rm E}$")
        rep_free_ratio = float(result.get("representative_free_epl_er_ratio", np.nan))
        med_free_ratio = float(result.get("median_free_epl_er_ratio", np.nan))
        if np.isfinite(rep_free_ratio):
            axes[3, 2].axvline(rep_free_ratio, linestyle=":", linewidth=0.9, label=r"free-EPL $\theta_{\rm E}$ (rep)")
        if np.isfinite(med_free_ratio):
            axes[3, 2].axvline(med_free_ratio, linestyle="-.", linewidth=0.9, label=r"free-EPL $\theta_{\rm E}$ (median)")
        axes[3, 2].set_xlim(0.0, max(2.0, float(config.er_extended_range[1]) + 0.2))
        axes[3, 2].set_xlabel(r"$\theta/\theta_{\rm E,rec}$")
        axes[3, 2].set_ylabel("azimuthal mean κ")
        axes[3, 2].set_title("Radial κ / EPL consistency")
        if np.any(np.asarray(radial["radial_kappa_p50"]) > 0.0):
            axes[3, 2].set_yscale("log")
        axes[3, 2].legend(fontsize=6.3, loc="best", ncol=2)

        macro = result.get("macro_qc", {})
        axes[3, 3].axis("off")
        lines = [
            f"Mode {mode}: macro QC = {macro.get('mode_qc_status', 'unknown')}",
            f"flags: {', '.join(macro.get('mode_qc_flags', [])) or 'none'}",
            "",
            f"screen EPL mismatch p50: {float(macro.get('screen_epl_mismatch_p50', np.nan)):.3g}",
            f"free-EPL |Δθ_E|/θ_E p50: {float(macro.get('free_epl_er_abs_fractional_difference_p50', np.nan)):.3g}",
            f"low-m residual power: {float(macro.get('low_order_angular_power_fraction', np.nan)):.3g}",
            "",
            "Support tiers:",
            "solid contour  = arc-supported",
            "dotted contour = ER core",
            "visible Δκ     = radial screening region",
            "",
            "Candidates:",
        ]
        if candidates:
            lines.extend(candidate_label(c) for c in candidates)
        else:
            lines.append("none")
        axes[3, 3].text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=8.0, family="monospace")
        axes[3, 3].set_title("QC / candidate summary")

        handles = [
            Line2D([0], [0], linestyle="-", linewidth=0.9, label="arc-supported boundary"),
            Line2D([0], [0], linestyle=":", linewidth=0.9, label="ER-core boundary"),
        ]
        handles.extend(
            Line2D([0], [0], marker="+", linestyle="None", label=candidate_label(candidate))
            for candidate in candidates
        )
        fig.suptitle(
            f"Subhalo screen — {mode} | screening EPL: "
            f"{'θ_E-matched' if config.epl_screen_match_einstein_radius else 'free normalization'}",
            fontsize=14,
        )
        fig.legend(handles=handles, loc="lower center", ncol=min(4, max(2, len(handles))), fontsize=7.0, frameon=False)
        fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.97))
        fig.savefig(output_dir / f"{prefix}01_mode_diagnostic.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        # Candidate-level detail products are generated for every non-weak
        # residual candidate and every candidate that requires explicit QC.
        # The figure is deliberately provenance-first: aggregate-map panels are
        # labelled p50/mean explicitly, observed data are fixed, and
        # distributions/scatters show individual matched ensemble samples.
        observed_arc_demand = result.get("median_observed_arc_demand")
        source_measurement_p50 = result.get("median_source_only_measurement")
        measurement_lens_excess = result.get("median_measurement_lens_excess")
        source_deficit_measurement = result.get("median_source_deficit_measurement")
        available_measurement = next(
            (
                np.asarray(v, float)
                for v in (
                    observed_arc_demand,
                    source_measurement_p50,
                    measurement_lens_excess,
                    source_deficit_measurement,
                )
                if v is not None
            ),
            None,
        )
        if available_measurement is not None:
            mscale = float(result.get("measurement_pixel_scale", convergence_pixel_scale))
            mcenter = result.get("measurement_center_yx")
            mh, mw = available_measurement.shape[-2:]
            mcenter = tuple(mcenter) if mcenter is not None else (0.5 * (mh - 1), 0.5 * (mw - 1))
            mx_grid, my_grid = coordinate_grid((mh, mw), center_yx=mcenter, pixel_scale=mscale)
            measurement_extent = physical_extent(mx_grid, my_grid, mscale)
            measurement_arc = result.get("measurement_arc_mask")
            if measurement_arc is not None:
                measurement_arc = np.asarray(measurement_arc, dtype=bool)
                if measurement_arc.shape != (mh, mw):
                    measurement_arc = None
        else:
            mx_grid = my_grid = measurement_extent = measurement_arc = None

        def _metric_text(value, *, suffix=""):
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                return "—"
            if not np.isfinite(numeric):
                return "—"
            return f"{numeric:.3g}{suffix}"

        flag_evidence = {
            "median_screen_epl_fit_failed": ("GLOBAL", "mass_profile.png / EPL adequacy"),
            "median_free_epl_fit_failed": ("GLOBAL", "mass_profile.png / EPL adequacy"),
            "low_epl_fit_success_fraction": ("GLOBAL", "mass_profile.png / EPL adequacy"),
            "epl_high_residual": ("GLOBAL", "mass_profile.png / Global EPL consistency"),
            "epl_er_mismatch": ("GLOBAL", "mass_profile.png / Global EPL consistency"),
            "broad_low_order_angular_structure": ("GLOBAL", "mass_shape_structure.png / residual + harmonics"),
            "poor_peak_localization": ("LOCALIZATION", "C2 / Peak-position persistence"),
            "broad_local_residual": ("MASS", "A1,A2,A4 / residual morphology"),
            "elongated_local_residual": ("MASS", "A1,A2,A4 / residual morphology"),
            "lens_light_arc_absorption": ("LIGHT", "B4 / source deficit + flexible-light excess"),
            "possible_luminous_counterpart": ("LIGHT", "B1,B2,B4 / persistent compact light excess"),
            "coupled_prior_arc_leakage": ("COUPLING", "B4,C3 / ownership + sample-wise coupling"),
        }

        for candidate in candidates:
            if str(candidate.get("screen_class", "weak")) == "weak" and str(candidate.get("qc_status", "pass")) == "pass":
                continue
            cid = str(candidate.get("candidate_id", "C00"))
            sample_count = int(candidate.get("mode_sample_count", len(result.get("success_global_indices", []))))

            # Rows A/B use four aligned evidence columns.  Row C remains three
            # deliberately wider panels by spanning the full figure width with
            # its own nested subgrid.
            fig = plt.figure(figsize=(30.0, 15.8))
            detail_gs = fig.add_gridspec(
                4, 4,
                height_ratios=[1.0, 1.0, 0.86, 0.24],
                wspace=0.18,
                hspace=0.27,
            )
            ax_a1, ax_a2, ax_a3, ax_a4 = [fig.add_subplot(detail_gs[0, j]) for j in range(4)]
            ax_b1, ax_b2, ax_b3, ax_b4 = [fig.add_subplot(detail_gs[1, j]) for j in range(4)]
            c_row = detail_gs[2, :].subgridspec(1, 3, wspace=0.18)
            ax_c1, ax_c2, ax_c3 = [fig.add_subplot(c_row[0, j]) for j in range(3)]
            ax_footer = fig.add_subplot(detail_gs[3, :])
            detail_colorbar_fraction = 0.038
            detail_colorbar_pad = 0.012

            for ax, title, arr, cmap, kwargs in (
                (ax_a1, "A1 — Median per-sample Δκ", median_residual, "bwr", {"norm": TwoSlopeNorm(vmin=-shared_residual_lim, vcenter=0.0, vmax=shared_residual_lim)}),
                (ax_a2, "A2 — Mean per-sample Δκ", mean_residual, "bwr", {"norm": TwoSlopeNorm(vmin=-shared_residual_lim, vcenter=0.0, vmax=shared_residual_lim)}),
                (ax_a3, "A3 — P(Δκ > 0)", positive_fraction, "viridis", {"vmin": 0.0, "vmax": 1.0}),
                (ax_a4, "A4 — Robust Δκ score", coherence, "bwr", {"norm": TwoSlopeNorm(vmin=-coh_lim, vcenter=0.0, vmax=coh_lim)}),
            ):
                im = imshow_tensor(ax, arr, physical_extent=extent, cmap=cmap, **kwargs)
                ax.set_title(title)
                fig.colorbar(im, ax=ax, fraction=detail_colorbar_fraction, pad=detail_colorbar_pad)
                decorate(
                    ax, grid_x=x_grid, grid_y=y_grid, result=result,
                    arc_mask=arc_on_kappa, candidates=[candidate], show_apertures=True,
                )

            # B1/B2 stay in the lens plane and deliberately share one symmetric
            # normalization so p50-vs-mean light structure can be compared by eye.
            def _show_light_residual(ax, arr, *, title):
                if arr is None or light_x is None:
                    ax.axis("off")
                    ax.text(0.5, 0.5, "lens-plane light residual unavailable", ha="center", va="center")
                    ax.set_title(title)
                    return
                shown = masked_copy(np.asarray(arr, float), light_extended)
                im = imshow_tensor(
                    ax, shown, physical_extent=light_extent, cmap="bwr",
                    norm=TwoSlopeNorm(vmin=-light_lim, vcenter=0.0, vmax=light_lim),
                )
                fig.colorbar(im, ax=ax, fraction=detail_colorbar_fraction, pad=detail_colorbar_pad)
                decorate(
                    ax, grid_x=light_x, grid_y=light_y, result=result,
                    arc_mask=arc_on_light, candidates=[candidate], show_apertures=True,
                )
                ax.set_title(title)

            _show_light_residual(ax_b1, med_light, title="B1 — Lens-plane ΔL: ensemble p50")
            _show_light_residual(ax_b2, mean_light, title="B2 — Lens-plane ΔL: ensemble mean")

            ownership_values = [
                v for v in (observed_arc_demand, source_deficit_measurement, measurement_lens_excess)
                if v is not None
            ]
            ownership_lim = residual_lim(*ownership_values) if ownership_values else 1.0

            def _show_measurement(ax, arr, *, title, positive_only=False):
                if arr is None or mx_grid is None:
                    ax.axis("off")
                    ax.text(0.5, 0.5, "unavailable", ha="center", va="center")
                    ax.set_title(title)
                    return
                shown = np.asarray(arr, dtype=float)
                if measurement_arc is not None:
                    shown = np.where(measurement_arc, shown, np.nan)
                if positive_only:
                    im = imshow_tensor(ax, np.clip(shown, 0.0, None), physical_extent=measurement_extent, cmap="gray")
                else:
                    im = imshow_tensor(
                        ax, shown, physical_extent=measurement_extent, cmap="bwr",
                        norm=TwoSlopeNorm(vmin=-ownership_lim, vcenter=0.0, vmax=ownership_lim),
                    )
                fig.colorbar(im, ax=ax, fraction=detail_colorbar_fraction, pad=detail_colorbar_pad)
                decorate(
                    ax, grid_x=mx_grid, grid_y=my_grid, result=result,
                    arc_mask=measurement_arc, candidates=[candidate], show_apertures=True,
                )
                ax.set_title(title)
            _show_measurement(ax_b3, observed_arc_demand, title="B3 — Observed arc demand\n(fixed observation)")
            _show_measurement(
                ax_b4,
                source_deficit_measurement,
                title="B4 — Source deficit + flexible-light excess\n(deficit uses reconstructed-source p50)",
            )

            # Overlay positive flexible lens-light excess on the source-deficit
            # background so the source-stealing failure mode is visible directly.
            if measurement_lens_excess is not None and mx_grid is not None:
                excess_map = np.clip(np.asarray(measurement_lens_excess, dtype=float), 0.0, None)
                if measurement_arc is not None:
                    excess_map = np.where(measurement_arc, excess_map, np.nan)
                finite = excess_map[np.isfinite(excess_map) & (excess_map > 0.0)]
                if finite.size:
                    vmax = float(np.nanmax(finite))
                    levels = sorted(set([0.5 * vmax, 0.8 * vmax]))
                    levels = [level for level in levels if np.isfinite(level) and level > 0.0]
                    if levels:
                        ax_b4.contour(mx_grid, my_grid, excess_map, levels=levels, linewidths=1.0)

            ownership_annotation = "\n".join([
                f"light status: {candidate.get('light_qc_status', 'unavailable')}",
                f"local stealing p50: {_metric_text(candidate.get('light_local_source_stealing_p50'))}",
                f"data ownership p50: {_metric_text(candidate.get('light_data_ownership_fraction_p50'))}",
                f"source-deficit corr: {_metric_text(candidate.get('light_source_deficit_corr_p50'))}",
                f"elongation: {_metric_text(candidate.get('light_component_elongation'))}",
                f"tangential offset: {_metric_text(candidate.get('light_tangential_alignment_offset_deg'), suffix='°')}",
            ])
            ax_b4.text(
                0.02, 0.02, ownership_annotation,
                transform=ax_b4.transAxes, ha="left", va="bottom", fontsize=6.6,
                linespacing=1.0,
                bbox=dict(boxstyle="round,pad=0.22", alpha=0.72, facecolor="white"),
            )

            masses = np.asarray(candidate.get("_epl_excess_mass_values_msun", []), float)
            masses = masses[np.isfinite(masses)]
            excess = np.asarray(candidate.get("_aperture_excess_values", []), float)
            excess = excess[np.isfinite(excess)]
            if masses.size:
                ax_c1.boxplot([masses], tick_labels=[cid])
                ax_c1.axhline(0.0, linestyle="--", linewidth=0.8)
                ax_c1.set_ylabel("EPL-residual aperture mass [M_⊙]")
                ax_c1.set_title("C1 — EPL-residual aperture mass")
            elif excess.size:
                ax_c1.boxplot([excess], tick_labels=[cid])
                ax_c1.axhline(0.0, linestyle="--", linewidth=0.8)
                ax_c1.set_ylabel("∫Δκ dA [arcsec²]")
                ax_c1.set_title("C1 — Signed aperture excess")
            else:
                ax_c1.axis("off")
                ax_c1.set_title("C1 — EPL-residual aperture mass")

            px = np.asarray(candidate.get("_local_peak_x_arcsec", []), float)
            py = np.asarray(candidate.get("_local_peak_y_arcsec", []), float)
            valid = np.isfinite(px) & np.isfinite(py)
            ax_c2.scatter(px[valid], py[valid], s=12, alpha=0.55, label="per-sample peak")
            x0, y0 = float(candidate["x_arcsec"]), float(candidate["y_arcsec"])
            ax_c2.scatter([x0], [y0], marker="+", s=80, linewidths=1.2, label="ensemble candidate")
            r68 = float(candidate.get("local_peak_position_r68_arcsec", np.nan))
            if np.isfinite(r68) and r68 > 0.0:
                ax_c2.add_patch(plt.Circle((x0, y0), r68, fill=False, linestyle="--", linewidth=0.8, label="r68"))
            ax_c2.set_aspect("equal", adjustable="box")
            ax_c2.set_xlabel("x [arcsec]"); ax_c2.set_ylabel("y [arcsec; +row]")
            ax_c2.set_title("C2 — Peak-position persistence"); ax_c2.legend(fontsize=6.5, borderpad=0.25, labelspacing=0.25)

            # C3 uses the same matched samples used by the coupling QC.  This
            # exposes whether stronger light excess accompanies stronger mass
            # excess instead of hiding the evidence in a text-only metric panel.
            kappa_values = np.asarray(candidate.get("_aperture_excess_values", []), dtype=float)
            light_values = np.asarray(candidate.get("_light_aperture_excess_values", []), dtype=float)
            n_joint = min(kappa_values.size, light_values.size)
            if n_joint:
                kk = kappa_values[:n_joint]
                ll = light_values[:n_joint]
                valid_joint = np.isfinite(kk) & np.isfinite(ll)
                ax_c3.scatter(ll[valid_joint], kk[valid_joint], s=22, alpha=0.65)
                ax_c3.axhline(0.0, linestyle=":", linewidth=0.8)
                ax_c3.axvline(0.0, linestyle=":", linewidth=0.8)
                ax_c3.set_xlabel("lens-light aperture excess")
                ax_c3.set_ylabel("κ aperture excess [arcsec²]")
                ax_c3.text(
                    0.03, 0.97,
                    "\n".join([
                        f"Spearman ρ = {_metric_text(candidate.get('kappa_light_aperture_spearman'))}",
                        f"P(Δκ>0, ΔL>0) = {_metric_text(candidate.get('kappa_light_joint_positive_fraction'))}",
                        f"coupling: {candidate.get('coupling_qc_status', 'unavailable')}",
                    ]),
                    transform=ax_c3.transAxes, ha="left", va="top", fontsize=7.2,
                    linespacing=1.0,
                    bbox=dict(boxstyle="round,pad=0.22", alpha=0.72, facecolor="white"),
                )
            else:
                ax_c3.text(0.5, 0.5, "matched κ/light sample values unavailable", ha="center", va="center", transform=ax_c3.transAxes)
            ax_c3.set_title("C3 — Sample-wise κ–lens-light coupling")
            ax_c3.grid(alpha=0.15)

            flags = candidate.get("qc_flags", [])
            if isinstance(flags, str):
                flags = [flags]
            evidence_lines = []
            for flag in flags:
                scope, evidence = flag_evidence.get(str(flag), ("QC", "candidate diagnostics"))
                evidence_lines.append(f"[{scope}] {flag} → {evidence}")
            if not evidence_lines:
                evidence_lines = ["[QC] no active flags"]

            ax_footer.axis("off")
            footer_lines = [
                f"Candidate {cid}   |   screen={candidate.get('screen_class', 'weak')}   |   "
                f"support={str(candidate.get('support_region', 'unknown')).replace('_', ' ')}   |   "
                f"QC={candidate.get('qc_status', 'pass')}",
                "Evidence references:",
                *evidence_lines,
            ]
            ax_footer.text(
                0.01, 0.96, "\n".join(footer_lines),
                ha="left", va="top", fontsize=8.1, family="monospace", linespacing=1.05,
            )

            fig.suptitle(
                f"{cid} — ensemble-defined candidate (N={sample_count})\n"
                f"{candidate.get('screen_class', 'weak')} · "
                f"{str(candidate.get('support_region', 'unknown')).replace('_', ' ')} · "
                f"QC {candidate.get('qc_status', 'pass')}\n"
                "Maps: primary-mode ensemble aggregate as labelled · observed data: fixed · "
                "scatter/distributions: individual primary-mode samples",
                fontsize=13.5, y=0.992,
            )
            fig.subplots_adjust(left=0.045, right=0.985, top=0.91, bottom=0.035)
            fig.savefig(output_dir / f"{prefix}candidate_{cid}_detail.png", dpi=180, bbox_inches="tight")
            plt.close(fig)


def build_subhalo_screen_diagnostics(
    *,
    root: Path,
    sample_rows: Sequence[Mapping[str, object]],
    convergence_flat: Any,
    lens_light_flat: Any,
    lens_light_reference: Any,
    y_target_flat: Any,
    arc_mask: Any,
    convergence_pixel_scale: float,
    lens_light_pixel_scale: float,
    measurement_pixel_scale: float,
    measurement_center_yx: Optional[Tuple[float, float]],
    measurement_shape_hw: Optional[Tuple[int, int]],
    lens_redshift: Optional[float] = None,
    source_redshift: Optional[float] = None,
    h0_km_s_mpc: float = 67.74,
    omega_m: float = 0.3089,
    config: Optional[SubhaloScreenConfig] = None,
    mode_scope: str = "reviewed_primary",
    save_figures: bool = True,
    full_y_flat: Any = None,
    source_only_flat: Any = None,
    lens_light_reference_measurement: Any = None,
) -> Dict[str, object]:
    """Build production-owned localized-convergence screening diagnostics.

    The scientific ordering is explicit: validate the smooth EPL macro null,
    inspect lens-light/source ownership, evaluate localized residual persistence,
    and only then attach the observational support tier. The output remains an
    uncalibrated screen, not a formal subhalo detection probability.
    """
    cfg = config or SubhaloScreenConfig()
    _validate_subhalo_screen_config(cfg)
    root = Path(root)
    output_dir = root / "production" / "subhalo_screen"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n = len(sample_rows)
    conv = _stack_nhw(convergence_flat, expected_n=n, name="convergence_flat")
    light_residual = _reference_light_stack(lens_light_flat, lens_light_reference, expected_n=n)
    ownership_stacks = _measurement_ownership_stacks(
        full_y_flat=full_y_flat,
        source_only_flat=source_only_flat,
        lens_light_reference_measurement=lens_light_reference_measurement,
        y_target_flat=y_target_flat,
        expected_n=n,
    )
    measurement_lens_excess = ownership_stacks["lens_excess"]
    source_only_measurement = ownership_stacks["source"]
    observed_arc_demand = ownership_stacks["arc_demand"]
    source_deficit_measurement = ownership_stacks["source_deficit"]

    h, w = map(int, conv.shape[-2:])
    x_grid, y_grid = coordinate_grid(
        (h, w),
        center_yx=(0.5 * (h - 1), 0.5 * (w - 1)),
        pixel_scale=float(convergence_pixel_scale),
    )
    common_arc = _common_mask2d(arc_mask)
    arc_on_kappa = _resample_mask_to_kappa(
        common_arc,
        kappa_shape=(h, w),
        convergence_pixel_scale=float(convergence_pixel_scale),
        measurement_pixel_scale=float(measurement_pixel_scale),
        measurement_center_yx=measurement_center_yx,
    )
    arc_on_light = None
    if light_residual is not None:
        arc_on_light = _resample_mask_to_kappa(
            common_arc,
            kappa_shape=tuple(light_residual.shape[-2:]),
            convergence_pixel_scale=float(lens_light_pixel_scale),
            measurement_pixel_scale=float(measurement_pixel_scale),
            measurement_center_yx=measurement_center_yx,
        )

    sigma_crit = None
    lens_kpc_scale = None
    if lens_redshift is not None and source_redshift is not None:
        try:
            sigma_crit = critical_surface_density_msun_kpc2(
                float(lens_redshift),
                float(source_redshift),
                h0=float(h0_km_s_mpc),
                omega_m=float(omega_m),
            )
            lens_kpc_scale = kpc_per_arcsec(
                float(lens_redshift), h0=float(h0_km_s_mpc), omega_m=float(omega_m)
            )
        except ValueError:
            sigma_crit = None
            lens_kpc_scale = None

    groups = _mode_groups(sample_rows, mode_scope)
    candidate_rows: List[Dict[str, object]] = []
    mode_summary_rows: List[Dict[str, object]] = []
    mode_results: Dict[str, Dict[str, object]] = {}

    for mode, global_indices in groups.items():
        if len(global_indices) < int(cfg.min_mode_samples):
            mode_summary_rows.append(
                {
                    "mode_id": mode,
                    "input_sample_count": int(len(global_indices)),
                    "epl_success_count": 0,
                    "epl_failed_count": 0,
                    "candidate_count": 0,
                    "possible_subhalo_count": 0,
                    "borderline_count": 0,
                    "qc_review_count": 0,
                    "status": "skipped_too_few_samples",
                }
            )
            continue

        er = np.asarray(
            [float(sample_rows[int(i)].get("einstein_radius_arcsec", np.nan)) for i in global_indices],
            dtype=float,
        )
        lens_centers = _candidate_lens_centers(sample_rows, global_indices)
        center_pixels = np.column_stack(
            [
                0.5 * (h - 1) + lens_centers[:, 1] / float(convergence_pixel_scale),
                0.5 * (w - 1) + lens_centers[:, 0] / float(convergence_pixel_scale),
            ]
        )
        fit_result = fit_epl_residual_stack(
            conv[global_indices],
            einstein_radii_arcsec=er,
            center_yx=center_pixels,
            pixel_scale=float(convergence_pixel_scale),
            fit_radius_re=cfg.epl_fit_radius_re,
            center_free=cfg.epl_center_free,
            match_einstein_radius=cfg.epl_screen_match_einstein_radius,
        )
        local_success = np.asarray(fit_result["success_indices"], dtype=int)
        success_global = global_indices[local_success]
        residual_stack = np.asarray(fit_result["residual_stack"], dtype=float)
        epl_stack = np.asarray(fit_result["epl_stack"], dtype=float)
        if len(success_global) < int(cfg.min_mode_samples):
            mode_summary_rows.append(
                {
                    "mode_id": mode,
                    "input_sample_count": int(len(global_indices)),
                    "epl_success_count": int(len(success_global)),
                    "epl_failed_count": int(len(fit_result["failed_indices"])),
                    "candidate_count": 0,
                    "possible_subhalo_count": 0,
                    "borderline_count": 0,
                    "qc_review_count": 0,
                    "status": "skipped_too_few_successful_epl_fits",
                }
            )
            continue

        er_success = er[local_success]
        centers_success = lens_centers[local_success]
        center_pixels_success = center_pixels[local_success]
        raw_success = conv[success_global]
        light_success = None if light_residual is None else light_residual[success_global]
        measurement_lens_excess_success = (
            None if measurement_lens_excess is None else measurement_lens_excess[success_global]
        )
        source_only_success = (
            None if source_only_measurement is None else source_only_measurement[success_global]
        )
        observed_arc_demand_success = (
            None if observed_arc_demand is None else observed_arc_demand[success_global]
        )
        source_deficit_success = (
            None if source_deficit_measurement is None else source_deficit_measurement[success_global]
        )
        source_stealing_values = np.asarray(
            [
                float(sample_rows[int(i)].get("lens_light_source_stealing_fraction", np.nan))
                for i in success_global
            ],
            dtype=float,
        )

        median_er = float(np.nanmedian(er_success))
        mean_er = float(np.nanmean(er_success))
        median_center = tuple(np.nanmedian(centers_success, axis=0).tolist())
        mean_center = tuple(np.nanmean(centers_success, axis=0).tolist())
        median_center_pix = (
            0.5 * (h - 1) + float(median_center[1]) / float(convergence_pixel_scale),
            0.5 * (w - 1) + float(median_center[0]) / float(convergence_pixel_scale),
        )
        mean_center_pix = (
            0.5 * (h - 1) + float(mean_center[1]) / float(convergence_pixel_scale),
            0.5 * (w - 1) + float(mean_center[0]) / float(convergence_pixel_scale),
        )
        median_kappa = np.nanmedian(raw_success, axis=0)
        mean_kappa = np.nanmean(raw_success, axis=0)
        median_screen_fit = fit_effective_epl(
            median_kappa,
            pixel_scale=float(convergence_pixel_scale),
            einstein_radius_arcsec=median_er,
            center_yx=median_center_pix,
            center_free=cfg.epl_center_free,
            fit_radius_factors=cfg.epl_fit_radius_re,
            einstein_radius_matched=cfg.epl_screen_match_einstein_radius,
        )
        median_free_fit = fit_effective_epl(
            median_kappa,
            pixel_scale=float(convergence_pixel_scale),
            einstein_radius_arcsec=median_er,
            center_yx=median_center_pix,
            center_free=cfg.epl_center_free,
            fit_radius_factors=cfg.epl_fit_radius_re,
            einstein_radius_matched=False,
        )
        median_map_epl = evaluate_effective_epl_map(
            median_kappa.shape,
            fit=median_screen_fit,
            pixel_scale=float(convergence_pixel_scale),
            einstein_radius_arcsec=median_er,
        )
        mean_screen_fit = fit_effective_epl(
            mean_kappa,
            pixel_scale=float(convergence_pixel_scale),
            einstein_radius_arcsec=mean_er,
            center_yx=mean_center_pix,
            center_free=cfg.epl_center_free,
            fit_radius_factors=cfg.epl_fit_radius_re,
            einstein_radius_matched=cfg.epl_screen_match_einstein_radius,
        )
        mean_map_epl = evaluate_effective_epl_map(
            mean_kappa.shape,
            fit=mean_screen_fit,
            pixel_scale=float(convergence_pixel_scale),
            einstein_radius_arcsec=mean_er,
        )
        median_residual = np.nanmedian(residual_stack, axis=0)
        mean_residual = np.nanmean(residual_stack, axis=0)
        median_abs = np.nanmedian(np.abs(residual_stack - median_residual[None]), axis=0)
        p16, p84 = np.nanpercentile(residual_stack, [16.0, 84.0], axis=0)

        macro_qc = _mode_macro_qc(
            fit_result=fit_result,
            local_success=local_success,
            residual_stack=residual_stack,
            x_grid=x_grid,
            y_grid=y_grid,
            median_center_xy=median_center,
            median_einstein_radius_arcsec=median_er,
            median_screen_fit=median_screen_fit,
            median_free_fit=median_free_fit,
            config=cfg,
        )

        proposed = propose_candidates(
            residual_stack,
            x_grid=x_grid,
            y_grid=y_grid,
            lens_center_xy=median_center,
            median_einstein_radius_arcsec=median_er,
            pixel_scale=float(convergence_pixel_scale),
            arc_mask=arc_on_kappa,
            config=cfg,
        )
        mode_candidates: List[Dict[str, object]] = []
        for proposal in proposed:
            x0 = float(proposal["x_arcsec"])
            y0 = float(proposal["y_arcsec"])
            aperture = aperture_distribution(
                residual_stack,
                x_grid=x_grid,
                y_grid=y_grid,
                x0=x0,
                y0=y0,
                pixel_scale=float(convergence_pixel_scale),
                radius_pix=cfg.aperture_radius_pix,
            )
            aperture_values = np.asarray(aperture.pop("aperture_excess_values"), dtype=float)
            peaks = local_peak_distribution(
                residual_stack,
                x_grid=x_grid,
                y_grid=y_grid,
                x0=x0,
                y0=y0,
                pixel_scale=float(convergence_pixel_scale),
                search_radius_pix=cfg.local_peak_search_radius_pix,
                smooth_sigma_pix=cfg.smooth_sigma_pix,
            )
            peak_offsets = np.asarray(peaks.pop("local_peak_offsets_arcsec"), dtype=float)
            peak_x = np.asarray(peaks.pop("local_peak_x_arcsec"), dtype=float)
            peak_y = np.asarray(peaks.pop("local_peak_y_arcsec"), dtype=float)
            radial = radial_distribution(
                x0=x0,
                y0=y0,
                lens_centers_xy=centers_success,
                einstein_radii_arcsec=er_success,
                config=cfg,
            )
            controls = _same_radius_controls(
                residual_stack,
                x_grid=x_grid,
                y_grid=y_grid,
                x0=x0,
                y0=y0,
                lens_center_xy=median_center,
                pixel_scale=float(convergence_pixel_scale),
                radius_pix=cfg.aperture_radius_pix,
                arc_mask=arc_on_kappa,
                arc_supported=bool(proposal.get("arc_supported", False)),
                n_controls=cfg.n_same_radius_controls,
            )
            mass = mass_distribution(
                raw_success,
                residual_stack,
                x_grid=x_grid,
                y_grid=y_grid,
                x0=x0,
                y0=y0,
                pixel_scale_arcsec=float(convergence_pixel_scale),
                radius_pix=cfg.aperture_radius_pix,
                sigma_crit_msun_kpc2=sigma_crit,
                kpc_per_arcsec_lens=lens_kpc_scale,
            )
            raw_mass_values = np.asarray(mass.pop("_raw_enclosed_mass_values_msun"), dtype=float)
            excess_mass_values = np.asarray(mass.pop("_epl_excess_mass_values_msun"), dtype=float)
            component = _candidate_component_metrics(
                median_residual,
                row=int(proposal["row"]),
                col=int(proposal["col"]),
                smooth_sigma_pix=float(cfg.smooth_sigma_pix),
                threshold_fraction=float(cfg.local_component_threshold_fraction),
            )
            localization_qc = _localization_qc(
                {**peaks, **component},
                pixel_scale=float(convergence_pixel_scale),
                config=cfg,
            )
            light_qc = _light_qc(
                light_success,
                x0=x0,
                y0=y0,
                lens_center_xy=median_center,
                pixel_scale=float(lens_light_pixel_scale),
                config=cfg,
                arc_mask_light=arc_on_light,
                source_stealing_values=source_stealing_values,
                measurement_lens_excess_stack=measurement_lens_excess_success,
                source_only_stack=source_only_success,
                observed_arc_demand_stack=observed_arc_demand_success,
                source_deficit_stack=source_deficit_success,
                kappa_aperture_values=aperture_values,
                measurement_pixel_scale=float(measurement_pixel_scale),
                measurement_center_yx=measurement_center_yx,
                arc_mask_measurement=common_arc,
            )
            row: Dict[str, object] = {
                "mode_id": mode,
                "mode_sample_count": int(len(success_global)),
                **proposal,
                **aperture,
                **peaks,
                **radial,
                **controls,
                **mass,
                **component,
                **localization_qc,
                **light_qc,
                **macro_qc,
                "_aperture_excess_values": aperture_values,
                "_local_peak_offsets_arcsec": peak_offsets,
                "_local_peak_x_arcsec": peak_x,
                "_local_peak_y_arcsec": peak_y,
                "_raw_enclosed_mass_values_msun": raw_mass_values,
                "_epl_excess_mass_values_msun": excess_mass_values,
            }
            row.update(classify_candidate(row, config=cfg))
            mode_candidates.append(row)

        mode_candidates.sort(key=candidate_sort_key)
        for display_rank, row in enumerate(mode_candidates, start=1):
            row["candidate_id"] = f"C{display_rank:02d}"
            row["candidate_display_rank"] = int(display_rank)
            row["candidate_uid"] = f"{mode}_C{display_rank:02d}"
        candidate_rows.extend(mode_candidates)

        representative_hits = [
            j
            for j, gi in enumerate(success_global)
            if bool(sample_rows[int(gi)].get("is_representative", False))
        ]
        if representative_hits:
            rep_local = int(representative_hits[0])
        elif np.any(np.isfinite(er_success)):
            rep_local = int(np.nanargmin(np.abs(er_success - median_er)))
        else:
            rep_local = 0

        radial_bundle = _radial_profile_bundle(
            raw_success,
            epl_stack,
            center_pixels_yx=center_pixels_success,
            einstein_radii_arcsec=er_success,
            representative_local=rep_local,
            median_kappa=median_kappa,
            median_epl=median_map_epl,
            median_center_yx=median_center_pix,
            median_einstein_radius_arcsec=median_er,
            mean_kappa=mean_kappa,
            mean_epl=mean_map_epl,
            mean_center_yx=mean_center_pix,
            mean_einstein_radius_arcsec=mean_er,
            pixel_scale=float(convergence_pixel_scale),
            rmax_re=max(2.0, float(cfg.er_extended_range[1]) + 0.2),
        )
        rep_original_local = int(local_success[rep_local])
        free_re_all = np.asarray(
            fit_result.get("free_einstein_radii_arcsec", np.full(len(global_indices), np.nan)),
            dtype=float,
        )
        rep_free_re = free_re_all[rep_original_local] if rep_original_local < free_re_all.size else np.nan
        median_free_re = float(macro_qc.get("median_free_epl_einstein_radius_arcsec", np.nan))
        rep_re = float(er_success[rep_local])
        rep_free_ratio = rep_free_re / rep_re if np.isfinite(rep_free_re) and rep_re > 0.0 else np.nan
        median_free_ratio = median_free_re / median_er if np.isfinite(median_free_re) and median_er > 0.0 else np.nan

        mode_results[mode] = {
            "success_global_indices": success_global,
            "median_center_xy": median_center,
            "median_einstein_radius_arcsec": median_er,
            "mean_center_xy": mean_center,
            "mean_einstein_radius_arcsec": mean_er,
            "representative_kappa": raw_success[rep_local],
            "representative_epl": epl_stack[rep_local],
            "representative_residual": residual_stack[rep_local],
            "median_kappa": median_kappa,
            "median_map_epl": median_map_epl,
            "median_residual": median_residual,
            "mean_kappa": mean_kappa,
            "mean_map_epl": mean_map_epl,
            "mean_residual": mean_residual,
            "residual_halfwidth": 0.5 * (p84 - p16),
            "positive_fraction_map": np.nanmean(residual_stack > 0.0, axis=0),
            "coherence_map": median_residual / np.maximum(1.4826 * median_abs, 1.0e-6),
            "representative_light_residual": None if light_success is None else light_success[rep_local],
            "median_light_residual": None if light_success is None else np.nanmedian(light_success, axis=0),
            "mean_light_residual": None if light_success is None else np.nanmean(light_success, axis=0),
            "median_measurement_lens_excess": None if measurement_lens_excess_success is None else np.nanmedian(measurement_lens_excess_success, axis=0),
            "median_source_only_measurement": None if source_only_success is None else np.nanmedian(source_only_success, axis=0),
            "median_observed_arc_demand": None if observed_arc_demand_success is None else np.nanmedian(observed_arc_demand_success, axis=0),
            "median_source_deficit_measurement": None if source_deficit_success is None else np.nanmedian(source_deficit_success, axis=0),
            "measurement_center_yx": measurement_center_yx,
            "measurement_pixel_scale": float(measurement_pixel_scale),
            "measurement_arc_mask": common_arc,
            "representative_free_epl_er_ratio": rep_free_ratio,
            "median_free_epl_er_ratio": median_free_ratio,
            "radial_profiles": radial_bundle,
            "macro_qc": macro_qc,
            "candidates": mode_candidates,
        }

        promoted_possible = sum(
            row.get("screen_class") == "possible" and row.get("qc_status") == "pass"
            for row in mode_candidates
        )
        promoted_borderline = sum(
            row.get("screen_class") == "borderline" and row.get("qc_status") == "pass"
            for row in mode_candidates
        )
        mode_summary_rows.append(
            {
                "mode_id": mode,
                "input_sample_count": int(len(global_indices)),
                "epl_success_count": int(len(success_global)),
                "epl_failed_count": int(len(fit_result["failed_indices"])),
                "median_einstein_radius_arcsec": median_er,
                **macro_qc,
                "candidate_count": int(len(mode_candidates)),
                "possible_residual_count": int(sum(row.get("screen_class") == "possible" for row in mode_candidates)),
                "possible_subhalo_count": int(promoted_possible),
                "borderline_count": int(promoted_borderline),
                "qc_review_count": int(sum(row.get("qc_status") == "review" for row in mode_candidates)),
                "qc_fail_count": int(sum(row.get("qc_status") == "fail" for row in mode_candidates)),
                "status": "screened",
            }
        )

    candidate_rows_sorted = sorted(candidate_rows, key=candidate_sort_key)
    if save_figures:
        _save_screen_figures(
            output_dir=output_dir,
            mode_results=mode_results,
            x_grid=x_grid,
            y_grid=y_grid,
            convergence_pixel_scale=float(convergence_pixel_scale),
            lens_light_pixel_scale=float(lens_light_pixel_scale),
            arc_on_kappa=arc_on_kappa,
            arc_on_light=arc_on_light,
            mode_scope=str(mode_scope),
            config=cfg,
        )
    _write_screen_tsv(output_dir / "candidates.tsv", candidate_rows_sorted)
    _write_screen_tsv(output_dir / "mode_summary.tsv", mode_summary_rows)

    promoted_possible = int(
        sum(
            row.get("screen_class") == "possible" and row.get("qc_status") == "pass"
            for row in candidate_rows_sorted
        )
    )
    promoted_borderline = int(
        sum(
            row.get("screen_class") == "borderline" and row.get("qc_status") == "pass"
            for row in candidate_rows_sorted
        )
    )
    support_order = ["arc_supported", "er_core", "er_extended"]
    if not cfg.candidate_search_requires_extended_support:
        support_order.append("outside_search_support")
    summary = {
        "schema_version": 9,
        "mass_scalar_version": MASS_SCALAR_VERSION,
        "result_root": str(root),
        "mode_scope": str(mode_scope),
        "screen_config": cfg.to_dict(),
        "support_region_order": support_order,
        # Historical key retained for existing result-local notebooks/scripts.
        "confidence_region_order": support_order,
        "arc_mask_is_hard_search_requirement": False,
        "screening_region": "configured radial support; arcs do not expand screening",
        "outside_epl_fit_window": "extrapolated smooth reference; not covered by inner macro QC",
        "candidate_search_requires_extended_support": bool(cfg.candidate_search_requires_extended_support),
        "screening_epl_einstein_radius_matched": bool(cfg.epl_screen_match_einstein_radius),
        "median_convergence_definition": "pixelwise median across successful reconstruction samples",
        "median_residual_definition": "pixelwise median of per-sample (kappa_i - screening_EPL_i)",
        "mean_convergence_definition": "pixelwise arithmetic mean across successful reconstruction samples",
        "mean_residual_definition": "pixelwise arithmetic mean of per-sample (kappa_i - screening_EPL_i)",
        "candidate_count": int(len(candidate_rows_sorted)),
        "possible_residual_count": int(sum(row.get("screen_class") == "possible" for row in candidate_rows_sorted)),
        "possible_subhalo_count": promoted_possible,
        "borderline_count": promoted_borderline,
        "qc_review_count": int(sum(row.get("qc_status") == "review" for row in candidate_rows_sorted)),
        "qc_fail_count": int(sum(row.get("qc_status") == "fail" for row in candidate_rows_sorted)),
        "mode_summary": mode_summary_rows,
        "candidates": [_screen_clean_row(row) for row in candidate_rows_sorted],
        "interpretation": (
            "Screen classes are uncalibrated reconstruction diagnostics. Macro-EPL, lens-light/source and "
            "localization QC are applied before a possible/borderline residual is promoted. Formal detection "
            "still requires smooth-null calibration and injected-subhalo recovery."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(_screen_clean_value(summary), indent=2, sort_keys=True) + "\n"
    )
    return {
        "enabled": True,
        "output_dir": output_dir,
        "summary_path": output_dir / "summary.json",
        "candidate_count": int(summary["candidate_count"]),
        "possible_subhalo_count": int(summary["possible_subhalo_count"]),
        "borderline_count": int(summary["borderline_count"]),
        "qc_review_count": int(summary["qc_review_count"]),
        "qc_fail_count": int(summary["qc_fail_count"]),
        "mode_count": int(len(mode_results)),
        "summary": summary,
    }
