"""Compact literature-facing production reports for observation inference.

This module is deliberately additive.  It consumes the same observation
candidate ensemble used by the historical evaluator but does not change its
chi2 ranking, automatic 4-sigma Einstein-radius rule, or raw inference output.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Patch, Rectangle
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from utils.radial_morphology import reporting_shape
from utils.publication_style import publication_context, paper_legend
from utils.radial_morphology import ISODENSITY_TARGET_RADII_RE, CONTOUR_MIN_RADIUS_PIXELS, extended_contour_targets, PUBLICATION_SHAPE_RADII_RE
from utils.production_publication import central_image_publication, mass_structure_publication
import numpy as np
from utils.plot_orientation import imshow_tensor
from utils.plot_style import semantic_panel_style
from utils.production_modes import (
    build_er_modes,
    build_reviewed_er_modes,
    parse_mode_clustering_config,
    primary_mode_mask,
    order_mode_collection_indices,
    select_gallery_indices,
)
import torch
import yaml

from utils.effective_epl import (
    EffectiveEPLFit,
    MASS_SCALAR_VERSION,
    IsodensityStructureProfile,
    RadialMassStructureProfile,
    effective_epl_einstein_radius_arcsec,
    evaluate_effective_epl_map,
    extract_central_isodensity_contour,
    fit_effective_epl,
    isodensity_structure_profile,
    radial_mass_structure_profile,
    radial_profile,
)
# Resolve the shared mass-window API at startup, before a long inference job.
from utils.production_mass_windows import build_production_mass_windows
from utils.physical_lensing import (
    arcsec_to_kpc,
    circularized_einstein_mass_msun,
    critical_surface_density_msun_kpc2,
    projected_mass_from_kappa_area_msun,
)
from utils.lens_mass_scalars import (
    align_axial_to_reference_deg,
    axial_angle_statistics_deg,
    axial_mean_deg,
    folded_pa_difference_deg,
    mass_window_config,
)
from utils.source_morphology import source_component_metrics
from utils.system_info import image_offset_to_sky_offsets_arcsec, image_pa_to_sky_pa_deg, resolve_system_info
from utils.spatial import map_center_yx_between_grids
from utils.lensing_geometry import DEFAULT_H0_KM_S_MPC, DEFAULT_OMEGA_M
from utils.lensing_quantities import (
    einstein_radius_auto_center_yx, einstein_radius_hard, half_light_radius,
    SCALAR_MEASUREMENT_VERSION,
)
from utils.central_image_analysis import (
    CENTRAL_IMAGE_BRIGHT,
    CENTRAL_IMAGE_FAINT,
    CENTRAL_IMAGE_CLASSIFICATION_DOMAIN,
    CENTRAL_IMAGE_PROFILE_SCHEMA_VERSION,
    CentralImageAnalysisResult,
    analyze_central_image_primary_group,
)
from utils.critical_curves import (
    CriticalCurveResult,
    critical_curve_area_einstein_radius,
    critical_curve_enclosed_kappa_area_arcsec2,
)
from utils.evaluation_cache_contract import (
    CAP_MEASUREMENT_GEOMETRY,
    CAP_OBSERVATION_ENSEMBLE_CORE,
    CAP_PRODUCTION_ARC_MASK,
    CAP_SOURCE_ONLY_POST_PSF,
    CAP_SOURCE_ONLY_PRE_PSF,
    EvaluationCacheAssessment,
    assess_evaluation_cache,
    format_evaluation_cache_assessment,
)


# Increment whenever the semantics or generated production diagnostics change in
# a way that should make ``--skip-existing`` rebuild older production folders.
PRODUCTION_ANALYSIS_VERSION = 51

# Orientation fields are explicit: folded differences/twist magnitudes are linear.
AXIAL_PA_FIELDS = frozenset({
    "effective_epl_pa_image_deg",
    "effective_epl_pa_sky_deg",
    "effective_epl_free_pa_image_deg",
    "effective_epl_free_pa_sky_deg",
    "mass_pa_inner_image_deg",
    "mass_pa_einstein_image_deg",
    "mass_pa_outer_image_deg",
    "mass_pa_inner_sky_deg",
    "mass_pa_einstein_sky_deg",
    "mass_pa_outer_sky_deg",
    "mass_pa_inner_reliable_image_deg",
    "mass_pa_einstein_reliable_image_deg",
    "mass_pa_outer_reliable_image_deg",
    "mass_pa_inner_reliable_sky_deg",
    "mass_pa_einstein_reliable_sky_deg",
    "mass_pa_outer_reliable_sky_deg",
    "mass_isodensity_free_pa_einstein_image_deg",
    "mass_isodensity_free_pa_einstein_sky_deg",
    "lens_light_pa_einstein_image_deg",
    "lens_light_pa_einstein_sky_deg",
})


def _plain(value: Any) -> Any:
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    return value


def validate_production_mass_windows(production_config) -> None:
    """Reject invalid analysis settings before preparation or report writes.

    Saved configurations are scientific provenance. Retired window definitions
    require an explicit replacement, never filtering or implicit migration.
    """
    cfg = _plain(production_config) or {}
    if bool(cfg.get("enabled", True)):
        mass_window_config(_plain(cfg.get("epl", {})) or {})


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(str(key)); seen.add(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _to_numpy(value) -> Optional[np.ndarray]:
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _map2d(value) -> np.ndarray:
    arr = _to_numpy(value).astype(float)
    if arr.ndim == 3:
        return np.clip(arr, 0.0, None).sum(axis=0)
    if arr.ndim == 2:
        return np.clip(arr, 0.0, None)
    raise ValueError(f"Expected [C,H,W] or [H,W], got {arr.shape}")



def _imshow_quantity(fig, ax, image, quantity: str, *, add_colorbar: bool = True):
    """Render one production image with the maintained trajectory/video style."""
    style = semantic_panel_style(image, quantity)
    im = imshow_tensor(ax, image, cmap=style.cmap, norm=style.norm)
    if add_colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        if style.ticks:
            cbar.set_ticks(style.ticks)
            cbar.ax.set_yticklabels(style.ticklabels)
    return im


def _display2d(value) -> np.ndarray:
    arr = _to_numpy(value).astype(float)
    if arr.ndim == 3:
        return np.nansum(arr, axis=0)
    if arr.ndim == 2:
        return arr
    raise ValueError(f"Expected [C,H,W] or [H,W], got {arr.shape}")


def _central_image_group_counts(result: CentralImageAnalysisResult) -> Dict[str, int]:
    return {
        "classified": int(np.count_nonzero(result.classification_valid)),
        "bright": int(np.count_nonzero(result.bright_mask)),
        "faint": int(np.count_nonzero(result.faint_mask)),
        "central_aperture_valid": int(np.count_nonzero(result.central_aperture_valid)),
        "profile_valid": int(np.count_nonzero(result.profile_valid)),
        "bright_profile_valid": int(np.count_nonzero(result.bright_profile_mask)),
        "faint_profile_valid": int(np.count_nonzero(result.faint_profile_mask)),
    }


def _write_central_image_profiles(
    path: Path,
    result: CentralImageAnalysisResult,
    *,
    peak_ratio_threshold: float,
    aperture_radius_arcsec: float,
    exclude_arc_mask: bool,
    post_psf_diagnostic: bool,
    measurement_center_yx: Optional[Tuple[float, float]],
) -> None:
    """Persist the explicit pre-/post-PSF central-image analysis contract."""
    center = (np.nan, np.nan) if measurement_center_yx is None else tuple(map(float, measurement_center_yx))
    np.savez_compressed(
        Path(path),
        schema_version=np.asarray(CENTRAL_IMAGE_PROFILE_SCHEMA_VERSION, dtype=np.int64),
        sample_indices=np.asarray(result.sample_indices, dtype=np.int64),
        sample_ids=np.asarray(result.sample_ids, dtype=str),
        classification_valid=np.asarray(result.classification_valid, dtype=bool),
        classification_failure_reason=np.asarray(result.classification_failure_reason, dtype=str),
        phenotype=np.asarray(result.phenotype, dtype=str),
        pre_psf_peak=np.asarray(result.pre_psf_peak, dtype=float),
        pre_psf_peak_ratio=np.asarray(result.pre_psf_peak_ratio, dtype=float),
        pre_psf_positive_flux=np.asarray(result.pre_psf_positive_flux, dtype=float),
        pre_psf_peak_offset_pixels=np.asarray(result.pre_psf_peak_offset_pixels, dtype=float),
        pre_psf_peak_offset_re=np.asarray(result.pre_psf_peak_offset_re, dtype=float),
        post_psf_valid=np.asarray(result.post_psf_valid, dtype=bool),
        post_psf_failure_reason=np.asarray(result.post_psf_failure_reason, dtype=str),
        post_psf_peak=np.asarray(result.post_psf_peak, dtype=float),
        post_psf_peak_ratio=np.asarray(result.post_psf_peak_ratio, dtype=float),
        post_psf_positive_flux=np.asarray(result.post_psf_positive_flux, dtype=float),
        post_psf_peak_offset_pixels=np.asarray(result.post_psf_peak_offset_pixels, dtype=float),
        post_psf_peak_offset_re=np.asarray(result.post_psf_peak_offset_re, dtype=float),
        source_aperture_radius_pixels=np.asarray(result.source_aperture_radius_pixels, dtype=float),
        central_aperture_valid=np.asarray(result.central_aperture_valid, dtype=bool),
        central_aperture_failure_reason=np.asarray(result.central_aperture_failure_reason, dtype=str),
        central_aperture_mean_kappa=np.asarray(result.central_aperture_mean_kappa, dtype=float),
        central_aperture_radius_pixels=np.asarray(result.central_aperture_radius_pixels, dtype=float),
        profile_valid=np.asarray(result.profile_valid, dtype=bool),
        profile_failure_reason=np.asarray(result.profile_failure_reason, dtype=str),
        profile_resolution_floor_re=np.asarray(result.profile_resolution_floor_re, dtype=float),
        profile_resolution_floor_arcsec=np.asarray(float(result.profile_resolution_floor_arcsec), dtype=float),
        slope_resolution_floor_re=np.asarray(result.slope_resolution_floor_re, dtype=float),
        slope_first_valid_radius_pixels=np.asarray(result.slope_first_valid_radius_pixels, dtype=float),
        slope_first_valid_radius_arcsec=np.asarray(result.slope_first_valid_radius_arcsec, dtype=float),
        inner_effective_slope=np.asarray(result.inner_effective_slope, dtype=float),
        inner_effective_slope_radius_min_pixels=np.asarray(result.inner_effective_slope_radius_min_pixels, dtype=float),
        inner_effective_slope_radius_max_pixels=np.asarray(result.inner_effective_slope_radius_max_pixels, dtype=float),
        inner_effective_slope_radius_min_re=np.asarray(result.inner_effective_slope_radius_min_re, dtype=float),
        inner_effective_slope_radius_max_re=np.asarray(result.inner_effective_slope_radius_max_re, dtype=float),
        inner_effective_slope_radius_min_arcsec=np.asarray(result.inner_effective_slope_radius_min_arcsec, dtype=float),
        inner_effective_slope_radius_max_arcsec=np.asarray(result.inner_effective_slope_radius_max_arcsec, dtype=float),
        radius_kappa_pixels=np.asarray(result.radius_kappa_pixels, dtype=float),
        radius_arcsec=np.asarray(result.radius_arcsec, dtype=float),
        radius_re_matrix=np.asarray(result.radius_re_matrix, dtype=float),
        profile_matrix=np.asarray(result.profile_matrix, dtype=float),
        slope_raw_matrix=np.asarray(result.slope_raw_matrix, dtype=float),
        slope_resolved_matrix=np.asarray(result.slope_resolved_matrix, dtype=float),
        analysis_status=np.asarray(str(result.status)),
        min_group_size_for_band=np.asarray(int(result.min_group_size_for_band), dtype=np.int64),
        classification_metric=np.asarray("pre_psf_peak_ratio"),
        classification_domain=np.asarray(CENTRAL_IMAGE_CLASSIFICATION_DOMAIN),
        peak_ratio_threshold=np.asarray(float(peak_ratio_threshold), dtype=float),
        aperture_radius_arcsec=np.asarray(float(aperture_radius_arcsec), dtype=float),
        exclude_arc_mask=np.asarray(bool(exclude_arc_mask), dtype=bool),
        post_psf_diagnostic=np.asarray(bool(post_psf_diagnostic), dtype=bool),
        profile_resolution_floor_kappa_pixels=np.asarray(float(result.profile_resolution_floor_kappa_pixels), dtype=float),
        local_slope_window_bins=np.asarray(int(result.local_slope_window_bins), dtype=np.int64),
        classification_center_semantics=np.asarray("observation_center"),
        classification_ratio_semantics=np.asarray(
            "central non-arc pre-PSF source-only peak / brightest positive pre-PSF source-only pixel on canonical arc mask"
        ),
        post_psf_ratio_semantics=np.asarray(
            "same fixed central non-arc aperture and canonical arc reference evaluated after PSF convolution; diagnostic only"
        ),
        measurement_center_y_pix=np.asarray(float(center[0]), dtype=float),
        measurement_center_x_pix=np.asarray(float(center[1]), dtype=float),
        profile_center_semantics=np.asarray("per_sample_kappa_peak_center"),
        profile_geometry_semantics=np.asarray("per_sample_free_epl_q_pa_about_kappa_peak_area_preserving_ellipse"),
        profile_resolution_semantics=np.asarray(
            "two-kappa-pixel spatial floor on the native convergence grid; converted to arcsec by the convergence pixel scale"
        ),
        radial_grid_semantics=np.asarray(
            "common native angular grid in arcsec with one-kappa-pixel spacing, limited to the intersection of valid profile supports"
        ),
        central_aperture_semantics=np.asarray(
            "mean finite kappa within a circular aperture centred on the per-sample kappa peak; radius equals the profile-resolution floor in kappa pixels"
        ),
        raw_local_slope_semantics=np.asarray(
            "three-bin local log-linear slope of the reconstructed kappa profile; may include sub-resolution bins"
        ),
        resolved_local_slope_semantics=np.asarray(
            "three-bin local log-linear slope whose complete stencil lies outside the kappa-profile resolution floor"
        ),
        inner_effective_slope_semantics=np.asarray(
            "log-linear slope through the first three kappa-profile bins; finite-baseline diagnostic, not a resolved local derivative"
        ),
    )


def _central_image_crop(
    image: np.ndarray,
    center_yx: Tuple[float, float],
    *,
    half_width_pixels: int = 14,
) -> Tuple[np.ndarray, Tuple[float, float]]:
    image = np.asarray(image, dtype=float)
    cy, cx = map(float, center_yx)
    half = max(1, int(half_width_pixels))
    y0 = max(0, int(math.floor(cy)) - half)
    y1 = min(image.shape[0], int(math.floor(cy)) + half + 1)
    x0 = max(0, int(math.floor(cx)) - half)
    x1 = min(image.shape[1], int(math.floor(cx)) + half + 1)
    return image[y0:y1, x0:x1], (cy - y0, cx - x0)


def _central_image_column_statistics(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("central-image profile matrix must be 2-D")
    p16 = np.full(matrix.shape[1], np.nan, dtype=float)
    p50 = np.full(matrix.shape[1], np.nan, dtype=float)
    p84 = np.full(matrix.shape[1], np.nan, dtype=float)
    mean = np.full(matrix.shape[1], np.nan, dtype=float)
    for column in range(matrix.shape[1]):
        values = matrix[:, column]
        values = values[np.isfinite(values)]
        if values.size:
            p16[column], p50[column], p84[column] = np.percentile(values, [16.0, 50.0, 84.0])
            mean[column] = float(np.mean(values))
    return p16, p50, p84, mean


@publication_context
def _plot_central_image_structure(
    path: Path,
    result: CentralImageAnalysisResult,
    source_only_pre_psf,
    source_only_post_psf,
    *,
    measurement_center_yx: Optional[Tuple[float, float]],
    peak_ratio_threshold: float,
) -> None:
    """Render intrinsic central-image phenotype, PSF appearance, and inner mass structure."""
    fig = plt.figure(figsize=(18.0, 15.0))
    outer = GridSpec(3, 3, figure=fig, hspace=0.36, wspace=0.30)
    ax_pre_bright = fig.add_subplot(outer[0, 0])
    ax_pre_faint = fig.add_subplot(outer[0, 1])
    ax_metric = fig.add_subplot(outer[0, 2])
    ax_post_bright = fig.add_subplot(outer[1, 0])
    ax_post_faint = fig.add_subplot(outer[1, 1])
    ax_pre_post = fig.add_subplot(outer[1, 2])
    ax_profile = fig.add_subplot(outer[2, 0])
    ax_slope = fig.add_subplot(outer[2, 1])
    ax_relation = fig.add_subplot(outer[2, 2])

    counts = _central_image_group_counts(result)
    pre_array = None if source_only_pre_psf is None else np.asarray(source_only_pre_psf)
    post_array = None if source_only_post_psf is None else np.asarray(source_only_post_psf)
    center_available = measurement_center_yx is not None
    threshold = float(peak_ratio_threshold)
    symlog_linthresh = max(threshold * 1.0e-3, 1.0e-8)
    group_specs = (
        (CENTRAL_IMAGE_BRIGHT, result.bright_mask, "central-image bright", "C0"),
        (CENTRAL_IMAGE_FAINT, result.faint_mask, "central-image faint", "C1"),
    )

    finite_radii = result.source_aperture_radius_pixels[
        result.classification_valid & np.isfinite(result.source_aperture_radius_pixels)
    ]
    display_half_width = 18
    if finite_radii.size:
        display_half_width = max(display_half_width, int(math.ceil(float(np.max(finite_radii)))) + 8)

    def render_group_means(array, axes, *, domain_label: str) -> None:
        crops: Dict[str, Tuple[np.ndarray, Tuple[float, float], float]] = {}
        if array is not None and center_available:
            for key, mask, _label, _color in group_specs:
                rows = np.flatnonzero(mask)
                if rows.size == 0:
                    continue
                global_indices = result.sample_indices[rows]
                maps = np.stack([_display2d(array[int(i)]) for i in global_indices], axis=0)
                mean_map = np.nanmean(maps, axis=0)
                crop, local_center = _central_image_crop(
                    mean_map, measurement_center_yx, half_width_pixels=display_half_width
                )
                radii = result.source_aperture_radius_pixels[rows]
                radii = radii[np.isfinite(radii)]
                radius_pixels = float(np.median(radii)) if radii.size else np.nan
                crops[key] = (crop, local_center, radius_pixels)
        style_payload = [value[0] for value in crops.values()]
        shared_style = semantic_panel_style(np.stack(style_payload), "source") if style_payload else None
        for (key, mask, label, _color), ax in zip(group_specs, axes):
            n_group = int(np.count_nonzero(mask))
            if key not in crops or shared_style is None:
                ax.axis("off")
                ax.text(0.5, 0.5, ("No reviewed primary reconstructions in this category" if n_group == 0 else f"{domain_label} maps or centre unavailable"), ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{domain_label} {label} (N={n_group})")
                continue
            crop, local_center, radius_pixels = crops[key]
            im = imshow_tensor(ax, crop, cmap=shared_style.cmap, norm=shared_style.norm)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            if np.isfinite(radius_pixels):
                ax.add_patch(Circle(
                    (float(local_center[1]), float(local_center[0])), radius=float(radius_pixels),
                    fill=False, edgecolor="white", linestyle="--", linewidth=1.2,
                ))
            ax.scatter([float(local_center[1])], [float(local_center[0])], marker="+", s=60, linewidths=1.2)
            ax.set_title(f"{domain_label} {label}: mean (N={n_group})")
            ax.set_xlabel("x [central crop pixel]")
            ax.set_ylabel("y [central crop pixel]")

    # Phenotype is always defined in the intrinsic pre-PSF domain.  The second
    # row deliberately reuses those same groups after PSF convolution.
    render_group_means(pre_array, (ax_pre_bright, ax_pre_faint), domain_label="Pre-PSF")
    render_group_means(post_array, (ax_post_bright, ax_post_faint), domain_label="Post-PSF")

    valid_metric = np.flatnonzero(result.classification_valid & np.isfinite(result.pre_psf_peak_ratio))
    if valid_metric.size:
        order = valid_metric[np.argsort(result.pre_psf_peak_ratio[valid_metric])]
        rank = {int(idx): position for position, idx in enumerate(order)}
        for _key, mask, label, color in group_specs:
            selected = np.asarray([idx for idx in order if mask[int(idx)]], dtype=int)
            if selected.size:
                positions = np.asarray([rank[int(idx)] for idx in selected], dtype=float)
                ax_metric.scatter(positions, result.pre_psf_peak_ratio[selected], label=label, color=color, s=32)
        ax_metric.axhline(threshold, linestyle="--", linewidth=1.2, label=rf"$C_{{\rm peak}}^{{\rm pre}}={threshold:g}$")
        values = result.pre_psf_peak_ratio[order]
        if np.all(values > 0.0):
            ax_metric.set_yscale("log")
        else:
            ax_metric.set_yscale("symlog", linthresh=symlog_linthresh)
            ax_metric.set_ylim(bottom=0.0)
        ax_metric.set_xlim(-0.7, max(0.7, float(order.size) - 0.3))
        ax_metric.set_xlabel(r"reviewed-primary samples sorted by $C_{\rm peak}^{\rm pre}$")
        ax_metric.set_ylabel(r"$C_{\rm peak}^{\rm pre}$")
        ax_metric.grid(alpha=0.2)
        ax_metric.legend(fontsize=8)
    else:
        ax_metric.axis("off")
        ax_metric.text(0.5, 0.5, "Pre-PSF central-image classification unavailable", ha="center", va="center", transform=ax_metric.transAxes)
    invalid_count = int(result.sample_indices.size - counts["classified"])
    ax_metric.set_title(f"Intrinsic central-image strength\nbright={counts['bright']}, faint={counts['faint']}, invalid={invalid_count}")

    pre_post_valid = (
        result.classification_valid & result.post_psf_valid
        & np.isfinite(result.pre_psf_peak_ratio) & np.isfinite(result.post_psf_peak_ratio)
    )
    if np.any(pre_post_valid):
        for _key, mask, label, color in group_specs:
            selected = pre_post_valid & mask
            if np.any(selected):
                ax_pre_post.scatter(result.pre_psf_peak_ratio[selected], result.post_psf_peak_ratio[selected], label=label, color=color, s=34, alpha=0.85)
        finite = np.concatenate([result.pre_psf_peak_ratio[pre_post_valid], result.post_psf_peak_ratio[pre_post_valid]])
        finite = finite[np.isfinite(finite) & (finite > 0.0)]
        if finite.size:
            lo, hi = float(np.min(finite)), float(np.max(finite))
            if hi > lo:
                ax_pre_post.plot([lo, hi], [lo, hi], linestyle=":", linewidth=1.0, label="pre = post")
            ax_pre_post.set_xscale("log")
            ax_pre_post.set_yscale("log")
        ax_pre_post.axvline(threshold, linestyle="--", linewidth=1.0)
        ax_pre_post.axhline(threshold, linestyle="--", linewidth=1.0, alpha=0.6)
        ax_pre_post.set_xlabel(r"$C_{\rm peak}^{\rm pre}$")
        ax_pre_post.set_ylabel(r"$C_{\rm peak}^{\rm post}$")
        ax_pre_post.grid(alpha=0.2)
        ax_pre_post.legend(fontsize=8)
    else:
        ax_pre_post.axis("off")
        ax_pre_post.text(0.5, 0.5, "Post-PSF diagnostic unavailable", ha="center", va="center", transform=ax_pre_post.transAxes)
    ax_pre_post.set_title(f"PSF effect on central-image strength (N={int(np.count_nonzero(pre_post_valid))})")

    radius_arcsec = np.asarray(result.radius_arcsec, dtype=float)

    def group_matrix(matrix: np.ndarray, mask: np.ndarray) -> np.ndarray:
        selected = matrix[mask] if matrix.ndim == 2 and matrix.shape[0] == mask.size else np.empty((0, radius_arcsec.size))
        if selected.size:
            selected = selected[np.any(np.isfinite(selected), axis=1)]
        return selected

    def _clipped_series(
        x: np.ndarray,
        ys: Sequence[np.ndarray],
        *,
        lo: Optional[float] = None,
        hi: Optional[float] = None,
    ) -> Tuple[np.ndarray, ...]:
        """Clip finite curves to an interval and interpolate exact boundaries."""
        x = np.asarray(x, dtype=float)
        arrays = [np.asarray(y, dtype=float) for y in ys]
        good = np.isfinite(x)
        for arr in arrays:
            good &= np.isfinite(arr)
        if np.count_nonzero(good) < 2:
            return tuple([np.asarray([], dtype=float)] * (len(arrays) + 1))
        xf = x[good]
        yf = [arr[good] for arr in arrays]
        order = np.argsort(xf)
        xf = xf[order]
        yf = [arr[order] for arr in yf]
        lower = float(xf[0]) if lo is None else max(float(lo), float(xf[0]))
        upper = float(xf[-1]) if hi is None else min(float(hi), float(xf[-1]))
        if upper < lower:
            return tuple([np.asarray([], dtype=float)] * (len(arrays) + 1))
        keep = (xf >= lower) & (xf <= upper)
        xout = xf[keep]
        yout = [arr[keep] for arr in yf]
        for boundary, prepend in ((lower, True), (upper, False)):
            if boundary <= xf[0] or boundary >= xf[-1] or np.any(np.isclose(xout, boundary)):
                continue
            values = [float(np.interp(boundary, xf, arr)) for arr in yf]
            if prepend:
                xout = np.insert(xout, 0, boundary)
                yout = [np.insert(arr, 0, value) for arr, value in zip(yout, values)]
            else:
                xout = np.append(xout, boundary)
                yout = [np.append(arr, value) for arr, value in zip(yout, values)]
        order = np.argsort(xout)
        return (xout[order], *[arr[order] for arr in yout])

    def plot_positive_profile(mask: np.ndarray, *, label: str, color: str) -> int:
        selected = group_matrix(result.profile_matrix, mask)
        n_group = int(selected.shape[0])
        if n_group == 0 or radius_arcsec.size == 0:
            return 0
        selected = np.where(selected > 0.0, selected, np.nan)
        p16, median, p84, _unused_mean = _central_image_column_statistics(selected)
        band = np.isfinite(p16) & np.isfinite(p84) & (p16 > 0.0) & (p84 > 0.0)
        line = np.isfinite(median) & (median > 0.0)
        if n_group >= int(result.min_group_size_for_band) and np.any(band):
            ax_profile.fill_between(radius_arcsec, p16, p84, where=band, color=color, alpha=0.14)
        ax_profile.plot(radius_arcsec[line], median[line], color=color, linewidth=2.2, label=f"{label} median (N={n_group})")
        return n_group

    bright_profile_mask = result.bright_profile_mask
    faint_profile_mask = result.faint_profile_mask
    n_bright_profile = plot_positive_profile(bright_profile_mask, label="central-image bright", color="C0")
    n_faint_profile = plot_positive_profile(faint_profile_mask, label="central-image faint", color="C1")
    profile_floor_arcsec = float(result.profile_resolution_floor_arcsec)
    if np.isfinite(profile_floor_arcsec):
        ax_profile.axvspan(0.0, profile_floor_arcsec, alpha=0.08, label=f"θ < {result.profile_resolution_floor_kappa_pixels:g} κ pixels")
    if radius_arcsec.size:
        ax_profile.set_xlim(0.0, float(np.nanmax(radius_arcsec)))
    ax_profile.set_yscale("log")
    ax_profile.set_xlabel(r"$\theta$ [arcsec]")
    ax_profile.set_ylabel(r"$\kappa$")
    ax_profile.set_title("Elliptical inner κ profile")
    ax_profile.grid(alpha=0.2)
    if n_bright_profile or n_faint_profile:
        ax_profile.legend(fontsize=8)
    else:
        ax_profile.text(0.5, 0.5, "Inner κ profiles unavailable", ha="center", va="center", transform=ax_profile.transAxes)

    def plot_slope_group(mask: np.ndarray, *, label: str, color: str) -> int:
        raw = group_matrix(result.slope_raw_matrix, mask)
        resolved = group_matrix(result.slope_resolved_matrix, mask)
        n_group = int(max(raw.shape[0], resolved.shape[0]))
        if n_group == 0 or radius_arcsec.size == 0:
            return 0
        raw16, raw_median, raw84, _unused_mean = _central_image_column_statistics(raw)
        res16, res_median, res84, _unused_mean = _central_image_column_statistics(resolved)
        raw_line = np.isfinite(raw_median)
        if np.any(raw_line):
            # Keep the historical confidence styling: one continuous raw
            # reconstruction trend underlies the resolved-profile emphasis.
            ax_slope.plot(
                radius_arcsec[raw_line], raw_median[raw_line], color=color,
                linewidth=1.45, alpha=0.28,
            )

        resolved_indices = np.flatnonzero(np.isfinite(res_median))
        first_resolved_arcsec = (
            float(radius_arcsec[int(resolved_indices[0])]) if resolved_indices.size else np.nan
        )

        if n_group >= int(result.min_group_size_for_band):
            if np.isfinite(profile_floor_arcsec):
                sub = _clipped_series(radius_arcsec, (raw16, raw84), hi=profile_floor_arcsec)
                if sub[0].size >= 2:
                    ax_slope.fill_between(sub[0], sub[1], sub[2], color=color, alpha=0.055)
                trans_hi = first_resolved_arcsec if np.isfinite(first_resolved_arcsec) else None
                trans = _clipped_series(
                    radius_arcsec, (raw16, raw84), lo=profile_floor_arcsec, hi=trans_hi
                )
                if trans[0].size >= 2:
                    ax_slope.fill_between(trans[0], trans[1], trans[2], color=color, alpha=0.09)
            resolved_band = np.isfinite(res16) & np.isfinite(res84)
            if np.any(resolved_band):
                ax_slope.fill_between(
                    radius_arcsec, res16, res84, where=resolved_band, color=color, alpha=0.14
                )

        if np.isfinite(profile_floor_arcsec):
            sub_line = _clipped_series(radius_arcsec, (raw_median,), hi=profile_floor_arcsec)
            if sub_line[0].size >= 2:
                ax_slope.plot(
                    sub_line[0], sub_line[1], color=color, linewidth=1.85,
                    linestyle="--", alpha=0.88,
                )
            transition_hi = first_resolved_arcsec if np.isfinite(first_resolved_arcsec) else None
            transition = _clipped_series(
                radius_arcsec, (raw_median,), lo=profile_floor_arcsec, hi=transition_hi
            )
            if transition[0].size >= 2:
                ax_slope.plot(
                    transition[0], transition[1], color=color, linewidth=1.9, alpha=0.55
                )
        if resolved_indices.size:
            ax_slope.plot(
                radius_arcsec[resolved_indices], res_median[resolved_indices], color=color,
                linewidth=2.2, label=f"{label} median (N={n_group})",
            )
        elif np.any(raw_line):
            ax_slope.plot([], [], color=color, linewidth=2.2, label=f"{label} median (N={n_group})")
        return n_group

    n_bright_slope = plot_slope_group(bright_profile_mask, label="central-image bright", color="C0")
    n_faint_slope = plot_slope_group(faint_profile_mask, label="central-image faint", color="C1")
    if np.isfinite(profile_floor_arcsec):
        ax_slope.axvspan(0.0, profile_floor_arcsec, alpha=0.08, label=f"θ < {result.profile_resolution_floor_kappa_pixels:g} κ pixels")
    if radius_arcsec.size:
        ax_slope.set_xlim(0.0, float(np.nanmax(radius_arcsec)))
    ax_slope.set_xlabel(r"$\theta$ [arcsec]")
    ax_slope.set_ylabel(r"$t_{\rm eff}(\theta)$")
    ax_slope.set_title("Inner logarithmic slope")
    ax_slope.grid(alpha=0.2)
    if n_bright_slope or n_faint_slope:
        ax_slope.legend(fontsize=8)
    else:
        ax_slope.text(0.5, 0.5, "Inner local slopes unavailable", ha="center", va="center", transform=ax_slope.transAxes)

    relation_valid = (
        result.classification_valid & result.central_aperture_valid
        & np.isfinite(result.pre_psf_peak_ratio) & np.isfinite(result.central_aperture_mean_kappa)
    )
    n_relation = int(np.count_nonzero(relation_valid))
    if n_relation:
        for _key, mask, label, color in group_specs:
            selected = relation_valid & mask
            if np.any(selected):
                ax_relation.scatter(result.pre_psf_peak_ratio[selected], result.central_aperture_mean_kappa[selected], label=label, color=color, s=34, alpha=0.85)
        ax_relation.axvline(threshold, linestyle="--", linewidth=1.2)
        ratios = result.pre_psf_peak_ratio[relation_valid]
        if np.all(ratios > 0.0):
            ax_relation.set_xscale("log")
        else:
            ax_relation.set_xscale("symlog", linthresh=symlog_linthresh)
            ax_relation.set_xlim(left=0.0)
        aperture_pixels = float(result.profile_resolution_floor_kappa_pixels)
        ax_relation.set_xlabel(r"$C_{\rm peak}^{\rm pre}$")
        ax_relation.set_ylabel(rf"$\bar{{\kappa}}_{{\rm cen}}(<{aperture_pixels:g}~\kappa{{\rm\ pixels}})$")
        ax_relation.grid(alpha=0.2)
        ax_relation.legend(fontsize=8)
    else:
        ax_relation.axis("off")
        ax_relation.text(0.5, 0.5, "Central-image / central-convergence relation unavailable", ha="center", va="center", transform=ax_relation.transAxes)
    ax_relation.set_title(f"Intrinsic central-image strength vs central convergence (N={n_relation})")

    fig.suptitle("Central-image structure — reviewed primary ER group", fontsize=13)
    fig.savefig(Path(path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _overlay_lensing_topology(
    *,
    source_ax,
    source,
    kappa_ax,
    kappa,
    critical_curve: Optional[CriticalCurveResult],
    source_center_x_arcsec: float = 0.0,
    source_center_y_arcsec: float = 0.0,
    source_pixel_scale: Optional[float] = None,
    convergence_pixel_scale: Optional[float] = None,
    show_legend: bool = True,
) -> None:
    """Overlay the maintained tangential caustic / critical curve diagnostics.

    The source-plane coordinates may be offset from (0,0) when the source grid
    was deliberately shifted.  The convergence-plane critical curve remains in
    arcseconds relative to the convergence-grid center.
    """
    if critical_curve is None or not critical_curve.valid:
        return

    if critical_curve.caustic_xy_arcsec is not None and source_pixel_scale is not None:
        source_map = _map2d(source)
        caustic = np.asarray(critical_curve.caustic_xy_arcsec, dtype=float)
        sx = (caustic[:, 0] - float(source_center_x_arcsec)) / float(source_pixel_scale) + 0.5 * (source_map.shape[1] - 1)
        sy = (caustic[:, 1] - float(source_center_y_arcsec)) / float(source_pixel_scale) + 0.5 * (source_map.shape[0] - 1)
        source_ax.plot(sx, sy, linewidth=1.25, label="Tangential caustic")
        if show_legend:
            source_ax.legend(loc="lower right", fontsize=6.3, framealpha=0.8)

    if critical_curve.critical_curve_xy_arcsec is not None and convergence_pixel_scale is not None:
        kappa_map = _map2d(kappa)
        curve = np.asarray(critical_curve.critical_curve_xy_arcsec, dtype=float)
        kx = curve[:, 0] / float(convergence_pixel_scale) + 0.5 * (kappa_map.shape[1] - 1)
        ky = curve[:, 1] / float(convergence_pixel_scale) + 0.5 * (kappa_map.shape[0] - 1)
        kappa_ax.plot(kx, ky, linewidth=1.25, label="Tangential critical curve")
        if show_legend:
            kappa_ax.legend(loc="lower right", fontsize=6.3, framealpha=0.8)


def balanced_latent_medoid(
    fields: Mapping[str, np.ndarray],
    selected_indices: Sequence[int],
    *,
    relative_tolerance: float = 1.0e-10,
) -> Dict[str, Any]:
    """Return a scale-balanced medoid over whichever latent fields vary.

    Identical/frozen fields are inactive regardless of their semantic name.
    Partially duplicated samples retain zero pairwise distance and remain
    separate ensemble members.
    """
    indices = np.asarray(list(selected_indices), dtype=int)
    if indices.size == 0:
        return {"representative_index": None, "scores": {}, "active_fields": [], "tie": False}
    if indices.size == 1:
        return {"representative_index": int(indices[0]), "scores": {int(indices[0]): 0.0}, "active_fields": [], "tie": False}
    n = int(indices.size)
    combined = np.zeros((n, n), dtype=float)
    active: List[str] = []
    scales: Dict[str, float] = {}
    for name, values in fields.items():
        arr = np.asarray(values, dtype=float)[indices]
        flat = np.nan_to_num(arr.reshape(n, -1), nan=0.0, posinf=0.0, neginf=0.0)
        diff = flat[:, None, :] - flat[None, :, :]
        distances = np.sqrt(np.sum(diff * diff, axis=-1))
        amp = max(1.0, float(np.max(np.abs(flat)))) * math.sqrt(max(1, flat.shape[1]))
        eps = float(relative_tolerance) * amp
        max_distance = float(np.max(distances))
        if not np.isfinite(max_distance) or max_distance <= eps:
            continue
        positive = distances[np.triu_indices(n, 1)]
        positive = positive[positive > eps]
        if positive.size == 0:
            continue
        scale = float(np.median(positive))
        if not np.isfinite(scale) or scale <= 0.0:
            continue
        combined += distances / scale
        active.append(str(name)); scales[str(name)] = scale
    if active:
        combined /= float(len(active))
    scores_array = np.sum(combined, axis=1)
    min_score = float(np.min(scores_array))
    ties = np.flatnonzero(np.isclose(scores_array, min_score, rtol=1.0e-12, atol=1.0e-12))
    chosen_local = int(ties[0])  # selected_indices are canonical run/sample order
    scores = {int(index): float(score) for index, score in zip(indices, scores_array)}
    return {
        "representative_index": int(indices[chosen_local]),
        "scores": scores,
        "active_fields": active,
        "field_scales": scales,
        "tie": bool(ties.size > 1),
    }


def _read_or_create_selection(path: Path) -> Dict[str, Any]:
    if not path.exists():
        payload = {"schema_version": 1, "include": {}, "exclude": {}}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        return payload
    payload = yaml.safe_load(path.read_text()) or {}
    if not isinstance(payload, Mapping) or int(payload.get("schema_version", 1)) != 1:
        raise ValueError(f"Invalid production selection file: {path}")
    for key in ("include", "exclude"):
        value = payload.get(key, {}) or {}
        if not isinstance(value, Mapping):
            raise ValueError(f"selection.{key} must be a mapping in {path}")
    return {"schema_version": 1, "include": dict(payload.get("include", {}) or {}), "exclude": dict(payload.get("exclude", {}) or {})}


def production_review_defaults() -> Dict[str, Any]:
    """Return the canonical editable production-review defaults.

    The production notebook imports this only as a source of documented default
    values.  Notebook variables remain authoritative for a rebuild and are then
    persisted to ``selection.yaml`` / ``review.yaml`` for reproducibility.
    """
    return {
        "selection": {
            "schema_version": 1,
            "include": {},
            "exclude": {},
        },
        "review": {
            "schema_version": 1,
            "representative_sample": None,
            "representative_reason": "",
            "er_gap_iqr_override": None,
            "minimum_mode_size_override": None,
            "reviewed_primary_er": {
                "mode": "automatic_mode",
                "min_arcsec": None,
                "max_arcsec": None,
                "auto_local_fraction": 0.25,
                "auto_mad_scale": 1.5,
                "auto_min_fraction_of_representative": 0.05,
                "auto_max_fraction_of_representative": 0.15,
            },
            "reviewed_primary_include": [],
            "reviewed_primary_exclude": [],
        },
    }




def _read_or_create_review(path: Path) -> Dict[str, Any]:
    if not path.exists():
        payload = production_review_defaults()["review"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        return payload
    payload = yaml.safe_load(path.read_text()) or {}
    if not isinstance(payload, Mapping) or int(payload.get("schema_version", 1)) != 1:
        raise ValueError(f"Invalid production review file: {path}")
    representative = payload.get("representative_sample", None)
    if representative is not None and not isinstance(representative, str):
        raise ValueError(f"review.representative_sample must be a string or null in {path}")
    er_gap_override = payload.get("er_gap_iqr_override", None)
    if er_gap_override is not None:
        try:
            er_gap_override = float(er_gap_override)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"review.er_gap_iqr_override must be a non-negative number or null in {path}") from exc
        if not np.isfinite(er_gap_override) or er_gap_override < 0.0:
            raise ValueError(f"review.er_gap_iqr_override must be a non-negative finite number or null in {path}")
    minimum_mode_size_override = payload.get("minimum_mode_size_override", None)
    if minimum_mode_size_override is not None:
        if isinstance(minimum_mode_size_override, bool):
            raise ValueError(f"review.minimum_mode_size_override must be an integer >= 2 or null in {path}")
        try:
            numeric_mode_size = float(minimum_mode_size_override)
            minimum_mode_size_override = int(numeric_mode_size)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"review.minimum_mode_size_override must be an integer >= 2 or null in {path}") from exc
        if (
            not np.isfinite(numeric_mode_size)
            or numeric_mode_size != float(minimum_mode_size_override)
            or minimum_mode_size_override < 2
        ):
            raise ValueError(f"review.minimum_mode_size_override must be an integer >= 2 or null in {path}")

    reviewed_primary_er = payload.get("reviewed_primary_er", None)
    if reviewed_primary_er is None:
        reviewed_primary_er = {}
    if not isinstance(reviewed_primary_er, Mapping):
        raise ValueError(f"review.reviewed_primary_er must be a mapping in {path}")
    reviewed_mode = str(reviewed_primary_er.get("mode", "automatic_mode") or "automatic_mode").strip().lower()
    allowed_reviewed_modes = {"automatic_mode", "auto_window", "explicit_window"}
    if reviewed_mode not in allowed_reviewed_modes:
        raise ValueError(
            "review.reviewed_primary_er.mode must be one of "
            f"{sorted(allowed_reviewed_modes)} in {path}"
        )

    def _optional_finite(key: str):
        value = reviewed_primary_er.get(key, None)
        if value is None:
            return None
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"review.reviewed_primary_er.{key} must be finite or null in {path}") from exc
        if not np.isfinite(value):
            raise ValueError(f"review.reviewed_primary_er.{key} must be finite or null in {path}")
        return value

    reviewed_min = _optional_finite("min_arcsec")
    reviewed_max = _optional_finite("max_arcsec")
    if reviewed_mode == "explicit_window":
        if reviewed_min is None or reviewed_max is None:
            raise ValueError(
                f"review.reviewed_primary_er explicit_window requires min_arcsec and max_arcsec in {path}"
            )
        if reviewed_min > reviewed_max:
            raise ValueError(
                f"review.reviewed_primary_er.min_arcsec must be <= max_arcsec in {path}"
            )

    def _positive_fraction(key: str, default: float, *, upper: Optional[float] = None) -> float:
        value = reviewed_primary_er.get(key, default)
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"review.reviewed_primary_er.{key} must be a positive finite number in {path}") from exc
        if not np.isfinite(value) or value <= 0.0 or (upper is not None and value > upper):
            suffix = f" and <= {upper:g}" if upper is not None else ""
            raise ValueError(
                f"review.reviewed_primary_er.{key} must be a positive finite number{suffix} in {path}"
            )
        return value

    auto_local_fraction = _positive_fraction("auto_local_fraction", 0.25, upper=1.0)
    auto_mad_scale = _positive_fraction("auto_mad_scale", 1.5)
    auto_min_fraction = _positive_fraction("auto_min_fraction_of_representative", 0.05)
    auto_max_fraction = _positive_fraction("auto_max_fraction_of_representative", 0.15)
    if auto_max_fraction < auto_min_fraction:
        raise ValueError(
            "review.reviewed_primary_er.auto_max_fraction_of_representative must be >= "
            f"auto_min_fraction_of_representative in {path}"
        )
    def _sample_id_list(key: str) -> list[str]:
        value = payload.get(key, []) or []
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ValueError(f"review.{key} must be a list of sample-id strings in {path}")
        out = []
        seen = set()
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"review.{key} entries must be non-empty strings in {path}")
            sample_id = item.strip()
            if sample_id in seen:
                raise ValueError(f"review.{key} contains duplicate sample id {sample_id!r} in {path}")
            seen.add(sample_id)
            out.append(sample_id)
        return out

    reviewed_primary_include = _sample_id_list("reviewed_primary_include")
    reviewed_primary_exclude = _sample_id_list("reviewed_primary_exclude")
    overlap = sorted(set(reviewed_primary_include) & set(reviewed_primary_exclude))
    if overlap:
        raise ValueError(
            "reviewed_primary_include and reviewed_primary_exclude overlap in "
            f"{path}: {overlap}"
        )

    return {
        "schema_version": 1,
        "representative_sample": representative,
        "representative_reason": str(payload.get("representative_reason", "") or "").strip(),
        "er_gap_iqr_override": er_gap_override,
        "minimum_mode_size_override": minimum_mode_size_override,
        "reviewed_primary_er": {
            "mode": reviewed_mode,
            "min_arcsec": reviewed_min,
            "max_arcsec": reviewed_max,
            "auto_local_fraction": auto_local_fraction,
            "auto_mad_scale": auto_mad_scale,
            "auto_min_fraction_of_representative": auto_min_fraction,
            "auto_max_fraction_of_representative": auto_max_fraction,
        },
        "reviewed_primary_include": reviewed_primary_include,
        "reviewed_primary_exclude": reviewed_primary_exclude,
    }


def _reviewed_primary_er_selection(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_mask: np.ndarray,
    representative_index: Optional[int],
    automatic_primary_mask: np.ndarray,
    review: Mapping[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resolve the literature/QC ER neighbourhood around the representative.

    Automatic ER modes remain a structural description of the full ensemble.
    This reviewed selection is deliberately separate: it can isolate the ER
    neighbourhood judged physically relevant even when that neighbourhood is a
    minority or lies inside a broad, continuous automatic mode.
    """
    candidate = np.asarray(candidate_mask, dtype=bool)
    automatic = np.asarray(automatic_primary_mask, dtype=bool)
    if candidate.shape != automatic.shape:
        raise ValueError("candidate and automatic primary masks must have identical shape")
    cfg = dict(review.get("reviewed_primary_er", {}) or {})
    mode = str(cfg.get("mode", "automatic_mode") or "automatic_mode").strip().lower()
    metadata: Dict[str, Any] = {
        "mode": mode,
        "selection_source": "automatic_mode",
        "min_arcsec": None,
        "max_arcsec": None,
        "representative_er_arcsec": None,
        "auto_local_fraction": float(cfg.get("auto_local_fraction", 0.25)),
        "auto_mad_scale": float(cfg.get("auto_mad_scale", 1.5)),
        "auto_min_fraction_of_representative": float(cfg.get("auto_min_fraction_of_representative", 0.05)),
        "auto_max_fraction_of_representative": float(cfg.get("auto_max_fraction_of_representative", 0.15)),
        "auto_local_count": None,
        "auto_local_mad_arcsec": None,
        "auto_half_width_arcsec": None,
    }
    if representative_index is None or mode == "automatic_mode":
        return automatic.copy(), metadata

    representative_index = int(representative_index)
    if representative_index < 0 or representative_index >= len(rows):
        raise IndexError("representative index is outside the production sample table")
    er = np.asarray([row.get("einstein_radius_arcsec", np.nan) for row in rows], dtype=float)
    rep_er = float(er[representative_index])
    if not np.isfinite(rep_er):
        raise ValueError("reviewed primary ER window requires a finite representative Einstein radius")
    metadata["representative_er_arcsec"] = rep_er

    if mode == "explicit_window":
        lower = float(cfg["min_arcsec"])
        upper = float(cfg["max_arcsec"])
        if rep_er < lower - 1.0e-12 or rep_er > upper + 1.0e-12:
            raise ValueError(
                "reviewed_primary_er explicit window must contain the representative: "
                f"R_E,rep={rep_er:.6g}, window=[{lower:.6g}, {upper:.6g}] arcsec"
            )
        metadata["selection_source"] = "explicit_window"
    elif mode == "auto_window":
        finite_indices = np.flatnonzero(candidate & np.isfinite(er))
        if finite_indices.size == 0:
            return automatic.copy(), metadata
        local_fraction = float(metadata["auto_local_fraction"])
        local_count = max(3, int(math.ceil(local_fraction * finite_indices.size)))
        local_count = min(local_count, int(finite_indices.size))
        distances = np.abs(er[finite_indices] - rep_er)
        order = np.lexsort((finite_indices, distances))
        local_values = er[finite_indices[order[:local_count]]]
        local_median = float(np.median(local_values))
        raw_mad = float(np.median(np.abs(local_values - local_median)))
        robust_sigma = 1.4826 * raw_mad
        min_half_width = float(metadata["auto_min_fraction_of_representative"]) * abs(rep_er)
        max_half_width = float(metadata["auto_max_fraction_of_representative"]) * abs(rep_er)
        half_width = max(float(metadata["auto_mad_scale"]) * robust_sigma, min_half_width)
        half_width = min(half_width, max_half_width)
        lower = rep_er - half_width
        upper = rep_er + half_width
        metadata.update({
            "selection_source": "auto_local_mad_window",
            "auto_local_count": int(local_count),
            "auto_local_mad_arcsec": raw_mad,
            "auto_half_width_arcsec": float(half_width),
        })
    else:
        raise ValueError(f"Unsupported reviewed_primary_er mode {mode!r}")

    selected = candidate & np.isfinite(er) & (er >= lower) & (er <= upper)
    if candidate[representative_index]:
        selected[representative_index] = True
    metadata["min_arcsec"] = float(lower)
    metadata["max_arcsec"] = float(upper)
    return selected, metadata

def _apply_reviewed_primary_membership_overrides(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_mask: np.ndarray,
    representative_index: Optional[int],
    base_primary_mask: np.ndarray,
    review: Mapping[str, Any],
    metadata: Mapping[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply notebook-friendly include/exclude lists to the reviewed primary group.

    These lists alter only final primary-group membership.  They do not change
    hard validity, force include/exclude QC decisions, or the preserved
    automatic ER grouping.  Once any membership edit is present, the edited
    primary group is locked and the remainder is reclustered by the normal
    reviewed-grouping backend.
    """
    candidate = np.asarray(candidate_mask, dtype=bool)
    base_primary = np.asarray(base_primary_mask, dtype=bool)
    if candidate.shape != base_primary.shape or candidate.shape != (len(rows),):
        raise ValueError("candidate/base-primary mask shape does not match production rows")
    if np.any(base_primary & ~candidate):
        raise ValueError("base reviewed-primary mask must be a subset of mode candidates")

    include = [str(value).strip() for value in (review.get("reviewed_primary_include", []) or [])]
    exclude = [str(value).strip() for value in (review.get("reviewed_primary_exclude", []) or [])]
    if len(include) != len(set(include)):
        raise ValueError("reviewed_primary_include contains duplicate sample ids")
    if len(exclude) != len(set(exclude)):
        raise ValueError("reviewed_primary_exclude contains duplicate sample ids")
    overlap = sorted(set(include) & set(exclude))
    if overlap:
        raise ValueError(
            "reviewed_primary_include and reviewed_primary_exclude must be disjoint; "
            f"overlap={overlap}"
        )

    by_id: Dict[str, int] = {}
    for index, row in enumerate(rows):
        sample_id = str(row.get("sample_id", ""))
        if not sample_id:
            raise ValueError(f"production row {index} has no sample_id")
        if sample_id in by_id:
            raise ValueError(f"duplicate production sample_id {sample_id!r}")
        by_id[sample_id] = index

    unknown = sorted((set(include) | set(exclude)) - set(by_id))
    if unknown:
        raise ValueError(f"Unknown reviewed-primary sample ids: {unknown}")

    final = base_primary.copy()
    for sample_id in include:
        index = by_id[sample_id]
        if not bool(candidate[index]):
            raise ValueError(
                f"Cannot primary-include {sample_id!r}: sample is not a hard-valid, non-force-excluded ER candidate"
            )
        final[index] = True
    for sample_id in exclude:
        index = by_id[sample_id]
        if not bool(candidate[index]):
            raise ValueError(
                f"Cannot primary-exclude {sample_id!r}: sample is not a hard-valid, non-force-excluded ER candidate"
            )
        if representative_index is not None and int(index) == int(representative_index):
            raise ValueError("The final representative cannot be listed in reviewed_primary_exclude")
        final[index] = False

    if representative_index is not None and bool(candidate[int(representative_index)]):
        if not bool(final[int(representative_index)]):
            raise ValueError("Reviewed-primary membership edits removed the final representative")
    if (include or exclude) and not np.any(final):
        raise ValueError("Reviewed-primary membership edits produced an empty primary group")

    meta = dict(metadata or {})
    base_source = str(meta.get("selection_source", "automatic_mode") or "automatic_mode")
    meta.update({
        "base_selection_source": base_source,
        "base_primary_count": int(np.sum(base_primary)),
        "membership_override_applied": bool(include or exclude),
        "manual_include": list(include),
        "manual_exclude": list(exclude),
        "manual_include_count": int(len(include)),
        "manual_exclude_count": int(len(exclude)),
    })
    if include or exclude:
        meta["selection_source"] = "manual_membership_override"
    return final, meta


def _decision_reason(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("reason", "")).strip()
    if value is None:
        return ""
    return str(value).strip()


def _resolve_selection(candidate_rows: Sequence[Mapping[str, Any]], selection: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    include = dict(selection.get("include", {}) or {})
    exclude = dict(selection.get("exclude", {}) or {})
    known = {str(row["sample_id"]) for row in candidate_rows}
    unknown = (set(include) | set(exclude)) - known
    if unknown:
        raise ValueError(f"production/selection.yaml references unknown samples: {sorted(unknown)}")
    overlap = set(include) & set(exclude)
    if overlap:
        raise ValueError(f"Samples cannot be both manually included and excluded: {sorted(overlap)}")
    effective = np.zeros(len(candidate_rows), dtype=bool)
    rows: List[Dict[str, Any]] = []
    hard_invalid_reasons = {"nonfinite_einstein_radius", "nonfinite_chi2"}
    for index, base in enumerate(candidate_rows):
        sid = str(base["sample_id"])
        auto = bool(base.get("accepted", False))
        reason = str(base.get("rejection_reason", "") or "")
        hard_valid = reason not in hard_invalid_reasons
        manual = "none"
        manual_reason = ""
        if sid in include:
            manual = "include"; manual_reason = _decision_reason(include[sid])
        elif sid in exclude:
            manual = "exclude"; manual_reason = _decision_reason(exclude[sid])
        if not hard_valid:
            selected = False
            final_reason = reason or "hard_invalid"
        elif manual == "include":
            selected = True
            final_reason = manual_reason or "manual_include"
        elif manual == "exclude":
            selected = False
            final_reason = manual_reason or "manual_exclude"
        else:
            selected = auto
            final_reason = "automatic_accept" if auto else (reason or "automatic_reject")
        effective[index] = selected
        rows.append({
            "sample_id": sid,
            "hard_valid": hard_valid,
            "automatic_decision": "include" if auto else "exclude",
            "automatic_reason": reason,
            "manual_decision": manual,
            "manual_reason": manual_reason,
            "effective_decision": "include" if selected else "exclude",
            "effective_reason": final_reason,
        })
    return rows, effective


def _safe_percentiles(values: Sequence[float]) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"),) * 3
    return tuple(float(v) for v in np.percentile(arr, [16.0, 50.0, 84.0]))


def _scalar_distribution_statistics(key: str, values: Sequence[float]) -> Dict[str, Any]:
    """One production dispatch for summaries and parameter-distribution plots."""
    arr = np.asarray(values, dtype=float)
    if key in AXIAL_PA_FIELDS:
        stats = axial_angle_statistics_deg(arr)
        return {
            "n": stats.n, "p16": stats.p16, "p50": stats.p50, "p84": stats.p84,
            "values": stats.aligned_values, "status": stats.status,
            "reference_deg": stats.reference_deg, "resultant_length": stats.resultant_length,
        }
    p16, p50, p84 = _safe_percentiles(arr)
    return {"n": int(np.count_nonzero(np.isfinite(arr))), "p16": p16, "p50": p50,
            "p84": p84, "values": arr}


def _radial_profile_region_summary(
    profile: Optional[RadialMassStructureProfile],
    radius_range_re: Sequence[float],
) -> Dict[str, float]:
    empty = {
        "q": np.nan,
        "pa_image_deg": np.nan,
        "pa_reliable_image_deg": np.nan,
        "pa_reliable_fraction": np.nan,
        "gamma_prime": np.nan,
        "mismatch": np.nan,
    }
    if profile is None:
        return empty
    lo, hi = map(float, radius_range_re)
    radius = np.asarray(profile.radius_re, dtype=float)
    mask = np.isfinite(radius) & (radius >= lo) & (radius <= hi)
    if not np.any(mask):
        return empty
    q_all = np.asarray(profile.q, dtype=float)[mask]
    gamma_all = np.asarray(profile.gamma_prime, dtype=float)[mask]
    mismatch_all = np.asarray(profile.shape_mismatch_log_rms, dtype=float)[mask]
    pa_all = np.asarray(profile.pa_image_deg, dtype=float)[mask]
    reliable = np.isfinite(pa_all)
    q = q_all[np.isfinite(q_all)]
    gamma = gamma_all[np.isfinite(gamma_all)]
    mismatch = mismatch_all[np.isfinite(mismatch_all)]
    return {
        "q": float(np.median(q)) if q.size else np.nan,
        # Preserve historical fields as the axial mean of all finite annular fits.
        "pa_image_deg": axial_mean_deg(pa_all),
        # Paper-facing reliability-filtered companion fields.
        "pa_reliable_image_deg": axial_mean_deg(pa_all[reliable]),
        "pa_reliable_fraction": float(np.mean(reliable)) if reliable.size else np.nan,
        "gamma_prime": float(np.median(gamma)) if gamma.size else np.nan,
        "mismatch": float(np.median(mismatch)) if mismatch.size else np.nan,
    }

def _unwrap_axial_series_deg(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).copy()
    finite = np.isfinite(arr)
    if np.count_nonzero(finite) <= 1:
        return arr
    idx = np.flatnonzero(finite)
    doubled = np.radians(2.0 * arr[idx])
    arr[idx] = 0.5 * np.degrees(np.unwrap(doubled))
    return arr


def _lens_light_shape_at_radius(
    geometry: Optional[Mapping[str, Any]], batch_index: int, radius_arcsec: float
) -> Tuple[float, float]:
    """Interpolate lens-light axis ratio and axial PA at one physical radius."""
    if geometry is None or not np.isfinite(radius_arcsec):
        return float("nan"), float("nan")
    radii = _to_numpy(geometry.get("radii_arcsec"))
    q = _to_numpy(geometry.get("axis_ratios"))
    pa = _to_numpy(geometry.get("position_angles_deg"))
    if radii is None or q is None or pa is None:
        return float("nan"), float("nan")
    radii = np.asarray(radii, dtype=float)
    q = np.asarray(q, dtype=float)
    pa = np.asarray(pa, dtype=float)
    if radii.ndim == 1:
        radii = radii[None, :]
    if q.ndim == 1:
        q = q[None, :]
    if pa.ndim == 1:
        pa = pa[None, :]
    if radii.ndim != 2 or q.ndim != 2 or pa.ndim != 2:
        return float("nan"), float("nan")
    row = min(max(int(batch_index), 0), radii.shape[0] - 1)
    row_q = min(row, q.shape[0] - 1)
    row_pa = min(row, pa.shape[0] - 1)
    usable = min(radii.shape[1], q.shape[1], pa.shape[1])
    r = radii[row, :usable].astype(float)
    qq = q[row_q, :usable].astype(float)
    pp = pa[row_pa, :usable].astype(float)
    finite = np.isfinite(r) & np.isfinite(qq) & np.isfinite(pp)
    if not np.any(finite):
        return float("nan"), float("nan")
    r = r[finite]; qq = qq[finite]; pp = pp[finite]
    order = np.argsort(r)
    r = r[order]; qq = qq[order]; pp = pp[order]
    unique_r, unique_idx = np.unique(r, return_index=True)
    qq = qq[unique_idx]; pp = pp[unique_idx]
    if unique_r.size == 1:
        return float(qq[0]), float(pp[0] % 180.0)
    target = float(np.clip(radius_arcsec, unique_r[0], unique_r[-1]))
    q_interp = float(np.interp(target, unique_r, qq))
    pa_unwrapped = _unwrap_axial_series_deg(pp)
    pa_interp = float(np.interp(target, unique_r, pa_unwrapped) % 180.0)
    return q_interp, pa_interp


def _lens_light_pa_at_radius(geometry: Optional[Mapping[str, Any]], batch_index: int, radius_arcsec: float) -> float:
    return _lens_light_shape_at_radius(geometry, batch_index, radius_arcsec)[1]


def _lens_light_center_yx_at_batch(
    geometry: Optional[Mapping[str, Any]], batch_index: int
) -> Optional[Tuple[float, float]]:
    """Return the active fitted/reference lens-light centre on the measurement grid."""
    if geometry is None:
        return None
    center = _to_numpy(geometry.get("center_yx"))
    if center is None:
        return None
    center = np.asarray(center, dtype=float)
    if center.ndim == 1 and center.size == 2:
        values = center
    elif center.ndim == 2 and center.shape[1] == 2 and center.shape[0] > 0:
        row = min(max(int(batch_index), 0), center.shape[0] - 1)
        values = center[row]
    else:
        return None
    if not np.all(np.isfinite(values)):
        return None
    return float(values[0]), float(values[1])


def _flux_centroid_model_xy(image, pixel_scale: float) -> Optional[Tuple[float, float]]:
    """Return a light-map flux centroid in the maintained model angular frame."""
    if image is None:
        return None
    arr = _map2d(image)
    total = float(np.sum(arr))
    if not np.isfinite(total) or total <= 0.0:
        return None
    h, w = arr.shape
    yy, xx = np.mgrid[:h, :w]
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)
    x = float(np.sum(arr * (xx - cx)) / total) * float(pixel_scale)
    y = float(np.sum(arr * (yy - cy)) / total) * float(pixel_scale)
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return x, y


def _production_lens_light_center(
    *,
    geometry: Optional[Mapping[str, Any]],
    batch_index: int,
    measurement_center_yx: Optional[Tuple[float, float]],
    measurement_shape_hw: Optional[Tuple[int, int]],
    measurement_pixel_scale: float,
    convergence_shape_hw: Tuple[int, int],
    convergence_center_yx: Tuple[float, float],
    convergence_pixel_scale: float,
    lens_light_image=None,
    lens_light_pixel_scale: Optional[float] = None,
) -> Dict[str, Any]:
    """Resolve the physical light-centre reference used by production positions.

    Preference order is the active fitted/reference lens-light geometry, then a
    flux centroid of the final lens-light map.  The returned model-frame x/y are
    relative to the maintained observation/model origin.  The convergence-grid
    centre is the same physical point and is used as the EPL fit origin.
    """
    geometry_center = _lens_light_center_yx_at_batch(geometry, batch_index)
    from utils.epl_reference import resolve_light_reference
    xy, source = resolve_light_reference(
        center_yx=geometry_center, shape_hw=measurement_shape_hw,
        pixel_scale=measurement_pixel_scale, light_image=lens_light_image,
        light_pixel_scale=lens_light_pixel_scale)
    if xy is not None:
        x, y = xy
        return {
            "center_yx_convergence": (
                0.5 * (convergence_shape_hw[0] - 1) + y / convergence_pixel_scale,
                0.5 * (convergence_shape_hw[1] - 1) + x / convergence_pixel_scale),
            "x_arcsec": x, "y_arcsec": y, "source": source, "available": True,
        }

    # The EPL compression can still be performed around the maintained model
    # origin, but no mass-light offset is claimed when a physical light centre is
    # unavailable.
    return {
        "center_yx_convergence": tuple(map(float, convergence_center_yx)),
        "x_arcsec": float("nan"),
        "y_arcsec": float("nan"),
        "source": "unavailable_model_origin_fallback",
        "available": False,
    }


def _lens_light_stealing_fraction(
    model_total, source_only, smooth_reference_measurement, arc_mask, batch_index: int
) -> float:
    if model_total is None or source_only is None or smooth_reference_measurement is None or arc_mask is None:
        return float("nan")
    lens_rec = np.clip(_to_numpy(model_total) - _to_numpy(source_only), 0.0, None)
    ref = _to_numpy(smooth_reference_measurement)
    if ref.ndim == 4:
        ref = ref[min(batch_index, ref.shape[0] - 1)]
    mask = _to_numpy(arc_mask)
    if mask.ndim == 4:
        mask = mask[min(batch_index, mask.shape[0] - 1)]
    if mask.ndim == 3:
        mask = np.any(mask > 0, axis=0)
    positive_excess = np.clip(lens_rec - ref, 0.0, None)
    if positive_excess.ndim == 3:
        positive_excess = positive_excess.sum(axis=0)
    source = np.clip(_to_numpy(source_only), 0.0, None)
    if source.ndim == 3:
        source = source.sum(axis=0)
    mask = np.asarray(mask, dtype=bool)
    num = float(positive_excess[mask].sum())
    src = float(source[mask].sum())
    denom = num + src
    return float(num / denom) if denom > 0.0 else float("nan")


def _format_plot_scalar(value: Any, *, digits: int = 3, scientific: bool = False) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    if scientific:
        return f"{number:.3e}"
    return f"{number:.{digits}f}"


def _normalize_component_ownership(value: Optional[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Normalize final component ownership while preserving provenance.

    ``unknown`` remains a valid value for genuinely old/incomplete metadata;
    rebuild compatibility may fill it from the persisted amplitude metadata.
    """
    raw = {} if value is None else dict(_plain(value) or {})
    out: Dict[str, Dict[str, Any]] = {}
    for name in ("source", "convergence", "lens_light"):
        item = raw.get(name, {})
        if isinstance(item, Mapping):
            owner = str(item.get("final_owner", "unknown") or "unknown").strip().lower()
            configured = item.get("external_reference_configured", None)
            provenance = str(item.get("provenance", item.get("metadata_source", "runtime")) or "runtime")
        else:
            owner = str(item or "unknown").strip().lower()
            configured = None
            provenance = "runtime"
        if owner not in {"latent", "external", "unknown"}:
            raise ValueError(f"Unsupported final owner {owner!r} for component {name!r}")
        out[name] = {
            "final_owner": owner,
            "external_reference_configured": None if configured is None else bool(configured),
            "provenance": provenance,
        }
    return out


def _owner_label(component_ownership: Mapping[str, Mapping[str, Any]], name: str) -> str:
    owner = str(component_ownership.get(name, {}).get("final_owner", "unknown"))
    return {"latent": "inferred", "external": "external", "unknown": "owner unknown"}.get(owner, owner)


def _load_amplitude_ownership(result_root: Path) -> Dict[str, Dict[str, Any]]:
    """Recover final source/lens ownership from ``amplitudes.pt`` when present.

    The persisted ``final_*_likelihood_source`` fields are authoritative for
    historical runs because they describe which endpoint actually owned the
    final likelihood, unlike merely checking whether an external-reference
    directory happens to exist.
    """
    result_root = Path(result_root)
    path = result_root / "amplitudes.pt"
    recovered: Dict[str, Dict[str, Any]] = {}
    if not path.is_file():
        return recovered
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, Mapping):
        return recovered
    field_map = {
        "source": "final_source_likelihood_source",
        "lens_light": "final_lens_light_likelihood_source",
    }
    for component, field in field_map.items():
        raw = payload.get(field)
        if raw is None:
            continue
        owner = str(raw or "").strip().lower()
        if owner in {"latent", "external"}:
            recovered[component] = {
                "final_owner": owner,
                "external_reference_configured": None,
                "provenance": "amplitudes_metadata",
            }
    return recovered


def _resolve_rebuild_component_ownership(
    result_root: Path,
    cached_value: Optional[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Resolve legacy ownership without mutating the historical eval cache."""
    if cached_value is not None:
        raw = dict(_plain(cached_value) or {})
        for name, item in list(raw.items()):
            if isinstance(item, Mapping):
                enriched = dict(item)
                enriched.setdefault("provenance", "evaluation_cache")
                raw[name] = enriched
        ownership = _normalize_component_ownership(raw)
    else:
        ownership = _normalize_component_ownership(None)

    amplitude_ownership = _load_amplitude_ownership(result_root)
    for name in ("source", "lens_light"):
        if ownership[name]["final_owner"] == "unknown" and name in amplitude_ownership:
            ownership[name] = dict(amplitude_ownership[name])

    # Convergence has no external-owner endpoint in the maintained production
    # contract. An evaluation cache containing reconstructed convergence is
    # therefore enough to identify it as inferred even for legacy caches.
    if ownership["convergence"]["final_owner"] == "unknown":
        ownership["convergence"] = {
            "final_owner": "latent",
            "external_reference_configured": False,
            "provenance": "production_contract",
        }
    return ownership

def _representative_scalar_columns(
    row: Optional[Mapping[str, Any]],
    *,
    epl_fit_radius_re: Optional[Tuple[float, float]] = None,
) -> Tuple[List[str], List[str]]:
    """Return compact literature/QC scalar text for the representative panel."""
    if row is None:
        return ["Representative scalar metadata unavailable"], []
    fit_re = None
    if epl_fit_radius_re is not None and len(epl_fit_radius_re) == 2:
        fit_re = f"{float(epl_fit_radius_re[0]):.2g}–{float(epl_fit_radius_re[1]):.2g} θ_E"
    fit_arcsec = (
        f"{_format_plot_scalar(row.get('effective_epl_fit_r_min_arcsec'))}–"
        f"{_format_plot_scalar(row.get('effective_epl_fit_r_max_arcsec'))} arcsec"
    )
    pa_sky = _format_plot_scalar(row.get("effective_epl_pa_sky_deg"), digits=1)
    left = [
        f"Mode: {str(row.get('mode_id', '') or '—')}",
        f"Owners: source={row.get('source_final_owner', 'unknown')}, lens={row.get('lens_light_final_owner', 'unknown')}",
        f"θ_E(mean κ): {_format_plot_scalar(row.get('einstein_radius_arcsec'))} arcsec",
        f"θ_E,crit: {_format_plot_scalar(row.get('einstein_radius_critical_arcsec'))} arcsec",
        f"θ_E,EPL implied: {_format_plot_scalar(row.get('effective_epl_implied_einstein_radius_arcsec'))} arcsec",
        f"Δθ_E,EPL/θ_E: {_format_plot_scalar(row.get('effective_epl_implied_minus_mean_fraction'))}",
        f"Δθ_E,crit/θ_E: {_format_plot_scalar(row.get('einstein_radius_critical_minus_mean_fraction'))}",
        f"critical curve: {str(row.get('critical_curve_status', '') or '—')}",
        f"R_E: {_format_plot_scalar(row.get('einstein_radius_kpc'))} kpc",
        f"log10 M_E(circ): {_format_plot_scalar(row.get('einstein_mass_log10_msun'))}",
        f"log10 M(<crit): {_format_plot_scalar(row.get('critical_curve_mass_log10_msun'))}",
        f"γ': {_format_plot_scalar(row.get('effective_epl_gamma_prime'))}",
        f"q: {_format_plot_scalar(row.get('effective_epl_q'))}",
        f"PA image: {_format_plot_scalar(row.get('effective_epl_pa_image_deg'), digits=1)} deg",
    ]
    if pa_sky != "—":
        left.append(f"PA sky: {pa_sky} deg")
    left += [
        f"|ΔPA| mass-light: {_format_plot_scalar(row.get('mass_light_pa_offset_deg'), digits=1)} deg",
        f"EPL mismatch: {_format_plot_scalar(row.get('effective_epl_mismatch'))}",
        f"iso q near θ_E: {_format_plot_scalar(row.get('mass_isodensity_free_q_einstein'))}",
        f"iso PA near θ_E: {_format_plot_scalar(row.get('mass_isodensity_free_pa_einstein_image_deg'), digits=1)} deg",
        f"iso PA fit-valid: {_format_plot_scalar(row.get('mass_isodensity_free_pa_reliable_fraction_einstein'))}",
        f"EPL fit: {fit_re or fit_arcsec}",
        f"fit annulus: {fit_arcsec}",
    ]
    right = [
        f"mass-light Δx: {_format_plot_scalar(row.get('mass_light_offset_x_arcsec'))} arcsec",
        f"mass-light Δy: {_format_plot_scalar(row.get('mass_light_offset_y_arcsec'))} arcsec",
        f"mass-light Δr: {_format_plot_scalar(row.get('mass_light_offset_arcsec'))} arcsec",
        f"mass-light ΔEast: {_format_plot_scalar(row.get('mass_light_offset_east_arcsec'))} arcsec",
        f"mass-light ΔNorth: {_format_plot_scalar(row.get('mass_light_offset_north_arcsec'))} arcsec",
        f"lens-light q(θ_E): {_format_plot_scalar(row.get('lens_light_q_einstein'))}",
        f"source-mass Δx: {_format_plot_scalar(row.get('source_mass_offset_x_arcsec'))} arcsec",
        f"source-mass Δy: {_format_plot_scalar(row.get('source_mass_offset_y_arcsec'))} arcsec",
        f"source-mass Δr: {_format_plot_scalar(row.get('source_mass_offset_arcsec'))} arcsec",
        f"source circular R50: {_format_plot_scalar(row.get('source_hlr_arcsec'))} arcsec",
        f"source circular R50: {_format_plot_scalar(row.get('source_hlr_kpc'))} kpc",
        f"lens R_eff: {_format_plot_scalar(row.get('lens_light_hlr_arcsec'))} arcsec",
        f"lens R_eff: {_format_plot_scalar(row.get('lens_light_hlr_kpc'))} kpc",
        f"source amp: {_format_plot_scalar(row.get('source_amplitude'))}",
        f"lens amp: {_format_plot_scalar(row.get('lens_light_amplitude'))}",
        f"χ²: {_format_plot_scalar(row.get('chi2'), digits=1)}",
        f"ν: {_format_plot_scalar(row.get('nu'), digits=0)}",
        f"χ²/valid pix: {_format_plot_scalar(row.get('weighted_residual_statistic'))}",
    ]
    stealing = _format_plot_scalar(row.get("lens_light_source_stealing_fraction"))
    if stealing != "—":
        right.append(f"lens-light stealing: {stealing}")
    flags = str(row.get("qc_flags", "") or "none")
    right.append(f"QC flags: {flags}")
    return left, right


@publication_context
def _plot_reconstruction(
    path: Path,
    observation,
    model,
    source_only,
    source,
    kappa,
    lens_light,
    sigma,
    valid_mask,
    title: str,
    *,
    representative_row: Optional[Mapping[str, Any]] = None,
    epl_fit_radius_re: Optional[Tuple[float, float]] = None,
    critical_curve: Optional[CriticalCurveResult] = None,
    source_pixel_scale: Optional[float] = None,
    convergence_pixel_scale: Optional[float] = None,
) -> None:
    obs = _display2d(observation); mod = _display2d(model)
    src_img = None if source_only is None else _display2d(source_only)
    lens_img = None if source_only is None else mod - src_img
    residual = mod - obs
    if sigma is not None:
        sig = _display2d(sigma)
        residual = np.divide(residual, sig, out=np.full_like(residual, np.nan), where=np.isfinite(sig) & (sig > 0))
    if valid_mask is not None:
        mask = _display2d(valid_mask) > 0
        residual = np.where(mask, residual, np.nan)
    panels = [
        ("Observation", obs, "measurement"), ("Total model", mod, "measurement"),
        ("Weighted residual" if sigma is not None else "Residual", residual, "residual"),
        ("Lensed source", src_img, "source"), ("Lens light", lens_img, "lens_light"),
        ("Source plane", _map2d(source), "source"), ("Convergence κ", _map2d(kappa), "convergence"),
    ]
    # Keep the image panels large, but reserve a full-width strip for the
    # literature/QC scalars.  The old 2x4 layout squeezed two long text columns
    # into one image-sized axis and caused them to overlap for real systems.
    fig = plt.figure(figsize=(15.5, 9.1))
    grid = fig.add_gridspec(3, 4, height_ratios=(1.0, 1.0, 0.52))
    panel_axes = [
        fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]), fig.add_subplot(grid[0, 3]),
        fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]),
        fig.add_subplot(grid[1, 2]),
    ]
    unused_ax = fig.add_subplot(grid[1, 3])
    unused_ax.axis("off")
    for ax, (label, image, quantity) in zip(panel_axes, panels):
        if image is None:
            ax.axis("off"); continue
        _imshow_quantity(fig, ax, image, quantity)
        ax.set_title(label); ax.set_xticks([]); ax.set_yticks([])

    _overlay_lensing_topology(
        source_ax=panel_axes[5], source=source,
        kappa_ax=panel_axes[6], kappa=kappa,
        critical_curve=critical_curve,
        source_center_x_arcsec=float((representative_row or {}).get("source_grid_center_x_arcsec", 0.0) or 0.0),
        source_center_y_arcsec=float((representative_row or {}).get("source_grid_center_y_arcsec", 0.0) or 0.0),
        source_pixel_scale=source_pixel_scale,
        convergence_pixel_scale=convergence_pixel_scale,
        show_legend=True,
    )

    scalar_ax = fig.add_subplot(grid[2, :])
    scalar_ax.axis("off")
    scalar_ax.set_title("Representative scalars")
    left, right = _representative_scalar_columns(representative_row, epl_fit_radius_re=epl_fit_radius_re)
    scalar_ax.text(0.01, 0.92, "\n".join(left), transform=scalar_ax.transAxes, ha="left", va="top", fontsize=7.8)
    scalar_ax.text(0.51, 0.92, "\n".join(right), transform=scalar_ax.transAxes, ha="left", va="top", fontsize=7.8)
    fig.suptitle(title)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975)); fig.savefig(path, dpi=170); plt.close(fig)


def _primary_mode_pixel_statistics(
    values,
    indices: Sequence[int],
    *,
    support_floor_fraction: float = 1.0e-3,
) -> Dict[str, Any]:
    """Return robust pixelwise mode statistics for one latent field.

    Absolute dispersion is the p16–p84 half-width. Fractional dispersion divides
    that width by |p50| and masks pixels whose median signal is below a fixed
    fraction of the field peak so zero-background source pixels cannot dominate.
    """
    selected = np.asarray(list(indices), dtype=int)
    if selected.size == 0:
        raise ValueError("primary-mode pixel statistics require at least one sample")
    if not np.isfinite(support_floor_fraction) or not (0.0 <= float(support_floor_fraction) < 1.0):
        raise ValueError("support_floor_fraction must be finite and in [0,1)")
    maps = np.asarray([_map2d(values[int(i)]) for i in selected], dtype=float)
    if selected.size > 1:
        p16, p50, p84 = np.nanpercentile(maps, [16.0, 50.0, 84.0], axis=0)
    else:
        p16 = p50 = p84 = maps[0].copy()
    absolute = np.clip(0.5 * (p84 - p16), 0.0, None)
    finite_median = np.abs(p50[np.isfinite(p50)])
    peak = float(np.max(finite_median)) if finite_median.size else 0.0
    floor = max(float(support_floor_fraction) * peak, np.finfo(float).tiny)
    support = np.isfinite(p50) & (np.abs(p50) >= floor)
    fractional = np.full_like(absolute, np.nan, dtype=float)
    denominator = np.maximum(np.abs(p50), floor)
    valid = support & np.isfinite(absolute)
    fractional[valid] = absolute[valid] / denominator[valid]
    finite_fractional = fractional[np.isfinite(fractional)]
    return {
        "p16": p16,
        "p50": p50,
        "p84": p84,
        "absolute_dispersion": absolute,
        "fractional_dispersion": fractional,
        "support_mask": support,
        "support_floor": floor,
        "support_floor_fraction": float(support_floor_fraction),
        "fractional_median": float(np.median(finite_fractional)) if finite_fractional.size else float("nan"),
        "fractional_p90": float(np.percentile(finite_fractional, 90.0)) if finite_fractional.size else float("nan"),
    }


@publication_context
def _plot_primary_mode_stability(
    path: Path,
    source,
    kappa,
    lens_light,
    indices: np.ndarray,
    *,
    support_floor_fraction: float,
    component_ownership: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> None:
    ownership = _normalize_component_ownership(component_ownership)
    fields = [
        (f"Source — {_owner_label(ownership, 'source')}", source, "source"),
        ("Convergence κ — inferred", kappa, "convergence"),
        (f"Lens light — {_owner_label(ownership, 'lens_light')}", lens_light, "lens_light"),
    ]
    row_labels = (
        "Pixelwise p50",
        "Absolute dispersion\n(p84−p16)/2",
        "Fractional dispersion\n/ |p50|",
    )
    fig, axes = plt.subplots(3, 3, figsize=(15.8, 10.8))
    for column, (label, values, quantity) in enumerate(fields):
        axes[0, column].set_title(label, fontsize=11.5, pad=8)
        if values is None:
            for row in range(3):
                axes[row, column].axis("off")
            continue
        stats = _primary_mode_pixel_statistics(values, indices, support_floor_fraction=support_floor_fraction)
        panels = (
            (0, stats["p50"], quantity),
            (1, stats["absolute_dispersion"], "uncertainty"),
            (2, stats["fractional_dispersion"], "fractional_uncertainty"),
        )
        for row, image, style_quantity in panels:
            _imshow_quantity(fig, axes[row, column], image, style_quantity)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            finite_image = np.asarray(image, dtype=float)
            finite_image = finite_image[np.isfinite(finite_image)]
            if row > 0 and (finite_image.size == 0 or float(np.max(finite_image)) <= 0.0):
                axes[row, column].text(
                    0.5,
                    0.5,
                    "zero dispersion across mode",
                    transform=axes[row, column].transAxes,
                    ha="center",
                    va="center",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.75},
                )
        axes[2, column].text(
            0.02,
            0.02,
            f"median={stats['fractional_median']:.3g}\n"
            f"p90={stats['fractional_p90']:.3g}\n"
            f"support ≥ {support_floor_fraction:.1e} × peak\n"
            "masked outside support",
            transform=axes[2, column].transAxes,
            ha="left",
            va="bottom",
            fontsize=7,
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.72},
        )
    for row, row_label in enumerate(row_labels):
        axes[row, 0].set_ylabel(row_label, fontsize=10, labelpad=12)
    fig.suptitle(
        f"Primary-mode latent stability (N={len(indices)}) — QC only\n"
        "p16/p50/p84 describe reconstruction-ensemble variation, not calibrated posterior uncertainty",
        y=0.985,
    )
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.055, wspace=0.26, hspace=0.20)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)

def _write_radial_mass_structure_profiles(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    profiles: Sequence[Optional[RadialMassStructureProfile]],
) -> bool:
    """Persist full per-sample radial mass-structure profiles without bloating TSVs."""
    path = Path(path)
    valid_profiles = [p for p in profiles if p is not None and np.asarray(p.radius_re).size > 0]
    if not valid_profiles:
        if path.exists():
            path.unlink()
        return False
    reference_radius = np.asarray(valid_profiles[0].radius_re, dtype=float)
    m = int(reference_radius.size)
    n = len(rows)
    q = np.full((n, m), np.nan, dtype=float)
    pa = np.full((n, m), np.nan, dtype=float)
    gamma = np.full((n, m), np.nan, dtype=float)
    mismatch = np.full((n, m), np.nan, dtype=float)
    radius_arcsec = np.full((n, m), np.nan, dtype=float)
    shape_count = np.zeros((n, m), dtype=int)
    slope_count = np.zeros((n, m), dtype=int)
    center_y = np.full(n, np.nan, dtype=float)
    center_x = np.full(n, np.nan, dtype=float)
    for i, profile in enumerate(profiles):
        if profile is None or np.asarray(profile.radius_re).size == 0:
            continue
        r_re = np.asarray(profile.radius_re, dtype=float)
        if r_re.shape != reference_radius.shape or not np.allclose(r_re, reference_radius, rtol=0.0, atol=1.0e-12):
            raise ValueError("Radial mass-structure profiles do not share a common R_E grid")
        q[i] = np.asarray(profile.q, dtype=float)
        pa[i] = np.asarray(profile.pa_image_deg, dtype=float)
        gamma[i] = np.asarray(profile.gamma_prime, dtype=float)
        mismatch[i] = np.asarray(profile.shape_mismatch_log_rms, dtype=float)
        radius_arcsec[i] = np.asarray(profile.radius_arcsec, dtype=float)
        shape_count[i] = np.asarray(profile.shape_fit_pixel_count, dtype=int)
        slope_count[i] = np.asarray(profile.slope_fit_bin_count, dtype=int)
        center_y[i] = float(profile.center_y_pix)
        center_x[i] = float(profile.center_x_pix)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        sample_id=np.asarray([str(row.get("sample_id", "")) for row in rows]),
        radius_re=reference_radius,
        radius_arcsec=radius_arcsec,
        q=q,
        pa_image_deg=pa,
        pa_reliable=np.isfinite(pa),
        gamma_prime=gamma,
        shape_mismatch_log_rms=mismatch,
        shape_fit_pixel_count=shape_count,
        slope_fit_bin_count=slope_count,
        center_y_pix=center_y,
        center_x_pix=center_x,
    )
    return True


def _nearest_resize_bool(mask: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    target_h, target_w = map(int, shape_hw)
    if arr.shape == (target_h, target_w):
        return arr
    if arr.ndim != 2:
        raise ValueError(f"Boolean mask must be 2-D before resizing, got {arr.shape}")
    yy = np.rint(np.linspace(0, arr.shape[0] - 1, target_h)).astype(int)
    xx = np.rint(np.linspace(0, arr.shape[1] - 1, target_w)).astype(int)
    return arr[np.ix_(yy, xx)]


def _arc_mask_2d_for_batch(arc_mask, batch_index: int, shape_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if arc_mask is None:
        return None
    arr = _to_numpy(arc_mask)
    if arr is None:
        return None
    if arr.ndim == 4:
        arr = arr[min(max(int(batch_index), 0), arr.shape[0] - 1)]
    if arr.ndim == 3:
        arr = np.any(arr > 0, axis=0)
    elif arr.ndim == 2:
        arr = arr > 0
    else:
        raise ValueError(f"production arc mask must resolve to [H,W], got {arr.shape}")
    return _nearest_resize_bool(np.asarray(arr, dtype=bool), shape_hw)


def _measurement_arc_mask_2d_for_batch(
    arc_mask, batch_index: int, shape_hw: Tuple[int, int]
) -> Optional[np.ndarray]:
    """Resolve the canonical arc mask on the native measurement grid.

    Central-image classification is defined on the measurement forward and must
    not silently resize its arc support.  Shape mismatch therefore makes this
    diagnostic unavailable rather than changing the mask geometry.
    """
    if arc_mask is None:
        return None
    arr = _to_numpy(arc_mask)
    if arr is None:
        return None
    if arr.ndim == 4:
        arr = arr[min(max(int(batch_index), 0), arr.shape[0] - 1)]
    if arr.ndim == 3:
        arr = np.any(arr > 0, axis=0)
    elif arr.ndim == 2:
        arr = arr > 0
    else:
        return None
    arr = np.asarray(arr, dtype=bool)
    if tuple(arr.shape) != tuple(int(v) for v in shape_hw):
        return None
    return arr


def _arc_azimuth_support_profile(
    arc_mask_2d: Optional[np.ndarray],
    *,
    center_yx: Tuple[float, float],
    einstein_radius_arcsec: float,
    pixel_scale: float,
    radii_re: Sequence[float],
    annulus_half_width_re: float,
    azimuth_bins: int,
) -> np.ndarray:
    radii = np.asarray(radii_re, dtype=float)
    out = np.full(radii.shape, np.nan, dtype=float)
    if arc_mask_2d is None or not np.isfinite(einstein_radius_arcsec) or einstein_radius_arcsec <= 0.0:
        return out
    mask = np.asarray(arc_mask_2d, dtype=bool)
    yy, xx = np.mgrid[: mask.shape[0], : mask.shape[1]]
    cy, cx = map(float, center_yx)
    dx = (xx - cx) * float(pixel_scale)
    dy = (yy - cy) * float(pixel_scale)
    r_re = np.hypot(dx, dy) / float(einstein_radius_arcsec)
    theta = (np.arctan2(dy, dx) + 2.0 * np.pi) % (2.0 * np.pi)
    bin_index = np.floor(theta / (2.0 * np.pi) * int(azimuth_bins)).astype(int)
    bin_index = np.clip(bin_index, 0, int(azimuth_bins) - 1)
    for j, radius in enumerate(radii):
        annulus = np.abs(r_re - float(radius)) <= float(annulus_half_width_re)
        selected = annulus & mask
        if not np.any(annulus):
            continue
        if not np.any(selected):
            out[j] = 0.0
            continue
        occupied = np.unique(bin_index[selected])
        out[j] = float(occupied.size / int(azimuth_bins))
    return out


def _isodensity_region_summary(
    profile: Optional[IsodensityStructureProfile],
    radius_range_re: Sequence[float] = (0.8, 1.2),
) -> Dict[str, float]:
    """Summarize explicit free/fixed-centre contour quantities in one radial band."""
    empty = {
        "free_q": np.nan,
        "free_pa_image_deg": np.nan,
        "free_pa_reliable_fraction": np.nan,
        "free_mismatch": np.nan,
        "center_drift_arcsec": np.nan,
        "fixed_m1": np.nan,
        "free_m3": np.nan,
        "free_m4": np.nan,
        "free_m4_cos": np.nan,
    }
    if profile is None:
        return empty
    lo, hi = map(float, radius_range_re)
    radius = np.asarray(profile.radius_re, dtype=float)
    mask = np.isfinite(radius) & (radius >= lo) & (radius <= hi)
    if not np.any(mask):
        return empty

    q = np.asarray(profile.free_q, dtype=float)[mask]
    mismatch = np.asarray(profile.free_ellipse_mismatch_log_rms, dtype=float)[mask]
    center_drift = np.asarray(profile.free_center_offset_arcsec, dtype=float)[mask]
    m1 = np.asarray(profile.fixed_m1_fractional_amplitude, dtype=float)[mask]
    m3 = np.asarray(profile.free_m3_fractional_amplitude, dtype=float)[mask]
    m4 = np.asarray(profile.free_m4_fractional_amplitude, dtype=float)[mask]
    m4_cos = np.asarray(profile.free_m4_cos, dtype=float)[mask]
    reliable = (np.asarray(profile.contour_profile_valid, dtype=bool) & np.asarray(profile.free_fit_success, dtype=bool))[mask]
    pa_values = np.asarray(profile.free_pa_image_deg, dtype=float)[mask]
    pa = axial_mean_deg(pa_values[reliable & np.isfinite(pa_values)])

    def med(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else np.nan

    return {
        "free_q": med(np.where(reliable, q, np.nan)),
        "free_pa_image_deg": pa,
        "free_pa_reliable_fraction": float(np.mean(reliable)) if reliable.size else np.nan,
        "free_mismatch": med(mismatch),
        "center_drift_arcsec": med(center_drift),
        "fixed_m1": med(m1),
        "free_m3": med(m3),
        "free_m4": med(m4),
        "free_m4_cos": med(m4_cos),
    }


def _isodensity_twist_span(profile: Optional[IsodensityStructureProfile]) -> Tuple[float, float, float]:
    if profile is None:
        return np.nan, np.nan, np.nan
    radius = np.asarray(profile.radius_re, dtype=float)
    pa = np.asarray(profile.free_pa_image_deg, dtype=float)
    valid = (np.isfinite(radius) & np.isfinite(pa)
             & np.asarray(profile.contour_profile_valid, dtype=bool)
             & np.asarray(profile.free_fit_success, dtype=bool))
    idx = np.flatnonzero(valid)
    if idx.size < 2:
        return np.nan, np.nan, np.nan
    first = int(idx[0]); last = int(idx[-1])
    return (
        folded_pa_difference_deg(float(pa[last]), float(pa[first])),
        float(radius[first]),
        float(radius[last]),
    )


def _write_isodensity_structure_profiles(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    profiles: Sequence[Optional[IsodensityStructureProfile]],
    arc_support_profiles: Sequence[Optional[np.ndarray]],
) -> bool:
    """Persist raw contours and validated area-radius reporting profiles (schema v3)."""
    path = Path(path)
    valid_profiles = [p for p in profiles if p is not None and np.asarray(p.target_radius_re).size > 0]
    if not valid_profiles:
        if path.exists():
            path.unlink()
        return False
    target_radius = np.asarray(valid_profiles[0].target_radius_re, dtype=float)
    m = int(target_radius.size)
    n = len(rows)

    float_fields = (
        "contour_level_kappa",
        "radius_re",
        "radius_arcsec",
        "free_center_y_pix",
        "free_center_x_pix",
        "free_q",
        "free_pa_image_deg",
        "free_ellipse_mismatch_log_rms",
        "free_center_offset_arcsec",
        "fixed_q",
        "fixed_pa_image_deg",
        "fixed_ellipse_mismatch_log_rms",
        "contour_area_pix2",
        "fixed_m1_cos",
        "fixed_m1_sin",
        "fixed_m1_fractional_amplitude",
        "fixed_m1_phase_deg",
        "free_m3_cos",
        "free_m3_sin",
        "free_m3_fractional_amplitude",
        "free_m3_phase_deg",
        "free_m4_cos",
        "free_m4_sin",
        "free_m4_fractional_amplitude",
        "free_m4_phase_deg",
    )
    fields = {name: np.full((n, m), np.nan, dtype=float) for name in float_fields}
    arc_support = np.full((n, m), np.nan, dtype=float)
    free_fit_success = np.zeros((n, m), dtype=bool)
    fixed_fit_success = np.zeros((n, m), dtype=bool)
    free_pa_reliable = np.zeros((n, m), dtype=bool)
    fixed_pa_reliable = np.zeros((n, m), dtype=bool)
    point_count = np.zeros((n, m), dtype=int)
    profile_valid = np.zeros((n, m), dtype=bool)
    profile_status = np.full((n, m), 'profile_unavailable', dtype='U40')
    from utils.radial_morphology import PUBLICATION_SHAPE_RADII_RE
    report_radius=np.asarray(PUBLICATION_SHAPE_RADII_RE,dtype=float)
    profile_q = np.full((n, len(report_radius)), np.nan)
    profile_pa = np.full((n, len(report_radius)), np.nan)
    center_y = np.full(n, np.nan)
    center_x = np.full(n, np.nan)

    for i, profile in enumerate(profiles):
        if profile is None or np.asarray(profile.target_radius_re).size == 0:
            continue
        r = np.asarray(profile.target_radius_re, dtype=float)
        if r.shape != target_radius.shape or not np.allclose(r, target_radius, rtol=0.0, atol=1.0e-12):
            raise ValueError("Isodensity profiles do not share a common requested R_E grid")
        for field in float_fields:
            fields[field][i] = np.asarray(getattr(profile, field), dtype=float)
        free_fit_success[i] = np.asarray(profile.free_fit_success, dtype=bool)
        fixed_fit_success[i] = np.asarray(profile.fixed_fit_success, dtype=bool)
        free_pa_reliable[i] = np.asarray(profile.free_pa_reliable, dtype=bool)
        fixed_pa_reliable[i] = np.asarray(profile.fixed_pa_reliable, dtype=bool)
        point_count[i] = np.asarray(profile.contour_point_count, dtype=int)
        profile_valid[i] = profile.contour_profile_valid
        profile_status[i] = profile.contour_profile_status
        profile_q[i], profile_pa[i] = reporting_shape(profile, report_radius)
        center_y[i] = float(profile.center_y_pix)
        center_x[i] = float(profile.center_x_pix)
        if i < len(arc_support_profiles) and arc_support_profiles[i] is not None:
            support = np.asarray(arc_support_profiles[i], dtype=float)
            if support.shape != target_radius.shape:
                raise ValueError("Arc-support profile does not match isodensity target-radius grid")
            arc_support[i] = support

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=np.asarray(3, dtype=int),
        profile_radius_re=report_radius,
        profile_q=profile_q,
        profile_pa_image_deg=profile_pa,
        profile_q_valid=np.isfinite(profile_q),
        profile_pa_valid=np.isfinite(profile_pa),
        contour_profile_valid=profile_valid,
        contour_profile_status=profile_status,
        sample_id=np.asarray([str(row.get("sample_id", "")) for row in rows]),
        target_radius_re=target_radius,
        global_reference_center_y_pix=center_y,
        global_reference_center_x_pix=center_x,
        free_fit_success=free_fit_success,
        fixed_fit_success=fixed_fit_success,
        free_pa_reliable=free_pa_reliable,
        fixed_pa_reliable=fixed_pa_reliable,
        contour_point_count=point_count,
        arc_azimuth_support_fraction=arc_support,
        **fields,
    )
    return True


def _add_isodensity_overlay(
    ax,
    image: np.ndarray,
    profile: Optional[IsodensityStructureProfile],
    *,
    pixel_scale: float,
    publication: bool = False,
) -> None:
    """Overlay selected contours and their primary free-centre ellipse fits."""
    if profile is None:
        return
    global_cy, global_cx = float(profile.center_y_pix), float(profile.center_x_pix)
    indices = np.arange(len(profile.target_radius_re))
    if publication:
        valid = np.asarray(profile.contour_profile_valid) & np.asarray(profile.free_fit_success)
        valid &= (profile.radius_re >= .3) & (profile.radius_re <= 2.)
        indices = indices[valid]
        # Illustration only: measurements retain every valid fitted contour.
        if len(indices) > 4:
            indices = indices[np.rint(np.linspace(0, len(indices)-1, 4)).astype(int)]
    for j in indices:
        radius_arcsec = float(profile.radius_arcsec[j])
        q = float(profile.free_q[j])
        pa = float(profile.free_pa_image_deg[j])
        level = float(profile.contour_level_kappa[j])
        cy = float(profile.free_center_y_pix[j])
        cx = float(profile.free_center_x_pix[j])
        if not (
            np.isfinite(radius_arcsec)
            and radius_arcsec > 0.0
            and np.isfinite(q)
            and np.isfinite(pa)
            and np.isfinite(level)
            and np.isfinite(cy)
            and np.isfinite(cx)
        ):
            continue
        contour = extract_central_isodensity_contour(
            image,
            level=level,
            center_yx=(global_cy, global_cx),
            target_radius_arcsec=radius_arcsec,
            pixel_scale=float(pixel_scale),
        )
        if contour is not None:
            ax.plot((contour[:, 0]-global_cx)*pixel_scale if publication else contour[:, 0],
                    (contour[:, 1]-global_cy)*pixel_scale if publication else contour[:, 1],
                    linewidth=0.5 if publication else 0.75, alpha=0.9, **({'color':'C0'} if publication else {}))
        radius_pix = radius_arcsec / float(pixel_scale)
        major = 2.0 * (radius_arcsec if publication else radius_pix) / math.sqrt(max(q, 1.0e-8))
        minor = major * q
        ax.add_patch(Ellipse(
            ((cx-global_cx)*pixel_scale,(cy-global_cy)*pixel_scale) if publication else (cx,cy), width=major, height=minor, angle=pa, fill=False,
            linestyle="--", linewidth=0.55 if publication else 0.7, alpha=0.9, **({"edgecolor":"black","zorder":3} if publication else {}),
        ))
    if not publication:
        ax.scatter([global_cx], [global_cy], marker="+", s=55, label="global free-EPL centre")


def _stack_common_radial_profiles(
    profile_pairs: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    pixel_scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stack radial profiles on the radius bins shared by every sample.

    ``radial_profile`` uses one-pixel annuli, so all profiles have the same
    radius-bin spacing but their outer extent can differ when the adopted
    centre moves relative to the finite image boundary.  Production ensemble
    percentiles therefore use only the jointly supported inner radial range.
    """
    if not profile_pairs:
        raise ValueError("At least one radial profile is required")

    normalized: List[Tuple[np.ndarray, np.ndarray]] = []
    common_length: Optional[int] = None
    for radius, profile in profile_pairs:
        radius_arr = np.asarray(radius, dtype=float).reshape(-1)
        profile_arr = np.asarray(profile, dtype=float).reshape(-1)
        usable = min(radius_arr.size, profile_arr.size)
        if usable <= 0:
            raise ValueError("Radial profiles must contain at least one bin")
        normalized.append((radius_arr[:usable], profile_arr[:usable]))
        common_length = usable if common_length is None else min(common_length, usable)

    assert common_length is not None and common_length > 0
    common_radius = normalized[0][0][:common_length]
    atol = max(1.0e-12, abs(float(pixel_scale)) * 1.0e-9)
    for radius_arr, _ in normalized[1:]:
        if not np.allclose(radius_arr[:common_length], common_radius, rtol=0.0, atol=atol, equal_nan=False):
            raise ValueError(
                "Primary-mode radial profiles do not share the expected one-pixel radius grid"
            )

    profiles = np.stack([profile_arr[:common_length] for _, profile_arr in normalized], axis=0)
    return common_radius, profiles


@publication_context
def _plot_mass_profile(
    path: Path,
    kappa,
    indices: np.ndarray,
    representative_index: int,
    fits: Sequence[EffectiveEPLFit],
    er: np.ndarray,
    pixel_scale: float,
    rows: Sequence[Mapping[str, Any]],
    radial_profiles: Sequence[Optional[RadialMassStructureProfile]],
    *,
    ensemble_payload,
    window_label=None,
    epl_fit_radius_re: Sequence[float] = (0.5, 1.5),
    representative_critical_curve: Optional[CriticalCurveResult] = None,
    critical_curve_enabled: bool = False,
    critical_curve_require_enclosing: bool = True,
    critical_curve_reject_boundary: bool = True,
    critical_curve_boundary_margin_pixels: float = 1.0,
    numerical_cache=None,
) -> None:
    """Wide global-EPL diagnostic for representative, pixelwise-p50, and pixelwise-mean maps."""
    indices = np.asarray(indices, dtype=int)
    rep = _map2d(kappa[representative_index])
    fit = fits[representative_index]
    row = rows[representative_index]
    primary_maps = np.stack([_map2d(kappa[int(i)]) for i in indices], axis=0)
    median_map = np.nanmedian(primary_maps, axis=0)
    mean_map = np.nanmean(primary_maps, axis=0)
    primary_er = np.asarray([float(er[int(i)]) for i in indices], dtype=float)
    finite_er = primary_er[np.isfinite(primary_er) & (primary_er > 0.0)]
    median_er = float(np.nanmedian(finite_er)) if finite_er.size else float(er[representative_index])
    ensemble_mean_er = float(np.nanmean(finite_er)) if finite_er.size else float(er[representative_index])
    valid_centres = np.asarray(
        [[fits[int(i)].center_y_pix, fits[int(i)].center_x_pix] for i in indices if fits[int(i)].success],
        dtype=float,
    )
    median_center = (
        tuple(np.nanmedian(valid_centres, axis=0))
        if valid_centres.size
        else (0.5 * (rep.shape[0] - 1), 0.5 * (rep.shape[1] - 1))
    )
    mean_center = (
        tuple(np.nanmean(valid_centres, axis=0))
        if valid_centres.size
        else (0.5 * (rep.shape[0] - 1), 0.5 * (rep.shape[1] - 1))
    )
    median_critical_curve = None
    mean_critical_curve = None
    if critical_curve_enabled:
        from utils.numerical_cache import cached_profile
        median_critical_curve = cached_profile(numerical_cache, critical_curve_area_einstein_radius,
            median_map,
            pixel_scale_arcsec=float(pixel_scale),
            require_enclosing_center=bool(critical_curve_require_enclosing),
            reject_boundary_touching=bool(critical_curve_reject_boundary),
            boundary_margin_pixels=float(critical_curve_boundary_margin_pixels),
        )
        mean_critical_curve = cached_profile(numerical_cache, critical_curve_area_einstein_radius,
            mean_map,
            pixel_scale_arcsec=float(pixel_scale),
            require_enclosing_center=bool(critical_curve_require_enclosing),
            reject_boundary_touching=bool(critical_curve_reject_boundary),
            boundary_margin_pixels=float(critical_curve_boundary_margin_pixels),
        )
    median_fit = ensemble_payload["median"]["fixed"]
    mean_fit = ensemble_payload["mean"]["fixed"]
    median_center = (median_fit.center_y_pix, median_fit.center_x_pix)
    mean_center = (mean_fit.center_y_pix, mean_fit.center_x_pix)
    rep_model = None
    if fit.success:
        rep_model = evaluate_effective_epl_map(
            rep.shape, fit=fit, pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(er[representative_index]),
        )
    median_model = None
    if median_fit.success:
        median_model = evaluate_effective_epl_map(
            median_map.shape, fit=median_fit, pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(median_er),
        )
    mean_model = None
    if mean_fit.success:
        mean_model = evaluate_effective_epl_map(
            mean_map.shape, fit=mean_fit, pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(ensemble_mean_er),
        )

    positive_arrays = [arr for arr in (rep, rep_model, median_map, median_model, mean_map, mean_model) if arr is not None]
    positive_chunks = [
        np.asarray(arr, dtype=float)[np.isfinite(arr) & (np.asarray(arr, dtype=float) > 0.0)]
        for arr in positive_arrays
        if np.any(np.isfinite(arr) & (np.asarray(arr, dtype=float) > 0.0))
    ]
    positive_values = np.concatenate(positive_chunks) if positive_chunks else np.asarray([], dtype=float)
    if positive_values.size:
        vlo = max(float(np.percentile(positive_values, 1.0)), 1.0e-8)
        vhi = max(float(np.percentile(positive_values, 99.5)), vlo * 10.0)
        shared_norm = LogNorm(vmin=vlo, vmax=vhi)
    else:
        shared_norm = None

    fig = plt.figure(figsize=(22.0, 20.6))
    outer = GridSpec(4, 1, figure=fig, height_ratios=[1.0, 1.0, 1.0, 1.05], hspace=0.32)
    row1 = outer[0].subgridspec(1, 3, wspace=0.32)
    row2 = outer[1].subgridspec(1, 3, wspace=0.32)
    row3 = outer[2].subgridspec(1, 3, wspace=0.32)
    bottom = outer[3].subgridspec(1, 2, width_ratios=[1.75, 1.0], wspace=0.25)
    bottom_right = bottom[1].subgridspec(2, 1, hspace=0.38)
    axes = np.asarray([
        [fig.add_subplot(row1[0, c]) for c in range(3)],
        [fig.add_subplot(row2[0, c]) for c in range(3)],
        [fig.add_subplot(row3[0, c]) for c in range(3)],
    ], dtype=object)
    ax_profile = fig.add_subplot(bottom[0, 0])
    ax_gamma = fig.add_subplot(bottom_right[0, 0])
    ax_qc = fig.add_subplot(bottom_right[1, 0])

    def show_kappa(ax, image, title):
        if shared_norm is None:
            _imshow_quantity(fig, ax, image, "convergence")
        else:
            im = imshow_tensor(ax, image, cmap="hot", norm=shared_norm)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        ax.set_title(title)
        ax.set_xlabel("x [pixel]"); ax.set_ylabel("y [pixel]")

    def add_epl_geometry(ax, sample_fit, re_arcsec):
        if not getattr(sample_fit, "success", False):
            return
        # Matplotlib patches participate in autoscaling.  The EPL fitting radii can
        # extend beyond a small/synthetic rendered map, but they must never enlarge
        # the image viewport and compress the science image into a tiny rectangle.
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        cx, cy = float(sample_fit.center_x_pix), float(sample_fit.center_y_pix)
        ax.scatter([cx], [cy], marker="+", s=75, linewidths=1.0)
        re_pix = float(re_arcsec) / float(pixel_scale)
        for radius in (sample_fit.fit_r_min_arcsec, sample_fit.fit_r_max_arcsec):
            ax.add_patch(Circle((sample_fit.fit_center_x_pix, sample_fit.fit_center_y_pix),
                radius=radius / float(pixel_scale), fill=False, linestyle=":", linewidth=.7))
        for factor, linestyle, linewidth in ((1.0, "-", 1.0),):
            major = 2.0 * factor * re_pix / math.sqrt(max(float(sample_fit.q), 1.0e-6))
            minor = major * float(sample_fit.q)
            ax.add_patch(Ellipse(
                (cx, cy), width=major, height=minor,
                angle=float(sample_fit.pa_image_deg), fill=False,
                linestyle=linestyle, linewidth=linewidth,
            ))
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    def add_einstein_topology(ax, image, mean_re_arcsec, critical_curve, *, show_legend=False):
        """Overlay the robust circular mean-kappa ER and selected critical loop."""
        xlim = ax.get_xlim(); ylim = ax.get_ylim()
        image2d = np.asarray(image, dtype=float)
        center_yx = einstein_radius_auto_center_yx(
            torch.as_tensor(image2d, dtype=torch.float64)[None]
        )[0].detach().cpu().numpy()
        re_pix = float(mean_re_arcsec) / float(pixel_scale)
        ax.add_patch(Circle(
            (float(center_yx[1]), float(center_yx[0])), radius=re_pix, fill=False,
            linestyle="--", linewidth=1.15, edgecolor="white", label=r"$\theta_{\rm E}$ from mean κ",
        ))
        if critical_curve is not None and critical_curve.valid and critical_curve.critical_curve_xy_arcsec is not None:
            curve = np.asarray(critical_curve.critical_curve_xy_arcsec, dtype=float)
            kx = curve[:, 0] / float(pixel_scale) + 0.5 * (image2d.shape[1] - 1)
            ky = curve[:, 1] / float(pixel_scale) + 0.5 * (image2d.shape[0] - 1)
            ax.plot(kx, ky, color="cyan", linewidth=1.25, label="Tangential critical curve")
        if show_legend:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels, loc="lower right", fontsize=6.5, framealpha=0.76)
        ax.set_xlim(xlim); ax.set_ylim(ylim)

    def log_residual(image, model, sample_fit):
        if model is None or not getattr(sample_fit, "success", False):
            return None, None
        residual = np.log(np.maximum(np.asarray(image, float), 1.0e-8)) - np.log(np.maximum(np.asarray(model, float), 1.0e-8))
        yy, xx = np.mgrid[:image.shape[0], :image.shape[1]]
        rr = np.hypot(yy - sample_fit.fit_center_y_pix, xx - sample_fit.fit_center_x_pix) * float(pixel_scale)
        mask = (rr >= float(sample_fit.fit_r_min_arcsec)) & (rr <= float(sample_fit.fit_r_max_arcsec)) & np.isfinite(residual)
        return residual, mask

    rep_residual, rep_mask = log_residual(rep, rep_model, fit)
    med_residual, med_mask = log_residual(median_map, median_model, median_fit)
    mean_residual, mean_mask = log_residual(mean_map, mean_model, mean_fit)
    residual_values = []
    for arr, mask in ((rep_residual, rep_mask), (med_residual, med_mask), (mean_residual, mean_mask)):
        if arr is not None and mask is not None and np.any(mask):
            residual_values.append(np.abs(np.asarray(arr)[mask]))
    residual_lim = max(float(np.percentile(np.concatenate(residual_values), 95.0)), 1.0e-3) if residual_values else 1.0

    show_kappa(axes[0, 0], rep, "Representative κ")
    add_epl_geometry(axes[0, 0], fit, float(er[representative_index]))
    add_einstein_topology(
        axes[0, 0], rep, float(er[representative_index]), representative_critical_curve, show_legend=True
    )
    if rep_model is not None:
        show_kappa(axes[0, 1], rep_model, "Representative effective EPL")
        add_epl_geometry(axes[0, 1], fit, float(er[representative_index]))
    else:
        axes[0, 1].text(0.5, 0.5, "effective EPL unavailable", ha="center", va="center", transform=axes[0, 1].transAxes)
        axes[0, 1].set_title("Representative effective EPL")
    if rep_residual is not None:
        im = imshow_tensor(
            axes[0, 2], np.where(rep_mask, rep_residual, np.nan), cmap="bwr",
            norm=TwoSlopeNorm(vmin=-residual_lim, vcenter=0.0, vmax=residual_lim),
        )
        fig.colorbar(im, ax=axes[0, 2], fraction=0.046, pad=0.03)
    else:
        axes[0, 2].text(0.5, 0.5, "effective EPL unavailable", ha="center", va="center", transform=axes[0, 2].transAxes)
    axes[0, 2].set_title("Representative log κ − log effective EPL — comparison region")
    axes[0, 2].set_xlabel("x [pixel]"); axes[0, 2].set_ylabel("y [pixel]")

    show_kappa(axes[1, 0], median_map, "Pixelwise p50 κ")
    add_epl_geometry(axes[1, 0], median_fit, median_er)
    add_einstein_topology(axes[1, 0], median_map, median_er, median_critical_curve, show_legend=True)
    if median_model is not None:
        show_kappa(axes[1, 1], median_model, "Effective EPL fit directly to pixelwise-p50 κ")
        add_epl_geometry(axes[1, 1], median_fit, median_er)
    else:
        axes[1, 1].text(0.5, 0.5, "effective EPL unavailable", ha="center", va="center", transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("Effective EPL fit directly to pixelwise-p50 κ")
    if med_residual is not None:
        im = imshow_tensor(
            axes[1, 2], np.where(med_mask, med_residual, np.nan), cmap="bwr",
            norm=TwoSlopeNorm(vmin=-residual_lim, vcenter=0.0, vmax=residual_lim),
        )
        fig.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.03)
    else:
        axes[1, 2].text(0.5, 0.5, "effective EPL unavailable", ha="center", va="center", transform=axes[1, 2].transAxes)
    axes[1, 2].set_title("Pixelwise-p50 log κ − log effective EPL — comparison region")
    axes[1, 2].set_xlabel("x [pixel]"); axes[1, 2].set_ylabel("y [pixel]")

    show_kappa(axes[2, 0], mean_map, "Pixelwise mean κ")
    add_epl_geometry(axes[2, 0], mean_fit, ensemble_mean_er)
    add_einstein_topology(axes[2, 0], mean_map, ensemble_mean_er, mean_critical_curve, show_legend=True)
    if mean_model is not None:
        show_kappa(axes[2, 1], mean_model, "Effective EPL fit directly to pixelwise-mean κ")
        add_epl_geometry(axes[2, 1], mean_fit, ensemble_mean_er)
    else:
        axes[2, 1].text(0.5, 0.5, "effective EPL unavailable", ha="center", va="center", transform=axes[2, 1].transAxes)
        axes[2, 1].set_title("Effective EPL fit directly to pixelwise-mean κ")
    if mean_residual is not None:
        im = imshow_tensor(
            axes[2, 2], np.where(mean_mask, mean_residual, np.nan), cmap="bwr",
            norm=TwoSlopeNorm(vmin=-residual_lim, vcenter=0.0, vmax=residual_lim),
        )
        fig.colorbar(im, ax=axes[2, 2], fraction=0.046, pad=0.03)
    else:
        axes[2, 2].text(0.5, 0.5, "effective EPL unavailable", ha="center", va="center", transform=axes[2, 2].transAxes)
    axes[2, 2].set_title("Pixelwise-mean log κ − log effective EPL — comparison region")
    axes[2, 2].set_xlabel("x [pixel]"); axes[2, 2].set_ylabel("y [pixel]")

    profile_pairs = []
    for i in indices:
        sample_fit = fits[int(i)]
        center = (sample_fit.center_y_pix, sample_fit.center_x_pix) if sample_fit.success else median_center
        profile_pairs.append(radial_profile(kappa[i], center_yx=center, pixel_scale=pixel_scale))
    common_r, profs = _stack_common_radial_profiles(profile_pairs, pixel_scale=pixel_scale)
    if len(indices) > 1:
        p16, p50, p84 = np.nanpercentile(profs, [16, 50, 84], axis=0)
        ax_profile.fill_between(common_r, p16, p84, alpha=0.18, label="primary κ p16–p84")
        ax_profile.plot(common_r, p50, linewidth=1.4, label="primary κ p50")
        ax_profile.plot(common_r, np.nanmean(profs, axis=0), linestyle="--", linewidth=1.2, label="primary κ mean")
    rep_center = (fit.center_y_pix, fit.center_x_pix)
    rrep, prep = radial_profile(kappa[representative_index], center_yx=rep_center, pixel_scale=pixel_scale)
    ax_profile.plot(rrep, prep, linewidth=1.8, label="representative κ")
    if rep_model is not None:
        rmod, pmod = radial_profile(rep_model, center_yx=rep_center, pixel_scale=pixel_scale)
        ax_profile.plot(rmod, pmod, linestyle="--", linewidth=1.3, label="representative EPL")
    rmed, pmed = radial_profile(median_map, center_yx=median_center, pixel_scale=pixel_scale)
    ax_profile.plot(rmed, pmed, linewidth=1.2, label="pixelwise-p50 κ")
    if median_model is not None:
        rm, pm = radial_profile(median_model, center_yx=median_center, pixel_scale=pixel_scale)
        ax_profile.plot(rm, pm, linestyle=":", linewidth=1.4, label="EPL(pixelwise-p50 κ)")
    rmean, pmean = radial_profile(mean_map, center_yx=mean_center, pixel_scale=pixel_scale)
    ax_profile.plot(rmean, pmean, linewidth=1.2, label="pixelwise-mean κ")
    if mean_model is not None:
        rm_mean, pm_mean = radial_profile(mean_model, center_yx=mean_center, pixel_scale=pixel_scale)
        ax_profile.plot(rm_mean, pm_mean, linestyle=":", linewidth=1.4, label="EPL(pixelwise-mean κ)")
    fit_lo = median_fit.fit_r_min_arcsec
    fit_hi = median_fit.fit_r_max_arcsec
    if np.isfinite(fit_lo) and np.isfinite(fit_hi) and fit_lo < fit_hi:
        ax_profile.axvspan(fit_lo, fit_hi, alpha=0.08, label="EPL fit region")
    mean_re = float(er[representative_index])
    implied_re = float(row.get("effective_epl_implied_einstein_radius_arcsec", np.nan))
    critical_re = float(row.get("einstein_radius_critical_arcsec", np.nan))
    ax_profile.axvline(mean_re, linestyle=":", linewidth=1.0, label=r"$\theta_{\rm E}$ from mean κ")
    if np.isfinite(implied_re):
        ax_profile.axvline(implied_re, linestyle="--", linewidth=1.0, label=r"$\theta_{\rm E}$ implied by rep EPL")
    if np.isfinite(critical_re):
        ax_profile.axvline(critical_re, linestyle="-.", linewidth=1.0, label=r"$\theta_{\rm E}$ from critical area")
    med_implied = effective_epl_einstein_radius_arcsec(median_fit, reference_einstein_radius_arcsec=median_er) if median_fit.success else float("nan")
    if np.isfinite(med_implied):
        ax_profile.axvline(med_implied, linestyle=(0, (1, 1)), linewidth=1.0, label=r"$\theta_{\rm E}$ implied by p50 EPL")
    ax_profile.set_yscale("log")
    ax_profile.set_xlabel(r"$\theta$ [arcsec]"); ax_profile.set_ylabel("azimuthal mean κ")
    ax_profile.set_title("Radial κ and global effective-EPL profiles")
    summary_lines = [
        f"θ_E(mean κ) = {_format_plot_scalar(row.get('einstein_radius_arcsec'))} arcsec",
        f"log10 M_E(circ) = {_format_plot_scalar(row.get('einstein_mass_log10_msun'))}",
        f"θ_E(crit) = {_format_plot_scalar(row.get('einstein_radius_critical_arcsec'))} arcsec",
        f"log10 M(<crit) = {_format_plot_scalar(row.get('critical_curve_mass_log10_msun'))}",
        f"critical: {str(row.get('critical_curve_status', '') or '—')}",
    ]
    ax_profile.text(
        0.985, 0.97, "\n".join(summary_lines), transform=ax_profile.transAxes,
        ha="right", va="top", fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "0.65", "alpha": 0.84},
    )
    ax_profile.grid(alpha=0.16); ax_profile.legend(fontsize=7.2, loc="upper left", ncol=2)

    rep_structure = radial_profiles[representative_index] if representative_index < len(radial_profiles) else None
    usable = [
        radial_profiles[int(i)] for i in indices
        if int(i) < len(radial_profiles)
        and radial_profiles[int(i)] is not None
        and np.asarray(radial_profiles[int(i)].radius_re).size > 0
    ]
    if usable:
        radius_re = np.asarray(usable[0].radius_re, dtype=float)
        gamma_stack = np.stack([np.asarray(p.gamma_prime, dtype=float) for p in usable], axis=0)
        g16, g50, g84 = np.nanpercentile(gamma_stack, [16, 50, 84], axis=0)
        ax_gamma.fill_between(radius_re, g16, g84, alpha=0.18, label="primary p16–p84")
        ax_gamma.plot(radius_re, g50, linewidth=1.7, label="primary p50")
        if rep_structure is not None and np.asarray(rep_structure.radius_re).size == radius_re.size:
            ax_gamma.plot(radius_re, np.asarray(rep_structure.gamma_prime, dtype=float), linewidth=1.8, linestyle="--", label="representative")
        if np.isfinite(float(row.get("effective_epl_gamma_prime", np.nan))):
            ax_gamma.axhline(float(row["effective_epl_gamma_prime"]), linestyle=":", label="global effective γ'")
        ax_gamma.axvspan(float(epl_fit_radius_re[0]), float(epl_fit_radius_re[1]), alpha=0.08, label="global EPL fit range")
        ax_gamma.axvline(1.0, linestyle=":", linewidth=1.0)
        ax_gamma.set_xlabel(r"$\theta/\theta_{\rm E}$"); ax_gamma.set_ylabel(r"local effective $\gamma\'(\theta)$")
        ax_gamma.set_title("Radially resolved mass-profile slope")
        ax_gamma.grid(alpha=0.18); ax_gamma.legend(fontsize=7.5, loc="best")
    else:
        ax_gamma.text(0.5, 0.5, "radial structure unavailable", ha="center", va="center", transform=ax_gamma.transAxes)
        ax_gamma.set_title("Radially resolved mass-profile slope")

    mismatch = np.asarray([rows[int(i)].get("effective_epl_mismatch", np.nan) for i in indices], dtype=float)
    re_fraction = np.asarray([rows[int(i)].get("effective_epl_implied_minus_mean_fraction", np.nan) for i in indices], dtype=float)
    valid = np.isfinite(mismatch) & np.isfinite(re_fraction)
    if np.any(valid):
        ax_qc.scatter(mismatch[valid], re_fraction[valid], s=28, alpha=0.65, label="primary samples")
        rep_x = float(row.get("effective_epl_mismatch", np.nan)); rep_y = float(row.get("effective_epl_implied_minus_mean_fraction", np.nan))
        if np.isfinite(rep_x) and np.isfinite(rep_y):
            ax_qc.scatter([rep_x], [rep_y], marker="*", s=120, label="representative")
        if median_fit.success:
            med_frac = (med_implied - median_er) / median_er if np.isfinite(med_implied) and median_er > 0 else np.nan
            if np.isfinite(med_frac):
                ax_qc.scatter([float(median_fit.mismatch_log_rms)], [med_frac], marker="s", s=70, label="pixelwise-p50 fit")
        if mean_fit.success:
            mean_implied = effective_epl_einstein_radius_arcsec(
                mean_fit, reference_einstein_radius_arcsec=ensemble_mean_er
            )
            mean_frac = (
                (mean_implied - ensemble_mean_er) / ensemble_mean_er
                if np.isfinite(mean_implied) and ensemble_mean_er > 0 else np.nan
            )
            if np.isfinite(mean_frac):
                ax_qc.scatter([float(mean_fit.mismatch_log_rms)], [mean_frac], marker="D", s=62, label="pixelwise-mean fit")
        ax_qc.axhline(0.0, linestyle=":", linewidth=1.0)
        ax_qc.set_xlabel("effective EPL log-κ mismatch")
        ax_qc.set_ylabel(r"$(\theta_{\rm E,EPL}-\theta_{\rm E,\kappa})/\theta_{\rm E,\kappa}$")
        ax_qc.set_title("Global EPL compression self-consistency")
        ax_qc.grid(alpha=0.18); ax_qc.legend(fontsize=8, loc="best")
    else:
        ax_qc.text(0.5, 0.5, "EPL normalization consistency unavailable", ha="center", va="center", transform=ax_qc.transAxes)
        ax_qc.set_title("Global EPL compression self-consistency")

    fig.suptitle(
        "Mass profile / global effective EPL\n"
        "Effective EPL parameters are post-processing summaries of κ, not image-plane lens-model parameters"+(" — "+window_label if window_label else ""),
        y=0.985,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.92, bottom=0.05)
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)

def _mass_shape_shared_axis(axes):
    """Use the outermost finite *plotted* q/PA point across the four shape panels.

    Exclude horizontal EPL-reference guides (axes/data blended transform), and
    ignore invalid bins.  The lower morphology/QC panels do not determine the
    radial range, but share its limits and ticks.
    """
    last_radius = 0.0
    for ax in axes:
        for line in ax.lines:
            if line.get_transform() is not ax.transData:
                continue
            radius = np.asarray(line.get_xdata(), dtype=float).ravel()
            value = np.asarray(line.get_ydata(), dtype=float).ravel()
            if radius.size != value.size:
                continue
            good = np.isfinite(radius) & np.isfinite(value) & (radius > 0.2)
            if np.any(good):
                last_radius = max(last_radius, float(np.max(radius[good])))
    # Keep a predictable fallback if none of the four panels has valid radial data.
    xmax = last_radius if last_radius > 0.2 else 2.2
    ticks = tuple(t for t in (0.2, 0.6, 1.0, 1.4, 1.8, 2.2) if t <= xmax + 1e-9)
    return (0.2, xmax), ticks


@publication_context
def _plot_mass_shape_structure(
    path: Path,
    kappa,
    indices: np.ndarray,
    representative_index: int,
    fixed_fits: Sequence[EffectiveEPLFit],
    free_fits: Sequence[EffectiveEPLFit],
    er: np.ndarray,
    pixel_scale: float,
    radial_profiles: Sequence[Optional[RadialMassStructureProfile]],
    isodensity_profiles: Sequence[Optional[IsodensityStructureProfile]],
    arc_support_profiles: Sequence[Optional[np.ndarray]],
    *,
    ensemble_payload,
    window_label=None,
    epl_fit_radius_re: Sequence[float] = (0.5, 1.5),
    epl_max_center_offset_re: float = 0.5,
    iso_target_radii_re: Sequence[float] = ISODENSITY_TARGET_RADII_RE,
    iso_max_center_offset_re: float = 0.25,
    iso_min_contour_points: int = 12,
) -> None:
    """Wide angular-structure diagnostic with EPL and isodensity estimators separated."""
    indices = np.asarray(indices, dtype=int)
    rep = _map2d(kappa[representative_index])
    rep_iso = isodensity_profiles[representative_index] if representative_index < len(isodensity_profiles) else None
    rep_rad = radial_profiles[representative_index] if representative_index < len(radial_profiles) else None
    primary_maps = np.stack([_map2d(kappa[int(i)]) for i in indices], axis=0)
    median_map = np.nanmedian(primary_maps, axis=0)
    mean_map = np.nanmean(primary_maps, axis=0)
    primary_er = np.asarray([float(er[int(i)]) for i in indices], dtype=float)
    finite_er = primary_er[np.isfinite(primary_er) & (primary_er > 0.0)]
    median_er = float(np.nanmedian(finite_er)) if finite_er.size else float(er[representative_index])
    mean_er = float(np.nanmean(finite_er)) if finite_er.size else float(er[representative_index])
    fixed_centers = np.asarray([
        [fixed_fits[int(i)].center_y_pix, fixed_fits[int(i)].center_x_pix]
        for i in indices if fixed_fits[int(i)].success
    ], dtype=float)
    lens_center = (
        tuple(np.nanmedian(fixed_centers, axis=0))
        if fixed_centers.size
        else (0.5 * (rep.shape[0] - 1), 0.5 * (rep.shape[1] - 1))
    )
    mean_lens_center = (
        tuple(np.nanmean(fixed_centers, axis=0))
        if fixed_centers.size
        else (0.5 * (rep.shape[0] - 1), 0.5 * (rep.shape[1] - 1))
    )
    median_fixed = ensemble_payload["median"]["fixed"]
    mean_fixed = ensemble_payload["mean"]["fixed"]
    median_free = ensemble_payload["median"]["free"]
    mean_free = ensemble_payload["mean"]["free"]
    median_iso = ensemble_payload["median"]["isodensity"]
    mean_iso = ensemble_payload["mean"]["isodensity"]
    fig = plt.figure(figsize=(22.0, 25.0))
    outer = GridSpec(5, 1, figure=fig, height_ratios=[1.08, 1.08, 0.72, 0.72, 0.64], hspace=0.43)
    top = outer[0].subgridspec(1, 3, wspace=0.30)
    residual_row = outer[1].subgridspec(1, 3, wspace=0.30)
    epl_row = outer[2].subgridspec(1, 2, wspace=0.22)
    iso_row = outer[3].subgridspec(1, 2, wspace=0.22)
    complexity_row = outer[4].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.22)
    ax_rep = fig.add_subplot(top[0, 0]); ax_med = fig.add_subplot(top[0, 1]); ax_mean = fig.add_subplot(top[0, 2])
    ax_rep_res = fig.add_subplot(residual_row[0, 0]); ax_med_res = fig.add_subplot(residual_row[0, 1]); ax_mean_res = fig.add_subplot(residual_row[0, 2])
    ax_eq = fig.add_subplot(epl_row[0, 0]); ax_epa = fig.add_subplot(epl_row[0, 1])
    ax_iq = fig.add_subplot(iso_row[0, 0]); ax_ipa = fig.add_subplot(iso_row[0, 1])
    ax_mult = fig.add_subplot(complexity_row[0, 0]); ax_support = fig.add_subplot(complexity_row[0, 1])

    _imshow_quantity(fig, ax_rep, rep, "convergence")
    _add_isodensity_overlay(ax_rep, rep, rep_iso, pixel_scale=pixel_scale)
    ax_rep.set_title("Representative κ: contours + fitted ellipses")
    _imshow_quantity(fig, ax_med, median_map, "convergence")
    _add_isodensity_overlay(ax_med, median_map, median_iso, pixel_scale=pixel_scale)
    ax_med.set_title("Pixelwise p50 κ: contours + fitted ellipses")
    _imshow_quantity(fig, ax_mean, mean_map, "convergence")
    _add_isodensity_overlay(ax_mean, mean_map, mean_iso, pixel_scale=pixel_scale)
    ax_mean.set_title("Pixelwise mean κ: contours + fitted ellipses")

    def _kappa_peak_center(image):
        center = einstein_radius_auto_center_yx(
            torch.as_tensor(np.asarray(image, dtype=float), dtype=torch.float64)[None]
        )[0].detach().cpu().numpy()
        return float(center[0]), float(center[1])

    def _add_center_markers(ax, image, reference_fit, mass_fit):
        xlim = ax.get_xlim(); ylim = ax.get_ylim()
        peak_y, peak_x = _kappa_peak_center(image)
        ax.scatter([peak_x], [peak_y], marker="x", s=45, linewidths=1.0, label=r"κ peak / $\theta_{\rm E}$ centre")
        if reference_fit.success:
            ax.scatter(
                [reference_fit.center_x_pix], [reference_fit.center_y_pix],
                marker="s", s=28, facecolors="none", linewidths=1.0, label="reference/light centre",
            )
        if mass_fit.success:
            ax.scatter(
                [mass_fit.center_x_pix], [mass_fit.center_y_pix],
                marker="+", s=60, linewidths=1.1, label="global free-EPL centre",
            )
        ax.set_xlim(xlim); ax.set_ylim(ylim)

    _add_center_markers(ax_rep, rep, fixed_fits[representative_index], free_fits[representative_index])
    _add_center_markers(ax_med, median_map, median_fixed, median_free)
    _add_center_markers(ax_mean, mean_map, mean_fixed, mean_free)
    handles, labels = ax_rep.get_legend_handles_labels()
    if handles:
        # De-duplicate labels introduced by the contour overlay and explicit markers.
        unique = {}
        for handle, label in zip(handles, labels):
            unique.setdefault(label, handle)
        ax_rep.legend(unique.values(), unique.keys(), fontsize=7, loc="best", framealpha=0.75)

    rep_fit = free_fits[representative_index]
    def _global_epl_residual(image, sample_fit, re_arcsec, *, selection_center_yx):
        if not sample_fit.success:
            return None, None, None
        model = evaluate_effective_epl_map(
            image.shape,
            fit=sample_fit,
            pixel_scale=float(pixel_scale),
            einstein_radius_arcsec=float(re_arcsec),
        )
        residual = np.log(np.maximum(image, 1.0e-8)) - np.log(np.maximum(model, 1.0e-8))
        yy, xx = np.mgrid[:image.shape[0], :image.shape[1]]
        selection_y, selection_x = sample_fit.fit_center_y_pix, sample_fit.fit_center_x_pix
        # fit_effective_epl(center_free=True) deliberately keeps the data-supported
        # fitting annulus anchored to its input/reference centre while only the EPL
        # model centre is allowed to move.  The residual display must use that same
        # selection annulus rather than silently recentering it on the fitted mass
        # centre.
        rr = np.hypot(yy - selection_y, xx - selection_x) * float(pixel_scale)
        valid = (
            np.isfinite(residual)
            & (rr >= float(sample_fit.fit_r_min_arcsec))
            & (rr <= float(sample_fit.fit_r_max_arcsec))
        )
        return residual, valid, model

    rep_reference_fit = fixed_fits[representative_index]
    # A failed fixed-centre EPL still stores the input/reference centre, which is
    # the centre that owned the free-EPL fit-annulus selection.
    rep_selection_center = (
        rep_reference_fit.center_y_pix, rep_reference_fit.center_x_pix
    )
    rep_residual, rep_valid, _ = _global_epl_residual(
        rep, rep_fit, float(er[representative_index]), selection_center_yx=rep_selection_center,
    )
    med_residual, med_valid, _ = _global_epl_residual(
        median_map, median_free, median_er, selection_center_yx=lens_center,
    )
    mean_residual, mean_valid, _ = _global_epl_residual(
        mean_map, mean_free, mean_er, selection_center_yx=mean_lens_center,
    )
    residual_chunks = [
        np.abs(arr[valid])
        for arr, valid in (
            (rep_residual, rep_valid),
            (med_residual, med_valid),
            (mean_residual, mean_valid),
        )
        if arr is not None and valid is not None and np.any(valid)
    ]
    residual_scale = (
        max(float(np.nanpercentile(np.concatenate(residual_chunks), 95.0)), 1.0e-3)
        if residual_chunks else 1.0
    )

    def _show_global_residual(ax, image, sample_fit, re_arcsec, residual, valid, title):
        if residual is None or valid is None or not sample_fit.success:
            ax.text(0.5, 0.5, "global EPL unavailable", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            ax.set_xlabel("x [pixel]"); ax.set_ylabel("y [pixel]")
            return
        im = imshow_tensor(
            ax,
            np.where(valid, residual, np.nan),
            cmap="bwr",
            vmin=-residual_scale,
            vmax=residual_scale,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        # Keep residual image extent fixed when adding the global-EPL guides.
        xlim = ax.get_xlim(); ylim = ax.get_ylim()
        cx, cy = float(sample_fit.center_x_pix), float(sample_fit.center_y_pix)
        ax.scatter([cx], [cy], marker="+", s=75, linewidths=1.0)
        re_pix = float(re_arcsec) / float(pixel_scale)
        for radius in (sample_fit.fit_r_min_arcsec, sample_fit.fit_r_max_arcsec):
            ax.add_patch(Circle((sample_fit.fit_center_x_pix, sample_fit.fit_center_y_pix),
                radius=radius / float(pixel_scale), fill=False, linestyle=":", linewidth=.65, alpha=.55))
        for factor, linestyle in ((1.0, "--"),):
            major = 2.0 * factor * re_pix / math.sqrt(max(float(sample_fit.q), 1.0e-6))
            minor = major * float(sample_fit.q)
            ax.add_patch(Ellipse(
                (cx, cy), width=major, height=minor, angle=float(sample_fit.pa_image_deg),
                fill=False, linestyle=linestyle, linewidth=0.65, alpha=0.55,
            ))
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_title(title)
        ax.set_xlabel("x [pixel]"); ax.set_ylabel("y [pixel]")

    _show_global_residual(
        ax_rep_res, rep, rep_fit, float(er[representative_index]), rep_residual, rep_valid,
        "Representative log κ − log global effective EPL",
    )
    _show_global_residual(
        ax_med_res, median_map, median_free, median_er, med_residual, med_valid,
        "Pixelwise-p50 log κ − log global effective EPL",
    )
    _show_global_residual(
        ax_mean_res, mean_map, mean_free, mean_er, mean_residual, mean_valid,
        "Pixelwise-mean log κ − log global effective EPL",
    )
    for ax in (ax_rep, ax_med, ax_mean):
        ax.set_xlabel("x [pixel]"); ax.set_ylabel("y [pixel]")

    usable_rad = [
        radial_profiles[int(i)] for i in indices
        if int(i) < len(radial_profiles) and radial_profiles[int(i)] is not None
    ]
    usable_iso = [
        isodensity_profiles[int(i)] for i in indices
        if int(i) < len(isodensity_profiles) and isodensity_profiles[int(i)] is not None
    ]

    # Row 3: annular EPL-equivalent shape only.
    if usable_rad:
        r = np.asarray(usable_rad[0].radius_re, dtype=float)
        q_stack = np.stack([np.asarray(p.q, dtype=float) for p in usable_rad], axis=0)
        q16, q50, q84 = np.nanpercentile(q_stack, [16, 50, 84], axis=0)
        ax_eq.fill_between(r, q16, q84, alpha=0.16, label="ensemble p16–p84")
        ax_eq.plot(r, q50, linewidth=1.8, label="ensemble p50")
        if rep_rad is not None:
            ax_eq.plot(r, np.asarray(rep_rad.q, dtype=float), linestyle="--", linewidth=1.5, label="representative")
        if rep_fit.success and np.isfinite(rep_fit.q):
            ax_eq.axhline(float(rep_fit.q), linestyle=":", linewidth=1.2, label="global effective EPL")

        rep_pa_ref = _unwrap_axial_series_deg(np.asarray(
            rep_rad.pa_image_deg if rep_rad is not None else usable_rad[0].pa_image_deg,
            dtype=float,
        ))
        pa_stack = np.stack([
            align_axial_to_reference_deg(np.asarray(p.pa_image_deg, dtype=float), rep_pa_ref)
            for p in usable_rad
        ], axis=0)
        reliable_stack = np.stack([
            np.isfinite(np.asarray(p.pa_image_deg, dtype=float))
            for p in usable_rad
        ], axis=0)
        pa_stack = np.where(reliable_stack, pa_stack, np.nan)
        with np.errstate(all="ignore"):
            p16, p50, p84 = np.nanpercentile(pa_stack, [16, 50, 84], axis=0)
        show = np.mean(reliable_stack, axis=0) >= 0.5
        ax_epa.fill_between(r, np.where(show, p16, np.nan), np.where(show, p84, np.nan), alpha=0.16, label="ensemble p16–p84")
        ax_epa.plot(r, np.where(show, p50, np.nan), linewidth=1.8, label="ensemble p50")
        if rep_rad is not None:
            rep_pa = align_axial_to_reference_deg(np.asarray(rep_rad.pa_image_deg, dtype=float), rep_pa_ref)
            rep_reliable = np.isfinite(rep_pa)
            ax_epa.plot(r, np.where(rep_reliable, rep_pa, np.nan), linestyle="--", linewidth=1.5, label="representative")
        if rep_fit.success and np.isfinite(rep_fit.pa_image_deg):
            global_pa = align_axial_to_reference_deg(np.asarray([rep_fit.pa_image_deg], dtype=float), np.asarray([np.nanmedian(rep_pa_ref)]))[0]
            ax_epa.axhline(float(global_pa), linestyle=":", linewidth=1.2, label="global effective EPL")
    else:
        ax_eq.text(0.5, 0.5, "annular EPL structure unavailable", ha="center", va="center", transform=ax_eq.transAxes)
        ax_epa.text(0.5, 0.5, "annular EPL structure unavailable", ha="center", va="center", transform=ax_epa.transAxes)
    ax_eq.set_xlabel(r"$\theta/\theta_{\rm E}$"); ax_eq.set_ylabel("axis ratio q"); ax_eq.set_ylim(0.15, 1.03)
    ax_eq.set_title("Annular EPL-equivalent ellipticity q(θ)"); ax_eq.grid(alpha=0.18); ax_eq.legend(fontsize=8, loc="best")
    ax_epa.set_xlabel(r"$\theta/\theta_{\rm E}$"); ax_epa.set_ylabel("image PA [deg]")
    ax_epa.set_title("Annular EPL-equivalent orientation PA(θ) — modulo 180°")
    ax_epa.grid(alpha=0.18); ax_epa.legend(fontsize=8, loc="best")

    # Row 4: validated contour morphology on actual area-equivalent radii.
    if usable_iso:
        riso = np.asarray(usable_iso[0].target_radius_re, dtype=float)
        sampled = [reporting_shape(p, riso) for p in usable_iso]
        q_iso = np.stack([v[0] for v in sampled])
        pa_iso = np.stack([v[1] for v in sampled])
        # Use the production axial summary independently at each radius.
        iq16, iq50, iq84 = np.nanpercentile(q_iso, [16, 50, 84], axis=0)
        ipa = np.asarray([[_scalar_distribution_statistics('effective_epl_pa_image_deg', pa_iso[:,j])[key]
                           for j in range(riso.size)] for key in ('p16','p50','p84')])
        
        ax_iq.fill_between(riso, iq16, iq84, alpha=.16, label='ensemble p16–p84')
        ax_iq.plot(riso, iq50, marker='o', linewidth=1.8, label='ensemble p50')
        # Break axial branch jumps instead of drawing artificial twists.
        for group in np.split(np.arange(riso.size), np.flatnonzero(np.abs(np.diff(ipa[1])) > 90)+1):
            ax_ipa.fill_between(riso[group], ipa[0,group], ipa[2,group], alpha=.16,
                                label='ensemble p16–p84' if group[0] == 0 else None)
            ax_ipa.plot(riso[group], ipa[1,group], marker='o', linewidth=1.8,
                        label='ensemble p50' if group[0] == 0 else None)
        for profile, label, ls, marker in ((rep_iso, 'representative', '--', 'o'),
                (median_iso, 'direct pixelwise-p50 map', ':', 's'),
                (mean_iso, 'direct pixelwise-mean map', '-.', '^')):
            if profile is None:
                continue
            q_values, pa_values = reporting_shape(profile, riso)
            ax_iq.plot(riso, q_values, linestyle=ls, marker=marker, label=label)
            for group in np.split(np.arange(riso.size), np.flatnonzero(np.abs(np.diff(pa_values)) > 90)+1):
                ax_ipa.plot(riso[group], pa_values[group], linestyle=ls, marker=marker,
                            label=label if group[0] == 0 else None)
    else:
        ax_iq.text(.5,.5,'isodensity structure unavailable',ha='center',transform=ax_iq.transAxes)
        ax_ipa.text(.5,.5,'isodensity structure unavailable',ha='center',transform=ax_ipa.transAxes)
    ax_iq.set_xlabel(r"Area-equivalent $\theta/\theta_{\rm E}$"); ax_iq.set_ylabel('axis ratio q'); ax_iq.set_ylim(.15,1.03)
    ax_iq.set_title('Isodensity axis ratio'); ax_iq.grid(alpha=.18); ax_iq.legend(fontsize=8)
    ax_ipa.set_xlabel(r"Area-equivalent $\theta/\theta_{\rm E}$"); ax_ipa.set_ylabel('image PA [deg]')
    ax_ipa.set_title('Isodensity position angle — modulo 180°'); ax_ipa.grid(alpha=.18); ax_ipa.legend(fontsize=8)

    # Row 5: centroid drift and centre-aware harmonic structure are shown
    # together because they are dimensionless, but retain distinct semantics.
    if usable_iso:
        riso = np.asarray(usable_iso[0].target_radius_re, dtype=float)
        derived = (
            (
                "centroid_drift_fraction",
                "centroid drift / R_contour",
                lambda p: np.asarray(p.free_center_offset_arcsec, dtype=float)
                / np.asarray(p.radius_arcsec, dtype=float),
            ),
            ("fixed_m1_fractional_amplitude", "fixed-centre m=1", lambda p: np.asarray(p.fixed_m1_fractional_amplitude, dtype=float)),
            ("free_m3_fractional_amplitude", "recentered m=3", lambda p: np.asarray(p.free_m3_fractional_amplitude, dtype=float)),
            ("free_m4_fractional_amplitude", "recentered m=4", lambda p: np.asarray(p.free_m4_fractional_amplitude, dtype=float)),
        )
        for _field, label, getter in derived:
            with np.errstate(divide="ignore", invalid="ignore"):
                stack = np.stack([getter(p) for p in usable_iso], axis=0)
            if not np.any(np.isfinite(stack)):
                continue
            with np.errstate(all="ignore"):
                h16, h50, h84 = np.nanpercentile(stack, [16, 50, 84], axis=0)
            if not np.any(np.isfinite(h50)):
                continue
            line, = ax_mult.plot(riso, h50, marker="o", linewidth=1.6, label=label)
            color = line.get_color()
            ax_mult.fill_between(riso, h16, h84, color=color, alpha=0.10)
            if median_iso is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    direct = getter(median_iso)
                if np.any(np.isfinite(direct)):
                    ax_mult.plot(
                        np.asarray(median_iso.target_radius_re, dtype=float), direct, color=color,
                        linestyle=":", marker="s", markersize=3.6, linewidth=1.1,
                        label=f"{label} direct pixelwise-p50 map",
                    )
            if mean_iso is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    direct = getter(mean_iso)
                if np.any(np.isfinite(direct)):
                    ax_mult.plot(
                        np.asarray(mean_iso.target_radius_re, dtype=float), direct, color=color,
                        linestyle="-.", marker="^", markersize=3.6, linewidth=1.1,
                        label=f"{label} direct pixelwise-mean map",
                    )

        support = []
        for i in indices:
            if int(i) >= len(arc_support_profiles) or arc_support_profiles[int(i)] is None:
                continue
            values = np.asarray(arc_support_profiles[int(i)], dtype=float)
            if np.any(np.isfinite(values)):
                support.append(values)
        if support:
            support_stack = np.stack(support, axis=0)
            if support_stack.shape[0] > 1:
                s16, s50, s84 = np.nanpercentile(support_stack, [16, 50, 84], axis=0)
                ax_support.fill_between(riso, s16, s84, alpha=0.16, label="ensemble p16–p84")
                ax_support.plot(riso, s50, marker="o", linewidth=1.7, label="ensemble p50")
            else:
                ax_support.plot(riso, support_stack[0], marker="o", linewidth=1.7, label="arc support")
    else:
        ax_mult.text(0.5, 0.5, "isodensity structure unavailable", ha="center", va="center", transform=ax_mult.transAxes)
    ax_mult.set_xlabel(r"$\theta/\theta_{\rm E}$")
    ax_mult.set_ylabel("fractional contour amplitude")
    ax_mult.set_title("Centroid drift and centre-aware isodensity structure")
    ax_mult.grid(alpha=0.18)
    if ax_mult.get_legend_handles_labels()[0]:
        ax_mult.legend(fontsize=7.5, loc="best")
    ax_support.set_xlabel(r"$\theta/\theta_{\rm E}$"); ax_support.set_ylabel("Angular coverage fraction")
    ax_support.set_ylim(-0.02, 1.02); ax_support.set_title("Arc-mask coverage")
    ax_support.grid(alpha=0.18)
    if ax_support.get_legend_handles_labels()[0]:
        ax_support.legend(fontsize=8, loc="best")

    # Share the same adaptive radial axis across all six diagnostic curves.
    # Only the four q/PA estimator panels choose the outermost valid radius;
    # the two QC panels follow it without changing numerical measurements.
    shape_axes = (ax_eq, ax_epa, ax_iq, ax_ipa, ax_mult, ax_support)
    shape_radius_limits, shape_radius_ticks = _mass_shape_shared_axis(shape_axes[:4])
    for shape_axis in shape_axes:
        shape_axis.set_xticks(shape_radius_ticks)
        shape_axis.set_xlim(*shape_radius_limits)

    fig.suptitle(
        "Mass shape structure: global/annular EPL and centre-aware isodensity morphology\n"
        "Free-centre contours define q/PA and m=3/4; fixed global mass centre defines m=1; arc-mask coverage is QC only"+(" — "+window_label if window_label else ""),
        y=0.988,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.94, bottom=0.045)
    fig.savefig(path, dpi=170, bbox_inches="tight"); plt.close(fig)

def _format_distribution_value(value: float) -> str:
    if not np.isfinite(value):
        return "—"
    magnitude = abs(float(value))
    if magnitude >= 1.0e4 or (0.0 < magnitude < 1.0e-3):
        return f"{float(value):.3e}"
    if magnitude >= 100.0:
        return f"{float(value):.2f}"
    return f"{float(value):.3f}"


def _hist_panel(ax, values: np.ndarray, *, label: str, representative_value: float, statistics: Optional[Mapping[str, Any]] = None) -> Dict[str, float]:
    values = np.asarray(values, dtype=float); values = values[np.isfinite(values)]
    n = int(values.size) if statistics is None else int(statistics["n"])
    ax.set_title(label)
    if values.size == 0:
        message = "undefined axial reference" if statistics is not None and statistics.get("status") == "undefined_reference" else "unavailable"
        ax.text(0.5, 0.5, f"{message}\nN={n}", ha="center", va="center", transform=ax.transAxes)
        return {"n": n, "p16": np.nan, "p50": np.nan, "p84": np.nan}
    if n >= 5:
        bins = min(12, max(4, int(round(math.sqrt(n))))); ax.hist(values, bins=bins, alpha=0.55)
    ax.plot(values, np.zeros(n), "|", markersize=8)
    p16, p50, p84 = (
        tuple(float(statistics[k]) for k in ("p16", "p50", "p84"))
        if statistics is not None else _safe_percentiles(values)
    )
    ax.axvspan(p16, p84, alpha=0.12); ax.axvline(p50, linestyle="-")
    if np.isfinite(representative_value):
        ax.axvline(representative_value, linestyle="--")
    annotation = [
        f"N={n}",
        f"p50={_format_distribution_value(float(p50))}",
        f"p16–p84={_format_distribution_value(float(p16))}–{_format_distribution_value(float(p84))}",
    ]
    if np.isfinite(representative_value):
        annotation.append(f"rep={_format_distribution_value(float(representative_value))}")
    ax.text(
        0.98, 0.95, "\n".join(annotation), ha="right", va="top", transform=ax.transAxes, fontsize=7.5,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.72},
    )
    return {"n": n, "p16": float(p16), "p50": float(p50), "p84": float(p84)}


@publication_context
def _plot_parameter_distributions(path: Path, rows: Sequence[Mapping[str, Any]], primary: np.ndarray, representative_index: int, *, window_label=None) -> None:
    metrics = [
        ("einstein_radius_arcsec", "θ_E(mean κ) [arcsec]"),
        ("einstein_radius_critical_arcsec", "θ_E(critical area) [arcsec]"),
        ("einstein_mass_log10_msun", "log10 M_E(circ) [Msun]"),
        ("effective_epl_gamma_prime", "Effective γ'"),
        ("effective_epl_q", "Effective mass q"),
        ("lens_light_q_einstein", "Lens-light q at θ_E"),
        ("mass_light_pa_offset_deg", "Mass-light |ΔPA| [deg]"),
        ("lens_light_r50_over_einstein_radius", "Lens-light map R50 / θ_E"),
        ("mass_light_offset_east_arcsec", "Mass-light ΔEast [arcsec]"),
        ("mass_light_offset_north_arcsec", "Mass-light ΔNorth [arcsec]"),
        ("mass_light_offset_arcsec", "Mass-light |Δr| [arcsec]"),
        ("effective_epl_pa_sky_deg", "Effective mass PA sky [deg E of N]"),
        ("lens_light_hlr_arcsec", "Lens-light map R50 [arcsec]"),
        ("source_hlr_arcsec", "Source R50 [arcsec]"),
        ("source_mass_offset_arcsec", "Source-mass |Δr| [arcsec]"),
        ("effective_epl_mismatch", "Effective EPL mismatch"),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(16.8, 13.6))
    for ax, (key, label) in zip(axes.ravel(), metrics):
        vals = np.asarray([rows[i].get(key, np.nan) for i in np.flatnonzero(primary)], dtype=float)
        rep = float(rows[representative_index].get(key, np.nan))
        statistics = _scalar_distribution_statistics(key, vals)
        if key in AXIAL_PA_FIELDS:
            reference = statistics["reference_deg"]
            rep = float(align_axial_to_reference_deg(rep, reference)) if np.isfinite(rep) else np.nan
            ax.set_xlabel("continuous PA branch, modulo 180°", fontsize=8)
        _hist_panel(ax, statistics["values"], label=label, representative_value=rep,
                    statistics=statistics)
    legend_handles = [
        Patch(alpha=0.12, label="p16–p84 primary interval"),
        Line2D([0], [0], linestyle="-", label="p50"),
        Line2D([0], [0], linestyle="--", label="representative"),
    ]
    paper_legend(fig, handles=legend_handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Literature-facing lens scalar distributions for the reviewed primary ER solution"+("\n"+window_label if window_label else ""))
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.965)); fig.savefig(path, dpi=170); plt.close(fig)


def _mode_colors(modes: Sequence[str]) -> Dict[str, str]:
    return {str(mode): f"C{i % 10}" for i, mode in enumerate(modes)}


@publication_context
def _plot_mode_structure(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    mode_info: Mapping[str, Any],
    auto_rep: Optional[int],
    representative: Optional[int],
    primary: np.ndarray,
    *,
    reviewed_primary_er: Optional[Mapping[str, Any]] = None,
) -> None:
    """Render the final reviewed ER grouping plus physical diagnostics.

    Einstein radius remains the sole grouping variable.  Under a reviewed
    window override, the window is one locked reviewed group and the remainder
    has been reclustered before reaching this plot.  The lower position panels
    deliberately report physically referenced offsets: source relative to the
    effective mass centre, and effective mass relative to the lens-light centre.
    """
    er = np.asarray([row.get("einstein_radius_arcsec", np.nan) for row in rows], dtype=float)
    hlr = np.asarray([row.get("source_hlr_arcsec", np.nan) for row in rows], dtype=float)
    gamma = np.asarray([row.get("effective_epl_gamma_prime", np.nan) for row in rows], dtype=float)
    fit_quality = np.asarray([row.get("weighted_residual_statistic", np.nan) for row in rows], dtype=float)
    source_mass_x = np.asarray([row.get("source_mass_offset_x_arcsec", np.nan) for row in rows], dtype=float)
    source_mass_y = np.asarray([row.get("source_mass_offset_y_arcsec", np.nan) for row in rows], dtype=float)
    mass_light_x = np.asarray([row.get("mass_light_offset_x_arcsec", np.nan) for row in rows], dtype=float)
    mass_light_y = np.asarray([row.get("mass_light_offset_y_arcsec", np.nan) for row in rows], dtype=float)
    candidate = np.asarray(mode_info["candidate_mask"], dtype=bool)
    labels = np.asarray(mode_info["mode_labels"], dtype=object)
    modes = sorted({str(v) for v in labels[candidate] if str(v)})
    colors = _mode_colors(modes)

    fig, axes = plt.subplots(3, 2, figsize=(12.6, 12.0))
    ax_hist, ax_hlr, ax_gamma, ax_fit, ax_source_mass, ax_mass_light = axes.ravel()
    er_scatter_axes = ((ax_hlr, hlr), (ax_gamma, gamma), (ax_fit, fit_quality))
    position_axes = (
        (ax_source_mass, source_mass_x, source_mass_y),
        (ax_mass_light, mass_light_x, mass_light_y),
    )

    finite_er = candidate & np.isfinite(er)
    if np.any(finite_er):
        all_er = er[finite_er]
        n_bins = min(64, max(36, int(round(4.0 * math.sqrt(all_er.size)))))
        bins = np.histogram_bin_edges(all_er, bins=n_bins)
        span = max(float(np.nanmax(all_er) - np.nanmin(all_er)), 1.0e-6)
        xpad = 0.025 * span
        shared_xlim = (float(np.nanmin(all_er) - xpad), float(np.nanmax(all_er) + xpad))
    else:
        bins = np.asarray([0.0, 1.0])
        shared_xlim = (0.0, 1.0)

    mode_handles: List[Line2D] = []
    for mode_index, mode in enumerate(modes):
        mask = candidate & (labels == mode)
        indices = np.flatnonzero(mask & np.isfinite(er))
        color = colors[mode]
        fraction = 100.0 * float(mask.sum()) / max(1, int(candidate.sum()))
        if indices.size:
            ax_hist.hist(
                er[indices], bins=bins, histtype="stepfilled", alpha=0.14,
                color=color, edgecolor="none", zorder=1,
            )
            ax_hist.hist(
                er[indices], bins=bins, histtype="step", linewidth=1.7,
                color=color, alpha=0.98, zorder=2,
            )
            rug_y = 0.030 + 0.030 * mode_index
            ax_hist.plot(
                er[indices], np.full(indices.size, rug_y), "|", color=color,
                markersize=9, markeredgewidth=1.15,
                transform=ax_hist.get_xaxis_transform(), clip_on=False, zorder=4,
            )
        mode_handles.append(Line2D(
            [0], [0], marker="o", linestyle="none", color=color, markersize=7,
            label=f"{mode}: N={int(mask.sum())} ({fraction:.1f}%)",
        ))
        for ax, yvalues in er_scatter_axes:
            finite = mask & np.isfinite(er) & np.isfinite(yvalues)
            ax.scatter(er[finite], yvalues[finite], s=28, alpha=0.68, color=color, linewidths=0.0, zorder=2)
        for ax, xvalues, yvalues in position_axes:
            finite = mask & np.isfinite(xvalues) & np.isfinite(yvalues)
            ax.scatter(xvalues[finite], yvalues[finite], s=28, alpha=0.68, color=color, linewidths=0.0, zorder=2)

    reference_handles: List[Any] = []
    if np.any(primary):
        for ax, yvalues in er_scatter_axes:
            finite = primary & np.isfinite(er) & np.isfinite(yvalues)
            ax.scatter(er[finite], yvalues[finite], s=70, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3)
        for ax, xvalues, yvalues in position_axes:
            finite = primary & np.isfinite(xvalues) & np.isfinite(yvalues)
            ax.scatter(xvalues[finite], yvalues[finite], s=70, facecolors="none", edgecolors="black", linewidths=0.8, zorder=3)
        reference_handles.append(Line2D(
            [0], [0], marker="o", linestyle="none", markerfacecolor="none",
            markeredgecolor="black", markersize=8, label="reviewed-primary sample outline",
        ))

    primary_er = er[primary & np.isfinite(er)]
    if primary_er.size:
        p16, p50, p84 = np.percentile(primary_er, [16.0, 50.0, 84.0])
        ax_hist.axvspan(p16, p84, color="0.25", alpha=0.08, zorder=0)
        ax_hist.axvline(p50, color="0.20", linewidth=1.35, zorder=3)
        reference_handles.extend([
            Patch(facecolor="0.35", alpha=0.12, edgecolor="none", label="reviewed-primary ER p16–p84"),
            Line2D([0], [0], color="0.20", linewidth=1.35, label=f"reviewed-primary ER p50 = {p50:.3f} arcsec"),
        ])

    reviewed_cfg = dict(reviewed_primary_er or {})
    reviewed_source = str(reviewed_cfg.get("selection_source", "automatic_mode") or "automatic_mode")
    reviewed_min = reviewed_cfg.get("min_arcsec", None)
    reviewed_max = reviewed_cfg.get("max_arcsec", None)
    if reviewed_source != "automatic_mode" and reviewed_min is not None and reviewed_max is not None:
        reviewed_min = float(reviewed_min)
        reviewed_max = float(reviewed_max)
        if np.isfinite(reviewed_min) and np.isfinite(reviewed_max):
            ax_hist.axvline(reviewed_min, color="C3", linestyle="--", linewidth=1.15, alpha=0.85, zorder=4)
            ax_hist.axvline(reviewed_max, color="C3", linestyle="--", linewidth=1.15, alpha=0.85, zorder=4)
            reference_handles.append(Line2D(
                [0], [0], color="C3", linestyle="--", linewidth=1.15,
                label=f"reviewed ER window [{reviewed_min:.3f}, {reviewed_max:.3f}] arcsec",
            ))

    def mark_representative(index: Optional[int], *, marker: str, color: str, linestyle: str, label: str, size: float) -> None:
        if index is None:
            return
        idx = int(index)
        if np.isfinite(er[idx]):
            ax_hist.axvline(er[idx], linestyle=linestyle, linewidth=1.45, color=color, zorder=5)
        for ax, yvalues in er_scatter_axes:
            if np.isfinite(er[idx]) and np.isfinite(yvalues[idx]):
                ax.scatter([er[idx]], [yvalues[idx]], marker=marker, s=size, linewidths=2.0 if marker == "x" else 0.7,
                           color=color, zorder=5)
        for ax, xvalues, yvalues in position_axes:
            if np.isfinite(xvalues[idx]) and np.isfinite(yvalues[idx]):
                ax.scatter([xvalues[idx]], [yvalues[idx]], marker=marker, s=size, linewidths=2.0 if marker == "x" else 0.7,
                           color=color, zorder=5)
        reference_handles.append(Line2D(
            [0], [0], marker=marker, linestyle=linestyle, color=color,
            markersize=9 if marker == "x" else 11, label=label,
        ))

    mark_representative(auto_rep, marker="x", color="C2", linestyle="--", label="automatic representative", size=95)
    if representative is not None and (auto_rep is None or int(representative) != int(auto_rep)):
        mark_representative(representative, marker="*", color="C3", linestyle=":", label="reviewed representative", size=165)

    for ax in (ax_hist, ax_hlr, ax_gamma, ax_fit):
        ax.set_xlim(*shared_xlim)
    for ax in axes.ravel():
        ax.grid(alpha=0.16, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax_hist.grid(axis="y", alpha=0.20, linewidth=0.7)
    ax_hist.set_ylim(bottom=0.0)

    ax_hist.set_ylabel("Reconstruction count")
    ax_hist.set_title("Einstein-radius mode distribution")
    ax_hlr.set_ylabel("Source R_eff [arcsec]")
    ax_hlr.set_title("Source size")
    ax_gamma.set_ylabel("Effective γ'")
    ax_gamma.set_title("Effective mass-profile slope")
    ax_fit.set_ylabel("χ² / valid pixel")
    ax_fit.set_title("Image-space fit quality")
    for ax in (ax_hist, ax_hlr, ax_gamma, ax_fit):
        ax.set_xlabel(r"$\theta_{\rm E}$ [arcsec]")

    for ax, title, xlabel, ylabel in (
        (ax_source_mass, "Source centroid relative to effective mass centre", "Δx source − mass [arcsec]", "Δy source − mass [arcsec; +y down]"),
        (ax_mass_light, "Effective mass centre relative to lens-light centre", "Δx mass − light [arcsec]", "Δy mass − light [arcsec; +y down]"),
    ):
        ax.axhline(0.0, linewidth=0.9, color="0.45", alpha=0.5, zorder=0)
        ax.axvline(0.0, linewidth=0.9, color="0.45", alpha=0.5, zorder=0)
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    fig.suptitle(
        "Einstein-radius production modes and reconstruction diagnostics\n"
        "Mode membership is defined by Einstein radius only; all other panels are diagnostic projections",
        y=0.992,
    )

    # Keep mode identity and review/interval semantics visually separate.  Both
    # legends are figure-level so every panel uses the same interpretation.
    if mode_handles:
        mode_legend = paper_legend(fig,
            handles=mode_handles, title="Einstein-radius modes", loc="lower left", bbox_to_anchor=(0.055, 0.008),
            ncol=min(3, len(mode_handles)), fontsize=8, title_fontsize=8.5, frameon=True, fancybox=True,
        )
        fig.add_artist(mode_legend)
    if reference_handles:
        paper_legend(fig,
            handles=reference_handles, title="Primary branch / representative", loc="lower right", bbox_to_anchor=(0.945, 0.008),
            ncol=2, fontsize=8, title_fontsize=8.5, frameon=True, fancybox=True,
        )

    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _gallery_row_label(row: Mapping[str, Any]) -> str:
    tags: List[str] = []
    if bool(row.get("is_representative", False)):
        tags.append("REP")
    elif bool(row.get("is_auto_representative", False)):
        tags.append("AUTO")
    if bool(row.get("is_mode_representative", False)) and "REP" not in tags:
        tags.append("MODE REP")
    tag_text = "" if not tags else " [" + ", ".join(tags) + "]"
    return (
        f"{row['sample_id']}{tag_text}\n"
        f"θ_E={float(row.get('einstein_radius_arcsec', np.nan)):.3f}  "
        f"Rsrc={float(row.get('source_hlr_arcsec', np.nan)):.3f}\n"
        f"γ'={float(row.get('effective_epl_gamma_prime', np.nan)):.3f}  "
        f"χ²/pix={float(row.get('weighted_residual_statistic', np.nan)):.3f}"
    )


def _physical_sample_index(row: Mapping[str, Any]) -> int:
    """Resolve the physical sample suffix used by observation-side payloads."""
    sample_id = str(row.get("sample_id", ""))
    if "sample" not in sample_id:
        return 0
    try:
        return int(sample_id.rsplit("sample", 1)[-1])
    except (TypeError, ValueError):
        return 0


def _sample_aligned_payload_item(values, *, index: int, row: Mapping[str, Any], total_rows: int):
    """Return one sample's observation-side payload without inventing new data.

    Candidate-aligned tensors are indexed directly.  Dataset-level observation
    payloads may instead carry only the physical sample batch; in that case the
    scientific sample suffix identifies the corresponding observation row.
    """
    if values is None:
        return None
    batch = int(values.shape[0])
    if batch == int(total_rows):
        return values[int(index)]
    if batch == 1:
        return values[0]
    physical_index = _physical_sample_index(row)
    if not (0 <= physical_index < batch):
        raise ValueError(
            f"Cannot align observation-side payload batch B={batch} to {row.get('sample_id')!r}; "
            f"resolved physical sample index {physical_index}"
        )
    return values[physical_index]


def _weighted_residual_for_collection(model, observation, sigma=None, valid_mask=None) -> np.ndarray:
    """Return the maintained normalized image-space residual for QC galleries."""
    mod = _display2d(model)
    obs = _display2d(observation)
    residual = mod - obs
    if sigma is not None:
        sig = _display2d(sigma)
        residual = np.divide(
            residual, sig, out=np.full_like(residual, np.nan),
            where=np.isfinite(sig) & (sig > 0),
        )
    if valid_mask is not None:
        mask = _display2d(valid_mask) > 0
        residual = np.where(mask, residual, np.nan)
    return residual


@publication_context
def _plot_representative_gallery(
    path: Path,
    gallery: Sequence[int],
    rows: Sequence[Mapping[str, Any]],
    source,
    kappa,
    lens_light,
    *,
    title: str,
    critical_curves: Optional[Sequence[Optional[CriticalCurveResult]]] = None,
    source_pixel_scale: Optional[float] = None,
    convergence_pixel_scale: Optional[float] = None,
) -> None:
    columns = [("Source", source, "source"), ("Convergence κ", kappa, "convergence"), ("Lens light", lens_light, "lens_light")]
    active = [(a,b,c) for a,b,c in columns if b is not None]
    fig, axes = plt.subplots(len(gallery), len(active), figsize=(4.0 * len(active), 3.2 * len(gallery)), squeeze=False)
    for r, index in enumerate(gallery):
        for c, (label, values, quantity) in enumerate(active):
            _imshow_quantity(fig, axes[r,c], _map2d(values[index]), quantity)
            axes[r,c].set_xticks([]); axes[r,c].set_yticks([])
            if r == 0: axes[r,c].set_title(label)
            if c == 0:
                row = rows[index]
                axes[r,c].set_ylabel(
                    f"{row['sample_id']}\nθ_E={float(row.get('einstein_radius_arcsec',np.nan)):.3f}\n"
                    f"Rsrc={float(row.get('source_hlr_arcsec',np.nan)):.3f}", fontsize=8
                )
        if critical_curves is not None and len(active) >= 2:
            row = rows[index]
            _overlay_lensing_topology(
                source_ax=axes[r, 0], source=source[index],
                kappa_ax=axes[r, 1], kappa=kappa[index],
                critical_curve=critical_curves[index],
                source_center_x_arcsec=float(row.get("source_grid_center_x_arcsec", 0.0) or 0.0),
                source_center_y_arcsec=float(row.get("source_grid_center_y_arcsec", 0.0) or 0.0),
                source_pixel_scale=source_pixel_scale,
                convergence_pixel_scale=convergence_pixel_scale,
                show_legend=True,
            )
    fig.suptitle(title)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


@publication_context
def _plot_mode_collection_page(
    path: Path,
    indices: Sequence[int],
    rows: Sequence[Mapping[str, Any]],
    source,
    kappa,
    lens_light,
    source_only,
    model,
    observation,
    sigma,
    valid_mask,
    *,
    title: str,
    critical_curves: Optional[Sequence[Optional[CriticalCurveResult]]] = None,
    source_pixel_scale: Optional[float] = None,
    convergence_pixel_scale: Optional[float] = None,
) -> None:
    """Render one exhaustive ER-mode QC collection page."""
    columns = [
        ("Source", source, "source"),
        ("Convergence κ", kappa, "convergence"),
        ("Lens light", lens_light, "lens_light"),
        ("Lensed source", source_only, "source"),
        ("Lensed image (total model)", model, "measurement"),
        ("Weighted residual", None, "residual"),
    ]
    active = [(a, b, c) for a, b, c in columns if b is not None or c == "residual"]
    fig, axes = plt.subplots(len(indices), len(active), figsize=(3.85 * len(active), 3.25 * len(indices)), squeeze=False)
    for r, index in enumerate(indices):
        for c, (label, values, quantity) in enumerate(active):
            row = rows[index]
            if quantity == "residual":
                obs_item = _sample_aligned_payload_item(
                    observation, index=index, row=row, total_rows=len(rows),
                )
                sigma_item = _sample_aligned_payload_item(
                    sigma, index=index, row=row, total_rows=len(rows),
                )
                mask_item = _sample_aligned_payload_item(
                    valid_mask, index=index, row=row, total_rows=len(rows),
                )
                image = _weighted_residual_for_collection(
                    model[index], obs_item, sigma=sigma_item, valid_mask=mask_item,
                )
            elif quantity == "measurement":
                image = _display2d(values[index])
            else:
                image = _map2d(values[index])
            artist = _imshow_quantity(
                fig, axes[r, c], image, quantity,
                add_colorbar=True,
            )
            if artist.colorbar is not None:
                bar = artist.colorbar
                # Preserve exact endpoints; omit neighbouring decade ticks that
                # would collide with the larger labels (no normalization change).
                ticks = bar.get_ticks()
                labels = [label.get_text() for label in bar.ax.get_yticklabels()]
                positions = np.asarray(bar.norm(ticks), dtype=float)
                keep = [0]
                for j in range(1,len(ticks)-1):
                    if positions[j]-positions[keep[-1]] >= .13 and positions[-1]-positions[j] >= .13:
                        keep.append(j)
                if len(ticks)>1:keep.append(len(ticks)-1)
                bar.set_ticks([ticks[j] for j in keep],labels=[labels[j] for j in keep])
                bar.ax.tick_params(labelsize=10, pad=2)
                endpoint_labels = bar.ax.get_yticklabels()
                endpoint_labels[0].set_verticalalignment('bottom')
                endpoint_labels[-1].set_verticalalignment('top')
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(label)
            if c == 0:
                axes[r, c].set_ylabel(_gallery_row_label(row), fontsize=7.4)
        if critical_curves is not None and len(active) >= 2:
            row = rows[index]
            _overlay_lensing_topology(
                source_ax=axes[r, 0], source=source[index],
                kappa_ax=axes[r, 1], kappa=kappa[index],
                critical_curve=critical_curves[index],
                source_center_x_arcsec=float(row.get("source_grid_center_x_arcsec", 0.0) or 0.0),
                source_center_y_arcsec=float(row.get("source_grid_center_y_arcsec", 0.0) or 0.0),
                source_pixel_scale=source_pixel_scale,
                convergence_pixel_scale=convergence_pixel_scale,
                show_legend=True,
            )
    fig.suptitle(title)
    fig.tight_layout(pad=.7, h_pad=1.1, w_pad=1.1, rect=(.01,0,1,.97)); fig.savefig(path, dpi=160); plt.close(fig)

@publication_context
def _plot_mode_representatives(
    path: Path, *, mode_representatives: Mapping[str, int], primary_mode: str, mode_info: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]], source, kappa, lens_light,
    critical_curves: Optional[Sequence[Optional[CriticalCurveResult]]] = None,
    source_pixel_scale: Optional[float] = None,
    convergence_pixel_scale: Optional[float] = None,
) -> None:
    """Compact one-representative-per-ER-mode review figure."""
    modes = [str(summary["mode_id"]) for summary in mode_info.get("summaries", []) if str(summary.get("mode_id", "")) in mode_representatives]
    if not modes:
        return
    summary_by_mode = {str(item["mode_id"]): item for item in mode_info.get("summaries", [])}
    columns = [("Source", source, "source"), ("Convergence κ", kappa, "convergence"), ("Lens light", lens_light, "lens_light")]
    active = [(a,b,c) for a,b,c in columns if b is not None]
    fig, axes = plt.subplots(len(modes), len(active), figsize=(4.0 * len(active), 3.25 * len(modes)), squeeze=False)
    for r, mode in enumerate(modes):
        index = int(mode_representatives[mode])
        summary = summary_by_mode.get(mode, {})
        for c, (label, values, quantity) in enumerate(active):
            _imshow_quantity(fig, axes[r,c], _map2d(values[index]), quantity)
            axes[r,c].set_xticks([]); axes[r,c].set_yticks([])
            if r == 0: axes[r,c].set_title(label)
            if c == 0:
                primary_tag = "  [PRIMARY]" if mode == primary_mode else ""
                axes[r,c].set_ylabel(
                    f"{mode}{primary_tag}\nN={int(summary.get('count',0))}, "
                    f"median θ_E={float(summary.get('er_median_arcsec',np.nan)):.3f}\n"
                    f"{rows[index]['sample_id']}", fontsize=8
                )
        if critical_curves is not None and len(active) >= 2:
            row = rows[index]
            _overlay_lensing_topology(
                source_ax=axes[r, 0], source=source[index],
                kappa_ax=axes[r, 1], kappa=kappa[index],
                critical_curve=critical_curves[index],
                source_center_x_arcsec=float(row.get("source_grid_center_x_arcsec", 0.0) or 0.0),
                source_center_y_arcsec=float(row.get("source_grid_center_y_arcsec", 0.0) or 0.0),
                source_pixel_scale=source_pixel_scale,
                convergence_pixel_scale=convergence_pixel_scale,
                show_legend=True,
            )
    fig.suptitle("Representative reconstruction for each Einstein-radius mode")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def _format_primary_interval(
    summary: Mapping[str, Any], key: str, *, digits: int = 3, scientific: bool = False
) -> str:
    values = [
        summary.get(f"{key}_primary_p16", np.nan),
        summary.get(f"{key}_primary_p50", np.nan),
        summary.get(f"{key}_primary_p84", np.nan),
    ]
    try:
        p16, p50, p84 = map(float, values)
    except (TypeError, ValueError):
        return "unavailable"
    if not np.all(np.isfinite([p16, p50, p84])):
        return "unavailable"
    if scientific:
        fmt = lambda value: f"{value:.3e}"
    else:
        fmt = lambda value: f"{value:.{digits}f}"
    return f"{fmt(p50)} [{fmt(p16)}, {fmt(p84)}]"


def _write_literature_parameters(
    path: Path,
    *,
    summary: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    representative: Optional[int],
) -> None:
    """Write a compact one-row table for cross-system literature comparison."""
    metrics = [
        "einstein_radius_arcsec",
        "einstein_radius_critical_arcsec",
        "einstein_mass_log10_msun",
        "critical_curve_mass_log10_msun",
        "critical_curve_mean_kappa",
        "effective_epl_gamma_prime",
        "effective_epl_q",
        "effective_epl_pa_sky_deg",
        "lens_light_q_einstein",
        "lens_light_pa_einstein_sky_deg",
        "mass_light_pa_offset_deg",
        "mass_light_offset_east_arcsec",
        "mass_light_offset_north_arcsec",
        "mass_light_offset_arcsec",
        "lens_light_hlr_arcsec",
        "lens_light_r50_over_einstein_radius",
    ]
    rep = {} if representative is None else dict(rows[int(representative)])
    out: Dict[str, Any] = {
        "system_id": summary.get("system_id", ""),
        "representative_sample_id": "" if representative is None else rep.get("sample_id", ""),
        "primary_mode": summary.get("primary_mode", ""),
        "n_primary": summary.get("n_reviewed_primary_selected", summary.get("n_primary_selected", 0)),
        "critical_curve_status_representative": "" if representative is None else rep.get("critical_curve_status", ""),
    }
    for key in metrics:
        out[f"{key}_representative"] = np.nan if representative is None else rep.get(key, np.nan)
        out[f"{key}_p16"] = summary.get(f"{key}_primary_p16", np.nan)
        out[f"{key}_p50"] = summary.get(f"{key}_primary_p50", np.nan)
        out[f"{key}_p84"] = summary.get(f"{key}_primary_p84", np.nan)
        if key in AXIAL_PA_FIELDS:
            for suffix in ("pa_status", "pa_reference_deg", "pa_resultant_length"):
                out[f"{key}_{suffix}"] = summary.get(f"{key}_primary_{suffix}", np.nan)
    _write_tsv(path, [out])


def _write_literature_report(path: Path, *, summary: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], representative: Optional[int], auto_representative: Optional[int], mode_info: Mapping[str, Any], review_reason: str) -> None:
    def fmt(v, digits=3):
        try:
            f=float(v)
            return "unavailable" if not np.isfinite(f) else f"{f:.{digits}f}"
        except Exception:
            return "unavailable"
    lines = [f"# {summary.get('system_id','')} production report", "", f"Review status: **{summary.get('review_status','')}**", "",
             "## Reconstruction selection", "",
             f"- Generated: {summary.get('n_generated',0)}",
             f"- Hard-valid: {summary.get('n_hard_valid',0)}",
             f"- Legacy automatic accepted: {summary.get('n_auto_selected',0)}",
             f"- Manual force-includes: {summary.get('n_manual_include',0)}",
             f"- Manual force-excludes: {summary.get('n_manual_exclude',0)}",
             f"- Effective legacy-QC selected: {summary.get('n_effective_selected',0)}",
             f"- Reviewed primary ER members: {summary.get('n_reviewed_primary_selected', summary.get('n_primary_selected',0))}",
             "", "## Physical solution mode", "",
             f"- Automatic primary mode: `{summary.get('automatic_primary_mode','')}`",
             f"- Final reviewed primary mode: `{summary.get('primary_mode','')}`",
             f"- Reviewed primary ER selection: `{summary.get('reviewed_primary_selection_source','automatic_mode')}`",
             f"- Reviewed primary ER window: {fmt(summary.get('reviewed_primary_er_min_arcsec'))}–{fmt(summary.get('reviewed_primary_er_max_arcsec'))} arcsec",
             f"- ER gap threshold: {fmt(summary.get('effective_er_gap_iqr'))} × ensemble IQR ({summary.get('er_gap_source','config')})",
             f"- Automatic representative: `{'' if auto_representative is None else rows[auto_representative]['sample_id']}`",
             f"- Final representative: `{'' if representative is None else rows[representative]['sample_id']}`"]
    summaries = list(mode_info.get("summaries", []))
    if summaries:
        lines += ["", "### Final reviewed ER-mode support", ""]
        for item in summaries:
            lines.append(
                f"- `{item.get('mode_id','')}`: N={int(item.get('count',0))}, "
                f"median θ_E={fmt(item.get('er_median_arcsec'))} arcsec, "
                f"median source circular R50={fmt(item.get('source_hlr_median_arcsec'))} arcsec"
            )
    if review_reason:
        lines.append(f"- Manual representative reason: {review_reason}")
    if bool(summary.get("central_image_analysis_enabled", False)):
        lines += [
            "", "### Central-image phenotype within reviewed primary ER group", "",
            f"- Status: `{summary.get('central_image_analysis_status','unavailable')}`",
            f"- Classification domain: `{summary.get('central_image_classification_domain','pre_psf')}`",
            f"- Central non-arc aperture radius: {fmt(summary.get('central_image_aperture_radius_arcsec'))} arcsec",
            f"- Pre-PSF central/arc peak-ratio threshold: {fmt(summary.get('central_image_peak_ratio_threshold'))}",
            f"- Classified: {summary.get('central_image_n_classified',0)}; bright: {summary.get('central_image_n_bright',0)}; faint: {summary.get('central_image_n_faint',0)}",
            f"- Post-PSF diagnostic valid: {summary.get('central_image_n_post_psf_valid',0)}",
            f"- Inner-profile valid: {summary.get('central_image_n_profile_valid',0)}",
            "- Phenotype is defined from the intrinsic pre-PSF source-only image in the fixed central non-arc aperture; post-PSF strength is reported separately as an observability diagnostic and does not relabel the phenotype.",
            "- The 0.01 threshold is a reconstruction phenotype threshold, not a calibrated observational central-image detection significance.",
        ]
    lines += [
        "", "## Primary-mode headline lens parameters", "",
        "Values below are p50 [p16, p84] across the final reviewed primary ER group; these intervals describe reconstruction-ensemble spread, not calibrated Bayesian credible intervals.", "",
        f"- Einstein radius from mean convergence: {_format_primary_interval(summary, 'einstein_radius_arcsec')} arcsec",
        f"- Circularized Einstein mass: log10(M/Msun)={_format_primary_interval(summary, 'einstein_mass_log10_msun')}",
        f"- Tangential critical-curve area-equivalent Einstein radius: {_format_primary_interval(summary, 'einstein_radius_critical_arcsec')} arcsec",
        f"- Projected mass enclosed by selected tangential critical curve: log10(M/Msun)={_format_primary_interval(summary, 'critical_curve_mass_log10_msun')}",
        f"- Mean kappa inside selected critical curve: {_format_primary_interval(summary, 'critical_curve_mean_kappa')}",
        f"- Effective EPL density slope gamma': {_format_primary_interval(summary, 'effective_epl_gamma_prime')}",
        f"- Effective EPL axis ratio q: {_format_primary_interval(summary, 'effective_epl_q')}",
        f"- Effective mass sky PA [deg E of N]: {_format_primary_interval(summary, 'effective_epl_pa_sky_deg', digits=1)}",
        f"- Lens-light q at θ_E: {_format_primary_interval(summary, 'lens_light_q_einstein')}",
        f"- Mass-light |Delta PA|: {_format_primary_interval(summary, 'mass_light_pa_offset_deg', digits=1)} deg",
        f"- Mass-light Delta East: {_format_primary_interval(summary, 'mass_light_offset_east_arcsec')} arcsec",
        f"- Mass-light Delta North: {_format_primary_interval(summary, 'mass_light_offset_north_arcsec')} arcsec",
        f"- Mass-light |Delta r|: {_format_primary_interval(summary, 'mass_light_offset_arcsec')} arcsec",
        f"- Lens-light circular map R50 / θ_E: {_format_primary_interval(summary, 'lens_light_r50_over_einstein_radius')}",
        "", "## Representative sample diagnostics", "",
    ]
    if representative is None:
        lines.append("No valid representative is available.")
    else:
        row=rows[representative]
        lines += [
            f"- Einstein radius from mean convergence: {fmt(row.get('einstein_radius_arcsec'))} arcsec",
            f"- Tangential critical-curve area-equivalent Einstein radius: {fmt(row.get('einstein_radius_critical_arcsec'))} arcsec",
            f"- Critical-minus-mean Einstein-radius fraction: {fmt(row.get('einstein_radius_critical_minus_mean_fraction'))}",
            f"- Critical-curve topology: {row.get('critical_curve_status','unavailable')}",
            f"- Circularized Einstein mass: log10(M/Msun)={fmt(row.get('einstein_mass_log10_msun'))}; M={fmt(row.get('einstein_mass_msun'),2)} Msun",
            f"- Projected mass enclosed by selected tangential critical curve: log10(M/Msun)={fmt(row.get('critical_curve_mass_log10_msun'))}; mean kappa={fmt(row.get('critical_curve_mean_kappa'))}",
            f"- Effective EPL density slope γ': {fmt(row.get('effective_epl_gamma_prime'))}",
            f"- Effective EPL axis ratio q: {fmt(row.get('effective_epl_q'))}",
            f"- Effective EPL image PA: {fmt(row.get('effective_epl_pa_image_deg'),1)} deg",
            f"- Effective EPL sky PA: {fmt(row.get('effective_epl_pa_sky_deg'),1)} deg E of N",
            f"- Lens-light shape at θ_E: q={fmt(row.get('lens_light_q_einstein'))}, image PA={fmt(row.get('lens_light_pa_einstein_image_deg'),1)} deg, sky PA={fmt(row.get('lens_light_pa_einstein_sky_deg'),1)} deg E of N",
            f"- Effective EPL mismatch: {fmt(row.get('effective_epl_mismatch'))}; robust soft-L1 cost/pixel={fmt(row.get('effective_epl_robust_cost_per_fit_pixel'))}",
            f"- Fixed→free EPL centre release: Δmismatch={fmt(row.get('effective_epl_fixed_free_mismatch_improvement'))} ({fmt(row.get('effective_epl_fixed_free_mismatch_improvement_fraction'))} fractional); Δrobust-cost={fmt(row.get('effective_epl_fixed_free_robust_cost_improvement'))}",
            f"- Einstein radius implied by free EPL normalization: {fmt(row.get('effective_epl_implied_einstein_radius_arcsec'))} arcsec; Δθ_E/θ_E={fmt(row.get('effective_epl_implied_minus_mean_fraction'))}",
            f"- Effective EPL fit annulus: {fmt(row.get('effective_epl_fit_r_min_arcsec'))}–{fmt(row.get('effective_epl_fit_r_max_arcsec'))} arcsec",
            f"- Free-centre EPL diagnostic: q={fmt(row.get('effective_epl_free_q'))}, γ'={fmt(row.get('effective_epl_free_gamma_prime'))}, PA={fmt(row.get('effective_epl_free_pa_image_deg'),1)} deg; |ΔC| from reference/κ peak={fmt(row.get('effective_epl_free_center_offset_from_reference_arcsec'))}/{fmt(row.get('effective_epl_free_center_offset_from_kappa_peak_arcsec'))} arcsec",
            f"- Fixed/free EPL sensitivity: Δq={fmt(row.get('effective_epl_fixed_free_delta_q'))}, |ΔPA|={fmt(row.get('effective_epl_fixed_free_delta_pa_deg'),1)} deg, Δγ'={fmt(row.get('effective_epl_fixed_free_delta_gamma_prime'))}",
            f"- Radial mass q (inner / Einstein / outer): {fmt(row.get('mass_q_inner'))} / {fmt(row.get('mass_q_einstein'))} / {fmt(row.get('mass_q_outer'))}",
            f"- Radial mass γ' (inner / Einstein / outer): {fmt(row.get('mass_gamma_prime_inner'))} / {fmt(row.get('mass_gamma_prime_einstein'))} / {fmt(row.get('mass_gamma_prime_outer'))}",
            f"- Radial mass PA twist inner-to-outer (all annular fits): {fmt(row.get('mass_pa_twist_inner_outer_deg'),1)} deg",
            f"- Radial mass PA twist inner-to-outer (fit-valid): {fmt(row.get('mass_pa_twist_inner_outer_reliable_deg'),1)} deg; reliable fractions inner/Einstein/outer={fmt(row.get('mass_pa_inner_reliable_fraction'))}/{fmt(row.get('mass_pa_einstein_reliable_fraction'))}/{fmt(row.get('mass_pa_outer_reliable_fraction'))}",
            f"- Isodensity shape near θ_E: q={fmt(row.get('mass_isodensity_free_q_einstein'))}, PA={fmt(row.get('mass_isodensity_free_pa_einstein_image_deg'),1)} deg, PA fit-valid fraction={fmt(row.get('mass_isodensity_free_pa_reliable_fraction_einstein'))}",
            f"- Isodensity contour diagnostics near θ_E: free-fit mismatch={fmt(row.get('mass_isodensity_free_mismatch_einstein'))}, free-centre drift={fmt(row.get('mass_isodensity_center_drift_einstein_arcsec'))} arcsec, fixed-centre m1={fmt(row.get('mass_isodensity_fixed_m1_einstein'))}, recentered m3/m4={fmt(row.get('mass_isodensity_free_m3_einstein'))}/{fmt(row.get('mass_isodensity_free_m4_einstein'))}",
            f"- Isodensity PA twist across valid contour span: {fmt(row.get('mass_isodensity_pa_twist_span_deg'),1)} deg over {fmt(row.get('mass_isodensity_pa_twist_r_min_re'))}–{fmt(row.get('mass_isodensity_pa_twist_r_max_re'))} θ_E",
            f"- Arc azimuthal coverage near θ_E: {fmt(row.get('mass_arc_azimuth_coverage_einstein'))}",
            f"- Final component ownership: source={row.get('source_final_owner','unknown')}, convergence={row.get('convergence_final_owner','unknown')}, lens_light={row.get('lens_light_final_owner','unknown')}",
            f"- Effective mass centre relative to lens-light centre (model frame): (Delta x, Delta y)=({fmt(row.get('mass_light_offset_x_arcsec'))}, {fmt(row.get('mass_light_offset_y_arcsec'))}) arcsec; |Delta r|={fmt(row.get('mass_light_offset_arcsec'))} arcsec",
            f"- Effective mass centre relative to lens-light centre (sky frame): (Delta East, Delta North)=({fmt(row.get('mass_light_offset_east_arcsec'))}, {fmt(row.get('mass_light_offset_north_arcsec'))}) arcsec",
            f"- Source centroid relative to effective mass centre: (Δx, Δy)=({fmt(row.get('source_mass_offset_x_arcsec'))}, {fmt(row.get('source_mass_offset_y_arcsec'))}) arcsec; |Δr|={fmt(row.get('source_mass_offset_arcsec'))} arcsec",
            f"- Lens-light centre provenance: {row.get('lens_light_center_source','unavailable')}; reconstructed-light centre=({fmt(row.get('lens_light_reconstructed_center_x_arcsec'))}, {fmt(row.get('lens_light_reconstructed_center_y_arcsec'))}) arcsec; reference→reconstructed drift={fmt(row.get('lens_light_reference_to_reconstructed_offset_arcsec'))} arcsec",
            f"- Source circular-aperture map R50: {fmt(row.get('source_hlr_arcsec'))} arcsec / {fmt(row.get('source_hlr_kpc'))} kpc",
            f"- Lens-light circular map R50: {fmt(row.get('lens_light_hlr_arcsec'))} arcsec / {fmt(row.get('lens_light_hlr_kpc'))} kpc; R50/θ_E={fmt(row.get('lens_light_r50_over_einstein_radius'))}",
        ]
    lines += [
        "",
        "Literature-facing positions are relative angular offsets in arcsec: mass is reported relative to the lens-light centre and source relative to the effective mass centre. "
        "Model-frame x/y remain in samples.tsv for reproducibility. When celestial WCS orientation is available, mass-light offsets additionally report Delta East/Delta North; absolute RA/Dec are not synthesized. +x follows increasing tensor column and +y follows increasing tensor row.",
        "ER-mode grouping and the circularized Einstein mass continue to use the maintained mean-convergence Einstein radius. The critical-area Einstein radius and the kappa-integrated projected mass inside its selected closed contour are secondary topology-sensitive diagnostics and do not alter selection or mode membership.",
        "Orientation PA intervals use a continuous branch modulo 180 degrees; endpoints may be negative or exceed 180. The ensemble doubled-angle mean owns the branch independently of the representative. An undefined axial reference yields unavailable PA quantiles.",
        "The quoted effective EPL q/PA/γ' retain the historical light-centred 0.5–1.5 θ_E post-processing compression of reconstructed κ for literature comparison; they are not image-plane EPL lens-model posterior parameters. The fitted normalization is free, so the separately reported implied EPL Einstein radius is a compression-consistency diagnostic rather than the primary θ_E definition.",
        "Radial annular-EPL q(θ)/PA(θ)/γ'(θ) and free-centre isodensity q(θ)/PA(θ) are complementary morphology diagnostics. Fixed-global-centre m=1 measures lopsidedness/centroid asymmetry, while recentered m=3/m=4 measure residual contour complexity after translation/q/PA are absorbed. Arc azimuthal coverage is reported as independent geometric data-support QC.",
        "Ensemble percentile intervals in `summary.tsv` describe reconstruction-ensemble spread, not calibrated Bayesian credible intervals.",
        "",
    ]
    path.write_text("\n".join(lines))


def _ensure_production_notebooks(production_dir: Path, *, refresh: bool = False) -> tuple[Path, Path]:
    """Create missing viewers; preserve result-local edits unless refresh is explicit."""
    review = production_dir / "review.ipynb"
    screen = production_dir / "subhalo_screen.ipynb"
    if refresh or not review.is_file():
        _copy_review_notebook(production_dir)
    if refresh or not screen.is_file():
        _copy_subhalo_screen_notebook(production_dir)
    return review, screen


def _copy_review_notebook(production_dir: Path) -> Path:
    template = Path(__file__).resolve().parents[1] / "notebooks" / "production_review.ipynb"
    if not template.is_file():
        raise FileNotFoundError(f"Canonical production review notebook is missing: {template}")
    return _copy_stage_bound_notebook(template, production_dir / "review.ipynb")


def _copy_stage_bound_notebook(template: Path, destination: Path) -> Path:
    """Bind a newly generated notebook to its stage, never to Jupyter's cwd."""
    stage = "daps" if destination.parent.name == "daps" and destination.parent.parent.name == "production" else "final"
    payload = json.loads(template.read_text())
    for cell in payload["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "NOTEBOOK_STAGE = None" not in source:
            continue
        source = source.replace("NOTEBOOK_STAGE = None", f"NOTEBOOK_STAGE = {stage!r}", 1)
        cell["source"] = source.splitlines(keepends=True)
        break
    else:
        raise RuntimeError(f"Canonical notebook lacks stage-binding placeholder: {template}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    return destination


def _copy_subhalo_screen_notebook(production_dir: Path) -> Path:
    """Copy the canonical result-local subhalo-screen viewer into production/.

    Scientific screening is owned by ``utils.subhalo_screen`` and runs inside
    the production backend. The notebook only reviews the generated tables and
    figures, so historical rebuilds never depend on notebook execution. Missing
    canonical templates are explicit production errors rather than silent skips.
    """
    template = Path(__file__).resolve().parents[1] / "notebooks" / "production_subhalo_screen.ipynb"
    if not template.is_file():
        raise FileNotFoundError(f"Canonical production subhalo-screen notebook is missing: {template}")
    return _copy_stage_bound_notebook(template, production_dir / "subhalo_screen.ipynb")


def _load_result_hydra_config(result_root: Path) -> Dict[str, Any]:
    # The inference driver writes its resolved runtime configuration here.
    # Hydra's launch snapshot may live elsewhere or predate geometry resolution.
    path = Path(result_root) / "config.yaml"
    if not path.is_file():
        path = Path(result_root) / ".hydra" / "config.yaml"
    if not path.is_file():
        return {}
    payload = yaml.safe_load(path.read_text()) or {}
    return dict(payload) if isinstance(payload, Mapping) else {}


def _legacy_production_config(result_root: Path, hydra_config: Mapping[str, Any]) -> Mapping[str, Any]:
    production = hydra_config.get("production") if isinstance(hydra_config, Mapping) else None
    if isinstance(production, Mapping):
        return dict(production)
    default_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    defaults = yaml.safe_load(default_path.read_text()) or {}
    production = defaults.get("production", {}) if isinstance(defaults, Mapping) else {}
    if not isinstance(production, Mapping):
        raise RuntimeError("Repository default production configuration is unavailable")
    return dict(production)


def _load_production_rebuild_cache_context(
    result_root: Path, *, stage: str = "final",
) -> Tuple[Dict[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    """Load one evaluation cache plus the effective production/observation config.

    Historical caches may predate explicit production metadata; the same legacy
    fallback used by the report builder is intentionally shared by capability
    assessment so rebuild currentness and report execution cannot disagree.
    """
    result_root = Path(result_root)
    cache_path = result_root / "evaluation" / ("daps/evaluation_data.pt" if stage == "daps" else "evaluation_data.pt")
    if not cache_path.is_file():
        raise RuntimeError(f"Missing canonical evaluation cache: {cache_path}")
    cache = torch.load(cache_path, map_location="cpu")
    if not isinstance(cache, Mapping):
        raise RuntimeError(f"Canonical evaluation cache must contain a mapping: {cache_path}")
    cache = dict(cache)
    hydra_config = _load_result_hydra_config(result_root)
    production_config = cache.get("production_config")
    if production_config is None:
        production_config = _legacy_production_config(result_root, hydra_config)
    observation_meta = cache.get("observation_meta")
    if observation_meta is None:
        observation_meta = _legacy_observation_meta(hydra_config)
    return cache, production_config, observation_meta


def required_production_evaluation_capabilities(
    production_config: Mapping[str, Any],
) -> frozenset[str]:
    """Declare evaluation products required by the enabled production features."""
    cfg = dict(_plain(production_config) or {})
    required = {CAP_OBSERVATION_ENSEMBLE_CORE}

    central_cfg = dict(_plain(cfg.get("central_image", {})) or {})
    if bool(central_cfg.get("enabled", True)):
        required.add(CAP_SOURCE_ONLY_PRE_PSF)
        required.add(CAP_MEASUREMENT_GEOMETRY)
        if bool(central_cfg.get("exclude_arc_mask", True)):
            required.add(CAP_PRODUCTION_ARC_MASK)
        if bool(central_cfg.get("post_psf_diagnostic", True)):
            required.add(CAP_SOURCE_ONLY_POST_PSF)

    return frozenset(required)


def load_and_assess_production_evaluation_cache(result_root: Path, *, stage: str = "final"):
    """Load tensors once for both capability assessment and report rebuilding."""
    context = _load_production_rebuild_cache_context(result_root, stage=stage)
    cache, config, _ = context
    return context, assess_evaluation_cache(cache, required_production_evaluation_capabilities(config))


def assess_production_evaluation_cache(result_root: Path) -> EvaluationCacheAssessment:
    return load_and_assess_production_evaluation_cache(result_root)[1]


def _require_production_evaluation_cache(
    cache: Mapping[str, Any],
    production_config: Mapping[str, Any],
) -> EvaluationCacheAssessment:
    assessment = assess_evaluation_cache(
        cache, required_production_evaluation_capabilities(production_config)
    )
    if assessment.sufficient:
        return assessment
    raise RuntimeError(
        "Evaluation cache is insufficient for the enabled production features: "
        + format_evaluation_cache_assessment(assessment)
        + ". Recover the current evaluation cache from canonical final artifacts "
        "before rebuilding production."
    )


def _legacy_observation_meta(hydra_config: Mapping[str, Any]) -> Mapping[str, Any]:
    data = hydra_config.get("data") if isinstance(hydra_config, Mapping) else None
    if not isinstance(data, Mapping):
        return {}
    # System-info resolution primarily needs the original image path; keeping the
    # data mapping intact also preserves pixel-scale/provenance fields when present.
    return dict(data)


def _parse_tsv_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _legacy_candidate_rows(result_root: Path, expected_count: int) -> List[Dict[str, Any]]:
    """Recover canonical production candidate rows from the historical ranking TSV."""
    path = Path(result_root) / "chi2_ranking.tsv"
    if not path.is_file():
        raise RuntimeError(
            "Legacy result has no production_candidate_rows in evaluation_data.pt and no root chi2_ranking.tsv "
            "from which to recover them. Run the maintained post-evaluation path once before using the review notebook."
        )
    with path.open(newline="") as handle:
        raw_rows = list(csv.DictReader(handle, delimiter="\t"))
    rows: List[Dict[str, Any]] = []
    float_keys = {
        "source_init_amplitude", "chi2", "chi2_minus_nu", "abs_chi2_minus_nu",
        "chi2_per_valid_pixel", "einstein_radius", "source_hlr", "lens_light_hlr",
        "source_amplitude", "lens_light_amplitude",
    }
    int_keys = {"run_id", "nu"}
    for raw in raw_rows:
        row: Dict[str, Any] = dict(raw)
        row["accepted"] = _parse_tsv_bool(raw.get("accepted", False))
        for key in float_keys:
            try:
                row[key] = float(raw.get(key, "nan"))
            except (TypeError, ValueError):
                row[key] = float("nan")
        for key in int_keys:
            try:
                row[key] = int(float(raw.get(key, 0)))
            except (TypeError, ValueError):
                row[key] = 0
        row["sample_id"] = str(raw.get("sample_id", ""))
        row["rejection_reason"] = str(raw.get("rejection_reason", "") or "")
        rows.append(row)
    rows.sort(key=lambda row: (int(row.get("run_id", 0)), _physical_sample_index(row), str(row.get("sample_id", ""))))
    if len(rows) != int(expected_count):
        raise RuntimeError(
            f"Legacy chi2_ranking.tsv contains {len(rows)} rows, expected {expected_count} from evaluation_data.pt"
        )
    if len({str(row.get("sample_id", "")) for row in rows}) != len(rows):
        raise RuntimeError("Legacy chi2_ranking.tsv sample_ids are not unique")
    return rows


def _legacy_source_geometry_rows(cache: Mapping[str, Any], candidate_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Recover source-centroid geometry from cached physical source maps."""
    source = _to_numpy(cache.get("full_source_samples"))
    if source is None or source.ndim < 5:
        raise RuntimeError("Legacy evaluation cache cannot recover source geometry: full_source_samples is missing")
    runs, batch = map(int, source.shape[:2])
    flat = source.reshape(runs * batch, *source.shape[2:])
    fovs = cache.get("fovs", {}) or {}
    fov = float(fovs.get("source", np.nan)) if isinstance(fovs, Mapping) else float("nan")
    center = cache.get("source_grid_center", [0.0, 0.0])
    if not np.isfinite(fov) or fov <= 0.0 or not isinstance(center, (list, tuple)) or len(center) != 2:
        raise RuntimeError("Legacy evaluation cache cannot recover source geometry: source FoV/grid centre is missing")
    cx0, cy0 = float(center[0]), float(center[1])
    rows: List[Dict[str, Any]] = []
    for index, candidate in enumerate(candidate_rows):
        image = _map2d(flat[index])
        h, w = image.shape
        sx = fov / float(max(1, w - 1)); sy = fov / float(max(1, h - 1))
        xcoords = cx0 + (np.arange(w, dtype=float) - 0.5 * (w - 1)) * sx
        ycoords = cy0 + (np.arange(h, dtype=float) - 0.5 * (h - 1)) * sy
        total = float(np.sum(image))
        if total > 0.0:
            flux_x = float(np.sum(image * xcoords[None, :]) / total)
            flux_y = float(np.sum(image * ycoords[:, None]) / total)
        else:
            flux_x, flux_y = cx0, cy0
        dx = flux_x - cx0; dy = flux_y - cy0
        k = int(max(1, min(5, h // 2, w // 2)))
        edge = np.zeros((h, w), dtype=bool)
        edge[:k, :] = True; edge[-k:, :] = True; edge[:, :k] = True; edge[:, -k:] = True
        outer_fraction = float(np.sum(image[edge]) / total) if total > 0.0 else 0.0
        peak = float(np.max(image))
        support = image > (0.01 * peak if peak > 0.0 else np.inf)
        if np.any(support):
            yy, xx = np.nonzero(support)
            margin_pix = float(np.min(np.minimum.reduce([xx, w - 1 - xx, yy, h - 1 - yy])))
            margin_arcsec = margin_pix * min(sx, sy)
        else:
            margin_arcsec = float("nan")
        rows.append({
            "sample_id": str(candidate.get("sample_id", "")),
            "run_id": int(candidate.get("run_id", 0)),
            "sample_index": _physical_sample_index(candidate),
            "accepted": bool(candidate.get("accepted", False)),
            "rejection_reason": str(candidate.get("rejection_reason", "") or ""),
            "source_grid_center_x_arcsec": cx0,
            "source_grid_center_y_arcsec": cy0,
            "source_flux_centroid_x_arcsec": flux_x,
            "source_flux_centroid_y_arcsec": flux_y,
            "flux_centroid_offset_x_arcsec": dx,
            "flux_centroid_offset_y_arcsec": dy,
            "flux_centroid_offset_radius_arcsec": float(np.hypot(dx, dy)),
            "outer_flux_fraction": outer_fraction,
            "support_edge_margin_arcsec": margin_arcsec,
        })
    return rows


def _resolve_central_image_peak_ratio_threshold(root: Path, central_cfg: Mapping[str, Any]) -> float:
    """Use the saved central-kappa relative floor for production classification."""
    config_path = Path(root) / "config.yaml"
    run_cfg = (
        yaml.safe_load(config_path.read_text()) or {}
        if config_path.is_file() else _load_result_hydra_config(Path(root))
    )
    regularizers = run_cfg.get("task", {}).get("operator", {}).get("regularizers", {})
    thresholds = []
    for entry in regularizers.get("image_plane", []) or []:
        if entry.get("name") != "central_lensed_source_exclusion":
            continue
        if "convergence" not in (entry.get("target_variables", []) or []):
            continue
        if float(entry.get("weight", 0.0)) <= 0.0:
            continue
        stage_weight = entry.get("stage_weight")
        if isinstance(stage_weight, Mapping) and not any(float(v) > 0.0 for v in stage_weight.values()):
            continue
        if entry.get("source_floor_mode") != "relative_arc_peak":
            continue
        if entry.get("source_field_domain", "post_psf") != "pre_psf":
            raise ValueError("Production intrinsic central-image threshold requires a pre_psf regularizer")
        thresholds.append(float(entry["source_floor_relative_arc_peak"]))
    if len(set(thresholds)) > 1:
        raise ValueError("Central-kappa regularizers have conflicting relative arc-peak thresholds")
    threshold = thresholds[0] if thresholds else float(central_cfg.get("peak_ratio_threshold", 0.01))
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("Central-image peak-ratio threshold must be finite and > 0")
    return threshold


def build_production_report(
    *,
    root: Path,
    candidate_rows: Sequence[Mapping[str, Any]],
    source_geometry_rows: Sequence[Mapping[str, Any]],
    y_target_flat,
    sigma_flat,
    mask_flat,
    full_y_flat,
    source_only_pre_psf_flat=None,
    source_only_flat,
    source_flat,
    convergence_flat,
    lens_light_flat,
    source_pixel_scale: float,
    convergence_pixel_scale: float,
    lens_light_pixel_scale: float,
    measurement_center_yx: Optional[Tuple[float, float]],
    measurement_shape_hw: Optional[Tuple[int, int]],
    production_config: Optional[Mapping[str, Any]],
    observation_meta: Optional[Mapping[str, Any]],
    lens_light_reference_geometry: Optional[Mapping[str, Any]] = None,
    lens_light_reference_measurement=None,
    lens_light_reference=None,
    measurement_pixel_scale: Optional[float] = None,
    arc_mask=None,
    component_ownership: Optional[Mapping[str, Any]] = None,
    refresh_review_notebook: bool = False,
    intensity_endpoint_statistics=None,
    intensity_amplitudes=None,
    numerical_cache=None,
    production_dir_override: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg = _plain(production_config) or {}
    if not bool(cfg.get("enabled", True)):
        return {"enabled": False}
    validate_production_mass_windows(cfg)
    ownership = _normalize_component_ownership(component_ownership)
    root = Path(root); production_dir = Path(production_dir_override) if production_dir_override is not None else root / "production"; production_dir.mkdir(parents=True, exist_ok=True)
    # This file is also the maintenance tool's completion/currentness signal.
    # A failed rebuild must not leave an older success signal over partial output.
    capabilities_path = production_dir / "capabilities.json"
    capabilities_path.unlink(missing_ok=True)

    # Materialize the result-local viewers before expensive diagnostics. This is
    # shared by ordinary production and cache/recovery rebuilds, so a partially
    # failed later diagnostic does not leave an otherwise inspectable production
    # tree without its canonical notebooks.
    review_notebook, subhalo_screen_notebook = _ensure_production_notebooks(
        production_dir, refresh=bool(refresh_review_notebook),
    )

    system_info = resolve_system_info(
        config=cfg.get("system_info", {}),
        observation_meta=observation_meta,
        repo_root=Path(__file__).resolve().parents[1],
        # Production is diagnostic post-processing of an already reconstructed
        # ensemble.  Old/external results are therefore allowed to recover a
        # maintained identity from their result path, or finally use the local
        # result-directory name.  This fallback carries no redshift/WCS science.
        identity_candidates=(str(root),),
        fallback_system_id=root.name,
    )
    cosmology = _plain(cfg.get("cosmology", {})) or {}
    h0 = float(cosmology.get("h0_km_s_mpc", DEFAULT_H0_KM_S_MPC)); omega_m = float(cosmology.get("omega_m", DEFAULT_OMEGA_M))
    prior_ref = _plain(cfg.get("kappa_prior_reference", {})) or {}
    epl_cfg = _plain(cfg.get("epl", {})) or {}
    epl_fit_radius_re = tuple(float(v) for v in epl_cfg.get("fit_radius_re", [0.5, 1.5]))
    if len(epl_fit_radius_re) != 2 or not (0.0 < epl_fit_radius_re[0] < epl_fit_radius_re[1]):
        raise ValueError("production.epl.fit_radius_re must contain two positive increasing values")
    epl_max_center_offset_re = float(epl_cfg.get("max_center_offset_re", 0.5))
    if not np.isfinite(epl_max_center_offset_re) or epl_max_center_offset_re <= 0.0:
        raise ValueError("production.epl.max_center_offset_re must be positive and finite")
    epl_implied_re_fraction_review = float(epl_cfg.get("implied_re_fraction_review", 0.10))
    if not np.isfinite(epl_implied_re_fraction_review) or epl_implied_re_fraction_review <= 0.0:
        raise ValueError("production.epl.implied_re_fraction_review must be positive and finite")
    epl_center_bound_review_fraction = float(epl_cfg.get("center_bound_review_fraction", 0.90))
    if not (0.0 < epl_center_bound_review_fraction <= 1.0):
        raise ValueError("production.epl.center_bound_review_fraction must lie in (0,1]")

    radial_cfg = _plain(cfg.get("radial_mass_structure", {})) or {}
    radial_enabled = bool(radial_cfg.get("enabled", True))
    radial_range_re = tuple(float(v) for v in radial_cfg.get("radius_range_re", [0.2, 2.2]))
    if len(radial_range_re) != 2 or not (0.0 < radial_range_re[0] < radial_range_re[1]):
        raise ValueError("production.radial_mass_structure.radius_range_re must contain two positive increasing values")
    radial_annulus_width_re = float(radial_cfg.get("annulus_width_re", 0.2))
    radial_slope_window_re = float(radial_cfg.get("slope_window_re", 0.4))
    radial_min_shape_pixels = int(radial_cfg.get("min_shape_pixels", 24))
    radial_min_slope_bins = int(radial_cfg.get("min_slope_bins", 4))
    if not np.isfinite(radial_annulus_width_re) or radial_annulus_width_re <= 0.0:
        raise ValueError("production.radial_mass_structure.annulus_width_re must be positive and finite")
    if not np.isfinite(radial_slope_window_re) or radial_slope_window_re <= 0.0:
        raise ValueError("production.radial_mass_structure.slope_window_re must be positive and finite")
    if radial_min_shape_pixels < 3 or radial_min_slope_bins < 2:
        raise ValueError("production.radial_mass_structure minimum sample counts are too small")
    radial_summary_regions_cfg = _plain(radial_cfg.get("summary_regions", {})) or {}
    radial_summary_regions = {
        "inner": tuple(float(v) for v in radial_summary_regions_cfg.get("inner", [0.2, 0.5])),
        "einstein": tuple(float(v) for v in radial_summary_regions_cfg.get("einstein", [0.8, 1.2])),
        "outer": tuple(float(v) for v in radial_summary_regions_cfg.get("outer", [1.5, 2.0])),
    }
    for name, region in radial_summary_regions.items():
        if len(region) != 2 or not (radial_range_re[0] <= region[0] < region[1] <= radial_range_re[1]):
            raise ValueError(
                f"production.radial_mass_structure.summary_regions.{name} must lie within radius_range_re"
            )

    iso_cfg = _plain(cfg.get("isodensity_structure", {})) or {}
    iso_enabled = bool(iso_cfg.get("enabled", True))
    if {"pa_reliable_q_max", "pa_reliable_mismatch_max"} & set(iso_cfg):
        warnings.warn(
            "Legacy isodensity PA thresholds in the saved production config are ignored; "
            "PA eligibility now depends on successful fits only.",
            UserWarning,
            stacklevel=2,
        )
    iso_target_radii_re = extended_contour_targets(iso_cfg.get("target_radii_re"))
    if (not iso_target_radii_re or any((not np.isfinite(v) or v <= 0.0) for v in iso_target_radii_re)
            or any(b <= a for a, b in zip(iso_target_radii_re[:-1], iso_target_radii_re[1:]))):
        raise ValueError("production.isodensity_structure.target_radii_re must be positive and strictly increasing")
    iso_max_center_offset_re = float(iso_cfg.get("max_center_offset_re", 0.25))
    iso_min_contour_points = int(iso_cfg.get("minimum_contour_points", 12))
    iso_arc_azimuth_bins = int(iso_cfg.get("arc_azimuth_bins", 72))
    iso_arc_half_width_re = float(iso_cfg.get("arc_support_half_width_re", 0.10))
    if not np.isfinite(iso_max_center_offset_re) or iso_max_center_offset_re <= 0.0:
        raise ValueError("production.isodensity_structure.max_center_offset_re must be positive and finite")
    if iso_min_contour_points < 8:
        raise ValueError("production.isodensity_structure.minimum_contour_points must be >= 8")
    if iso_arc_azimuth_bins < 8:
        raise ValueError("production.isodensity_structure.arc_azimuth_bins must be >= 8")
    if not np.isfinite(iso_arc_half_width_re) or iso_arc_half_width_re <= 0.0:
        raise ValueError("production.isodensity_structure.arc_support_half_width_re must be positive and finite")

    central_cfg = _plain(cfg.get("central_image", {})) or {}
    central_enabled = bool(central_cfg.get("enabled", True))
    central_aperture_radius_arcsec = float(central_cfg.get("aperture_radius_arcsec", 0.20))
    central_exclude_arc_mask = bool(central_cfg.get("exclude_arc_mask", True))
    central_post_psf_diagnostic = bool(central_cfg.get("post_psf_diagnostic", True))
    central_peak_ratio_threshold = _resolve_central_image_peak_ratio_threshold(root, central_cfg)
    if not np.isfinite(central_aperture_radius_arcsec) or central_aperture_radius_arcsec <= 0.0:
        raise ValueError("production.central_image.aperture_radius_arcsec must be positive and finite")
    if not np.isfinite(central_peak_ratio_threshold) or central_peak_ratio_threshold <= 0.0:
        raise ValueError("production.central_image.peak_ratio_threshold must be finite and > 0")

    qc_cfg = _plain(cfg.get("qc", {})) or {}
    mode_collection_size = int(qc_cfg.get("mode_collection_size", 5))
    if mode_collection_size < 1:
        raise ValueError("production.qc.mode_collection_size must be >= 1")
    fractional_support_floor = float(qc_cfg.get("fractional_support_floor", 1.0e-3))
    if not np.isfinite(fractional_support_floor) or not (0.0 <= fractional_support_floor < 1.0):
        raise ValueError("production.qc.fractional_support_floor must be finite and in [0,1)")

    critical_cfg = _plain(cfg.get("critical_curve", {})) or {}
    critical_enabled = bool(critical_cfg.get("enabled", True))
    critical_require_enclosing = bool(critical_cfg.get("require_enclosing_center", True))
    critical_reject_boundary = bool(critical_cfg.get("reject_boundary_touching", True))
    critical_boundary_margin = float(critical_cfg.get("boundary_margin_pixels", 1.0))
    if not np.isfinite(critical_boundary_margin) or critical_boundary_margin < 0.0:
        raise ValueError("production.critical_curve.boundary_margin_pixels must be finite and >= 0")

    src = _to_numpy(source_flat); conv = _to_numpy(convergence_flat); light = _to_numpy(lens_light_flat)
    yhat = _to_numpy(full_y_flat)
    ysrc_pre = _to_numpy(source_only_pre_psf_flat)
    ysrc_post = _to_numpy(source_only_flat)
    target = _to_numpy(y_target_flat)
    sigma = _to_numpy(sigma_flat); valid_mask = _to_numpy(mask_flat)
    n = int(src.shape[0])
    if len(candidate_rows) != n:
        raise ValueError(f"candidate_rows={len(candidate_rows)} do not match production sample count={n}")
    geometry_by_id = {str(row["sample_id"]): dict(row) for row in source_geometry_rows}

    selection = _read_or_create_selection(production_dir / "selection.yaml")
    selection_rows, selected = _resolve_selection(candidate_rows, selection)
    _write_tsv(production_dir / "selection_effective.tsv", selection_rows)

    if measurement_center_yx is not None and measurement_shape_hw is not None:
        if measurement_pixel_scale is None:
            raise ValueError("Production centre mapping requires measurement_pixel_scale")
        convergence_center = map_center_yx_between_grids(
            measurement_center_yx, measurement_shape_hw, tuple(conv.shape[-2:]),
            source_pixel_scale=measurement_pixel_scale,
            target_pixel_scale=convergence_pixel_scale,
        )
    else:
        convergence_center = (0.5 * (conv.shape[-2] - 1), 0.5 * (conv.shape[-1] - 1))

    from time import perf_counter
    from utils.mass_fit_cache import MassFitCache
    from utils.numerical_cache import production_numerical_cache, cached_epl_pair, cached_profile
    numerical_started = perf_counter()
    if numerical_cache is None:
        numerical_cache = production_numerical_cache(root)
    fit_cache = MassFitCache(Path(root)/"evaluation"/"production_cache"/"mass_fits")
    fixed_fits: List[EffectiveEPLFit] = []
    free_fits: List[EffectiveEPLFit] = []
    radial_profiles: List[Optional[RadialMassStructureProfile]] = []
    isodensity_profiles: List[Optional[IsodensityStructureProfile]] = []
    arc_support_profiles: List[Optional[np.ndarray]] = []
    critical_results: List[Optional[CriticalCurveResult]] = []
    sample_rows: List[Dict[str, Any]] = []
    for i, base in enumerate(candidate_rows):
        er = float(base.get("einstein_radius", np.nan))
        critical_result = None
        if critical_enabled:
            critical_result = cached_profile(numerical_cache, critical_curve_area_einstein_radius,
                _map2d(conv[i]),
                pixel_scale_arcsec=float(convergence_pixel_scale),
                require_enclosing_center=critical_require_enclosing,
                reject_boundary_touching=critical_reject_boundary,
                boundary_margin_pixels=critical_boundary_margin,
            )
        critical_results.append(critical_result)
        critical_er = float("nan") if critical_result is None else float(critical_result.radius_arcsec)
        critical_area = float("nan") if critical_result is None else float(critical_result.area_arcsec2)
        critical_kappa_area = (
            cached_profile(numerical_cache, critical_curve_enclosed_kappa_area_arcsec2,
                _map2d(conv[i]), result=critical_result,
                pixel_scale_arcsec=float(convergence_pixel_scale),
                supersampling=8,
            )
            if critical_result is not None and critical_result.valid else np.nan
        )
        critical_mean_kappa = (
            critical_kappa_area / critical_area
            if np.isfinite(critical_kappa_area) and np.isfinite(critical_area) and critical_area > 0.0 else np.nan
        )
        critical_delta = critical_er - er if np.isfinite(critical_er) and np.isfinite(er) else np.nan
        critical_fraction = critical_delta / er if np.isfinite(critical_delta) and er != 0.0 else np.nan
        sid = str(base["sample_id"]); geometry = geometry_by_id.get(sid, {})
        batch_index = int(sid.rsplit("sample", 1)[-1]) if "sample" in sid else 0
        lens_center = _production_lens_light_center(
            geometry=lens_light_reference_geometry,
            batch_index=batch_index,
            measurement_center_yx=measurement_center_yx,
            measurement_shape_hw=measurement_shape_hw,
            measurement_pixel_scale=measurement_pixel_scale,
            convergence_shape_hw=tuple(conv.shape[-2:]),
            convergence_center_yx=convergence_center,
            convergence_pixel_scale=convergence_pixel_scale,
            lens_light_image=None if light is None else light[i],
            lens_light_pixel_scale=lens_light_pixel_scale,
        )
        reconstructed_light_center_xy = (
            _flux_centroid_model_xy(light[i], float(lens_light_pixel_scale))
            if light is not None and lens_light_pixel_scale is not None
            else None
        )
        reconstructed_light_x = (
            float(reconstructed_light_center_xy[0])
            if reconstructed_light_center_xy is not None else np.nan
        )
        reconstructed_light_y = (
            float(reconstructed_light_center_xy[1])
            if reconstructed_light_center_xy is not None else np.nan
        )
        reference_to_reconstructed_light_offset = (
            float(np.hypot(
                reconstructed_light_x - float(lens_center["x_arcsec"]),
                reconstructed_light_y - float(lens_center["y_arcsec"]),
            ))
            if reconstructed_light_center_xy is not None
            and lens_center.get("source") == "active_lens_light_reference_geometry"
            and bool(lens_center.get("available", False))
            else np.nan
        )
        epl_center = lens_center["center_yx_convergence"]
        fixed, free = cached_epl_pair(fit_cache, fit_effective_epl, conv[i],
            pixel_scale=convergence_pixel_scale, einstein_radius_arcsec=er, center_yx=epl_center,
            fit_radius_factors=epl_fit_radius_re, max_center_offset_re=epl_max_center_offset_re)
        fixed_fits.append(fixed); free_fits.append(free)
        kappa_peak_yx = einstein_radius_auto_center_yx(
            torch.as_tensor(_map2d(conv[i]), dtype=torch.float64)[None]
        )[0].detach().cpu().numpy()
        kappa_peak_y = float(kappa_peak_yx[0]); kappa_peak_x = float(kappa_peak_yx[1])
        if free.success:
            free_center_offset_from_reference_arcsec = float(np.hypot(
                free.center_y_pix - float(epl_center[0]),
                free.center_x_pix - float(epl_center[1]),
            ) * convergence_pixel_scale)
            free_center_offset_from_kappa_peak_arcsec = float(np.hypot(
                free.center_y_pix - kappa_peak_y,
                free.center_x_pix - kappa_peak_x,
            ) * convergence_pixel_scale)
            allowed_component_offset_arcsec = float(epl_max_center_offset_re) * er
            free_center_bound_fraction = (
                max(abs(float(free.center_offset_y_arcsec)), abs(float(free.center_offset_x_arcsec)))
                / allowed_component_offset_arcsec
                if np.isfinite(allowed_component_offset_arcsec) and allowed_component_offset_arcsec > 0.0
                else np.nan
            )
        else:
            free_center_offset_from_reference_arcsec = np.nan
            free_center_offset_from_kappa_peak_arcsec = np.nan
            free_center_bound_fraction = np.nan
        radial_profile_result: Optional[RadialMassStructureProfile] = None
        if radial_enabled and free.success and np.isfinite(er) and er > 0.0:
            radial_profile_result = cached_profile(numerical_cache, radial_mass_structure_profile,
                conv[i],
                pixel_scale=convergence_pixel_scale,
                einstein_radius_arcsec=er,
                center_yx=(free.center_y_pix, free.center_x_pix),
                radius_range_re=radial_range_re,
                annulus_width_re=radial_annulus_width_re,
                slope_window_re=radial_slope_window_re,
                min_shape_pixels=radial_min_shape_pixels,
                min_slope_bins=radial_min_slope_bins,
                initial_q=free.q,
                initial_pa_image_deg=free.pa_image_deg,
            )
        radial_profiles.append(radial_profile_result)
        radial_regions = {
            name: _radial_profile_region_summary(
                radial_profile_result, region,
            )
            for name, region in radial_summary_regions.items()
        }

        isodensity_profile_result: Optional[IsodensityStructureProfile] = None
        arc_support_result: Optional[np.ndarray] = None
        if iso_enabled and free.success and np.isfinite(er) and er > 0.0:
            isodensity_profile_result = cached_profile(numerical_cache, isodensity_structure_profile,
                conv[i],
                pixel_scale=convergence_pixel_scale,
                einstein_radius_arcsec=er,
                center_yx=(free.center_y_pix, free.center_x_pix),
                target_radii_re=iso_target_radii_re,
                initial_q=free.q,
                initial_pa_image_deg=free.pa_image_deg,
                max_center_offset_re=iso_max_center_offset_re,
                minimum_contour_points=iso_min_contour_points,
            )
            arc_mask_2d = _arc_mask_2d_for_batch(arc_mask, batch_index, tuple(conv.shape[-2:]))
            arc_support_result = _arc_azimuth_support_profile(
                arc_mask_2d,
                center_yx=(free.center_y_pix, free.center_x_pix),
                einstein_radius_arcsec=er,
                pixel_scale=convergence_pixel_scale,
                radii_re=iso_target_radii_re,
                annulus_half_width_re=iso_arc_half_width_re,
                azimuth_bins=iso_arc_azimuth_bins,
            )
        isodensity_profiles.append(isodensity_profile_result)
        arc_support_profiles.append(arc_support_result)
        iso_einstein = _isodensity_region_summary(isodensity_profile_result, radial_summary_regions["einstein"])
        iso_twist, iso_twist_r_min, iso_twist_r_max = _isodensity_twist_span(isodensity_profile_result)
        if isodensity_profile_result is None:
            iso_valid_fraction = np.nan
        else:
            iso_valid_fraction = float(np.mean(np.asarray(isodensity_profile_result.free_fit_success, dtype=bool)))
        if arc_support_result is None:
            arc_coverage_einstein = np.nan
        else:
            iso_r = np.asarray(iso_target_radii_re, dtype=float)
            lo_iso, hi_iso = radial_summary_regions["einstein"]
            iso_mask = (iso_r >= float(lo_iso)) & (iso_r <= float(hi_iso))
            vals = np.asarray(arc_support_result, dtype=float)[iso_mask]
            vals = vals[np.isfinite(vals)]
            arc_coverage_einstein = float(np.median(vals)) if vals.size else np.nan

        fixed_implied_re = effective_epl_einstein_radius_arcsec(
            fixed, reference_einstein_radius_arcsec=er
        )
        fixed_implied_delta = fixed_implied_re - er if np.isfinite(fixed_implied_re) and np.isfinite(er) else np.nan
        fixed_implied_fraction = fixed_implied_delta / er if np.isfinite(fixed_implied_delta) and er != 0.0 else np.nan
        free_implied_re = effective_epl_einstein_radius_arcsec(
            free, reference_einstein_radius_arcsec=er
        )
        free_implied_fraction = (free_implied_re - er) / er if np.isfinite(free_implied_re) and np.isfinite(er) and er != 0.0 else np.nan

        morphology = source_component_metrics(src[i])
        lens_q, lens_pa = _lens_light_shape_at_radius(lens_light_reference_geometry, batch_index, er)
        lens_pa_sky = image_pa_to_sky_pa_deg(lens_pa, system_info) if np.isfinite(lens_pa) else None
        pa_sky = image_pa_to_sky_pa_deg(fixed.pa_image_deg, system_info) if fixed.success else None
        free_pa_sky = image_pa_to_sky_pa_deg(free.pa_image_deg, system_info) if free.success else None
        fixed_free_delta_q = free.q - fixed.q if fixed.success and free.success else np.nan
        fixed_free_delta_pa = folded_pa_difference_deg(free.pa_image_deg, fixed.pa_image_deg)
        fixed_free_delta_gamma = free.gamma_prime - fixed.gamma_prime if fixed.success and free.success else np.nan
        fixed_free_mismatch_improvement = (
            fixed.mismatch_log_rms - free.mismatch_log_rms
            if fixed.success and free.success
            and np.isfinite(fixed.mismatch_log_rms) and np.isfinite(free.mismatch_log_rms)
            else np.nan
        )
        fixed_free_mismatch_improvement_fraction = (
            fixed_free_mismatch_improvement / fixed.mismatch_log_rms
            if np.isfinite(fixed_free_mismatch_improvement)
            and np.isfinite(fixed.mismatch_log_rms)
            and fixed.mismatch_log_rms > 0.0
            else np.nan
        )
        fixed_free_robust_cost_improvement = (
            fixed.robust_cost_per_fit_pixel - free.robust_cost_per_fit_pixel
            if fixed.success and free.success
            and np.isfinite(fixed.robust_cost_per_fit_pixel)
            and np.isfinite(free.robust_cost_per_fit_pixel)
            else np.nan
        )
        z_l = system_info.lens_redshift; z_s = system_info.primary_source_redshift
        if z_l is not None:
            re_kpc = float(arcsec_to_kpc(er, z_l, h0=h0, omega_m=omega_m)) if np.isfinite(er) else np.nan
            lens_hlr_kpc = float(arcsec_to_kpc(float(base.get("lens_light_hlr", np.nan)), z_l, h0=h0, omega_m=omega_m))
        else:
            re_kpc = lens_hlr_kpc = np.nan
        source_hlr_kpc = (
            float(arcsec_to_kpc(float(base.get("source_hlr", np.nan)), z_s, h0=h0, omega_m=omega_m)) if z_s is not None else np.nan
        )
        einstein_mass = (
            circularized_einstein_mass_msun(er, z_l, z_s, h0=h0, omega_m=omega_m)
            if z_l is not None and z_s is not None and np.isfinite(er) else np.nan
        )
        einstein_mass_log10 = (
            float(np.log10(einstein_mass)) if np.isfinite(einstein_mass) and einstein_mass > 0.0 else np.nan
        )
        critical_curve_mass = (
            projected_mass_from_kappa_area_msun(
                critical_kappa_area, z_l, z_s, h0=h0, omega_m=omega_m
            )
            if z_l is not None and z_s is not None and np.isfinite(critical_kappa_area) else np.nan
        )
        critical_curve_mass_log10 = (
            float(np.log10(critical_curve_mass))
            if np.isfinite(critical_curve_mass) and critical_curve_mass > 0.0 else np.nan
        )
        mass_light_sky = (
            image_offset_to_sky_offsets_arcsec(
                float(free.center_offset_x_arcsec), float(free.center_offset_y_arcsec), system_info
            )
            if free.success and lens_center["available"] else None
        )
        mass_light_east = np.nan if mass_light_sky is None else float(mass_light_sky[0])
        mass_light_north = np.nan if mass_light_sky is None else float(mass_light_sky[1])
        lens_r50 = float(base.get("lens_light_hlr", np.nan))
        lens_r50_over_er = lens_r50 / er if np.isfinite(lens_r50) and np.isfinite(er) and er > 0.0 else np.nan
        steal = _lens_light_stealing_fraction(yhat[i], None if ysrc_post is None else ysrc_post[i], lens_light_reference_measurement, arc_mask, batch_index)
        radial_pa_sky = {
            name: (
                image_pa_to_sky_pa_deg(values["pa_image_deg"], system_info)
                if np.isfinite(values["pa_image_deg"]) else None
            )
            for name, values in radial_regions.items()
        }
        radial_pa_reliable_sky = {
            name: (
                image_pa_to_sky_pa_deg(values["pa_reliable_image_deg"], system_info)
                if np.isfinite(values["pa_reliable_image_deg"]) else None
            )
            for name, values in radial_regions.items()
        }
        iso_pa_sky = (
            image_pa_to_sky_pa_deg(iso_einstein["free_pa_image_deg"], system_info)
            if np.isfinite(iso_einstein["free_pa_image_deg"]) else None
        )
        selection_row = selection_rows[i]
        row = {
            "run_id": int(base.get("run_id", 0)), "sample_id": sid,
            "hard_valid": bool(selection_row["hard_valid"]), "auto_selected": bool(base.get("accepted", False)),
            "manual_state": selection_row["manual_decision"], "effective_selected": bool(selected[i]),
            "selection_reason": selection_row["effective_reason"],
            "qc_flags": "",
            "chi2": float(base.get("chi2", np.nan)), "nu": int(base.get("nu", 0)),
            "weighted_residual_statistic": float(base.get("chi2_per_valid_pixel", np.nan)),
            "einstein_radius_arcsec": er, "einstein_radius_kpc": re_kpc,
            "einstein_mass_msun": einstein_mass, "einstein_mass_log10_msun": einstein_mass_log10,
            "einstein_radius_critical_arcsec": critical_er,
            "einstein_radius_critical_area_arcsec2": critical_area,
            "critical_curve_kappa_area_arcsec2": critical_kappa_area,
            "critical_curve_mean_kappa": critical_mean_kappa,
            "critical_curve_mass_msun": critical_curve_mass,
            "critical_curve_mass_log10_msun": critical_curve_mass_log10,
            "einstein_radius_critical_minus_mean_arcsec": critical_delta,
            "einstein_radius_critical_minus_mean_fraction": critical_fraction,
            "critical_curve_status": "disabled" if critical_result is None else critical_result.status,
            "critical_curve_num_candidate_loops": 0 if critical_result is None else int(critical_result.num_candidate_loops),
            "critical_curve_num_enclosing_loops": 0 if critical_result is None else int(critical_result.num_enclosing_loops),
            "critical_curve_selected_encloses_center": False if critical_result is None else bool(critical_result.selected_encloses_center),
            "critical_curve_boundary_valid": False if critical_result is None else bool(critical_result.boundary_valid),
            "source_hlr_arcsec": float(base.get("source_hlr", np.nan)), "source_hlr_kpc": source_hlr_kpc,
            "source_amplitude": float(base.get("source_amplitude", np.nan)),
            "source_init_amplitude": float(base.get("source_init_amplitude", np.nan)),
            "source_grid_center_x_arcsec": geometry.get("source_grid_center_x_arcsec", np.nan),
            "source_grid_center_y_arcsec": geometry.get("source_grid_center_y_arcsec", np.nan),
            "source_centroid_x_arcsec": geometry.get("source_flux_centroid_x_arcsec", np.nan),
            "source_centroid_y_arcsec": geometry.get("source_flux_centroid_y_arcsec", np.nan),
            "source_centroid_radius_arcsec": (
                float(np.hypot(
                    float(geometry.get("source_flux_centroid_x_arcsec", np.nan)),
                    float(geometry.get("source_flux_centroid_y_arcsec", np.nan)),
                ))
                if np.isfinite(float(geometry.get("source_flux_centroid_x_arcsec", np.nan)))
                and np.isfinite(float(geometry.get("source_flux_centroid_y_arcsec", np.nan)))
                else np.nan
            ),
            "source_centroid_offset_x_arcsec": geometry.get("flux_centroid_offset_x_arcsec", np.nan),
            "source_centroid_offset_y_arcsec": geometry.get("flux_centroid_offset_y_arcsec", np.nan),
            "source_centroid_offset_radius_arcsec": geometry.get("flux_centroid_offset_radius_arcsec", np.nan),
            "source_outer_flux_fraction": geometry.get("outer_flux_fraction", np.nan),
            "source_support_edge_margin_arcsec": geometry.get("support_edge_margin_arcsec", np.nan),
            "source_component_count": morphology["significant_connected_component_count"],
            "source_main_component_flux_fraction": morphology["main_peak_component_flux_fraction"],
            "source_detached_flux_fraction": morphology["detached_significant_flux_fraction"],
            "source_second_component_flux_fraction": morphology["second_largest_component_flux_fraction"],
            "lens_light_hlr_arcsec": float(base.get("lens_light_hlr", np.nan)), "lens_light_hlr_kpc": lens_hlr_kpc,
            "lens_light_amplitude": float(base.get("lens_light_amplitude", np.nan)),
            "lens_light_source_stealing_fraction": steal,
            "mass_scalar_version": MASS_SCALAR_VERSION,
            "effective_epl_parameter_diagnostics": json.dumps(fixed.parameter_diagnostics, sort_keys=True),
            "effective_epl_free_parameter_diagnostics": json.dumps(free.parameter_diagnostics, sort_keys=True),
            "effective_epl_q": fixed.q, "effective_epl_pa_image_deg": fixed.pa_image_deg,
            "effective_epl_pa_sky_deg": np.nan if pa_sky is None else float(pa_sky),
            "effective_epl_t": fixed.t, "effective_epl_gamma_prime": fixed.gamma_prime,
            "effective_epl_robust_cost_per_fit_pixel": fixed.robust_cost_per_fit_pixel,
            "effective_epl_fit_r_min_arcsec": fixed.fit_r_min_arcsec,
            "effective_epl_fit_requested_r_min_arcsec": fixed.fit_requested_r_min_arcsec,
            "effective_epl_fit_requested_r_max_arcsec": fixed.fit_requested_r_max_arcsec,
            "effective_epl_fit_max_enclosed_radius_arcsec": fixed.fit_max_enclosed_radius_arcsec,
            "effective_epl_fit_r_max_arcsec": fixed.fit_r_max_arcsec,
            "effective_epl_implied_einstein_radius_arcsec": fixed_implied_re,
            "effective_epl_implied_minus_mean_arcsec": fixed_implied_delta,
            "effective_epl_implied_minus_mean_fraction": fixed_implied_fraction,
            "effective_epl_free_q": free.q,
            "effective_epl_free_pa_image_deg": free.pa_image_deg,
            "effective_epl_free_pa_sky_deg": np.nan if free_pa_sky is None else float(free_pa_sky),
            "effective_epl_free_t": free.t,
            "effective_epl_free_gamma_prime": free.gamma_prime,
            "effective_epl_free_mismatch": free.mismatch_log_rms,
            "effective_epl_free_robust_cost_per_fit_pixel": free.robust_cost_per_fit_pixel,
            "effective_epl_fixed_free_mismatch_improvement": fixed_free_mismatch_improvement,
            "effective_epl_fixed_free_mismatch_improvement_fraction": fixed_free_mismatch_improvement_fraction,
            "effective_epl_fixed_free_robust_cost_improvement": fixed_free_robust_cost_improvement,
            "effective_epl_free_implied_einstein_radius_arcsec": free_implied_re,
            "effective_epl_free_implied_minus_mean_fraction": free_implied_fraction,
            "effective_epl_reference_center_y_pix": float(epl_center[0]),
            "effective_epl_reference_center_x_pix": float(epl_center[1]),
            "effective_epl_free_center_y_pix": free.center_y_pix if free.success else np.nan,
            "effective_epl_free_center_x_pix": free.center_x_pix if free.success else np.nan,
            "kappa_peak_center_y_pix": kappa_peak_y,
            "kappa_peak_center_x_pix": kappa_peak_x,
            "effective_epl_free_center_offset_from_reference_arcsec": free_center_offset_from_reference_arcsec,
            "effective_epl_free_center_offset_from_kappa_peak_arcsec": free_center_offset_from_kappa_peak_arcsec,
            "effective_epl_free_center_bound_fraction": free_center_bound_fraction,
            "effective_epl_free_center_near_bound": bool(
                np.isfinite(free_center_bound_fraction)
                and free_center_bound_fraction >= epl_center_bound_review_fraction
            ),
            "effective_epl_fixed_free_delta_q": fixed_free_delta_q,
            "effective_epl_fixed_free_delta_pa_deg": fixed_free_delta_pa,
            "effective_epl_fixed_free_delta_gamma_prime": fixed_free_delta_gamma,
            "mass_q_inner": radial_regions["inner"]["q"],
            "mass_q_einstein": radial_regions["einstein"]["q"],
            "mass_q_outer": radial_regions["outer"]["q"],
            "mass_pa_inner_image_deg": radial_regions["inner"]["pa_image_deg"],
            "mass_pa_einstein_image_deg": radial_regions["einstein"]["pa_image_deg"],
            "mass_pa_outer_image_deg": radial_regions["outer"]["pa_image_deg"],
            "mass_pa_inner_sky_deg": np.nan if radial_pa_sky["inner"] is None else float(radial_pa_sky["inner"]),
            "mass_pa_einstein_sky_deg": np.nan if radial_pa_sky["einstein"] is None else float(radial_pa_sky["einstein"]),
            "mass_pa_outer_sky_deg": np.nan if radial_pa_sky["outer"] is None else float(radial_pa_sky["outer"]),
            "mass_pa_inner_reliable_image_deg": radial_regions["inner"]["pa_reliable_image_deg"],
            "mass_pa_einstein_reliable_image_deg": radial_regions["einstein"]["pa_reliable_image_deg"],
            "mass_pa_outer_reliable_image_deg": radial_regions["outer"]["pa_reliable_image_deg"],
            "mass_pa_inner_reliable_sky_deg": np.nan if radial_pa_reliable_sky["inner"] is None else float(radial_pa_reliable_sky["inner"]),
            "mass_pa_einstein_reliable_sky_deg": np.nan if radial_pa_reliable_sky["einstein"] is None else float(radial_pa_reliable_sky["einstein"]),
            "mass_pa_outer_reliable_sky_deg": np.nan if radial_pa_reliable_sky["outer"] is None else float(radial_pa_reliable_sky["outer"]),
            "mass_pa_inner_reliable_fraction": radial_regions["inner"]["pa_reliable_fraction"],
            "mass_pa_einstein_reliable_fraction": radial_regions["einstein"]["pa_reliable_fraction"],
            "mass_pa_outer_reliable_fraction": radial_regions["outer"]["pa_reliable_fraction"],
            "mass_gamma_prime_inner": radial_regions["inner"]["gamma_prime"],
            "mass_gamma_prime_einstein": radial_regions["einstein"]["gamma_prime"],
            "mass_gamma_prime_outer": radial_regions["outer"]["gamma_prime"],
            "mass_shape_mismatch_inner": radial_regions["inner"]["mismatch"],
            "mass_shape_mismatch_einstein": radial_regions["einstein"]["mismatch"],
            "mass_shape_mismatch_outer": radial_regions["outer"]["mismatch"],
            "mass_delta_q_outer_minus_inner": (
                radial_regions["outer"]["q"] - radial_regions["inner"]["q"]
                if np.isfinite(radial_regions["outer"]["q"]) and np.isfinite(radial_regions["inner"]["q"]) else np.nan
            ),
            "mass_pa_twist_inner_outer_deg": folded_pa_difference_deg(
                radial_regions["outer"]["pa_image_deg"], radial_regions["inner"]["pa_image_deg"]
            ),
            "mass_pa_twist_inner_outer_reliable_deg": folded_pa_difference_deg(
                radial_regions["outer"]["pa_reliable_image_deg"], radial_regions["inner"]["pa_reliable_image_deg"]
            ),
            "mass_isodensity_free_q_einstein": iso_einstein["free_q"],
            "mass_isodensity_free_pa_einstein_image_deg": iso_einstein["free_pa_image_deg"],
            "mass_isodensity_free_pa_einstein_sky_deg": np.nan if iso_pa_sky is None else float(iso_pa_sky),
            "mass_isodensity_free_pa_reliable_fraction_einstein": iso_einstein["free_pa_reliable_fraction"],
            "mass_isodensity_free_mismatch_einstein": iso_einstein["free_mismatch"],
            "mass_isodensity_center_drift_einstein_arcsec": iso_einstein["center_drift_arcsec"],
            "mass_isodensity_fixed_m1_einstein": iso_einstein["fixed_m1"],
            "mass_isodensity_free_m3_einstein": iso_einstein["free_m3"],
            "mass_isodensity_free_m4_einstein": iso_einstein["free_m4"],
            "mass_isodensity_free_m4_cos_einstein": iso_einstein["free_m4_cos"],
            "mass_isodensity_pa_twist_span_deg": iso_twist,
            "mass_isodensity_pa_twist_r_min_re": iso_twist_r_min,
            "mass_isodensity_pa_twist_r_max_re": iso_twist_r_max,
            "mass_isodensity_valid_contour_fraction": iso_valid_fraction,
            "mass_arc_azimuth_coverage_einstein": arc_coverage_einstein,
            "mass_delta_gamma_prime_outer_minus_inner": (
                radial_regions["outer"]["gamma_prime"] - radial_regions["inner"]["gamma_prime"]
                if np.isfinite(radial_regions["outer"]["gamma_prime"]) and np.isfinite(radial_regions["inner"]["gamma_prime"]) else np.nan
            ),
            "lens_light_center_x_arcsec": lens_center["x_arcsec"],
            "lens_light_center_y_arcsec": lens_center["y_arcsec"],
            "lens_light_center_source": lens_center["source"],
            "lens_light_reconstructed_center_x_arcsec": reconstructed_light_x,
            "lens_light_reconstructed_center_y_arcsec": reconstructed_light_y,
            "lens_light_reference_to_reconstructed_offset_arcsec": reference_to_reconstructed_light_offset,
            # Absolute model-frame mass coordinates are retained for reproducibility,
            # while mass-light offsets below are the preferred physical report.
            "effective_mass_center_x_arcsec": (
                (float(lens_center["x_arcsec"]) if lens_center["available"] else 0.0)
                + float(free.center_offset_x_arcsec)
                if free.success else np.nan
            ),
            "effective_mass_center_y_arcsec": (
                (float(lens_center["y_arcsec"]) if lens_center["available"] else 0.0)
                + float(free.center_offset_y_arcsec)
                if free.success else np.nan
            ),
            "mass_light_offset_x_arcsec": (
                float(free.center_offset_x_arcsec) if free.success and lens_center["available"] else np.nan
            ),
            "mass_light_offset_y_arcsec": (
                float(free.center_offset_y_arcsec) if free.success and lens_center["available"] else np.nan
            ),
            "mass_light_offset_arcsec": (
                float(np.hypot(free.center_offset_x_arcsec, free.center_offset_y_arcsec))
                if free.success and lens_center["available"] else np.nan
            ),
            "mass_light_offset_east_arcsec": mass_light_east,
            "mass_light_offset_north_arcsec": mass_light_north,
            "lens_light_q_einstein": lens_q,
            "lens_light_pa_einstein_image_deg": lens_pa,
            "lens_light_pa_einstein_sky_deg": np.nan if lens_pa_sky is None else float(lens_pa_sky),
            "lens_light_r50_over_einstein_radius": lens_r50_over_er,
            "source_mass_offset_x_arcsec": (
                float(geometry.get("source_flux_centroid_x_arcsec", np.nan))
                - ((float(lens_center["x_arcsec"]) if lens_center["available"] else 0.0) + float(free.center_offset_x_arcsec))
                if free.success and np.isfinite(float(geometry.get("source_flux_centroid_x_arcsec", np.nan)))
                else np.nan
            ),
            "source_mass_offset_y_arcsec": (
                float(geometry.get("source_flux_centroid_y_arcsec", np.nan))
                - ((float(lens_center["y_arcsec"]) if lens_center["available"] else 0.0) + float(free.center_offset_y_arcsec))
                if free.success and np.isfinite(float(geometry.get("source_flux_centroid_y_arcsec", np.nan)))
                else np.nan
            ),
            "mass_light_pa_offset_deg": folded_pa_difference_deg(fixed.pa_image_deg, lens_pa),
            "effective_epl_mismatch": fixed.mismatch_log_rms,
            "source_final_owner": ownership["source"]["final_owner"],
            "convergence_final_owner": ownership["convergence"]["final_owner"],
            "lens_light_final_owner": ownership["lens_light"]["final_owner"],
            "source_final_owner_provenance": ownership["source"].get("provenance", "runtime"),
            "convergence_final_owner_provenance": ownership["convergence"].get("provenance", "runtime"),
            "lens_light_final_owner_provenance": ownership["lens_light"].get("provenance", "runtime"),
            "distance_to_medoid": np.nan, "is_representative": False,
        }
        if np.isfinite(float(row["source_mass_offset_x_arcsec"])) and np.isfinite(float(row["source_mass_offset_y_arcsec"])):
            row["source_mass_offset_arcsec"] = float(np.hypot(
                float(row["source_mass_offset_x_arcsec"]), float(row["source_mass_offset_y_arcsec"])
            ))
        else:
            row["source_mass_offset_arcsec"] = np.nan
        flags = []
        if int(row["source_component_count"]) > 1: flags.append("source_multicomponent")
        margin = float(row["source_support_edge_margin_arcsec"])
        if np.isfinite(margin) and margin <= 0.0: flags.append("source_boundary")
        if np.isfinite(row["effective_epl_mismatch"]) and float(row["effective_epl_mismatch"]) > 0.5: flags.append("poor_epl_compression")
        if fixed.success and not np.isfinite(float(row["effective_epl_implied_einstein_radius_arcsec"])):
            flags.append("epl_implied_re_undefined")
        elif np.isfinite(float(row["effective_epl_implied_minus_mean_fraction"])) and abs(float(row["effective_epl_implied_minus_mean_fraction"])) > epl_implied_re_fraction_review:
            flags.append("epl_normalization_re_mismatch")
        iso_rel = float(row.get("mass_isodensity_free_pa_reliable_fraction_einstein", np.nan))
        if iso_enabled and np.isfinite(iso_rel) and iso_rel < 0.5:
            flags.append("isodensity_pa_insufficient_fit_support_near_re")
        if bool(row.get("effective_epl_free_center_near_bound", False)):
            flags.append("free_epl_center_near_bound")
        if critical_enabled and str(row.get("critical_curve_status", "")) != "selected_enclosing": flags.append("critical_curve_unresolved")
        row["qc_flags"] = ";".join(flags)
        sample_rows.append(row)

    radial_profiles_written = _write_radial_mass_structure_profiles(
        production_dir / "mass_structure_profiles.npz", sample_rows, radial_profiles,
    ) if radial_enabled else False
    if not radial_enabled:
        stale_radial_profiles = production_dir / "mass_structure_profiles.npz"
        if stale_radial_profiles.exists():
            stale_radial_profiles.unlink()

    isodensity_profiles_written = _write_isodensity_structure_profiles(
        production_dir / "mass_isodensity_profiles.npz", sample_rows,
        isodensity_profiles, arc_support_profiles,
    ) if iso_enabled else False
    if not iso_enabled:
        stale_iso_profiles = production_dir / "mass_isodensity_profiles.npz"
        if stale_iso_profiles.exists():
            stale_iso_profiles.unlink()

    selected_indices = np.flatnonzero(selected)
    review = _read_or_create_review(production_dir / "review.yaml")
    mode_cfg_payload = dict(_plain(cfg.get("mode_review", {})) or {})
    er_gap_override = review.get("er_gap_iqr_override", None)
    if er_gap_override is not None:
        mode_cfg_payload["minimum_er_gap_iqr"] = float(er_gap_override)
    minimum_mode_size_override = review.get("minimum_mode_size_override", None)
    if minimum_mode_size_override is not None:
        mode_cfg_payload["minimum_mode_size"] = int(minimum_mode_size_override)
    mode_cfg = parse_mode_clustering_config(mode_cfg_payload)
    # Mode discovery intentionally sees every hard-valid sample unless the human
    # explicitly force-excluded it. This prevents the legacy global ER outlier
    # rule from hiding a physically meaningful minority ER branch.
    mode_candidate = np.asarray([
        bool(row["hard_valid"]) and str(row.get("manual_state", "none")) != "exclude"
        for row in sample_rows
    ], dtype=bool)
    automatic_mode_info = build_er_modes(sample_rows, candidate_mask=mode_candidate, config=mode_cfg)
    automatic_mode_labels = np.asarray(automatic_mode_info["mode_labels"], dtype=object)
    automatic_er_labels = np.asarray(automatic_mode_info["er_labels"], dtype=int)

    auto_seed_indices = selected_indices if selected_indices.size else np.flatnonzero(mode_candidate)
    auto_medoid = balanced_latent_medoid(
        {"source": src, "convergence": conv, **({} if light is None else {"lens_light": light})}, auto_seed_indices
    )
    auto_representative = auto_medoid["representative_index"]
    automatic_primary_mode = "" if auto_representative is None else str(automatic_mode_labels[auto_representative])

    manual_sid = review.get("representative_sample", None)
    representative = auto_representative
    representative_source = "automatic_medoid"
    if manual_sid:
        by_id = {str(row["sample_id"]): idx for idx, row in enumerate(sample_rows)}
        if manual_sid not in by_id:
            raise ValueError(f"production/review.yaml references unknown representative sample: {manual_sid}")
        manual_index = int(by_id[manual_sid])
        if not bool(sample_rows[manual_index]["hard_valid"]):
            raise ValueError("Manual production representative must be hard-valid")
        if str(sample_rows[manual_index].get("manual_state", "none")) == "exclude":
            raise ValueError("Manual production representative cannot be force-excluded")
        if not str(automatic_mode_labels[manual_index]):
            raise ValueError("Manual production representative has no resolved Einstein-radius mode")
        representative = manual_index
        representative_source = "manual"

    if representative is not None:
        automatic_primary = primary_mode_mask(automatic_mode_labels, int(representative), mode_candidate)
    else:
        automatic_primary = np.zeros(n, dtype=bool)
    reviewed_primary_base, reviewed_primary_er = _reviewed_primary_er_selection(
        sample_rows,
        candidate_mask=mode_candidate,
        representative_index=representative,
        automatic_primary_mask=automatic_primary,
        review=review,
    )
    primary, reviewed_primary_er = _apply_reviewed_primary_membership_overrides(
        sample_rows,
        candidate_mask=mode_candidate,
        representative_index=representative,
        base_primary_mask=reviewed_primary_base,
        review=review,
        metadata=reviewed_primary_er,
    )
    mode_info = build_reviewed_er_modes(
        sample_rows,
        candidate_mask=mode_candidate,
        automatic_mode_info=automatic_mode_info,
        reviewed_primary_mask=primary,
        reviewed_primary_selection_source=str(reviewed_primary_er.get("selection_source", "automatic_mode")),
        config=mode_cfg,
    )
    mode_labels = np.asarray(mode_info["mode_labels"], dtype=object)
    er_labels = np.asarray(mode_info["er_labels"], dtype=int)
    primary_mode = "" if representative is None else str(mode_labels[int(representative)])
    if representative is not None and not primary_mode:
        raise RuntimeError("Reviewed ER regrouping lost the final representative")
    primary_indices = np.flatnonzero(primary)

    central_analysis: Optional[CentralImageAnalysisResult] = None
    for row in sample_rows:
        row.update({
            "central_image_in_primary": False,
            "central_image_classification_valid": False,
            "central_image_classification_failure_reason": "disabled" if not central_enabled else "not_in_reviewed_primary",
            "central_image_phenotype": "",
            "central_image_pre_psf_peak": np.nan,
            "central_image_pre_psf_peak_ratio": np.nan,
            "central_image_pre_psf_positive_flux": np.nan,
            "central_image_pre_psf_peak_offset_pixels": np.nan,
            "central_image_pre_psf_peak_offset_re": np.nan,
            "central_image_post_psf_valid": False,
            "central_image_post_psf_failure_reason": "disabled" if not central_post_psf_diagnostic else "not_in_reviewed_primary",
            "central_image_post_psf_peak": np.nan,
            "central_image_post_psf_peak_ratio": np.nan,
            "central_image_post_psf_positive_flux": np.nan,
            "central_image_post_psf_peak_offset_pixels": np.nan,
            "central_image_post_psf_peak_offset_re": np.nan,
            "central_image_source_aperture_radius_pixels": np.nan,
            "central_image_central_aperture_valid": False,
            "central_image_central_aperture_failure_reason": "disabled" if not central_enabled else "not_in_reviewed_primary",
            "central_image_central_aperture_mean_kappa": np.nan,
            "central_image_central_aperture_radius_pixels": np.nan,
            "central_image_profile_valid": False,
            "central_image_profile_failure_reason": "disabled" if not central_enabled else "not_in_reviewed_primary",
            "central_image_profile_resolution_floor_re": np.nan,
            "central_image_profile_resolution_floor_arcsec": np.nan,
            "central_image_slope_resolution_floor_re": np.nan,
            "central_image_slope_first_valid_radius_pixels": np.nan,
            "central_image_slope_first_valid_radius_arcsec": np.nan,
            "central_image_inner_effective_slope": np.nan,
            "central_image_inner_effective_slope_radius_min_pixels": np.nan,
            "central_image_inner_effective_slope_radius_max_pixels": np.nan,
            "central_image_inner_effective_slope_radius_min_re": np.nan,
            "central_image_inner_effective_slope_radius_max_re": np.nan,
            "central_image_inner_effective_slope_radius_min_arcsec": np.nan,
            "central_image_inner_effective_slope_radius_max_arcsec": np.nan,
        })
    if central_enabled:
        kappa_peak_center_yx = np.asarray([
            (
                float(row.get("kappa_peak_center_y_pix", np.nan)),
                float(row.get("kappa_peak_center_x_pix", np.nan)),
            )
            for row in sample_rows
        ], dtype=float)
        profile_q = np.asarray([fit.q if fit.success else np.nan for fit in free_fits], dtype=float)
        profile_pa = np.asarray([fit.pa_image_deg if fit.success else np.nan for fit in free_fits], dtype=float)
        profile_shape_valid = np.asarray([bool(fit.success) for fit in free_fits], dtype=bool)

        central_arc_masks = None
        if measurement_shape_hw is not None and arc_mask is not None:
            resolved_arc_masks = []
            for row in sample_rows:
                sid = str(row.get("sample_id", ""))
                batch_index = int(sid.rsplit("sample", 1)[-1]) if "sample" in sid else 0
                resolved = _measurement_arc_mask_2d_for_batch(
                    arc_mask, batch_index, tuple(int(v) for v in measurement_shape_hw)
                )
                if resolved is None:
                    resolved_arc_masks = []
                    break
                resolved_arc_masks.append(resolved)
            if resolved_arc_masks:
                central_arc_masks = np.stack(resolved_arc_masks, axis=0)

        central_analysis = analyze_central_image_primary_group(
            sample_indices=primary_indices,
            sample_ids=[str(row["sample_id"]) for row in sample_rows],
            source_only_pre_psf=ysrc_pre,
            source_only_post_psf=ysrc_post,
            convergence=conv,
            arc_masks=central_arc_masks,
            einstein_radii_arcsec=[float(row.get("einstein_radius_arcsec", np.nan)) for row in sample_rows],
            kappa_peak_center_yx=kappa_peak_center_yx,
            profile_q=profile_q,
            profile_pa_image_deg=profile_pa,
            profile_shape_valid=profile_shape_valid,
            measurement_center_yx=measurement_center_yx,
            measurement_shape_hw=measurement_shape_hw,
            measurement_pixel_scale=measurement_pixel_scale,
            convergence_pixel_scale=float(convergence_pixel_scale),
            aperture_radius_arcsec=float(central_aperture_radius_arcsec),
            exclude_arc_mask=bool(central_exclude_arc_mask),
            peak_ratio_threshold=float(central_peak_ratio_threshold),
            post_psf_diagnostic=bool(central_post_psf_diagnostic),
        )
        for local_index, global_index in enumerate(central_analysis.sample_indices):
            row = sample_rows[int(global_index)]
            row.update({
                "central_image_in_primary": True,
                "central_image_classification_valid": bool(central_analysis.classification_valid[local_index]),
                "central_image_classification_failure_reason": str(central_analysis.classification_failure_reason[local_index]),
                "central_image_phenotype": str(central_analysis.phenotype[local_index]),
                "central_image_pre_psf_peak": float(central_analysis.pre_psf_peak[local_index]),
                "central_image_pre_psf_peak_ratio": float(central_analysis.pre_psf_peak_ratio[local_index]),
                "central_image_pre_psf_positive_flux": float(central_analysis.pre_psf_positive_flux[local_index]),
                "central_image_pre_psf_peak_offset_pixels": float(central_analysis.pre_psf_peak_offset_pixels[local_index]),
                "central_image_pre_psf_peak_offset_re": float(central_analysis.pre_psf_peak_offset_re[local_index]),
                "central_image_post_psf_valid": bool(central_analysis.post_psf_valid[local_index]),
                "central_image_post_psf_failure_reason": str(central_analysis.post_psf_failure_reason[local_index]),
                "central_image_post_psf_peak": float(central_analysis.post_psf_peak[local_index]),
                "central_image_post_psf_peak_ratio": float(central_analysis.post_psf_peak_ratio[local_index]),
                "central_image_post_psf_positive_flux": float(central_analysis.post_psf_positive_flux[local_index]),
                "central_image_post_psf_peak_offset_pixels": float(central_analysis.post_psf_peak_offset_pixels[local_index]),
                "central_image_post_psf_peak_offset_re": float(central_analysis.post_psf_peak_offset_re[local_index]),
                "central_image_source_aperture_radius_pixels": float(central_analysis.source_aperture_radius_pixels[local_index]),
                "central_image_central_aperture_valid": bool(central_analysis.central_aperture_valid[local_index]),
                "central_image_central_aperture_failure_reason": str(central_analysis.central_aperture_failure_reason[local_index]),
                "central_image_central_aperture_mean_kappa": float(central_analysis.central_aperture_mean_kappa[local_index]),
                "central_image_central_aperture_radius_pixels": float(central_analysis.central_aperture_radius_pixels[local_index]),
                "central_image_profile_valid": bool(central_analysis.profile_valid[local_index]),
                "central_image_profile_failure_reason": str(central_analysis.profile_failure_reason[local_index]),
                "central_image_profile_resolution_floor_re": float(central_analysis.profile_resolution_floor_re[local_index]),
                "central_image_profile_resolution_floor_arcsec": float(central_analysis.profile_resolution_floor_arcsec),
                "central_image_slope_resolution_floor_re": float(central_analysis.slope_resolution_floor_re[local_index]),
                "central_image_slope_first_valid_radius_pixels": float(central_analysis.slope_first_valid_radius_pixels[local_index]),
                "central_image_slope_first_valid_radius_arcsec": float(central_analysis.slope_first_valid_radius_arcsec[local_index]),
                "central_image_inner_effective_slope": float(central_analysis.inner_effective_slope[local_index]),
                "central_image_inner_effective_slope_radius_min_pixels": float(central_analysis.inner_effective_slope_radius_min_pixels[local_index]),
                "central_image_inner_effective_slope_radius_max_pixels": float(central_analysis.inner_effective_slope_radius_max_pixels[local_index]),
                "central_image_inner_effective_slope_radius_min_re": float(central_analysis.inner_effective_slope_radius_min_re[local_index]),
                "central_image_inner_effective_slope_radius_max_re": float(central_analysis.inner_effective_slope_radius_max_re[local_index]),
                "central_image_inner_effective_slope_radius_min_arcsec": float(central_analysis.inner_effective_slope_radius_min_arcsec[local_index]),
                "central_image_inner_effective_slope_radius_max_arcsec": float(central_analysis.inner_effective_slope_radius_max_arcsec[local_index]),
            })
        _write_central_image_profiles(
            production_dir / "central_image_profiles.npz",
            central_analysis,
            peak_ratio_threshold=float(central_peak_ratio_threshold),
            aperture_radius_arcsec=float(central_aperture_radius_arcsec),
            exclude_arc_mask=bool(central_exclude_arc_mask),
            post_psf_diagnostic=bool(central_post_psf_diagnostic),
            measurement_center_yx=measurement_center_yx,
        )
    else:
        stale_central_profiles = production_dir / "central_image_profiles.npz"
        if stale_central_profiles.exists():
            stale_central_profiles.unlink()

    # The medoid remains useful as an automatic anchor and distance diagnostic,
    # but a manual representative intentionally replaces it for literature-facing
    # products and re-anchors the entire primary Einstein-radius branch.
    primary_medoid = balanced_latent_medoid(
        {"source": src, "convergence": conv, **({} if light is None else {"lens_light": light})}, primary_indices
    )
    for index, score in primary_medoid.get("scores", {}).items():
        sample_rows[index]["distance_to_medoid"] = score
    reviewed_primary_manual_include = set(reviewed_primary_er.get("manual_include", []))
    reviewed_primary_manual_exclude = set(reviewed_primary_er.get("manual_exclude", []))
    for i, row in enumerate(sample_rows):
        row["automatic_er_mode"] = "" if automatic_er_labels[i] < 0 else f"er{int(automatic_er_labels[i]):02d}"
        row["automatic_mode_id"] = str(automatic_mode_labels[i])
        row["er_mode"] = "" if er_labels[i] < 0 else f"er{int(er_labels[i]):02d}"
        row["mode_id"] = str(mode_labels[i])
        row["mode_candidate"] = bool(mode_candidate[i])
        row["automatic_primary_mode_member"] = bool(automatic_primary[i])
        row["reviewed_primary_base_selected"] = bool(reviewed_primary_base[i])
        row["reviewed_primary_membership_override"] = (
            "include" if str(row["sample_id"]) in reviewed_primary_manual_include
            else "exclude" if str(row["sample_id"]) in reviewed_primary_manual_exclude
            else ""
        )
        row["reviewed_primary_selected"] = bool(primary[i])
        row["primary_selected"] = bool(primary[i])
        row["reviewed_primary_er_min_arcsec"] = reviewed_primary_er.get("min_arcsec")
        row["reviewed_primary_er_max_arcsec"] = reviewed_primary_er.get("max_arcsec")
        row["reviewed_primary_selection_source"] = reviewed_primary_er.get("selection_source")
        row["is_auto_representative"] = bool(auto_representative is not None and i == auto_representative)
        row["is_representative"] = bool(representative is not None and i == representative)

    mode_representatives: Dict[str, int] = {}
    for mode_summary in mode_info.get("summaries", []):
        mode = str(mode_summary.get("mode_id", ""))
        mode_indices = np.flatnonzero(mode_candidate & (mode_labels == mode))
        if mode_indices.size == 0:
            continue
        if representative is not None and mode == primary_mode:
            mode_rep = int(representative)
        else:
            mode_medoid = balanced_latent_medoid(
                {"source": src, "convergence": conv, **({} if light is None else {"lens_light": light})}, mode_indices
            )
            mode_rep = mode_medoid.get("representative_index")
            if mode_rep is None:
                continue
            mode_rep = int(mode_rep)
        mode_representatives[mode] = mode_rep
    for i, row in enumerate(sample_rows):
        row["is_mode_representative"] = bool(i in set(mode_representatives.values()))

    n_hard_valid = int(sum(bool(r["hard_valid"]) for r in sample_rows))
    n_manual_include = int(sum(str(r.get("manual_state")) == "include" for r in sample_rows))
    n_manual_exclude = int(sum(str(r.get("manual_state")) == "exclude" for r in sample_rows))
    auto_er_fraction = 0.0
    if auto_representative is not None and np.any(mode_candidate):
        auto_er = automatic_er_labels[auto_representative]
        denom = int(mode_candidate.sum())
        auto_er_fraction = float(np.sum(mode_candidate & (automatic_er_labels == auto_er)) / denom)
    auto_mode_fraction = auto_er_fraction
    quality_fraction = float(selected.sum() / n_hard_valid) if n_hard_valid else 0.0
    if representative_source == "manual" or str(reviewed_primary_er.get("selection_source", "automatic_mode")) != "automatic_mode":
        review_status = "manual_reviewed"
    elif representative is None:
        review_status = "failed"
    elif (
        quality_fraction >= mode_cfg.minimum_auto_quality_fraction
        and auto_er_fraction >= mode_cfg.minimum_auto_primary_er_fraction
        and int(primary.sum()) >= mode_cfg.minimum_primary_mode_samples
    ):
        review_status = "auto_confident"
    else:
        review_status = "review_recommended"

    mode_rows = []
    for i, row in enumerate(sample_rows):
        mode_rows.append({
            "sample_id": row["sample_id"], "run_id": row["run_id"],
            "hard_valid": row["hard_valid"], "legacy_auto_selected": row["auto_selected"],
            "manual_state": row["manual_state"], "mode_candidate": row["mode_candidate"],
            "einstein_radius_arcsec": row["einstein_radius_arcsec"],
            "einstein_radius_critical_arcsec": row["einstein_radius_critical_arcsec"],
            "einstein_radius_critical_minus_mean_fraction": row["einstein_radius_critical_minus_mean_fraction"],
            "critical_curve_status": row["critical_curve_status"],
            "source_hlr_arcsec": row["source_hlr_arcsec"],
            "automatic_er_mode": row["automatic_er_mode"],
            "automatic_mode_id": row["automatic_mode_id"],
            "er_mode": row["er_mode"], "mode_id": row["mode_id"],
            "automatic_primary_mode": bool(
                automatic_primary_mode and row["automatic_mode_id"] == automatic_primary_mode
            ),
            "automatic_primary_mode_member": row["automatic_primary_mode_member"],
            "reviewed_primary_base_selected": row["reviewed_primary_base_selected"],
            "reviewed_primary_membership_override": row["reviewed_primary_membership_override"],
            "reviewed_primary_selected": row["reviewed_primary_selected"],
            "primary_selected": row["primary_selected"],
            "reviewed_primary_er_min_arcsec": row["reviewed_primary_er_min_arcsec"],
            "reviewed_primary_er_max_arcsec": row["reviewed_primary_er_max_arcsec"],
            "reviewed_primary_selection_source": row["reviewed_primary_selection_source"],
            "is_auto_representative": row["is_auto_representative"], "is_representative": row["is_representative"],
            "is_mode_representative": row["is_mode_representative"],
        })
    _write_tsv(production_dir / "modes.tsv", mode_rows)
    _write_tsv(production_dir / "samples.tsv", sample_rows)

    summary: Dict[str, Any] = {
        "system_id": system_info.system_id,
        "n_generated": n,
        "n_hard_valid": n_hard_valid,
        "n_auto_selected": int(sum(bool(r["auto_selected"]) for r in sample_rows)),
        "n_manual_include": n_manual_include,
        "n_manual_exclude": n_manual_exclude,
        "n_effective_selected": int(selected.sum()),
        "n_mode_candidates": int(mode_candidate.sum()),
        "n_reviewed_primary_base_selected": int(np.sum(reviewed_primary_base)),
        "n_reviewed_primary_manual_include": int(reviewed_primary_er.get("manual_include_count", 0)),
        "n_reviewed_primary_manual_exclude": int(reviewed_primary_er.get("manual_exclude_count", 0)),
        "n_reviewed_primary_selected": int(primary.sum()),
        "n_primary_selected": int(primary.sum()),
        "effective_selection_fraction": quality_fraction,
        "automatic_primary_er_fraction": auto_er_fraction,
        "automatic_primary_mode_fraction": auto_mode_fraction,
        "automatic_primary_mode": automatic_primary_mode,
        "primary_mode": primary_mode,
        "n_reviewed_modes": int(len(mode_info.get("summaries", []))),
        "n_automatic_modes": int(len(automatic_mode_info.get("summaries", []))),
        "reviewed_primary_selection_source": reviewed_primary_er.get("selection_source"),
        "reviewed_primary_base_selection_source": reviewed_primary_er.get("base_selection_source", reviewed_primary_er.get("selection_source")),
        "reviewed_primary_membership_override_applied": bool(reviewed_primary_er.get("membership_override_applied", False)),
        "reviewed_primary_er_mode": reviewed_primary_er.get("mode"),
        "reviewed_primary_er_min_arcsec": reviewed_primary_er.get("min_arcsec"),
        "reviewed_primary_er_max_arcsec": reviewed_primary_er.get("max_arcsec"),
        "reviewed_primary_representative_er_arcsec": reviewed_primary_er.get("representative_er_arcsec"),
        "reviewed_primary_auto_local_count": reviewed_primary_er.get("auto_local_count"),
        "reviewed_primary_auto_local_mad_arcsec": reviewed_primary_er.get("auto_local_mad_arcsec"),
        "reviewed_primary_auto_half_width_arcsec": reviewed_primary_er.get("auto_half_width_arcsec"),
        "effective_er_gap_iqr": float(mode_cfg.minimum_er_gap_iqr),
        "er_gap_source": "manual_review_override" if er_gap_override is not None else "config",
        "effective_epl_fit_r_min_re": float(epl_fit_radius_re[0]),
        "effective_epl_fit_r_max_re": float(epl_fit_radius_re[1]),
        "effective_epl_implied_re_fraction_review": float(epl_implied_re_fraction_review),
        "isodensity_structure_enabled": bool(iso_enabled),
        "isodensity_structure_profiles_written": bool(isodensity_profiles_written),
        "isodensity_structure_target_radii_re": ",".join(f"{v:g}" for v in iso_target_radii_re),
        "qc_mode_collection_size": int(mode_collection_size),
        "qc_fractional_support_floor": float(fractional_support_floor),
        "critical_curve_enabled": bool(critical_enabled),
        "radial_mass_structure_enabled": bool(radial_enabled),
        "radial_mass_structure_profiles_written": bool(radial_profiles_written),
        "radial_mass_structure_r_min_re": float(radial_range_re[0]),
        "radial_mass_structure_r_max_re": float(radial_range_re[1]),
        "radial_mass_structure_annulus_width_re": float(radial_annulus_width_re),
        "radial_mass_structure_slope_window_re": float(radial_slope_window_re),
        "critical_curve_valid_fraction_ensemble": float(np.mean([critical_results[i] is not None and critical_results[i].valid for i in selected_indices])) if selected_indices.size else np.nan,
        "critical_curve_valid_fraction_primary": float(np.mean([critical_results[i] is not None and critical_results[i].valid for i in primary_indices])) if primary_indices.size else np.nan,
        "source_final_owner": ownership["source"]["final_owner"],
        "convergence_final_owner": ownership["convergence"]["final_owner"],
        "lens_light_final_owner": ownership["lens_light"]["final_owner"],
        "source_final_owner_provenance": ownership["source"].get("provenance", "runtime"),
        "convergence_final_owner_provenance": ownership["convergence"].get("provenance", "runtime"),
        "lens_light_final_owner_provenance": ownership["lens_light"].get("provenance", "runtime"),
        "review_status": review_status,
        "representative_source": representative_source,
        "automatic_representative_sample_id": "" if auto_representative is None else sample_rows[auto_representative]["sample_id"],
        "representative_run_id": "" if representative is None else sample_rows[representative]["run_id"],
        "representative_sample_id": "" if representative is None else sample_rows[representative]["sample_id"],
        "system_status": "failed" if representative is None else ("representative_only" if primary.sum() == 1 else "ensemble_valid"),
    }
    if central_analysis is not None:
        central_counts = _central_image_group_counts(central_analysis)
        summary.update({
            "central_image_analysis_enabled": True,
            "central_image_analysis_status": str(central_analysis.status),
            "central_image_classification_domain": CENTRAL_IMAGE_CLASSIFICATION_DOMAIN,
            "central_image_peak_ratio_threshold": float(central_peak_ratio_threshold),
            "central_image_aperture_radius_arcsec": float(central_aperture_radius_arcsec),
            "central_image_exclude_arc_mask": bool(central_exclude_arc_mask),
            "central_image_post_psf_diagnostic": bool(central_post_psf_diagnostic),
            "central_image_n_classified": int(central_counts["classified"]),
            "central_image_n_bright": int(central_counts["bright"]),
            "central_image_n_faint": int(central_counts["faint"]),
            "central_image_n_post_psf_valid": int(np.count_nonzero(central_analysis.post_psf_valid)),
            "central_image_n_central_aperture_valid": int(central_counts["central_aperture_valid"]),
            "central_image_n_profile_valid": int(central_counts["profile_valid"]),
            "central_image_n_bright_profile_valid": int(central_counts["bright_profile_valid"]),
            "central_image_n_faint_profile_valid": int(central_counts["faint_profile_valid"]),
            "central_image_profiles_written": True,
        })
    else:
        summary.update({
            "central_image_analysis_enabled": False,
            "central_image_analysis_status": "disabled",
            "central_image_classification_domain": CENTRAL_IMAGE_CLASSIFICATION_DOMAIN,
            "central_image_peak_ratio_threshold": float(central_peak_ratio_threshold),
            "central_image_aperture_radius_arcsec": float(central_aperture_radius_arcsec),
            "central_image_exclude_arc_mask": bool(central_exclude_arc_mask),
            "central_image_post_psf_diagnostic": bool(central_post_psf_diagnostic),
            "central_image_n_classified": 0,
            "central_image_n_bright": 0,
            "central_image_n_faint": 0,
            "central_image_n_post_psf_valid": 0,
            "central_image_n_central_aperture_valid": 0,
            "central_image_n_profile_valid": 0,
            "central_image_n_bright_profile_valid": 0,
            "central_image_n_faint_profile_valid": 0,
            "central_image_profiles_written": False,
        })
    summary_keys = [
        "einstein_radius_arcsec", "einstein_radius_critical_arcsec",
        "einstein_radius_critical_minus_mean_arcsec", "einstein_radius_critical_minus_mean_fraction",
        "einstein_radius_kpc", "einstein_mass_msun", "einstein_mass_log10_msun",
        "critical_curve_kappa_area_arcsec2", "critical_curve_mean_kappa",
        "critical_curve_mass_msun", "critical_curve_mass_log10_msun",
        "effective_epl_q",
        "effective_epl_pa_image_deg", "effective_epl_pa_sky_deg", "effective_epl_t", "effective_epl_gamma_prime",
        "effective_epl_robust_cost_per_fit_pixel",
        "effective_epl_implied_einstein_radius_arcsec", "effective_epl_implied_minus_mean_arcsec",
        "effective_epl_implied_minus_mean_fraction",
        "effective_epl_free_q", "effective_epl_free_pa_image_deg", "effective_epl_free_pa_sky_deg",
        "effective_epl_free_t", "effective_epl_free_gamma_prime", "effective_epl_free_mismatch",
        "effective_epl_free_robust_cost_per_fit_pixel",
        "effective_epl_fixed_free_mismatch_improvement",
        "effective_epl_fixed_free_mismatch_improvement_fraction",
        "effective_epl_fixed_free_robust_cost_improvement",
        "effective_epl_free_implied_einstein_radius_arcsec", "effective_epl_free_implied_minus_mean_fraction",
        "effective_epl_reference_center_y_pix", "effective_epl_reference_center_x_pix",
        "effective_epl_free_center_y_pix", "effective_epl_free_center_x_pix",
        "kappa_peak_center_y_pix", "kappa_peak_center_x_pix",
        "effective_epl_free_center_offset_from_reference_arcsec",
        "effective_epl_free_center_offset_from_kappa_peak_arcsec",
        "effective_epl_free_center_bound_fraction", "effective_epl_free_center_near_bound",
        "effective_epl_fixed_free_delta_q", "effective_epl_fixed_free_delta_pa_deg",
        "effective_epl_fixed_free_delta_gamma_prime",
        "mass_q_inner", "mass_q_einstein", "mass_q_outer",
        "mass_pa_inner_image_deg", "mass_pa_einstein_image_deg", "mass_pa_outer_image_deg",
        "mass_pa_inner_sky_deg", "mass_pa_einstein_sky_deg", "mass_pa_outer_sky_deg",
        "mass_pa_inner_reliable_image_deg", "mass_pa_einstein_reliable_image_deg", "mass_pa_outer_reliable_image_deg",
        "mass_pa_inner_reliable_sky_deg", "mass_pa_einstein_reliable_sky_deg", "mass_pa_outer_reliable_sky_deg",
        "mass_pa_inner_reliable_fraction", "mass_pa_einstein_reliable_fraction", "mass_pa_outer_reliable_fraction",
        "mass_gamma_prime_inner", "mass_gamma_prime_einstein", "mass_gamma_prime_outer",
        "mass_shape_mismatch_inner", "mass_shape_mismatch_einstein", "mass_shape_mismatch_outer",
        "mass_delta_q_outer_minus_inner", "mass_pa_twist_inner_outer_deg",
        "mass_pa_twist_inner_outer_reliable_deg",
        "mass_isodensity_free_q_einstein", "mass_isodensity_free_pa_einstein_image_deg", "mass_isodensity_free_pa_einstein_sky_deg",
        "mass_isodensity_free_pa_reliable_fraction_einstein", "mass_isodensity_free_mismatch_einstein",
        "mass_isodensity_center_drift_einstein_arcsec", "mass_isodensity_fixed_m1_einstein",
        "mass_isodensity_free_m3_einstein", "mass_isodensity_free_m4_einstein",
        "mass_isodensity_free_m4_cos_einstein",
        "mass_isodensity_pa_twist_span_deg", "mass_isodensity_pa_twist_r_min_re",
        "mass_isodensity_pa_twist_r_max_re", "mass_isodensity_valid_contour_fraction",
        "mass_arc_azimuth_coverage_einstein",
        "mass_delta_gamma_prime_outer_minus_inner",
        "mass_light_offset_x_arcsec", "mass_light_offset_y_arcsec",
        "mass_light_offset_east_arcsec", "mass_light_offset_north_arcsec",
        "mass_light_offset_arcsec", "mass_light_pa_offset_deg",
        "lens_light_q_einstein", "lens_light_pa_einstein_image_deg",
        "lens_light_pa_einstein_sky_deg", "lens_light_r50_over_einstein_radius",
        "lens_light_center_x_arcsec", "lens_light_center_y_arcsec",
        "lens_light_reconstructed_center_x_arcsec", "lens_light_reconstructed_center_y_arcsec",
        "lens_light_reference_to_reconstructed_offset_arcsec",
        "effective_mass_center_x_arcsec", "effective_mass_center_y_arcsec",
        "source_centroid_x_arcsec", "source_centroid_y_arcsec", "source_centroid_radius_arcsec",
        "source_mass_offset_x_arcsec", "source_mass_offset_y_arcsec", "source_mass_offset_arcsec",
        "source_hlr_arcsec", "source_hlr_kpc",
        "lens_light_hlr_arcsec", "lens_light_hlr_kpc", "source_amplitude", "lens_light_amplitude",
        "effective_epl_mismatch", "lens_light_source_stealing_fraction",
    ]
    for key in summary_keys:
        for scope, indices in (("ensemble", selected_indices), ("primary", primary_indices)):
            statistics = _scalar_distribution_statistics(
                key, [sample_rows[i].get(key, np.nan) for i in indices]
            )
            for percentile in ("p16", "p50", "p84"):
                summary[f"{key}_{scope}_{percentile}"] = statistics[percentile]
            if key in AXIAL_PA_FIELDS:
                summary[f"{key}_{scope}_pa_status"] = statistics["status"]
                summary[f"{key}_{scope}_pa_reference_deg"] = statistics["reference_deg"]
                summary[f"{key}_{scope}_pa_resultant_length"] = statistics["resultant_length"]

    # Subhalo screening is a production-owned diagnostic, not notebook-owned
    # execution.  This keeps ordinary production, historical cache rebuilds and
    # interactive review rebuilds on one deterministic scientific path.
    subhalo_cfg_payload = _plain(cfg.get("subhalo_screen", {})) or {}
    subhalo_enabled = bool(subhalo_cfg_payload.get("enabled", True))
    subhalo_result: Dict[str, Any]
    if subhalo_enabled:
        from utils.subhalo_screen import (
            build_subhalo_screen_diagnostics,
            subhalo_screen_config_from_mapping,
        )

        screen_cfg = subhalo_screen_config_from_mapping(subhalo_cfg_payload)
        screen_mode_scope = str(subhalo_cfg_payload.get("mode_scope", "reviewed_primary"))
        screen_save_figures = bool(subhalo_cfg_payload.get("save_figures", True))
        if measurement_pixel_scale is None:
            # Historical callers predating this field are still supported.  The
            # convergence scale is a safe geometry fallback for plotting/QC;
            # maintained observation/cache rebuild callers pass the exact image
            # pixel scale below.
            active_measurement_pixel_scale = float(convergence_pixel_scale)
        else:
            active_measurement_pixel_scale = float(measurement_pixel_scale)

        subhalo_result = build_subhalo_screen_diagnostics(
            root=root,
            sample_rows=sample_rows,
            convergence_flat=conv,
            lens_light_flat=light,
            lens_light_reference=lens_light_reference,
            y_target_flat=target,
            arc_mask=arc_mask,
            convergence_pixel_scale=float(convergence_pixel_scale),
            lens_light_pixel_scale=float(lens_light_pixel_scale),
            measurement_pixel_scale=active_measurement_pixel_scale,
            measurement_center_yx=measurement_center_yx,
            measurement_shape_hw=measurement_shape_hw,
            lens_redshift=system_info.lens_redshift if system_info.has_physical_kappa_conversion else None,
            source_redshift=system_info.primary_source_redshift if system_info.has_physical_kappa_conversion else None,
            h0_km_s_mpc=float(h0),
            omega_m=float(omega_m),
            config=screen_cfg,
            mode_scope=screen_mode_scope,
            save_figures=screen_save_figures,
            full_y_flat=yhat,
            source_only_flat=ysrc_post,
            lens_light_reference_measurement=lens_light_reference_measurement,
        )
        summary["subhalo_screen_status"] = "screened"
        summary["subhalo_candidate_count"] = int(subhalo_result.get("candidate_count", 0))
        summary["possible_subhalo_count"] = int(subhalo_result.get("possible_subhalo_count", 0))
        summary["borderline_subhalo_count"] = int(subhalo_result.get("borderline_count", 0))
        summary["subhalo_qc_review_count"] = int(subhalo_result.get("qc_review_count", 0))
        summary["subhalo_qc_fail_count"] = int(subhalo_result.get("qc_fail_count", 0))
    else:
        stale_subhalo_dir = production_dir / "subhalo_screen"
        if stale_subhalo_dir.is_dir():
            shutil.rmtree(stale_subhalo_dir)
        subhalo_result = {"enabled": False}
        summary["subhalo_screen_status"] = "disabled"
        summary["subhalo_candidate_count"] = 0
        summary["possible_subhalo_count"] = 0
        summary["borderline_subhalo_count"] = 0
        summary["subhalo_qc_review_count"] = 0
        summary["subhalo_qc_fail_count"] = 0

    # Optional intensity reporting uses finalized ER labels and never selection.
    from utils.intensity_diagnostics import (
        load_endpoints, resolve_intensity_rows, summarize_groups, plot_intensity_diagnostics,
    )
    from utils.postprocess_guard import run_nonfatal_postprocess

    def _build_intensity_diagnostics():
        for filename in ("intensity_diagnostics.png", "intensity_samples.tsv", "intensity_summary.tsv"):
            (production_dir / filename).unlink(missing_ok=True)
        config_path = root / "config.yaml"
        run_config = (
            yaml.safe_load(config_path.read_text()) or {}
            if config_path.is_file() else _load_result_hydra_config(root)
        )
        endpoint_statistics = intensity_endpoint_statistics
        if endpoint_statistics is None:
            endpoint_statistics = load_endpoints(root)
        intensity_rows = resolve_intensity_rows(
            sample_rows, src, light, endpoint_statistics=endpoint_statistics,
            run_config=run_config, ownership=ownership, amplitudes=intensity_amplitudes,
        )
        group_summary = summarize_groups(intensity_rows)
        plot_intensity_diagnostics(
            production_dir / "intensity_diagnostics.png", intensity_rows,
            colors=_mode_colors(sorted({r["er_group"] for r in intensity_rows})),
            representative_id=None if representative is None else sample_rows[representative]["sample_id"],
        )
        _write_tsv(production_dir / "intensity_samples.tsv", [
            {key: value for key, value in row.items() if key != "mapping"} for row in intensity_rows
        ])
        _write_tsv(production_dir / "intensity_summary.tsv", group_summary)
        summary["intensity_diagnostics_status"] = "written"
        summary["intensity_raw_endpoint_records"] = sum(r["provenance"] == "saved_raw_endpoint" for r in intensity_rows)
        summary["intensity_recovered_basis_records"] = sum(r["provenance"] == "recovered_effective_basis" for r in intensity_rows)

    summary["intensity_diagnostics_status"] = "unavailable"
    run_nonfatal_postprocess(
        _build_intensity_diagnostics, root=root, stage="production.intensity_diagnostics"
    )
    _write_tsv(production_dir / "summary.tsv", [summary])
    _write_literature_parameters(
        production_dir / "literature_parameters.tsv",
        summary=summary, rows=sample_rows, representative=representative,
    )

    window_comparison = build_production_mass_windows(production_dir, conv, sample_rows, primary,
        representative, convergence_pixel_scale, cfg, system_info, arc_mask=arc_mask,
        reference_fits=(fixed_fits, free_fits), fit_cache=fit_cache, numerical_cache=numerical_cache)
    capabilities = {
        "build_complete": True,
        "mass_scalar_version": MASS_SCALAR_VERSION,
        "mass_window_comparison": window_comparison,
        "schema_version": 12,
        "production_analysis_version": PRODUCTION_ANALYSIS_VERSION,
        "scalar_measurement_version": SCALAR_MEASUREMENT_VERSION,
        "intensity_diagnostics": {
            "endpoint_schema_version": 1,
            "peak_distribution": "physical_map_peak_by_er_group",
            "status": summary["intensity_diagnostics_status"],
            "grouping": "existing_reviewed_er_groups",
            "raw_range_recovered_from_clipped_maps": False,
            "used_for_selection": False,
        },
        "system_id": system_info.system_id,
        "kappa_semantics": "dimensionless_reduced_convergence",
        "ordinary_single_source_forward_uses_physical_redshift": False,
        "has_celestial_wcs": system_info.has_celestial_wcs, "has_absolute_radec": system_info.has_absolute_radec,
        "has_sky_orientation": system_info.has_sky_orientation, "has_photometric_calibration": system_info.has_photometric_calibration,
        "has_lens_redshift": system_info.lens_redshift is not None, "has_source_redshift": system_info.primary_source_redshift is not None,
        "has_physical_kappa_conversion": system_info.has_physical_kappa_conversion, "infers_external_shear": False,
        "physical_lens_redshift": system_info.lens_redshift, "physical_source_redshifts": list(system_info.source_redshifts),
        "cosmology": {"h0_km_s_mpc": h0, "omega_m": omega_m},
        "kappa_prior_reference_lens_redshift": prior_ref.get("lens_redshift", 0.5),
        "kappa_prior_reference_source_redshift": prior_ref.get("source_redshift", 1.5),
        "kappa_prior_reference_used_to_rescale_inferred_kappa": False,
        "kappa_prior_caveat": (
            "The convergence diffusion prior was trained on a population associated with a fixed reference lensing geometry. "
            "This may prefer some numerical kappa amplitudes, but the inferred kappa is used directly as the observed system's reduced convergence and is not rescaled to the training geometry."
        ),
        "metadata_sources": system_info.provenance,
        "component_ownership": ownership,
        "position_coordinates": {
            "primary_reporting_frame": "physical_relative_angular_offsets_arcsec_with_optional_sky_east_north",
            "mass_reference": "lens-light centre",
            "source_reference": "effective mass centre",
            "model_frame_origin": "maintained observation/model origin; stored only for reproducibility",
            "x_convention": "+x increases tensor column",
            "y_convention": "+y increases tensor row (down in maintained display)",
            "source_centroid": "flux-weighted source-plane centroid",
            "mass_center": "free-centre effective-EPL compression over the configured annulus",
            "lens_light_center_preference": "active fitted/reference geometry; final lens-light flux centroid fallback",
            "reconstructed_lens_light_center_fields": [
                "lens_light_reconstructed_center_x_arcsec",
                "lens_light_reconstructed_center_y_arcsec",
                "lens_light_reference_to_reconstructed_offset_arcsec"
            ],
            "lens_light_reference_to_reconstructed_offset_semantics": "finite only when an independent active fitted/reference lens-light geometry exists; unavailable rather than zero when the production reference itself falls back to the reconstructed-light centroid",
            "absolute_radec_available_from_observation_wcs": bool(system_info.has_absolute_radec),
            "sky_orientation_available": bool(system_info.has_sky_orientation),
            "mass_light_east_north_reported_when_available": True,
            "sky_pa_convention": "degrees east of north, modulo 180",
            "pa_summary": {
                "fields": sorted(AXIAL_PA_FIELDS),
                "reference": "ensemble doubled-angle mean, independent of representative",
                "interval": "continuous p16/p50/p84 branch; median in [0,180), endpoints unwrapped",
                "undefined_reference": "unavailable quantiles; finite sample count and resultant retained",
                "folded_differences": "ordinary scalar percentiles",
            },
            "absolute_radec_reported": False,
        },
        "medoid": {"active_fields": primary_medoid.get("active_fields", []), "tie": bool(primary_medoid.get("tie", False))},
        "einstein_radius": {
            "primary": {
                "field": "einstein_radius_arcsec",
                "definition": "circular mean convergence equals one",
                "center": "per-sample raw central convergence peak",
                "used_for_mode_grouping": True,
                "used_for_einstein_mass": True,
            },
            "critical_area": {
                "enabled": bool(critical_enabled),
                "field": "einstein_radius_critical_arcsec",
                "definition": "sqrt(area enclosed by selected tangential critical curve / pi)",
                "role": "secondary_topology_and_enclosed_mass_diagnostic",
                "enclosed_mass_field": "critical_curve_mass_msun",
                "enclosed_mass_definition": "Sigma_crit times supersampled integral of kappa dA inside the selected closed critical contour",
                "mean_kappa_field": "critical_curve_mean_kappa",
                "used_for_mode_grouping": False,
                "used_for_einstein_mass": False,
                "used_for_primary_einstein_mass": False,
                "requires_enclosing_center": bool(critical_require_enclosing),
                "rejects_boundary_touching": bool(critical_reject_boundary),
                "boundary_margin_pixels": float(critical_boundary_margin),
            },
        },
        "production_modes": {
            "grouping_variable": "einstein_radius_arcsec",
            "source_hlr_role": "diagnostic_and_gallery_only",
            "automatic_er_clustering": automatic_mode_info.get("er_metadata", {}),
            "reviewed_er_clustering": mode_info.get("er_metadata", {}),
            "effective_minimum_er_gap_iqr": float(mode_cfg.minimum_er_gap_iqr),
            "er_gap_source": "manual_review_override" if er_gap_override is not None else "config",
            "automatic_primary_mode": automatic_primary_mode,
            "primary_mode": primary_mode,
            "reviewed_primary_er": reviewed_primary_er,
            "reviewed_primary_semantics": (
                "automatic_mode preserves the unaided ER partition when no per-sample primary edits are present; "
                "auto_window/explicit_window or reviewed-primary include/exclude edits lock the final primary set "
                "as one reviewed group and recluster the remaining mode candidates with the same ER-only algorithm"
            ),
            "automatic_mode_fields": ["automatic_er_mode", "automatic_mode_id"],
            "reviewed_mode_fields": [
                "er_mode", "mode_id", "reviewed_primary_base_selected",
                "reviewed_primary_membership_override", "reviewed_primary_selected",
            ],
            "primary_selected_compatibility": "alias of reviewed_primary_selected",
            "review_status": review_status,
            "representative_source": representative_source,
            "mode_representatives": {mode: sample_rows[index]["sample_id"] for mode, index in sorted(mode_representatives.items())},
        },
        "production_qc": {
            "mode_collection_size": int(mode_collection_size),
            "fractional_support_floor": float(fractional_support_floor),
            "primary_mode_stability": "pixelwise p50 plus absolute and supported fractional p16-p84 half-width",
            "uncertainty_semantics": "reconstruction-ensemble dispersion; not calibrated Bayesian posterior uncertainty",
        },
        "subhalo_screen": {
            "enabled": bool(subhalo_result.get("enabled", False)),
            "scientific_owner": "utils.subhalo_screen.build_subhalo_screen_diagnostics",
            "output_dir": "subhalo_screen",
            "candidate_count": int(subhalo_result.get("candidate_count", 0)),
            "possible_subhalo_count": int(subhalo_result.get("possible_subhalo_count", 0)),
            "borderline_count": int(subhalo_result.get("borderline_count", 0)),
            "qc_review_count": int(subhalo_result.get("qc_review_count", 0)),
            "qc_fail_count": int(subhalo_result.get("qc_fail_count", 0)),
            "screening_epl": "R_E-matched smooth null; separate from the historical free-normalization literature-facing effective EPL",
            "candidate_residual": "pixelwise median across per-sample (kappa_i - screening_EPL_i)",
            "macro_qc": "EPL fit success/mismatch, free-EPL Einstein-scale consistency, and broad low-order angular residual structure",
            "light_qc": "smooth-reference lens-light residual plus source-stealing/source-like measurement morphology when available",
            "localization_qc": "peak-position persistence plus connected-component size/elongation",
            "arc_mask_role": "highest observational-support tier; not a hard requirement",
            "support_regions": ["arc_supported", "er_core", "er_extended"],
            "support_region_semantics": "qualitative data/geometric support, not calibrated confidence probability",
            "default_candidate_search": "restricted to ER-extended support",
            "detection_semantics": "uncalibrated reconstruction screening; formal detection requires smooth-null and injected-subhalo calibration",
        },
        "epl": {
            "semantics": "effective 2-D EPL-equivalent post-processing compression of reconstructed kappa; not an image-plane EPL lens-model posterior",
            "normalization_semantics": "normalization_at_re is fitted freely and is not assumed to equal the conventional EPL lens-strength normalization",
            "fit_radius_re": [float(epl_fit_radius_re[0]), float(epl_fit_radius_re[1])],
            "fits_core": False,
            "implied_einstein_radius_field": "effective_epl_implied_einstein_radius_arcsec",
            "implied_re_fraction_review": float(epl_implied_re_fraction_review),
            "reference_center_fit": "effective_epl_* remains the literature-facing fit fixed to the resolved lens-light/reference centre",
            "free_center_fit": "effective_epl_free_* fits the same fixed data annulus with a free centre and defines the global effective mass centre used by radial/isodensity structure diagnostics",
            "free_center_initialization": "optimized fixed-centre EPL when available; generic image-moment initializer fallback",
            "mismatch_semantics": "mismatch_log_rms is the ordinary RMS log-kappa residual used for scientific compression diagnostics; it is not the optimizer objective",
            "optimizer_objective": "SciPy least_squares soft_l1 loss with f_scale=0.15; robust_cost_per_fit_pixel stores 2*result.cost/N_fit",
            "fixed_free_improvement_fields": [
                "effective_epl_fixed_free_mismatch_improvement",
                "effective_epl_fixed_free_mismatch_improvement_fraction",
                "effective_epl_fixed_free_robust_cost_improvement"
            ],
            "free_center_offset_fields": [
                "effective_epl_free_center_offset_from_reference_arcsec",
                "effective_epl_free_center_offset_from_kappa_peak_arcsec"
            ],
            "center_bound_review_fraction": float(epl_center_bound_review_fraction),
            "center_bound_semantics": "QC only; optimizer result is not modified when the free centre approaches its component-wise bound",
            "slope_convention": "gamma_prime = t + 1",
        },
        "radial_mass_structure": {
            "enabled": bool(radial_enabled),
            "profile_file": "mass_structure_profiles.npz" if radial_profiles_written else None,
            "center": "per-sample free-centre global effective EPL mass centre",
            "radius_range_re": [float(radial_range_re[0]), float(radial_range_re[1])],
            "annulus_width_re": float(radial_annulus_width_re),
            "slope_window_re": float(radial_slope_window_re),
            "shape_semantics": "annular 2-D EPL-equivalent q/PA with centre and local slope fixed",
            "slope_semantics": "robust finite-window log-linear fit of circular annular mean kappa versus radius; gamma_prime=t+1",
            "radial_summary_support": {"normal_style_minimum": 2, "normal_style_minimum_fraction": .5, "denominator": "complete primary ensemble", "low_support": "pale median; dashed interval edges; light fill alpha .07; singleton median only"},
            "used_for_selection": False,
            "used_for_er_modes": False,
            "summary_regions_re": {name: [float(v[0]), float(v[1])] for name, v in radial_summary_regions.items()},
        },
        "isodensity_structure": {
            "enabled": bool(iso_enabled),
            "profile_file": "mass_isodensity_profiles.npz" if isodensity_profiles_written else None,
            "profile_schema_version": 3,
            "reporting_radius": "actual contour area-equivalent radius / native R_E; interpolated to profile_radius_re only within contiguous valid support",
            "profile_validity": "outward decreasing kappa level, increasing area and nested central contours; raw fits retained for QC",
            "reporting_fields": ["profile_radius_re", "profile_q", "profile_pa_image_deg", "profile_q_valid", "profile_pa_valid"],
            "global_reference_center": "per-sample free-centre global effective EPL mass centre",
            "target_radii_re": [float(v) for v in iso_target_radii_re],
            "profile_radius_re": [float(v) for v in PUBLICATION_SHAPE_RADII_RE],
            "target_sampling_policy": "requested levels plus required publication support/guards; separate common reporting grid",
            "minimum_area_radius_pixels": CONTOUR_MIN_RADIUS_PIXELS,
            "contour_selection": "closed contour enclosing the global reference centre at the kappa level inferred from the circularized profile",
            "primary_shape_semantics": "q/PA are from a free-centre, area-preserving ellipse fit to each selected contour",
            "centroid_drift_semantics": "free contour-centre displacement relative to the global free-EPL centre",
            "m1_semantics": "fractional radial m=1 residual around a separately fitted ellipse whose centre is fixed to the global free-EPL centre",
            "m3_m4_semantics": "fractional radial m=3/m=4 residuals around the free-centre ellipse after translation/q/PA are absorbed",
            "harmonic_parameterization": "a_m cos(m theta)+b_m sin(m theta); amplitude=hypot(a_m,b_m), phase=atan2(b_m,a_m)/m",
            "radial_summary_support": {"normal_style_minimum": 2, "normal_style_minimum_fraction": .5, "denominator": "complete primary ensemble", "low_support": "pale median; dashed interval edges; light fill alpha .07; singleton median only"},
            "arc_support_semantics": "azimuthal fraction of each radial annulus covered by the maintained arc mask; reported as QC and not used as a morphology fitting weight",
            "arc_azimuth_bins": int(iso_arc_azimuth_bins),
            "arc_support_half_width_re": float(iso_arc_half_width_re),
            "used_for_selection": False,
            "used_for_er_modes": False,
        },
        "central_image_analysis": {
            "enabled": bool(central_enabled),
            "profile_file": "central_image_profiles.npz" if central_analysis is not None else None,
            "profile_schema_version": CENTRAL_IMAGE_PROFILE_SCHEMA_VERSION,
            "scope": "final reviewed primary Einstein-radius group only",
            "classification_center": "dataset-resolved observation/measurement centre",
            "classification_domain": CENTRAL_IMAGE_CLASSIFICATION_DOMAIN,
            "classification_quantity": "central non-arc pre-PSF source-only peak divided by the brightest positive pre-PSF source-only peak on the canonical arc mask",
            "classification_threshold": float(central_peak_ratio_threshold),
            "classification_labels": [CENTRAL_IMAGE_BRIGHT, CENTRAL_IMAGE_FAINT],
            "aperture_radius_arcsec": float(central_aperture_radius_arcsec),
            "exclude_arc_mask": bool(central_exclude_arc_mask),
            "post_psf_diagnostic": bool(central_post_psf_diagnostic),
            "post_psf_semantics": "same fixed central non-arc aperture and canonical arc reference after PSF convolution; diagnostic only and never used to relabel phenotype",
            "profile_center": "maintained per-sample raw central kappa-peak centre",
            "profile_geometry": "per-sample free-EPL q/PA area-preserving ellipse centred on the kappa peak",
            "profile_radius_range_re": [0.0, 0.5],
            "profile_plot_radius_unit": "arcsec",
            "profile_resolution_semantics": "two kappa-grid pixels on the native convergence grid; displayed in arcsec using the convergence pixel scale and not defined by R_E",
            "local_slope_semantics": "one three-bin raw t_eff(R)=-d ln(kappa)/d ln(R) estimator is retained at all available radii; dashed styling marks slope centres inside the two-kappa-pixel profile floor, dim solid marks stencil overlap with that floor, and normal solid marks complete-stencil resolved support",
            "local_slope_band_semantics": "p16-p84 ensemble spread is retained for the raw sub-resolution/transitional slope with reduced opacity and for the fully resolved slope with normal opacity",
            "central_aperture_convergence_semantics": "mean finite kappa within a circular aperture centred on the maintained per-sample kappa peak; aperture radius equals the two-kappa-pixel profile-resolution floor",
            "central_aperture_convergence_used_for_relation_panel": True,
            "inner_effective_slope_semantics": "log-linear slope through the first three kappa-profile bins; retained as a finite-baseline diagnostic but no longer used as the central-image relation-panel ordinate",
            "single_phenotype_semantics": "a one-sided bright/faint primary ensemble is a valid result; the threshold is never adapted to force two groups",
            "threshold_semantics": "dimensionless pre-PSF central-non-arc to canonical-arc peak-ratio phenotype threshold, not a calibrated observational detection significance",
            "used_for_selection": False,
            "used_for_er_modes": False,
            "used_for_representative_selection": False,
        },
        "ensemble_interpretation": "reconstruction ensemble; p16/p50/p84 are ensemble percentiles, not calibrated Bayesian credible intervals",
    }
    capabilities["publication_figures"] = {
        "central_image": "central_image_structure_paper.png",
        "mass_structure": "mass_shape_structure_paper.png",
        "formats": ["png", "pdf"],
        "central_summary": "pixelwise arithmetic-mean maps and median per-reconstruction elliptical profiles; classification unchanged",
        "central_profile_display_range_arcsec": [0.0, 0.3],
        "mass_summary": "pixelwise median convergence map with its directly fitted median-map contours/ellipses; ensemble contour q/PA and circular slope are separate measurements",
        "radial_display_range_re": [0.3, 2.0],
        "map_coordinates": "tensor-frame angular offsets from the median-map free-EPL centre; no image array shift/flip",
        "legend_policy": "grey frame; up to three entries on one row, otherwise two rows in reading order",
    }
    if system_info.has_physical_kappa_conversion:
        capabilities["sigma_crit_msun_kpc2"] = critical_surface_density_msun_kpc2(
            system_info.lens_redshift, system_info.primary_source_redshift, h0=h0, omega_m=omega_m
        )

    stale_ensemble = production_dir / "ensemble.png"
    if stale_ensemble.exists():
        stale_ensemble.unlink()
    for stale_name in (
        "reconstruction.png", "representative_gallery.png", "mode_representatives.png",
        "mass_profile.png", "mass_shape_structure.png", "central_image_structure.png",
        "mass_shape_structure_paper.png", "mass_shape_structure_paper.pdf", "mass_shape_structure_paper.caption.txt",
        "central_image_structure_paper.png", "central_image_structure_paper.pdf", "central_image_structure_paper.caption.txt", "parameter_distributions.png", "position_diagnostics.png",
    ):
        stale_path = production_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    analysis_seconds = perf_counter()-numerical_started
    rendering_started = perf_counter()
    qc_dir = production_dir / "qc"; qc_dir.mkdir(parents=True, exist_ok=True)
    # Remove obsolete one-file mode galleries and the superseded absolute-spread
    # product. Complete ER-mode collections are rebuilt from scratch so regrouping
    # cannot leave stale pages from an old mode count or membership.
    for stale_name in ("ensemble_spread.png", "primary_mode_stability.png"):
        stale_path = qc_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    for stale_gallery in qc_dir.glob("mode_gallery_*.png"):
        stale_gallery.unlink()
    for stale_mode_dir in qc_dir.glob("mode_er*"):
        if stale_mode_dir.is_dir():
            shutil.rmtree(stale_mode_dir)

    _plot_mode_structure(
        production_dir / "mode_structure.png",
        sample_rows,
        mode_info,
        auto_representative,
        representative,
        primary,
        reviewed_primary_er=reviewed_primary_er,
    )
    if central_analysis is not None:
        _plot_central_image_structure(
            production_dir / "central_image_structure.png",
            central_analysis,
            ysrc_pre,
            ysrc_post,
            measurement_center_yx=measurement_center_yx,
            peak_ratio_threshold=float(central_peak_ratio_threshold),
        )
        central_image_publication(
            production_dir / "central_image_structure_paper.png", central_analysis, ysrc_pre,
            center_yx=measurement_center_yx, crop=_central_image_crop,
            pixel_scale=measurement_pixel_scale, system_id=system_info.system_id,
        )
    _plot_mode_representatives(
        production_dir / "mode_representatives.png", mode_representatives=mode_representatives, primary_mode=primary_mode,
        mode_info=mode_info, rows=sample_rows, source=src, kappa=conv, lens_light=light,
        critical_curves=critical_results if critical_enabled else None,
        source_pixel_scale=source_pixel_scale,
        convergence_pixel_scale=convergence_pixel_scale,
    )
    mode_summary_by_id = {str(item.get("mode_id", "")): item for item in mode_info.get("summaries", [])}
    for mode in sorted(mode_representatives):
        mode_mask = mode_candidate & (mode_labels == mode)
        ordered = order_mode_collection_indices(sample_rows, mode_mask=mode_mask)
        if not ordered:
            continue
        mode_dir = qc_dir / f"mode_{mode}"
        mode_dir.mkdir(parents=True, exist_ok=True)
        summary_item = mode_summary_by_id.get(mode, {})
        total_pages = int(math.ceil(len(ordered) / float(mode_collection_size)))
        for page_number, offset in enumerate(range(0, len(ordered), mode_collection_size)):
            page_indices = ordered[offset : offset + mode_collection_size]
            _plot_mode_collection_page(
                mode_dir / f"collection_{page_number:03d}.png", page_indices, sample_rows,
                src, conv, light, ysrc_post, yhat, target, sigma, valid_mask,
                title=(
                    f"{mode}: complete Einstein-radius mode collection "
                    f"(N={len(ordered)}, median θ_E={float(summary_item.get('er_median_arcsec', np.nan)):.3f} arcsec) "
                    f"— page {page_number + 1}/{total_pages}"
                ),
                critical_curves=critical_results if critical_enabled else None,
                source_pixel_scale=source_pixel_scale,
                convergence_pixel_scale=convergence_pixel_scale,
            )
    if representative is not None:
        rep_batch = int(str(sample_rows[representative]["sample_id"]).rsplit("sample", 1)[-1]) if "sample" in str(sample_rows[representative]["sample_id"]) else 0
        obs = target[representative] if target is not None and target.shape[0] == n else target[min(rep_batch, target.shape[0]-1)]
        sig = None if sigma is None else (sigma[representative] if sigma.shape[0] == n else sigma[min(rep_batch, sigma.shape[0]-1)])
        msk = None if valid_mask is None else (valid_mask[representative] if valid_mask.shape[0] == n else valid_mask[min(rep_batch, valid_mask.shape[0]-1)])
        _plot_reconstruction(
            production_dir / "reconstruction.png", obs, yhat[representative],
            None if ysrc_post is None else ysrc_post[representative], src[representative], conv[representative],
            None if light is None else light[representative], sig, msk,
            f"{system_info.system_id}: production representative {sample_rows[representative]['sample_id']}",
            representative_row=sample_rows[representative], epl_fit_radius_re=epl_fit_radius_re,
            critical_curve=critical_results[representative] if critical_enabled else None,
            source_pixel_scale=source_pixel_scale, convergence_pixel_scale=convergence_pixel_scale,
        )
        primary_gallery = select_gallery_indices(
            sample_rows, primary_mask=primary, representative_index=int(representative),
            gallery_size=mode_cfg.gallery_size, er_weight=mode_cfg.gallery_er_weight,
        )
        _plot_representative_gallery(
            production_dir / "representative_gallery.png", primary_gallery, sample_rows, src, conv, light,
            title="Primary Einstein-radius mode: representative and nearby samples",
            critical_curves=critical_results if critical_enabled else None,
            source_pixel_scale=source_pixel_scale,
            convergence_pixel_scale=convergence_pixel_scale,
        )
        _plot_primary_mode_stability(
            qc_dir / "primary_mode_stability.png", src, conv, light, primary_indices,
            support_floor_fraction=fractional_support_floor, component_ownership=ownership,
        )
        from utils.production_mass_windows import prepare_ensemble_mass_payload
        ensemble_payload = prepare_ensemble_mass_payload(conv, primary_indices, fixed_fits,
            np.asarray([float(r.get("einstein_radius", np.nan)) for r in candidate_rows]),
            convergence_pixel_scale, cfg, fit_cache=fit_cache, numerical_cache=numerical_cache)
        _plot_mass_profile(
            production_dir / "mass_profile.png", conv, primary_indices, representative, fixed_fits,
            np.asarray([float(r.get("einstein_radius", np.nan)) for r in candidate_rows]),
            convergence_pixel_scale, sample_rows, radial_profiles,
            ensemble_payload=ensemble_payload, epl_fit_radius_re=epl_fit_radius_re,
            representative_critical_curve=critical_results[representative] if critical_enabled else None,
            critical_curve_enabled=critical_enabled,
            critical_curve_require_enclosing=critical_require_enclosing,
            critical_curve_reject_boundary=critical_reject_boundary,
            critical_curve_boundary_margin_pixels=critical_boundary_margin,
            numerical_cache=numerical_cache,
        )
        if iso_enabled:
            _plot_mass_shape_structure(
                production_dir / "mass_shape_structure.png", conv, primary_indices, representative,
                fixed_fits, free_fits,
                np.asarray([float(r.get("einstein_radius", np.nan)) for r in candidate_rows]),
                convergence_pixel_scale, radial_profiles, isodensity_profiles, arc_support_profiles,
                ensemble_payload=ensemble_payload, epl_fit_radius_re=epl_fit_radius_re,
                epl_max_center_offset_re=epl_max_center_offset_re,
                iso_target_radii_re=iso_target_radii_re,
                iso_max_center_offset_re=iso_max_center_offset_re,
                iso_min_contour_points=iso_min_contour_points,
            )
            mass_structure_publication(
                production_dir / "mass_shape_structure_paper.png",
                np.nanmedian(np.stack([_map2d(conv[int(i)]) for i in primary_indices]), axis=0),
                ensemble_payload["median"]["isodensity"],
                [isodensity_profiles[int(i)] for i in primary_indices],
                [radial_profiles[int(i)] for i in primary_indices],
                pixel_scale=convergence_pixel_scale, overlay=_add_isodensity_overlay, system_id=system_info.system_id,
            )
        _plot_parameter_distributions(production_dir / "parameter_distributions.png", sample_rows, primary, representative)
    _write_literature_report(
        production_dir / "literature_report.md", summary=summary, rows=sample_rows, representative=representative,
        auto_representative=auto_representative, mode_info=mode_info, review_reason=str(review.get("representative_reason", "") or ""),
    )
    if window_comparison.get("enabled"):
        with (production_dir / "literature_report.md").open("a") as handle:
            handle.write("\nMass-window comparison: [raw fits](mass_windows/window_fits.tsv), "
                         "[definitions and paired summaries](mass_windows/window_definitions.json). "
                         "Primary values above retain the primary aperture convention.\n")
    timing = dict(total_seconds=perf_counter()-numerical_started,
        analysis_before_render_seconds=analysis_seconds, render_and_ensemble_seconds=perf_counter()-rendering_started,
        mass_fits=fit_cache.summary(), measurements=numerical_cache.summary())
    (production_dir/"cache_timing.json").write_text(json.dumps(timing, indent=2)+"\n")
    print("[production cache] " + json.dumps(timing), flush=True)
    capabilities_path.write_text(json.dumps(capabilities, indent=2, sort_keys=True) + "\n")
    return {
        "enabled": True, "mass_window_comparison": window_comparison, "production_dir": production_dir, "representative_index": representative,
        "automatic_representative_index": auto_representative, "selected": selected, "primary_selected": primary,
        "reviewed_primary_selected": primary, "reviewed_primary_base_selected": reviewed_primary_base,
        "reviewed_primary_er": reviewed_primary_er,
        "review_notebook": review_notebook, "subhalo_screen_notebook": subhalo_screen_notebook,
        "subhalo_screen": subhalo_result,
        "primary_mode": primary_mode, "review_status": review_status, "system_info": system_info, "sample_rows": sample_rows,
    }


def _refresh_cached_scalar_rows(cache, candidate_rows, *, numerical_cache=None):
    """Share physical-map scalar refresh between report rebuild and preview."""
    rows = [dict(row) for row in candidate_rows]
    for key, field, measure in (
        ("source_hlr", "source", half_light_radius),
        ("einstein_radius", "convergence", einstein_radius_hard),
        ("lens_light_hlr", "lens_light", half_light_radius),
    ):
        maps = cache.get(f"full_{field}_samples")
        if maps is None:
            values = np.full(len(rows), np.nan)
        else:
            maps = torch.as_tensor(maps).float()
            maps = maps.reshape(-1, *maps.shape[2:]).clamp_min(0).sum(dim=1)
            pixel_scale = float(cache["pixel_scales"][field])
            def compute():
                return measure(maps, pixel_scale).cpu().numpy()
            if numerical_cache is None:
                values = compute()
            else:
                from utils.numerical_cache import numerical_function_policy
                values = numerical_cache.get_or_compute(key, inputs=maps.cpu().numpy(),
                    settings=dict(pixel_scale=pixel_scale, function_policy=numerical_function_policy(measure)),
                    compute=compute)
        if len(values) != len(rows):
            raise ValueError("cached physical maps and candidate rows must have equal sample counts")
        for row, value in zip(rows, values):
            row[key] = float(value)
            # Preview accepts either historical spelling; refresh both if present.
            if f"{key}_arcsec" in row:
                row[f"{key}_arcsec"] = float(value)
    for row in rows:
        if not np.isfinite(row["einstein_radius"]):
            row["accepted"] = False
            row["rejection_reason"] = "nonfinite_einstein_radius"
    return rows


def inspect_er_mode_grouping_from_cache(
    result_root: Path,
    *,
    force_include: Optional[Mapping[str, Any]] = None,
    force_exclude: Optional[Mapping[str, Any]] = None,
    er_gap_iqr_override: Optional[float] = None,
    minimum_mode_size_override: Optional[int] = None,
    representative_sample: Optional[str] = None,
    reviewed_primary_er: Optional[Mapping[str, Any]] = None,
    reviewed_primary_include: Optional[Sequence[str]] = None,
    reviewed_primary_exclude: Optional[Sequence[str]] = None,
    stage: str = "final",
) -> Dict[str, Any]:
    """Preview automatic and reviewed ER grouping without rebuilding plots.

    This helper intentionally owns the same candidate selection and ER clustering
    implementation used by :func:`build_production_report`.  The review notebook
    can therefore show the actual candidate IQR, physical gap threshold, candidate
    mode sizes, silhouette/gap diagnostics, and the final reviewed regrouping
    without reimplementing production semantics.
    Nothing is written to the result root.
    """
    result_root = Path(result_root)
    cache_path = result_root / "evaluation" / ("daps/evaluation_data.pt" if stage == "daps" else "evaluation_data.pt")
    if not cache_path.is_file():
        raise RuntimeError(f"Missing canonical evaluation cache: {cache_path}")
    cache = torch.load(cache_path, map_location="cpu")
    runs, batch = cache["full_y_samples"].shape[:2]
    expected_count = int(runs * batch)
    hydra_config = _load_result_hydra_config(result_root)

    production_config = cache.get("production_config")
    if production_config is None:
        production_config = _legacy_production_config(result_root, hydra_config)
    production_config = dict(_plain(production_config) or {})

    candidate_rows = cache.get("production_candidate_rows")
    if candidate_rows is None:
        candidate_rows = _legacy_candidate_rows(result_root, expected_count)
    if len(candidate_rows) != expected_count:
        raise RuntimeError(
            f"Production candidate rows contain {len(candidate_rows)} samples, "
            f"expected {expected_count} from cached tensors"
        )

    candidate_rows = _refresh_cached_scalar_rows(cache, candidate_rows)

    selection = {
        "schema_version": 1,
        "include": dict(force_include or {}),
        "exclude": dict(force_exclude or {}),
    }
    selection_rows, effective_selected = _resolve_selection(candidate_rows, selection)

    minimal_rows: List[Dict[str, Any]] = []
    mode_candidate = np.zeros(len(candidate_rows), dtype=bool)
    for index, (base, selection_row) in enumerate(zip(candidate_rows, selection_rows)):
        er = float(base.get("einstein_radius_arcsec", base.get("einstein_radius", np.nan)))
        hlr = float(base.get("source_hlr_arcsec", base.get("source_hlr", np.nan)))
        minimal_rows.append({
            "sample_id": str(base.get("sample_id", "")),
            "einstein_radius_arcsec": er,
            "source_hlr_arcsec": hlr,
        })
        mode_candidate[index] = (
            bool(selection_row["hard_valid"])
            and str(selection_row.get("manual_decision", "none")) != "exclude"
            and np.isfinite(er)
        )

    mode_cfg_payload = dict(_plain(production_config.get("mode_review", {})) or {})
    default_cfg = parse_mode_clustering_config(mode_cfg_payload)
    if er_gap_iqr_override is not None:
        mode_cfg_payload["minimum_er_gap_iqr"] = float(er_gap_iqr_override)
    if minimum_mode_size_override is not None:
        mode_cfg_payload["minimum_mode_size"] = int(minimum_mode_size_override)
    effective_cfg = parse_mode_clustering_config(mode_cfg_payload)

    mode_info = build_er_modes(minimal_rows, candidate_mask=mode_candidate, config=effective_cfg)
    metadata = dict(mode_info.get("er_metadata", {}) or {})
    candidate_count = int(np.sum(mode_candidate))
    gap_scale = float(metadata.get("gap_scale", np.nan))
    raw_iqr = float(metadata.get("iqr", np.nan))

    candidate_details: List[Dict[str, Any]] = []
    sizes_by_k = dict(metadata.get("candidate_mode_sizes", {}) or {})
    silhouettes = dict(metadata.get("candidate_silhouettes", {}) or {})
    gaps_iqr = dict(metadata.get("candidate_min_gap_iqr", {}) or {})
    gaps_value = dict(metadata.get("candidate_min_gap_value", {}) or {})
    for key in sorted(sizes_by_k, key=lambda value: int(value)):
        sizes = [int(value) for value in sizes_by_k.get(key, [])]
        silhouette = float(silhouettes.get(key, np.nan))
        gap_iqr = float(gaps_iqr.get(key, np.nan))
        gap_value = float(gaps_value.get(key, np.nan))
        size_pass = bool(sizes) and min(sizes) >= int(effective_cfg.minimum_mode_size)
        gap_pass = (
            np.isfinite(gap_iqr)
            and (
                float(effective_cfg.minimum_er_gap_iqr) <= 0.0
                or gap_iqr + 1.0e-12 >= float(effective_cfg.minimum_er_gap_iqr)
            )
        )
        silhouette_pass = np.isfinite(silhouette) and silhouette >= float(effective_cfg.minimum_silhouette)
        candidate_details.append({
            "mode_count": int(key),
            "mode_sizes": sizes,
            "minimum_mode_size_pass": size_pass,
            "minimum_gap_arcsec": gap_value,
            "minimum_gap_iqr": gap_iqr,
            "minimum_gap_pass": gap_pass,
            "silhouette": silhouette,
            "silhouette_pass": silhouette_pass,
            "selected": int(metadata.get("selected_mode_count", 1)) == int(key),
        })

    labels = np.asarray(mode_info.get("er_labels", []), dtype=int)
    selected_sizes: List[int] = []
    for label in sorted(set(labels[mode_candidate].tolist())) if candidate_count else []:
        if label >= 0:
            selected_sizes.append(int(np.sum(mode_candidate & (labels == label))))

    # Resolve the same final representative used by a rebuild.  A manual sample
    # is preferred; otherwise use the balanced latent medoid over effective QC
    # selections (or all mode candidates when no legacy-QC sample survives).
    def _flat(value):
        if value is None:
            return None
        return value.reshape(expected_count, *value.shape[2:])

    seed_indices = np.flatnonzero(effective_selected)
    if seed_indices.size == 0:
        seed_indices = np.flatnonzero(mode_candidate)
    medoid_fields = {
        "source": _flat(cache["full_source_samples"]),
        "convergence": _flat(cache["full_convergence_samples"]),
    }
    lens_light = _flat(cache.get("full_lens_light_samples"))
    if lens_light is not None:
        medoid_fields["lens_light"] = lens_light
    auto_medoid = balanced_latent_medoid(medoid_fields, seed_indices)
    representative_index = auto_medoid.get("representative_index")
    representative_source = "automatic_medoid"
    if representative_sample:
        by_id = {str(row.get("sample_id", "")): index for index, row in enumerate(minimal_rows)}
        if representative_sample not in by_id:
            raise ValueError(f"Unknown representative sample in grouping preview: {representative_sample}")
        representative_index = int(by_id[representative_sample])
        if not bool(mode_candidate[representative_index]):
            raise ValueError("Grouping-preview representative must be hard-valid and not force-excluded")
        representative_source = "manual"

    automatic_labels = np.asarray(mode_info.get("mode_labels", []), dtype=object)
    if representative_index is None:
        automatic_primary = np.zeros(expected_count, dtype=bool)
    else:
        automatic_primary = primary_mode_mask(automatic_labels, int(representative_index), mode_candidate)

    preview_review = production_review_defaults()["review"]
    if reviewed_primary_er is not None:
        preview_review["reviewed_primary_er"].update(dict(reviewed_primary_er))
    preview_review["reviewed_primary_include"] = list(reviewed_primary_include or [])
    preview_review["reviewed_primary_exclude"] = list(reviewed_primary_exclude or [])
    reviewed_primary_base, reviewed_meta = _reviewed_primary_er_selection(
        minimal_rows,
        candidate_mask=mode_candidate,
        representative_index=representative_index,
        automatic_primary_mask=automatic_primary,
        review=preview_review,
    )
    reviewed_primary, reviewed_meta = _apply_reviewed_primary_membership_overrides(
        minimal_rows,
        candidate_mask=mode_candidate,
        representative_index=representative_index,
        base_primary_mask=reviewed_primary_base,
        review=preview_review,
        metadata=reviewed_meta,
    )
    reviewed_info = build_reviewed_er_modes(
        minimal_rows,
        candidate_mask=mode_candidate,
        automatic_mode_info=mode_info,
        reviewed_primary_mask=reviewed_primary,
        reviewed_primary_selection_source=str(reviewed_meta.get("selection_source", "automatic_mode")),
        config=effective_cfg,
    )
    reviewed_mode_labels = np.asarray(reviewed_info.get("mode_labels", []), dtype=object)
    reviewed_mode_sizes = [int(item.get("count", 0)) for item in reviewed_info.get("summaries", [])]
    reviewed_primary_mode = (
        "" if representative_index is None else str(reviewed_mode_labels[int(representative_index)])
    )

    return {
        "candidate_count": candidate_count,
        "q25_arcsec": float(metadata.get("q25", np.nan)),
        "median_arcsec": float(metadata.get("median", np.nan)),
        "q75_arcsec": float(metadata.get("q75", np.nan)),
        "iqr_arcsec": raw_iqr,
        "gap_scale_arcsec": gap_scale,
        "gap_scale_source": str(metadata.get("gap_scale_source", "unknown")),
        "repository_default_minimum_er_gap_iqr": float(default_cfg.minimum_er_gap_iqr),
        "effective_minimum_er_gap_iqr": float(effective_cfg.minimum_er_gap_iqr),
        "repository_default_minimum_mode_size": int(default_cfg.minimum_mode_size),
        "effective_minimum_mode_size": int(effective_cfg.minimum_mode_size),
        "minimum_silhouette": float(effective_cfg.minimum_silhouette),
        "required_gap_arcsec": (
            float(effective_cfg.minimum_er_gap_iqr) * gap_scale if np.isfinite(gap_scale) else float("nan")
        ),
        "repository_default_required_gap_arcsec": (
            float(default_cfg.minimum_er_gap_iqr) * gap_scale if np.isfinite(gap_scale) else float("nan")
        ),
        "selected_mode_count": int(metadata.get("selected_mode_count", 0)),
        "selected_mode_sizes": selected_sizes,
        "selected_silhouette": float(metadata.get("silhouette", np.nan)),
        "candidate_details": candidate_details,
        "representative_sample": (
            None if representative_index is None else minimal_rows[int(representative_index)]["sample_id"]
        ),
        "representative_source": representative_source,
        "reviewed_primary_selection_source": reviewed_meta.get("selection_source"),
        "reviewed_primary_er_min_arcsec": reviewed_meta.get("min_arcsec"),
        "reviewed_primary_er_max_arcsec": reviewed_meta.get("max_arcsec"),
        "reviewed_primary_base_count": int(np.sum(reviewed_primary_base)),
        "reviewed_primary_manual_include": list(reviewed_meta.get("manual_include", [])),
        "reviewed_primary_manual_exclude": list(reviewed_meta.get("manual_exclude", [])),
        "reviewed_primary_count": int(np.sum(reviewed_primary)),
        "reviewed_primary_mode": reviewed_primary_mode,
        "reviewed_mode_count": int(len(reviewed_info.get("summaries", []))),
        "reviewed_mode_sizes": reviewed_mode_sizes,
        "reviewed_override_applied": bool(reviewed_info.get("reviewed_override_applied", False)),
    }


def rebuild_production_report_from_cache(
    result_root: Path,
    *,
    refresh_review_notebook: bool = False,
    mass_window_comparison: Optional[Mapping[str, Any]] = None,
    isodensity_radii_re: Optional[Sequence[float]] = None,
    cache_context=None,
    stage: str = "final",
) -> Dict[str, Any]:
    """Rebuild production outputs from an existing observation result.

    Current caches carry production-specific rows/config directly.  Older result
    roots that predate the production folder can be upgraded in memory from the
    historical chi2 ranking, cached latent tensors, and (when present) the Hydra
    run configuration.  Inference is never rerun and the evaluation cache is not
    mutated by this compatibility path.
    """
    if stage not in {"final", "daps"}:
        raise ValueError(f"Unknown production stage: {stage}")
    result_root = Path(result_root)
    production_dir = result_root / "production" / ("daps" if stage == "daps" else "")
    cache, production_config, observation_meta = (
        _load_production_rebuild_cache_context(result_root, stage=stage) if cache_context is None else cache_context
    )
    radial_config_path = production_dir / "radial_profile_config.yaml"
    if isodensity_radii_re is None and radial_config_path.is_file():
        isodensity_radii_re = yaml.safe_load(radial_config_path.read_text())["target_radii_re"]
    if isodensity_radii_re is not None:
        radii = np.asarray(isodensity_radii_re,dtype=float)
        if radii.ndim != 1 or not radii.size or not np.isfinite(radii).all() or np.any(radii<=0) or np.any(np.diff(radii)<=0):
            raise ValueError('Isodensity radii must be positive, finite and increasing')
        production_config = dict(production_config)
        contour_config = dict(production_config.get("isodensity_structure", {}) or {})
        contour_config["target_radii_re"] = radii.tolist()
        production_config["isodensity_structure"] = contour_config
    window_config_path = production_dir / "mass_window_config.yaml"
    if mass_window_comparison is None and window_config_path.is_file():
        mass_window_comparison = yaml.safe_load(window_config_path.read_text())
    if mass_window_comparison is not None:
        production_config = dict(production_config)
        epl = dict(production_config.get("epl", {}) or {})
        epl["window_comparison"] = dict(mass_window_comparison)
        mass_window_config(epl)
        production_config["epl"] = epl
    validate_production_mass_windows(production_config)
    _require_production_evaluation_cache(cache, production_config)

    y_n = cache["y_n"]
    runs, batch = cache["full_y_samples"].shape[:2]
    expected_count = int(runs * batch)

    candidate_rows = cache.get("production_candidate_rows")
    if candidate_rows is None:
        candidate_rows = _legacy_candidate_rows(result_root, expected_count)

    source_geometry_rows = cache.get("production_source_geometry_rows")
    if source_geometry_rows is None:
        legacy_summary = result_root / "diagnostics" / "source_grid_geometry" / "source_grid_geometry_summary.tsv"
        if legacy_summary.is_file():
            with legacy_summary.open(newline="") as handle:
                source_geometry_rows = list(csv.DictReader(handle, delimiter="\t"))
            # Convert only the numeric geometry fields consumed by production;
            # identifiers/reasons remain strings.
            numeric_keys = {
                "run_id", "sample_index", "source_fov_arcsec",
                "source_grid_center_x_arcsec", "source_grid_center_y_arcsec",
                "source_pixel_scale_x_arcsec", "source_pixel_scale_y_arcsec",
                "source_flux_centroid_x_arcsec", "source_flux_centroid_y_arcsec",
                "flux_centroid_offset_x_arcsec", "flux_centroid_offset_y_arcsec",
                "flux_centroid_offset_radius_arcsec", "outer_flux_fraction",
                "support_edge_margin_pixels", "support_edge_margin_arcsec",
            }
            converted: List[Dict[str, Any]] = []
            for raw in source_geometry_rows:
                row = dict(raw)
                for key in numeric_keys:
                    if key in row:
                        try:
                            row[key] = float(row[key])
                        except (TypeError, ValueError):
                            row[key] = float("nan")
                row["sample_id"] = str(row.get("sample_id", ""))
                converted.append(row)
            source_geometry_rows = converted
        else:
            source_geometry_rows = _legacy_source_geometry_rows(cache, candidate_rows)

    if len(candidate_rows) != expected_count:
        raise RuntimeError(
            f"Production candidate rows contain {len(candidate_rows)} samples, expected {expected_count} from cached tensors"
        )
    if len(source_geometry_rows) != expected_count:
        raise RuntimeError(
            f"Production source-geometry rows contain {len(source_geometry_rows)} samples, expected {expected_count} from cached tensors"
        )

    target = y_n
    if target.ndim == 4 and int(target.shape[0]) == 1:
        target = target.expand(batch, -1, -1, -1)
    target_flat = target.unsqueeze(0).expand(runs, -1, -1, -1, -1).reshape(runs * batch, *target.shape[1:])

    def flat(value):
        if value is None:
            return None
        return value.reshape(runs * batch, *value.shape[2:])

    from utils.numerical_cache import production_numerical_cache
    numerical_cache = production_numerical_cache(result_root)
    if stage == "daps":
        numerical_cache.directory = result_root / "evaluation" / "daps" / "production_cache" / "measurements"
    candidate_rows = _refresh_cached_scalar_rows(cache, candidate_rows, numerical_cache=numerical_cache)

    sigma = cache.get("sigma"); mask = cache.get("eval_mask")
    if sigma is not None and sigma.ndim == 4:
        sigma = sigma.unsqueeze(0).expand(runs, -1, -1, -1, -1).reshape(runs * batch, *sigma.shape[1:])
    if mask is not None and mask.ndim == 4:
        mask = mask.unsqueeze(0).expand(runs, -1, -1, -1, -1).reshape(runs * batch, *mask.shape[1:])

    component_ownership = (
        _normalize_component_ownership(cache.get("component_ownership"))
        if stage == "daps" else
        _resolve_rebuild_component_ownership(result_root, cache.get("component_ownership"))
    )

    result = build_production_report(
        root=result_root, candidate_rows=candidate_rows, source_geometry_rows=source_geometry_rows,
        y_target_flat=target_flat, sigma_flat=sigma, mask_flat=mask, full_y_flat=flat(cache["full_y_samples"]),
        source_only_pre_psf_flat=flat(cache.get("full_y_source_only_pre_psf_samples")),
        source_only_flat=flat(cache.get("full_y_source_only_samples")), source_flat=flat(cache["full_source_samples"]),
        convergence_flat=flat(cache["full_convergence_samples"]), lens_light_flat=flat(cache.get("full_lens_light_samples")),
        source_pixel_scale=cache["pixel_scales"]["source"], convergence_pixel_scale=cache["pixel_scales"]["convergence"],
        lens_light_pixel_scale=cache["pixel_scales"]["lens_light"], measurement_center_yx=cache.get("measurement_center_yx"),
        measurement_shape_hw=cache.get("measurement_shape_hw"), production_config=production_config, observation_meta=observation_meta,
        lens_light_reference_geometry=cache.get("lens_light_reference_geometry"), lens_light_reference_measurement=cache.get("lens_light_reference_measurement"),
        lens_light_reference=cache.get("lens_light_reference"),
        measurement_pixel_scale=(
            float(cache.get("fovs", {}).get("measurement")) / float(max(int(y_n.shape[-1]) - 1, 1))
            if cache.get("fovs", {}).get("measurement") is not None
            else None
        ),
        arc_mask=cache.get("production_arc_mask"), component_ownership=component_ownership,
        numerical_cache=numerical_cache,
        intensity_endpoint_statistics=cache.get("intensity_endpoint_statistics"),
        intensity_amplitudes={"source": flat(cache.get("full_source_amplitudes")),
                              "lens_light": flat(cache.get("full_lens_light_amplitudes"))},
        refresh_review_notebook=bool(refresh_review_notebook),
        production_dir_override=production_dir,
    )
    result["legacy_cache_compatibility_used"] = any(
        key not in cache
        for key in ("production_config", "observation_meta", "production_candidate_rows", "production_source_geometry_rows")
    )
    if isodensity_radii_re is not None:
        radial_config_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=radial_config_path.parent, prefix=".radial_profile_", delete=False) as handle:
            pending_path = Path(handle.name)
            try:
                yaml.safe_dump({"target_radii_re":radii.tolist()},handle,sort_keys=False)
                handle.flush()
                pending_path.replace(radial_config_path)
            finally:
                pending_path.unlink(missing_ok=True)
    if mass_window_comparison is not None:
        # Commit review controls only after a successful build; preserve a prior
        # override if validation, capability checks or report generation failed.
        window_config_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=window_config_path.parent,
                                         prefix=".mass_window_", delete=False) as handle:
            pending_path = Path(handle.name)
            try:
                handle.write(yaml.safe_dump(dict(mass_window_comparison), sort_keys=False))
                handle.close()
                pending_path.replace(window_config_path)
            except Exception:
                (production_dir / "capabilities.json").unlink(missing_ok=True)
                raise
            finally:
                pending_path.unlink(missing_ok=True)
    return result
