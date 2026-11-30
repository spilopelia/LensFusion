"""Shared readable reporting for mock strong-lens evaluation.

This module owns the *reporting* layer shared by immediate small-batch mock
inference and standalone large-population ``post_eval.py``.  It deliberately
reuses the maintained ER/HLR definitions and treats image-plane chi2 per valid
pixel as a fit diagnostic rather than a formal reduced chi-square.

The report is figure-first: compact JSON/TXT summaries plus paper-facing and
supplementary plots.  Detailed per-system arrays are stored in a compressed
NPZ, with narrow TSV audit tables for recovery/failure semantics.
"""

from __future__ import annotations

from utils.publication_style import paper_legend

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import torch

from utils.lensing_quantities import einstein_radius_hard
from utils.measurement_metrics import measurement_chi2_torch
from utils.post_eval_figure_io import save_analytic_figure
from utils.mock_reporting_plotting import (
    report_style, draw_recovery_histogram_column, plot_error_histogram,
    error_histogram_extent, error_legend_handles, finish_paper_figure,
    panel_label, separate_joined_ticks, legend_kwargs, style_axis, PAPER_WIDTH_IN,
    RECOVERY_CURVE_COLORS, CATEGORY_COLORS, DENSITY_CMAP,
    MEDIAN_COLOR, PERCENTILE_COLOR, PERCENTILE_LABEL, ZERO_COLOR, THRESHOLD_COLOR,
    style_density, density_line, count_colorbar, style_log_ticks,
    SUPPLEMENTARY_WIDTH_IN, SUPPLEMENTARY_COLUMN_WIDTH_IN,
    draw_recovery_density, plot_conditional_error, _recovery_series,
    RADIUS_DISPLAY, MINIMUM_BIN_SYSTEMS, apply_display_axis, view_counts,
    draw_system_counts, FRAGMENTATION_ERROR_BOUNDS, TREND_MARKER_SIZE, share_system_count_axes,
    data_coordinate_display, set_numeric_x_axis, draw_gt_bin_support, gt_bin_support,
    background_legend_handles, LOW_SUPPORT_FRACTION, LOW_SUPPORT_LABEL, SYSTEM_COUNT_LABEL,
)
from utils.source_morphology import (
    DEFAULT_SOURCE_COMPONENT_SMOOTHING_SIGMA_PIX,
    DEFAULT_SOURCE_COMPONENT_THRESHOLD_FRACTION_OF_PEAK,
    source_component_metrics,
)
from utils.utils import half_light_radius, hlr_if_single_galaxy
from utils.lensing_quantities import SCALAR_MEASUREMENT_VERSION


DEFAULT_LARGE_POPULATION_THRESHOLD = 50

# Canonical mock recovery semantics.  These are scientific reporting
# conventions, not plot-local thresholds: all per-run classifications,
# selector audits, summaries, and figures consume the same values.
ER_RECOVERY_ABS_FRAC_THRESHOLD = 0.10
SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD = 0.10
SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD = 0.10
# Canonical repeated-run selection is a mock-only GT-assisted best-of-N policy.
# It prioritizes ER recovery, then source-R50 recovery, then the one-sided
# fragmentation criterion, and finally normalized image-plane chi-square.
CANONICAL_RUN_SELECTION_POLICY = "oracle_er_r50_fragmentation_then_chi2"

# The immediately preceding (2026-09-23) canonical benchmark is retained only
# as an explicit comparison payload so the effect of the semantic change can be
# quantified without rerunning inference.
LEGACY_20260923_ER_RECOVERY_ABS_FRAC_THRESHOLD = 0.15
LEGACY_20260923_SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD = 0.30

# Square scientific panels and separate narrow colorbars are sized consistently
# for individual columns and the two-column recovery figure.
RECOVERY_COLUMN_WIDTH_IN = PAPER_WIDTH_IN / 2
RECOVERY_FIGURE_HEIGHT_IN = 4.845

RECOVERY_STATE_LABELS = {
    -1: "Ground truth ineligible",
    0: "Full recovery",
    1: "Scalar recovery, fragmented",
    2: "ER recovered, R50 failed",
    3: "R50 recovered, ER failed",
    4: "Scalar mismatch",
    5: "Non-evaluable",
}
RECOVERY_STATE_SLUGS = {
    -1: "gt_ineligible",
    0: "full_recovery",
    1: "scalar_recovery_fragmentation_failure",
    2: "er_recovered_r50_failed",
    3: "r50_recovered_er_failed",
    4: "scalar_mismatch",
    5: "non_evaluable",
}
ALL_RECOVERY_STATE_CODES = (0, 1, 2, 3, 4, 5)

# Exact selected-run 3-bit recovery composition.  The canonical six-state
# field above remains stable for downstream tables and historical comparisons;
# human-facing composition plots/QC may expose the exact criterion bits without
# redefining that state contract.  Within each scalar group, odd code =
# fragmentation pass and even code = fragmentation failure.
RECOVERY_CRITERIA_SCALAR_GROUPS = (
    ("ER + R50 recovered", 7, 6),
    ("ER recovered / R50 mismatch", 5, 4),
    ("R50 recovered / ER mismatch", 3, 2),
    ("ER + R50 mismatch", 1, 0),
)

SOURCE_COMPONENT_RELATION_LABELS = {
    -1: "unavailable",
    0: "same",
    1: "additional",
    2: "missing_or_merged",
}
MASS_STRUCTURE_REFERENCE_PERCENTILES = np.arange(0.0, 101.0, 1.0, dtype=float)



def _cpu_tensor(value, *, dtype=torch.float32) -> Optional[torch.Tensor]:
    if value is None:
        return None
    return torch.as_tensor(value, dtype=dtype, device="cpu")


def _strip_run_maps(value) -> Optional[torch.Tensor]:
    """Return run-major maps as ``[R,B,H,W]`` by summing channels."""
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim == 5:  # [R,B,C,H,W]
        return tensor.clamp_min(0).sum(dim=2)
    if tensor.ndim == 4:  # [R,B,H,W]
        return tensor.clamp_min(0)
    raise ValueError(f"expected [R,B,C,H,W] or [R,B,H,W], got {tuple(tensor.shape)}")


def _strip_gt_maps(value) -> Optional[torch.Tensor]:
    """Return GT maps as ``[B,H,W]`` by summing channels."""
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim == 4:  # [B,C,H,W]
        return tensor.clamp_min(0).sum(dim=1)
    if tensor.ndim == 3:  # [B,H,W]
        return tensor.clamp_min(0)
    raise ValueError(f"expected [B,C,H,W] or [B,H,W], got {tuple(tensor.shape)}")


def _positive_map_batch(value: torch.Tensor) -> torch.Tensor:
    """Reduce one sample chunk to positive ``[B,H,W]`` maps."""
    if value.ndim == 4:  # [B,C,H,W]
        return value.clamp_min(0).sum(dim=1)
    if value.ndim == 3:  # [B,H,W]
        return value.clamp_min(0)
    raise ValueError(f"expected [B,C,H,W] or [B,H,W], got {tuple(value.shape)}")


def _normalize_centers(center_yx, B: int) -> Optional[torch.Tensor]:
    if center_yx is None:
        return None
    c = _cpu_tensor(center_yx)
    if c.ndim == 1:
        c = c.reshape(1, 2)
    if int(c.shape[0]) == 1 and B > 1:
        c = c.expand(B, 2)
    if tuple(c.shape) != (B, 2):
        raise ValueError(f"center_yx must be [B,2] or [2], got {tuple(c.shape)}")
    return c


def _run_einstein_radius(
    value,
    pixel_scale: float,
    *,
    center_yx=None,
    chunk_size: int = 128,
) -> Optional[np.ndarray]:
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (4, 5):
        raise ValueError(f"expected [R,B,H,W] or [R,B,C,H,W], got {tuple(tensor.shape)}")
    R, B = int(tensor.shape[0]), int(tensor.shape[1])
    centers = _normalize_centers(center_yx, B)
    out = np.full((R, B), np.nan, dtype=np.float64)
    step = max(1, int(chunk_size))
    for r in range(R):
        for start in range(0, B, step):
            end = min(B, start + step)
            maps = _positive_map_batch(tensor[r, start:end])
            vals = einstein_radius_hard(
                maps,
                float(pixel_scale),
                center_yx=(None if centers is None else centers[start:end]),
            )
            out[r, start:end] = vals.detach().cpu().numpy().astype(np.float64)
    return out


def _gt_einstein_radius(
    value,
    pixel_scale: float,
    *,
    center_yx=None,
    chunk_size: int = 128,
) -> Optional[np.ndarray]:
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (3, 4):
        raise ValueError(f"expected [B,H,W] or [B,C,H,W], got {tuple(tensor.shape)}")
    B = int(tensor.shape[0])
    centers = _normalize_centers(center_yx, B)
    out = np.full(B, np.nan, dtype=np.float64)
    step = max(1, int(chunk_size))
    for start in range(0, B, step):
        end = min(B, start + step)
        maps = _positive_map_batch(tensor[start:end])
        vals = einstein_radius_hard(
            maps,
            float(pixel_scale),
            center_yx=(None if centers is None else centers[start:end]),
        )
        out[start:end] = vals.detach().cpu().numpy().astype(np.float64)
    return out


def _run_hlr(value, pixel_scale: float, *, chunk_size: int = 128) -> Optional[np.ndarray]:
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (4, 5):
        raise ValueError(f"expected [R,B,H,W] or [R,B,C,H,W], got {tuple(tensor.shape)}")
    R, B = int(tensor.shape[0]), int(tensor.shape[1])
    out = np.full((R, B), np.nan, dtype=np.float64)
    step = max(1, int(chunk_size))
    for r in range(R):
        for start in range(0, B, step):
            end = min(B, start + step)
            maps = _positive_map_batch(tensor[r, start:end])
            vals = half_light_radius(maps, float(pixel_scale), eps=1.0e-12)
            out[r, start:end] = vals.detach().cpu().numpy().astype(np.float64)
    return out


def _gt_hlr(value, pixel_scale: float, *, chunk_size: int = 128) -> Optional[np.ndarray]:
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (3, 4):
        raise ValueError(f"expected [B,H,W] or [B,C,H,W], got {tuple(tensor.shape)}")
    B = int(tensor.shape[0])
    out = np.full(B, np.nan, dtype=np.float64)
    step = max(1, int(chunk_size))
    for start in range(0, B, step):
        end = min(B, start + step)
        maps = _positive_map_batch(tensor[start:end])
        vals = half_light_radius(maps, float(pixel_scale), eps=1.0e-12)
        out[start:end] = vals.detach().cpu().numpy().astype(np.float64)
    return out


def _run_source_component_counts(value, *, chunk_size: int = 128) -> Optional[np.ndarray]:
    """Return astrodendro source-component counts as ``[R,B]``.

    This deliberately reuses :func:`hlr_if_single_galaxy` so the canonical
    post-evaluation report and the historical HLR evaluator use the same
    morphology definition.  The returned component count is the scientific
    primitive; the helper's legacy ``n<=1`` boolean is intentionally ignored.
    """
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (4, 5):
        raise ValueError(f"expected [R,B,H,W] or [R,B,C,H,W], got {tuple(tensor.shape)}")
    R, B = int(tensor.shape[0]), int(tensor.shape[1])
    out = np.full((R, B), -1, dtype=np.int64)
    step = max(1, int(chunk_size))
    for r in range(R):
        for start in range(0, B, step):
            end = min(B, start + step)
            maps = _positive_map_batch(tensor[r, start:end])
            _, counts = hlr_if_single_galaxy(maps, 1.0)
            out[r, start:end] = counts.detach().cpu().numpy().astype(np.int64)
    return out


def _gt_source_component_counts(value, *, chunk_size: int = 128) -> Optional[np.ndarray]:
    """Return GT astrodendro source-component counts as ``[B]``."""
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (3, 4):
        raise ValueError(f"expected [B,H,W] or [B,C,H,W], got {tuple(tensor.shape)}")
    B = int(tensor.shape[0])
    out = np.full(B, -1, dtype=np.int64)
    step = max(1, int(chunk_size))
    for start in range(0, B, step):
        end = min(B, start + step)
        maps = _positive_map_batch(tensor[start:end])
        _, counts = hlr_if_single_galaxy(maps, 1.0)
        out[start:end] = counts.detach().cpu().numpy().astype(np.int64)
    return out


SOURCE_TOPOLOGY_METRIC_KEYS = (
    "significant_connected_component_count",
    "significant_flux_fraction_of_total",
    "largest_significant_component_fraction_of_significant_flux",
    "fragmented_significant_flux_fraction",
)


def _source_topology_for_map(value) -> Dict[str, float]:
    return source_component_metrics(
        value,
        smoothing_sigma_pix=DEFAULT_SOURCE_COMPONENT_SMOOTHING_SIGMA_PIX,
        threshold_fraction_of_peak=DEFAULT_SOURCE_COMPONENT_THRESHOLD_FRACTION_OF_PEAK,
    )


def _run_source_topology_metrics(value, *, chunk_size: int = 128) -> Optional[Dict[str, np.ndarray]]:
    """Return continuous connected-source topology metrics as ``[R,B]`` arrays.

    The chunk argument controls traversal only; topology is measured per source
    map by the shared :func:`source_component_metrics` owner.  These arrays are
    descriptive diagnostics and never participate in canonical run selection.
    """
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (4, 5):
        raise ValueError(f"expected [R,B,H,W] or [R,B,C,H,W], got {tuple(tensor.shape)}")
    R, B = int(tensor.shape[0]), int(tensor.shape[1])
    out = {
        key: np.full((R, B), np.nan, dtype=np.float64)
        for key in SOURCE_TOPOLOGY_METRIC_KEYS
    }
    step = max(1, int(chunk_size))
    values = tensor.detach().cpu().numpy()
    for r in range(R):
        for start in range(0, B, step):
            end = min(B, start + step)
            for b in range(start, end):
                metrics = _source_topology_for_map(values[r, b])
                for key in SOURCE_TOPOLOGY_METRIC_KEYS:
                    out[key][r, b] = float(metrics[key])
    out["significant_connected_component_count"] = np.rint(
        out["significant_connected_component_count"]
    ).astype(np.int64)
    return out


def _gt_source_topology_metrics(value, *, chunk_size: int = 128) -> Optional[Dict[str, np.ndarray]]:
    """Return continuous connected-source topology metrics as ``[B]`` arrays."""
    tensor = _cpu_tensor(value)
    if tensor is None:
        return None
    if tensor.ndim not in (3, 4):
        raise ValueError(f"expected [B,H,W] or [B,C,H,W], got {tuple(tensor.shape)}")
    B = int(tensor.shape[0])
    out = {
        key: np.full(B, np.nan, dtype=np.float64)
        for key in SOURCE_TOPOLOGY_METRIC_KEYS
    }
    step = max(1, int(chunk_size))
    values = tensor.detach().cpu().numpy()
    for start in range(0, B, step):
        end = min(B, start + step)
        for b in range(start, end):
            metrics = _source_topology_for_map(values[b])
            for key in SOURCE_TOPOLOGY_METRIC_KEYS:
                out[key][b] = float(metrics[key])
    out["significant_connected_component_count"] = np.rint(
        out["significant_connected_component_count"]
    ).astype(np.int64)
    return out


def _fractional_error(rec, gt) -> Optional[np.ndarray]:
    if rec is None or gt is None:
        return None
    rec = np.asarray(rec, dtype=float)
    gt = np.asarray(gt, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(gt) & (np.abs(gt) > 1.0e-12), (rec - gt) / gt, np.nan)


def _select_best(run_values, best_run_idx) -> Optional[np.ndarray]:
    if run_values is None:
        return None
    arr = np.asarray(run_values, dtype=float)
    best = np.asarray(best_run_idx, dtype=int)
    if arr.ndim != 2 or arr.shape[1] != best.size:
        raise ValueError(f"expected [R,B] values matching best_run_idx, got {arr.shape} vs {best.shape}")
    return arr[best, np.arange(best.size)]


def _select_best_values(run_values, best_run_idx):
    """Select ``[R,B,...]`` values without coercing their dtype."""
    if run_values is None:
        return None
    arr = np.asarray(run_values)
    best = np.asarray(best_run_idx, dtype=int).ravel()
    if arr.ndim < 2 or arr.shape[1] != best.size:
        raise ValueError(f"expected run-major values matching best_run_idx, got {arr.shape} vs {best.shape}")
    return arr[best, np.arange(best.size)]


def _masked_stats(values, mask=None) -> Dict[str, Any]:
    if values is None:
        return {"n": 0, "p16": None, "p50": None, "p84": None}
    arr = np.asarray(values, dtype=float).ravel()
    good = np.isfinite(arr)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.size != arr.size:
            raise ValueError(f"mask size {m.size} != value size {arr.size}")
        good &= m
    return _safe_stats(arr[good])


def _signed_and_absolute_stats(values, mask=None) -> Dict[str, Any]:
    signed = _masked_stats(values, mask=mask)
    if values is None:
        absolute = _safe_stats([])
    else:
        absolute = _masked_stats(np.abs(np.asarray(values, dtype=float)), mask=mask)
    return {"signed": signed, "absolute": absolute}


def _masked_run_stats(values, sample_mask) -> Dict[str, Any]:
    """Summarize a run-major ``[R,B]`` array over an explicit sample population."""
    if values is None:
        return _safe_stats([])
    arr = np.asarray(values, dtype=float)
    mask = np.asarray(sample_mask, dtype=bool).ravel()
    if arr.ndim != 2 or arr.shape[1] != mask.size:
        raise ValueError(
            f"run/sample mask shape mismatch: values={arr.shape}, sample_mask={mask.shape}"
        )
    return _safe_stats(arr[:, mask])


def _safe_stats(values) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "p16": None, "p50": None, "p84": None}
    return {
        "n": int(arr.size),
        "p16": float(np.percentile(arr, 16)),
        "p50": float(np.percentile(arr, 50)),
        "p84": float(np.percentile(arr, 84)),
    }


def _relative_run_spread(run_values, gt_values, *, evaluable_runs=None, gt_eligible=None) -> Optional[np.ndarray]:
    """Return run-to-run std/GT only when at least two runs are evaluable."""
    if run_values is None or gt_values is None:
        return None
    runs = np.asarray(run_values, dtype=float)
    gt = np.asarray(gt_values, dtype=float).ravel()
    if runs.ndim != 2 or runs.shape[1] != gt.size:
        raise ValueError(f"run/GT shape mismatch: {runs.shape} vs {gt.shape}")
    valid = np.isfinite(runs)
    if evaluable_runs is not None:
        e = np.asarray(evaluable_runs, dtype=bool)
        if e.shape != runs.shape:
            raise ValueError(f"evaluable_runs shape {e.shape} != run values {runs.shape}")
        valid &= e
    masked = np.where(valid, runs, np.nan)
    n_valid = np.sum(valid, axis=0)
    spread = np.full(gt.size, np.nan, dtype=np.float64)
    enough = n_valid >= 2
    if np.any(enough):
        with np.errstate(divide="ignore", invalid="ignore"):
            spread[enough] = np.nanstd(masked[:, enough], axis=0) / np.abs(gt[enough])
    spread[~np.isfinite(spread)] = np.nan
    if gt_eligible is not None:
        eligible = np.asarray(gt_eligible, dtype=bool).ravel()
        if eligible.size != gt.size:
            raise ValueError(f"gt_eligible size {eligible.size} != GT size {gt.size}")
        spread[~eligible] = np.nan
    return spread


def _recovery_pass_matrix(
    run_values,
    gt_values,
    eligible_mask,
    *,
    abs_frac_threshold: float,
):
    """Return evaluable/pass masks for a fixed fractional-recovery criterion."""
    if run_values is None or gt_values is None:
        return None, None, None
    runs = np.asarray(run_values, dtype=float)
    gt = np.asarray(gt_values, dtype=float).ravel()
    eligible = np.asarray(eligible_mask, dtype=bool).ravel()
    if runs.ndim != 2 or runs.shape[1] != gt.size or gt.size != eligible.size:
        raise ValueError(
            f"run/GT/eligibility shape mismatch: runs={runs.shape}, gt={gt.shape}, eligible={eligible.shape}"
        )
    gt_ok = eligible & np.isfinite(gt) & (np.abs(gt) > 1.0e-12)
    evaluable = np.isfinite(runs) & gt_ok[None, :]
    frac = np.full_like(runs, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac[:, gt_ok] = (runs[:, gt_ok] - gt[None, gt_ok]) / gt[None, gt_ok]
    passed = evaluable & (np.abs(frac) <= float(abs_frac_threshold) + 1.0e-12)
    return evaluable, passed, gt_ok




def _log10_ratio(rec, gt) -> Optional[np.ndarray]:
    """Return ``log10(rec/gt)`` where both quantities are finite and positive."""
    if rec is None or gt is None:
        return None
    rec = np.asarray(rec, dtype=float)
    gt = np.asarray(gt, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            np.isfinite(rec) & np.isfinite(gt) & (rec > 0.0) & (gt > 0.0),
            np.log10(rec / gt),
            np.nan,
        )
    return out


def _fractional_size_recovery_pass_matrix(
    run_values,
    gt_values,
    eligible_mask,
    *,
    abs_frac_threshold: float,
):
    """Return evaluable/pass masks for a positive size with a fractional tolerance."""
    if not np.isfinite(abs_frac_threshold) or abs_frac_threshold < 0:
        raise ValueError('Size recovery fractional threshold must be finite and nonnegative')
    if run_values is None or gt_values is None:
        return None, None, None, None
    runs = np.asarray(run_values, dtype=float)
    gt = np.asarray(gt_values, dtype=float).ravel()
    eligible = np.asarray(eligible_mask, dtype=bool).ravel()
    if runs.ndim != 2 or runs.shape[1] != gt.size or gt.size != eligible.size:
        raise ValueError(
            f"run/GT/eligibility shape mismatch: runs={runs.shape}, gt={gt.shape}, eligible={eligible.shape}"
        )
    gt_ok = eligible & np.isfinite(gt) & (gt > 0.0)
    evaluable = np.isfinite(runs) & (runs > 0.0) & gt_ok[None, :]
    fractional_error = np.full_like(runs, np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        fractional_error[:, gt_ok] = runs[:, gt_ok] / gt[None, gt_ok] - 1
    passed = evaluable & (np.abs(fractional_error) <= float(abs_frac_threshold) + 1.0e-12)
    return evaluable, passed, gt_ok, fractional_error


def _integrated_positive_flux(images, *, pixel_scale: float) -> Optional[np.ndarray]:
    """Integrate positive image flux in bounded system slices.

    The finite-map rule, accumulation dtype, and pixel area are unchanged.
    """
    if images is None:
        return None
    scale = float(pixel_scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"pixel_scale must be finite and positive, got {pixel_scale!r}")
    tensor = _cpu_tensor(images)
    if tensor.ndim not in (4, 5):
        raise ValueError(
            f"flux integration expects [B,C,H,W] or [R,B,C,H,W], got {tuple(tensor.shape)}"
        )
    sample_dim = 0 if tensor.ndim == 4 else 1
    B = int(tensor.shape[sample_dim])
    chunks = []
    for start in range(0, B, 128):
        end = min(B, start + 128)
        block = tensor[start:end] if sample_dim == 0 else tensor[:, start:end]
        axes = (1, 2, 3) if sample_dim == 0 else (2, 3, 4)
        finite = torch.isfinite(block).all(dim=axes)
        flux = block.clamp_min(0).sum(dim=axes).to(torch.float64) * (scale ** 2)
        chunks.append(torch.where(finite, flux, torch.full_like(flux, float('nan'))))
    return torch.cat(chunks, dim=sample_dim).cpu().numpy().astype(np.float64)


def _effective_fov_magnification(
    source_only_image,
    intrinsic_source,
    *,
    image_pixel_scale: float,
    source_pixel_scale: float,
) -> Optional[np.ndarray]:
    """Extended-source magnification over the persisted finite model fields."""
    image_flux = _integrated_positive_flux(source_only_image, pixel_scale=float(image_pixel_scale))
    source_flux = _integrated_positive_flux(intrinsic_source, pixel_scale=float(source_pixel_scale))
    if image_flux is None or source_flux is None:
        return None
    image_flux = np.asarray(image_flux, dtype=float)
    source_flux = np.asarray(source_flux, dtype=float)
    if image_flux.ndim == 2 and source_flux.ndim == 2:
        if image_flux.shape != source_flux.shape:
            raise ValueError(f"run magnification flux shape mismatch: {image_flux.shape} vs {source_flux.shape}")
    elif image_flux.ndim == 1 and source_flux.ndim == 1:
        if image_flux.shape != source_flux.shape:
            raise ValueError(f"Ground truth magnification flux shape mismatch: {image_flux.shape} vs {source_flux.shape}")
    else:
        raise ValueError(
            f"source-only image/source rank mismatch for magnification: {image_flux.shape} vs {source_flux.shape}"
        )
    out = np.full_like(image_flux, np.nan, dtype=np.float64)
    good = np.isfinite(image_flux) & np.isfinite(source_flux) & (image_flux >= 0.0) & (source_flux > 1.0e-12)
    out[good] = image_flux[good] / source_flux[good]
    return out


def _recovery_criteria_code_matrix(
    er_pass_runs,
    source_r50_pass_runs,
    source_fragmentation_pass_runs,
    recovery_assessable_runs,
) -> Optional[np.ndarray]:
    """Return exact ER/R50/fragmentation criterion codes as ``[R,B]``.

    The integer code is the exact ER/R50/fragmentation criterion code
    ``4*ER + 2*R50 + fragmentation``.  This preserves the established
    lexicographic priority ER -> R50, promotes the one-sided fragmentation
    criterion to canonical success authority, and leaves chi-square as the
    final within-tier tie-breaker.  Runs for which all three criteria cannot be
    assessed receive -1.
    """
    if (
        er_pass_runs is None
        or source_r50_pass_runs is None
        or source_fragmentation_pass_runs is None
        or recovery_assessable_runs is None
    ):
        return None
    er_ok = np.asarray(er_pass_runs, dtype=bool)
    src_ok = np.asarray(source_r50_pass_runs, dtype=bool)
    frag_ok = np.asarray(source_fragmentation_pass_runs, dtype=bool)
    assessable = np.asarray(recovery_assessable_runs, dtype=bool)
    if not (er_ok.shape == src_ok.shape == frag_ok.shape == assessable.shape):
        raise ValueError("ER/source-R50/fragmentation recovery matrices must share one [R,B] shape")
    code = np.full(er_ok.shape, -1, dtype=np.int8)
    code[assessable] = (
        4 * er_ok[assessable].astype(np.int8)
        + 2 * src_ok[assessable].astype(np.int8)
        + frag_ok[assessable].astype(np.int8)
    )
    return code


def select_mock_run_indices(
    *,
    chi2_best_run_idx,
    chi2_per_valid_all,
    recovery_criteria_code_runs,
    recovery_gt_eligible,
) -> Dict[str, np.ndarray]:
    """Select the canonical mock run using one GT-assisted best-of-N rule.

    This selector is intentionally *mock evaluation only*.  For each GT-eligible
    system it chooses the highest available recovery criteria code

    ``ER -> R50 -> fragmentation`` (encoded as ``4*ER + 2*R50 + frag``)

    and then the smallest finite normalized image-plane chi-square within that
    code.  The run index is the final deterministic tie-breaker.  GT-ineligible
    systems fall back to the historical minimum-chi-square index and remain
    non-evaluable in the canonical benchmark.

    The historical chi-square choice is retained solely for supplementary
    selection auditing; it never competes with the canonical selector.
    """
    chi2_best = np.asarray(chi2_best_run_idx, dtype=np.int64).ravel()
    chi2 = np.asarray(chi2_per_valid_all, dtype=float)
    gt_eligible = np.asarray(recovery_gt_eligible, dtype=bool).ravel()
    codes = np.asarray(recovery_criteria_code_runs, dtype=np.int8)
    if chi2.ndim != 2 or chi2.shape[1] != chi2_best.size:
        raise ValueError(f"chi2_per_valid_all shape {chi2.shape} does not match chi2-best vector {chi2_best.shape}")
    R, B = chi2.shape
    if codes.shape != (R, B):
        raise ValueError(f"recovery_criteria_code_runs must be {(R, B)}, got {codes.shape}")
    if gt_eligible.size != B:
        raise ValueError(f"recovery_gt_eligible must have size {B}, got {gt_eligible.size}")
    if np.any(chi2_best < 0) or np.any(chi2_best >= R):
        raise ValueError(f"chi2_best_run_idx must lie in [0,{R})")

    selected = chi2_best.copy()
    selected_code = np.full(B, -1, dtype=np.int8)
    chi2_best_code = np.full(B, -1, dtype=np.int8)
    for b in range(B):
        chi2_best_code[b] = int(codes[int(chi2_best[b]), b])
        if not gt_eligible[b]:
            continue
        valid_codes = codes[:, b]
        max_code = int(np.max(valid_codes))
        if max_code < 0:
            continue
        candidates = np.flatnonzero(valid_codes == max_code)
        finite = [(float(chi2[r, b]), int(r)) for r in candidates if np.isfinite(chi2[r, b])]
        chosen = min(finite)[1] if finite else int(np.min(candidates))
        selected[b] = chosen
        selected_code[b] = max_code

    chi2_recovery_miss = gt_eligible & (chi2_best_code < selected_code)
    same_run = selected == chi2_best
    same_code = gt_eligible & (chi2_best_code == selected_code)
    return {
        "selected_run_idx": selected,
        "chi2_best_run_idx": chi2_best,
        "selected_recovery_criteria_code": selected_code,
        "chi2_best_recovery_criteria_code": chi2_best_code,
        "chi2_recovery_miss": chi2_recovery_miss,
        "chi2_same_run_as_selected": same_run,
        "chi2_same_recovery_criteria_code": same_code,
        "policy": CANONICAL_RUN_SELECTION_POLICY,
    }


def _broadcast_measurement_tensor(value, shape: Tuple[int, ...], *, dtype=torch.float32) -> torch.Tensor:
    """Broadcast scalar/per-sample/image tensors to a measurement shape."""
    out = _cpu_tensor(value, dtype=dtype)
    shape = tuple(int(v) for v in shape)
    if out.ndim == 1 and len(shape) >= 1 and int(out.shape[0]) == int(shape[0]):
        out = out.reshape((int(shape[0]),) + (1,) * (len(shape) - 1))
    else:
        while out.ndim < len(shape):
            out = out.unsqueeze(0)
    try:
        return torch.broadcast_to(out, shape)
    except RuntimeError as exc:
        raise ValueError(f"value shape {tuple(out.shape)} is not broadcastable to {shape}") from exc


def _residual_tail_fraction(
    full_y_samples,
    y_n,
    sigma,
    eval_mask=None,
    *,
    threshold_sigma: float = 3.0,
    sample_chunk: int = 128,
) -> np.ndarray:
    pred = _cpu_tensor(full_y_samples)
    if pred.ndim != 5:
        raise ValueError(f"full_y_samples must be [R,B,C,H,W], got {tuple(pred.shape)}")
    R, B = int(pred.shape[0]), int(pred.shape[1])
    out = np.full((R, B), np.nan, dtype=np.float64)
    measurement = _broadcast_measurement_tensor(y_n, tuple(pred.shape[1:]), dtype=pred.dtype)
    sigma_all = _broadcast_measurement_tensor(sigma, tuple(pred.shape[1:]), dtype=pred.dtype)
    mask_all = None
    if eval_mask is not None:
        mask_all = _broadcast_measurement_tensor(eval_mask, tuple(pred.shape[1:]), dtype=torch.bool)
    for r in range(R):
        for start in range(0, B, max(1, int(sample_chunk))):
            end = min(B, start + max(1, int(sample_chunk)))
            p = pred[r, start:end]
            m = measurement[start:end]
            s = sigma_all[start:end]
            valid = torch.isfinite(p) & torch.isfinite(m) & torch.isfinite(s) & (s > 1.0e-12)
            if mask_all is not None:
                valid &= mask_all[start:end] > 0
            norm_abs = torch.where(valid, torch.abs((p - m) / torch.clamp(s, min=1.0e-12)), torch.zeros_like(p))
            reduce_dims = tuple(range(1, p.ndim))
            count = valid.sum(dim=reduce_dims)
            tail = (valid & (norm_abs > float(threshold_sigma))).sum(dim=reduce_dims)
            frac = tail.to(torch.float64) / count.clamp_min(1).to(torch.float64)
            frac = torch.where(count > 0, frac, torch.full_like(frac, float("nan")))
            out[r, start:end] = frac.numpy()
    return out


def _flux_sum_under_mask(images, mask) -> np.ndarray:
    """Positive measurement-plane flux inside each sample arc mask."""
    img = _cpu_tensor(images)
    if img.ndim not in (4, 5):
        raise ValueError(f"measurement-plane images must be [B,C,H,W] or [R,B,C,H,W], got {tuple(img.shape)}")
    arc = _cpu_tensor(mask, dtype=torch.bool)
    if arc.ndim == 3:
        arc = arc[:, None]
    if arc.ndim != 4:
        raise ValueError(f"arc mask must be [B,1,H,W] or [B,C,H,W], got {tuple(arc.shape)}")
    B = int(img.shape[0] if img.ndim == 4 else img.shape[1])
    if int(arc.shape[0]) != B:
        raise ValueError('Arc mask/sample count mismatch')
    chunks = []
    for start in range(0, B, 128):
        end = min(B, start + 128)
        subset = img[start:end] if img.ndim == 4 else img[:, start:end]
        submask = arc[start:end]
        if img.ndim == 5:
            submask = submask.unsqueeze(0)
        submask = torch.broadcast_to(submask, subset.shape)
        axes = (1, 2, 3) if img.ndim == 4 else (2, 3, 4)
        chunks.append(torch.where(submask, subset.clamp_min(0), torch.zeros_like(subset)).sum(dim=axes))
    return torch.cat(chunks, dim=0 if img.ndim == 4 else 1).numpy().astype(np.float64)


def _normalized_l1_image_error_under_mask(run_images, gt_images, mask) -> np.ndarray:
    """Run-major arc-supported source-only L1 error normalized by GT arc flux.

    Keep the original finite-map and positive-denominator validity rules, but
    never build a whole-population [R,B,C,H,W] residual tensor.
    """
    runs = _cpu_tensor(run_images)
    gt = _cpu_tensor(gt_images)
    if runs.ndim != 5 or gt.ndim != 4:
        raise ValueError(
            "source-only image error expects reconstructed [R,B,C,H,W] and GT [B,C,H,W], "
            f"got {tuple(runs.shape)} and {tuple(gt.shape)}"
        )
    if tuple(runs.shape[1:]) != tuple(gt.shape):
        raise ValueError(
            f"source-only reconstructed/GT shape mismatch: {tuple(runs.shape[1:])} vs {tuple(gt.shape)}"
        )
    arc = _cpu_tensor(mask, dtype=torch.bool)
    if arc.ndim == 3:
        arc = arc[:, None]
    if arc.ndim != 4:
        raise ValueError(f"arc mask must be [B,1,H,W] or [B,C,H,W], got {tuple(arc.shape)}")
    R, B = int(runs.shape[0]), int(runs.shape[1])
    result = np.full((R, B), np.nan, dtype=np.float64)
    for start in range(0, B, 128):
        end = min(B, start + 128)
        block, truth = runs[:, start:end], gt[start:end]
        valid_arc = torch.broadcast_to(arc[start:end], truth.shape)
        arc_runs = valid_arc.unsqueeze(0)
        finite_gt = torch.isfinite(truth).all(dim=(1, 2, 3))
        finite_runs = torch.isfinite(block).all(dim=(2, 3, 4))
        denom = torch.where(valid_arc, torch.abs(truth), torch.zeros_like(truth)).sum(dim=(1, 2, 3)).to(torch.float64)
        numer = torch.where(arc_runs, torch.abs(block - truth.unsqueeze(0)), torch.zeros_like(block)).sum(dim=(2, 3, 4)).to(torch.float64)
        valid = finite_runs & finite_gt[None, :] & torch.isfinite(denom)[None, :] & (denom[None, :] > 1.0e-12)
        out = numer / denom.clamp_min(1.0e-12)[None, :]
        result[:, start:end] = torch.where(valid, out, torch.full_like(out, float('nan'))).cpu().numpy()
    return result


def compute_mock_evaluation_metrics(
    *,
    sample_ids: Sequence[int],
    chi2_best_run_idx,
    gt_eligible_mask,
    full_y_samples,
    y_n,
    sigma,
    eval_mask=None,
    full_y_source_only_samples=None,
    gt_y=None,
    gt_y_source_only=None,
    arc_mask=None,
    full_kappa_samples=None,
    gt_kappa=None,
    full_source_samples=None,
    gt_source=None,
    full_lens_light_samples=None,
    gt_lens_light=None,
    pixel_scale_image: Optional[float] = None,
    pixel_scale_kappa: Optional[float] = None,
    pixel_scale_source: Optional[float] = None,
    pixel_scale_lens_light: Optional[float] = None,
    einstein_radius_center_yx=None,
    chunk_size: int = 128,
    lens_scalar_metrics: Optional[Mapping[str, Any]] = None,
    chi2_per_valid_all=None,
    er_recovery_abs_frac_threshold: float = ER_RECOVERY_ABS_FRAC_THRESHOLD,
    source_r50_recovery_abs_frac_threshold: float = SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD,
    source_fragmentation_delta_failure_threshold: float = SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD,
) -> Dict[str, Any]:
    """Compute the canonical mock evaluation payload.

    Canonical recovery has three scientific criteria on the same run:
    Einstein radius, source half-light radius, and one-sided excess source
    fragmentation.  A run passes the fragmentation criterion only when
    ``Delta f_frag < source_fragmentation_delta_failure_threshold``; component
    count remains descriptive only.  Effective magnification remains a
    supplementary degeneracy diagnostic.

    Repeated-run selection is a mock-only GT-assisted best-of-N evaluation rule:
    ER recovery has first priority, source-R50 recovery second priority,
    fragmentation recovery third priority, and normalized image-plane
    chi-square breaks ties inside the highest available recovery tier.  The
    historical minimum-chi-square run is retained only as a supplementary
    selection audit.
    """
    sample_ids = np.asarray(sample_ids, dtype=np.int64).ravel()
    chi2_best = np.asarray(chi2_best_run_idx, dtype=np.int64).ravel()
    base_gt_eligible = np.asarray(gt_eligible_mask, dtype=bool).ravel()
    if not (sample_ids.size == chi2_best.size == base_gt_eligible.size):
        raise ValueError("sample_ids, chi2_best_run_idx, and gt_eligible_mask must have the same length")

    pred = _cpu_tensor(full_y_samples)
    if pred.ndim != 5 or int(pred.shape[1]) != sample_ids.size:
        raise ValueError(
            f"full_y_samples must be [R,B,C,H,W] with B={sample_ids.size}, got {tuple(pred.shape)}"
        )
    R, B = int(pred.shape[0]), int(pred.shape[1])
    if np.any(chi2_best < 0) or np.any(chi2_best >= R):
        raise ValueError(f"chi2_best_run_idx must lie in [0,{R}), got {chi2_best.tolist()[:10]}")

    # Image-plane fit metrics.  chi2 remains descriptive and GT-blind.
    if chi2_per_valid_all is None:
        _, _, chi2_norm_t = measurement_chi2_torch(pred, _cpu_tensor(y_n), sigma, mask=eval_mask)
        chi2_norm = chi2_norm_t.detach().cpu().numpy().astype(np.float64)
    else:
        chi2_norm = np.asarray(chi2_per_valid_all, dtype=float)
        if chi2_norm.shape != (R, B):
            raise ValueError(f"chi2_per_valid_all must be {(R, B)}, got {chi2_norm.shape}")
    chi2_norm_chi2_best = _select_best(chi2_norm, chi2_best)
    tail3_all = _residual_tail_fraction(pred, y_n, sigma, eval_mask, sample_chunk=chunk_size)

    # Lens-scale recovery.
    er_runs = er_gt = None
    if full_kappa_samples is not None and gt_kappa is not None and pixel_scale_kappa is not None:
        er_runs = _run_einstein_radius(
            full_kappa_samples,
            float(pixel_scale_kappa),
            center_yx=einstein_radius_center_yx,
            chunk_size=chunk_size,
        )
        er_gt = _gt_einstein_radius(
            gt_kappa,
            float(pixel_scale_kappa),
            center_yx=einstein_radius_center_yx,
            chunk_size=chunk_size,
        )
    er_evaluable_runs, er_recovery_pass_runs, er_gt_eligible = _recovery_pass_matrix(
        er_runs,
        er_gt,
        base_gt_eligible,
        abs_frac_threshold=float(er_recovery_abs_frac_threshold),
    )

    # Source size and morphology.  R50 is evaluated directly from the total
    # reconstructed source map.  The historical astrodendro leaf count is kept
    # only for audit/reproducibility; active structural diagnostics use the
    # shared connected-component source_morphology owner and remain continuous.
    source_runs = source_gt = None
    source_n_comp_runs = source_n_comp_gt = None
    source_topology_runs = source_topology_gt = None
    if full_source_samples is not None and gt_source is not None and pixel_scale_source is not None:
        source_runs = _run_hlr(full_source_samples, float(pixel_scale_source), chunk_size=chunk_size)
        source_gt = _gt_hlr(gt_source, float(pixel_scale_source), chunk_size=chunk_size)
        source_n_comp_runs = _run_source_component_counts(full_source_samples, chunk_size=chunk_size)
        source_n_comp_gt = _gt_source_component_counts(gt_source, chunk_size=chunk_size)
        source_topology_runs = _run_source_topology_metrics(full_source_samples, chunk_size=chunk_size)
        source_topology_gt = _gt_source_topology_metrics(gt_source, chunk_size=chunk_size)
    (
        source_r50_evaluable_runs,
        source_r50_recovery_pass_runs,
        source_r50_gt_eligible,
        source_r50_fractional_error_runs,
    ) = _fractional_size_recovery_pass_matrix(
        source_runs,
        source_gt,
        base_gt_eligible,
        abs_frac_threshold=float(source_r50_recovery_abs_frac_threshold),
    ) if source_runs is not None and source_gt is not None else (None, None, None, None)

    source_r50_log10_ratio_runs = _log10_ratio(source_runs, source_gt)

    source_component_evaluable_runs = None
    source_component_mismatch_runs = None
    if source_n_comp_runs is not None and source_n_comp_gt is not None and source_r50_gt_eligible is not None:
        if source_n_comp_runs.shape != (R, B) or source_n_comp_gt.shape != (B,):
            raise ValueError("source component-count arrays do not match [R,B]/[B]")
        source_component_evaluable_runs = (
            source_r50_gt_eligible[None, :]
            & (source_n_comp_runs >= 0)
            & (source_n_comp_gt[None, :] >= 0)
        )
        source_component_mismatch_runs = (
            source_component_evaluable_runs
            & (source_n_comp_runs >= 2)
            & (source_n_comp_runs != source_n_comp_gt[None, :])
        )

    source_connected_component_count_runs = source_connected_component_count_gt = None
    source_significant_flux_fraction_runs = source_significant_flux_fraction_gt = None
    source_largest_component_fraction_runs = source_largest_component_fraction_gt = None
    source_fragmentation_runs = source_fragmentation_gt = None
    source_fragmentation_delta_runs = None
    source_fragmentation_pass_runs = None
    source_topology_assessable_runs = source_topology_gt_eligible = None
    if source_topology_runs is not None and source_topology_gt is not None:
        source_connected_component_count_runs = np.asarray(
            source_topology_runs["significant_connected_component_count"], dtype=np.int64
        )
        source_connected_component_count_gt = np.asarray(
            source_topology_gt["significant_connected_component_count"], dtype=np.int64
        )
        source_significant_flux_fraction_runs = np.asarray(
            source_topology_runs["significant_flux_fraction_of_total"], dtype=float
        )
        source_significant_flux_fraction_gt = np.asarray(
            source_topology_gt["significant_flux_fraction_of_total"], dtype=float
        )
        source_largest_component_fraction_runs = np.asarray(
            source_topology_runs["largest_significant_component_fraction_of_significant_flux"], dtype=float
        )
        source_largest_component_fraction_gt = np.asarray(
            source_topology_gt["largest_significant_component_fraction_of_significant_flux"], dtype=float
        )
        source_fragmentation_runs = np.asarray(
            source_topology_runs["fragmented_significant_flux_fraction"], dtype=float
        )
        source_fragmentation_gt = np.asarray(
            source_topology_gt["fragmented_significant_flux_fraction"], dtype=float
        )
        if source_fragmentation_runs.shape != (R, B) or source_fragmentation_gt.shape != (B,):
            raise ValueError("source topology arrays do not match [R,B]/[B]")
        source_topology_gt_eligible = base_gt_eligible & np.isfinite(source_fragmentation_gt)
        source_topology_assessable_runs = (
            source_topology_gt_eligible[None, :]
            & np.isfinite(source_fragmentation_runs)
        )
        source_fragmentation_delta_runs = (
            source_fragmentation_runs - source_fragmentation_gt[None, :]
        )
        source_fragmentation_pass_runs = (
            source_topology_assessable_runs
            & (source_fragmentation_delta_runs < float(source_fragmentation_delta_failure_threshold))
        )

    # Effective finite-FOV magnification.  The persisted amplitude-scaled source
    # and source-only image are integrated over their own angular pixel areas.
    magnification_runs = magnification_gt = None
    if (
        full_y_source_only_samples is not None
        and full_source_samples is not None
        and gt_y_source_only is not None
        and gt_source is not None
        and pixel_scale_image is not None
        and pixel_scale_source is not None
    ):
        magnification_runs = _effective_fov_magnification(
            full_y_source_only_samples,
            full_source_samples,
            image_pixel_scale=float(pixel_scale_image),
            source_pixel_scale=float(pixel_scale_source),
        )
        magnification_gt = _effective_fov_magnification(
            gt_y_source_only,
            gt_source,
            image_pixel_scale=float(pixel_scale_image),
            source_pixel_scale=float(pixel_scale_source),
        )
    magnification_evaluable_runs = magnification_gt_eligible = magnification_log10_ratio_runs = None
    if magnification_runs is not None and magnification_gt is not None:
        magnification_gt_eligible = (
            base_gt_eligible & np.isfinite(magnification_gt) & (magnification_gt > 0.0)
        )
        magnification_evaluable_runs = (
            np.isfinite(magnification_runs)
            & (magnification_runs > 0.0)
            & magnification_gt_eligible[None, :]
        )
        magnification_log10_ratio_runs = _log10_ratio(magnification_runs, magnification_gt)

    # Lens-light size is supplementary and uses the same canonical selected run.
    light_runs = light_gt = None
    if full_lens_light_samples is not None and gt_lens_light is not None and pixel_scale_lens_light is not None:
        light_runs = _run_hlr(full_lens_light_samples, float(pixel_scale_lens_light), chunk_size=chunk_size)
        light_gt = _gt_hlr(gt_lens_light, float(pixel_scale_lens_light), chunk_size=chunk_size)
    lens_r50_gt_eligible = lens_r50_evaluable_runs = None
    if light_runs is not None and light_gt is not None:
        lens_r50_gt_eligible = base_gt_eligible & np.isfinite(light_gt) & (light_gt > 1.0e-12)
        lens_r50_evaluable_runs = np.isfinite(light_runs) & (light_runs > 0.0) & lens_r50_gt_eligible[None, :]

    # Canonical benchmark: ER, source R50, and one-sided excess fragmentation
    # must all be GT-evaluable and pass on the same run.  Component count,
    # measurement fidelity, magnification, and mass structure remain descriptive.
    recovery_gt_eligible = recovery_assessable_runs = recovery_pass_runs = None
    if (
        er_gt_eligible is not None
        and source_r50_gt_eligible is not None
        and source_topology_gt_eligible is not None
        and source_fragmentation_pass_runs is not None
    ):
        recovery_gt_eligible = er_gt_eligible & source_r50_gt_eligible & source_topology_gt_eligible
        recovery_assessable_runs = (
            er_evaluable_runs
            & source_r50_evaluable_runs
            & source_topology_assessable_runs
            & recovery_gt_eligible[None, :]
        )
        recovery_pass_runs = (
            er_recovery_pass_runs
            & source_r50_recovery_pass_runs
            & source_fragmentation_pass_runs
            & recovery_gt_eligible[None, :]
        )

    recovery_criteria_code_runs = _recovery_criteria_code_matrix(
        er_recovery_pass_runs,
        source_r50_recovery_pass_runs,
        source_fragmentation_pass_runs,
        recovery_assessable_runs,
    )
    if recovery_criteria_code_runs is None or recovery_gt_eligible is None:
        # The selector still needs a deterministic index for supplementary-only
        # configurations where canonical ER/R50/fragmentation recovery cannot be assessed.
        selected = chi2_best.copy()
        selection = {
            "selected_run_idx": selected,
            "chi2_best_run_idx": chi2_best,
            "selected_recovery_criteria_code": np.full(B, -1, dtype=np.int8),
            "chi2_best_recovery_criteria_code": np.full(B, -1, dtype=np.int8),
            "chi2_recovery_miss": np.zeros(B, dtype=bool),
            "chi2_same_run_as_selected": np.ones(B, dtype=bool),
            "chi2_same_recovery_criteria_code": np.zeros(B, dtype=bool),
            "policy": CANONICAL_RUN_SELECTION_POLICY,
        }
    else:
        selection = select_mock_run_indices(
            chi2_best_run_idx=chi2_best,
            chi2_per_valid_all=chi2_norm,
            recovery_criteria_code_runs=recovery_criteria_code_runs,
            recovery_gt_eligible=recovery_gt_eligible,
        )
        selected = np.asarray(selection["selected_run_idx"], dtype=np.int64)

    # Selected values and error coordinates used by every human-facing product.
    chi2_norm_selected = _select_best(chi2_norm, selected)
    tail3_selected = _select_best(tail3_all, selected)
    er_selected = _select_best(er_runs, selected)
    er_fractional_error_selected = _fractional_error(er_selected, er_gt)
    source_r50_selected = _select_best(source_runs, selected)
    source_r50_fractional_error_selected = _fractional_error(source_r50_selected, source_gt)
    source_r50_log10_ratio_selected = _select_best(source_r50_log10_ratio_runs, selected)
    magnification_selected = _select_best(magnification_runs, selected)
    magnification_log10_ratio_selected = _select_best(magnification_log10_ratio_runs, selected)
    source_mst_like_residual_selected = None
    if source_r50_log10_ratio_selected is not None and magnification_log10_ratio_selected is not None:
        source_mst_like_residual_selected = (
            np.asarray(magnification_log10_ratio_selected, dtype=float)
            + 2.0 * np.asarray(source_r50_log10_ratio_selected, dtype=float)
        )
    lens_r50_selected = _select_best(light_runs, selected)
    lens_r50_fractional_error_selected = _fractional_error(lens_r50_selected, light_gt)

    er_selected_evaluable = _select_best_values(er_evaluable_runs, selected)
    er_selected_pass = _select_best_values(er_recovery_pass_runs, selected)
    source_r50_selected_evaluable = _select_best_values(source_r50_evaluable_runs, selected)
    source_r50_selected_pass = _select_best_values(source_r50_recovery_pass_runs, selected)
    magnification_selected_evaluable = _select_best_values(magnification_evaluable_runs, selected)
    lens_r50_selected_evaluable = _select_best_values(lens_r50_evaluable_runs, selected)
    selected_source_n_comp = _select_best_values(source_n_comp_runs, selected)
    selected_source_component_mismatch = _select_best_values(source_component_mismatch_runs, selected)
    selected_source_connected_component_count = _select_best_values(
        source_connected_component_count_runs, selected
    )
    selected_source_significant_flux_fraction = _select_best(
        source_significant_flux_fraction_runs, selected
    )
    selected_source_largest_component_fraction = _select_best(
        source_largest_component_fraction_runs, selected
    )
    selected_source_fragmentation = _select_best(source_fragmentation_runs, selected)
    selected_source_topology_assessable = _select_best_values(
        source_topology_assessable_runs, selected
    )
    selected_source_fragmentation_pass = _select_best_values(
        source_fragmentation_pass_runs, selected
    )
    source_fragmentation_delta_selected = _select_best(
        source_fragmentation_delta_runs, selected
    )

    selected_run_success = selected_run_non_evaluable = None
    any_run_success = any_run_assessable = None
    recovery_state_code = None
    selected_success_chi2 = None
    chi2_recovery_miss = np.asarray(selection["chi2_recovery_miss"], dtype=bool)
    if recovery_gt_eligible is not None:
        selected_assessable = np.asarray(
            _select_best_values(recovery_assessable_runs, selected), dtype=bool
        )
        selected_run_success = np.asarray(
            _select_best_values(recovery_pass_runs, selected), dtype=bool
        )
        selected_run_non_evaluable = recovery_gt_eligible & ~selected_assessable
        any_run_success = recovery_gt_eligible & np.any(recovery_pass_runs, axis=0)
        any_run_assessable = recovery_gt_eligible & np.any(recovery_assessable_runs, axis=0)
        selected_success_chi2 = np.asarray(
            _select_best_values(recovery_pass_runs, chi2_best), dtype=bool
        )

        # Under the oracle selector, any available full-recovery run must be the
        # canonical selected run.  Keep the explicit equality check executable so
        # a later selector change cannot silently break that contract.
        if np.any(recovery_gt_eligible & (selected_run_success != any_run_success)):
            raise RuntimeError(
                "oracle run selection failed to choose an available ER+R50+fragmentation recovery"
            )

        recovery_state_code = np.full(B, -1, dtype=np.int8)
        for i in range(B):
            if not recovery_gt_eligible[i]:
                continue
            if not selected_assessable[i]:
                recovery_state_code[i] = 5
                continue
            er_ok = bool(er_selected_pass[i])
            source_ok = bool(source_r50_selected_pass[i])
            frag_ok = bool(selected_source_fragmentation_pass[i])
            if er_ok and source_ok and frag_ok:
                recovery_state_code[i] = 0
            elif er_ok and source_ok:
                recovery_state_code[i] = 1
            elif er_ok:
                recovery_state_code[i] = 2
            elif source_ok:
                recovery_state_code[i] = 3
            else:
                recovery_state_code[i] = 4

    # Connected-component count remains diagnostic only; the continuous
    # fragmentation coordinate now has canonical recovery authority.
    selected_source_component_warning = None
    if selected_source_component_mismatch is not None:
        selected_source_component_warning = np.asarray(selected_source_component_mismatch, dtype=bool)

    # Preserve the 2026-09-23 benchmark exactly as an audit comparison.  Its
    # canonical run selection was chi2-only and its success gate used ER 15%
    # plus source R50 30%; component diagnostics affected failure naming, not the
    # joint pass itself.
    legacy_er_evaluable_runs, legacy_er_pass_runs, legacy_er_gt_eligible = _recovery_pass_matrix(
        er_runs,
        er_gt,
        base_gt_eligible,
        abs_frac_threshold=LEGACY_20260923_ER_RECOVERY_ABS_FRAC_THRESHOLD,
    )
    legacy_source_evaluable_runs, legacy_source_pass_runs, legacy_source_gt_eligible = _recovery_pass_matrix(
        source_runs,
        source_gt,
        base_gt_eligible,
        abs_frac_threshold=LEGACY_20260923_SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD,
    )
    legacy_20260923_recovery_gt_eligible = legacy_20260923_recovery_pass_runs = None
    legacy_20260923_selected_success_chi2 = None
    if legacy_er_gt_eligible is not None and legacy_source_gt_eligible is not None:
        legacy_20260923_recovery_gt_eligible = legacy_er_gt_eligible & legacy_source_gt_eligible
        legacy_20260923_recovery_pass_runs = (
            legacy_er_pass_runs
            & legacy_source_pass_runs
            & legacy_20260923_recovery_gt_eligible[None, :]
        )
        legacy_20260923_selected_success_chi2 = np.asarray(
            _select_best_values(legacy_20260923_recovery_pass_runs, chi2_best), dtype=bool
        )

    # Older draft catastrophic rule retained for manuscript reproducibility.
    source_fragmentation_supported_runs = source_component_warning_runs = None
    source_component_mismatch_unresolved_runs = legacy_catastrophic_failure_runs = None
    legacy_draft_success_selected = selected_legacy_catastrophic_failure = None
    if source_component_mismatch_runs is not None and legacy_source_evaluable_runs is not None:
        legacy_source_bad_runs = legacy_source_evaluable_runs & ~legacy_source_pass_runs
        source_fragmentation_supported_runs = source_component_mismatch_runs & legacy_source_bad_runs
        source_component_warning_runs = source_component_mismatch_runs & legacy_source_pass_runs
        source_component_mismatch_unresolved_runs = source_component_mismatch_runs & ~legacy_source_evaluable_runs
        if legacy_er_evaluable_runs is not None:
            legacy_er_bad_runs = legacy_er_evaluable_runs & ~legacy_er_pass_runs
            legacy_catastrophic_failure_runs = (
                source_component_mismatch_runs & legacy_er_bad_runs & legacy_source_bad_runs
            )
            selected_legacy_catastrophic_failure = _select_best_values(
                legacy_catastrophic_failure_runs, chi2_best
            )
            legacy_failure = np.asarray(selected_legacy_catastrophic_failure, dtype=bool)
            legacy_draft_success_selected = (
                base_gt_eligible
                & np.asarray(_select_best_values(legacy_source_evaluable_runs, chi2_best), dtype=bool)
                & ~legacy_failure
            )

    peak_contrast_post = None
    if gt_y is not None and gt_y_source_only is not None and gt_lens_light is not None:
        source_post = _strip_gt_maps(gt_y_source_only)
        foreground_post = _strip_gt_maps(gt_y) - source_post
        src_peak = source_post.flatten(1).amax(1).numpy()
        lens_peak_post = foreground_post.flatten(1).amax(1).numpy()
        peak_contrast_post = np.full(B, np.nan)
        valid = np.isfinite(src_peak) & np.isfinite(lens_peak_post) & (src_peak > 0) & (lens_peak_post > 0)
        peak_contrast_post[valid] = np.log10(src_peak[valid] / lens_peak_post[valid])

    light_ratio_pre = None
    if gt_lens_light is not None and gt_source is not None:
        lens_maps = _strip_gt_maps(gt_lens_light)
        source_maps = _strip_gt_maps(gt_source)
        lens_peak = lens_maps.clamp_min(0).flatten(1).amax(1).numpy()
        source_peak = source_maps.clamp_min(0).flatten(1).amax(1).numpy()
        light_ratio_pre = np.full(B, np.nan)
        good_peak = np.isfinite(lens_peak) & np.isfinite(source_peak) & (lens_peak > 0) & (source_peak > 0)
        light_ratio_pre[good_peak] = np.log10(lens_peak[good_peak] / source_peak[good_peak])

    # Arc contrast and finite-FOV magnification remain supplementary difficulty /
    # degeneracy diagnostics and have no authority over canonical recovery.
    arc_contrast_gt = source_fraction_gt = source_fraction_selected = source_fraction_error = None
    deflected_source_arc_flux_gt = deflected_source_arc_flux_runs = None
    deflected_source_arc_flux_selected = deflected_source_arc_flux_fractional_error_selected = None
    deflected_source_arc_normalized_l1_error_runs = deflected_source_arc_normalized_l1_error_selected = None
    if (
        arc_mask is not None
        and gt_y is not None
        and gt_y_source_only is not None
        and full_y_source_only_samples is not None
    ):
        gt_source_flux = _flux_sum_under_mask(gt_y_source_only, arc_mask)
        gt_lens_flux = _flux_sum_under_mask(_cpu_tensor(gt_y) - _cpu_tensor(gt_y_source_only), arc_mask)
        rec_source_flux = _flux_sum_under_mask(full_y_source_only_samples, arc_mask)
        rec_lens_flux = _flux_sum_under_mask(
            _cpu_tensor(full_y_samples) - _cpu_tensor(full_y_source_only_samples), arc_mask
        )
        eps_flux = 1.0e-12
        source_fraction_gt = gt_source_flux / np.maximum(gt_source_flux + gt_lens_flux, eps_flux)
        source_fraction_runs = rec_source_flux / np.maximum(rec_source_flux + rec_lens_flux, eps_flux)
        source_fraction_selected = _select_best(source_fraction_runs, selected)
        source_fraction_error = source_fraction_selected - source_fraction_gt
        arc_contrast_gt = np.log10(
            np.maximum(gt_source_flux, eps_flux) / np.maximum(gt_lens_flux, eps_flux)
        )
        deflected_source_arc_flux_gt = np.asarray(gt_source_flux, dtype=float)
        deflected_source_arc_flux_runs = np.asarray(rec_source_flux, dtype=float)
        deflected_source_arc_flux_selected = _select_best(deflected_source_arc_flux_runs, selected)
        deflected_source_arc_flux_fractional_error_selected = _fractional_error(
            deflected_source_arc_flux_selected, deflected_source_arc_flux_gt
        )
        deflected_source_arc_normalized_l1_error_runs = _normalized_l1_image_error_under_mask(
            full_y_source_only_samples, gt_y_source_only, arc_mask
        )
        deflected_source_arc_normalized_l1_error_selected = _select_best(
            deflected_source_arc_normalized_l1_error_runs, selected
        )

    metrics: Dict[str, Any] = {
        "scalar_measurement_version": SCALAR_MEASUREMENT_VERSION,
        "sample_ids": sample_ids,
        "num_runs": R,
        "base_gt_eligible": base_gt_eligible,
        "run_selection_policy": str(selection["policy"]),
        "selected_run_idx": selected,
        "chi2_best_run_idx": chi2_best,
        "recovery_criteria_code_runs": recovery_criteria_code_runs,
        "recovery_criteria_code_selected": np.asarray(selection["selected_recovery_criteria_code"], dtype=np.int8),
        "chi2_best_recovery_criteria_code": np.asarray(selection["chi2_best_recovery_criteria_code"], dtype=np.int8),
        "chi2_recovery_miss": np.asarray(selection["chi2_recovery_miss"], dtype=bool),
        "chi2_same_run_as_selected": np.asarray(selection["chi2_same_run_as_selected"], dtype=bool),
        "chi2_same_recovery_criteria_code": np.asarray(selection["chi2_same_recovery_criteria_code"], dtype=bool),
        "chi2_norm_all": chi2_norm,
        "chi2_norm_chi2_best": chi2_norm_chi2_best,
        "chi2_norm_selected": chi2_norm_selected,
        "residual_gt3sigma_fraction_all": tail3_all,
        "residual_gt3sigma_fraction_selected": tail3_selected,
        "er_gt": er_gt,
        "er_runs": er_runs,
        "er_selected": er_selected,
        "er_fractional_error_selected": er_fractional_error_selected,
        "source_r50_gt": source_gt,
        "source_r50_raw_runs": source_runs,
        "source_r50_raw_selected": source_r50_selected,
        "source_r50_raw_fractional_error_selected": source_r50_fractional_error_selected,
        "source_r50_log10_ratio_runs": source_r50_log10_ratio_runs,
        "source_r50_fractional_error_runs": source_r50_fractional_error_runs,
        "source_r50_log10_ratio_selected": source_r50_log10_ratio_selected,
        "effective_fov_magnification_gt": magnification_gt,
        "effective_fov_magnification_runs": magnification_runs,
        "effective_fov_magnification_selected": magnification_selected,
        "magnification_log10_ratio_runs": magnification_log10_ratio_runs,
        "magnification_log10_ratio_selected": magnification_log10_ratio_selected,
        "lens_r50_gt": light_gt,
        "lens_r50_runs": light_runs,
        "lens_r50_selected": lens_r50_selected,
        "lens_r50_fractional_error_selected": lens_r50_fractional_error_selected,
        "er_recovery_abs_frac_threshold": float(er_recovery_abs_frac_threshold),
        "source_r50_recovery_abs_frac_threshold": float(source_r50_recovery_abs_frac_threshold),
        "source_fragmentation_delta_failure_threshold": float(source_fragmentation_delta_failure_threshold),
        "er_gt_eligible": er_gt_eligible,
        "source_r50_gt_eligible": source_r50_gt_eligible,
        "source_fragmentation_gt_eligible": source_topology_gt_eligible,
        "magnification_gt_eligible": magnification_gt_eligible,
        "lens_r50_gt_eligible": lens_r50_gt_eligible,
        "recovery_gt_eligible": recovery_gt_eligible,
        "er_evaluable_runs": er_evaluable_runs,
        "source_r50_evaluable_runs": source_r50_evaluable_runs,
        "source_fragmentation_evaluable_runs": source_topology_assessable_runs,
        "magnification_evaluable_runs": magnification_evaluable_runs,
        "lens_r50_evaluable_runs": lens_r50_evaluable_runs,
        "recovery_assessable_runs": recovery_assessable_runs,
        "er_recovery_pass_runs": er_recovery_pass_runs,
        "source_r50_recovery_pass_runs": source_r50_recovery_pass_runs,
        "source_fragmentation_recovery_pass_runs": source_fragmentation_pass_runs,
        "recovery_pass_runs": recovery_pass_runs,
        "er_selected_evaluable": er_selected_evaluable,
        "er_selected_pass": er_selected_pass,
        "source_r50_selected_evaluable": source_r50_selected_evaluable,
        "source_r50_selected_pass": source_r50_selected_pass,
        "source_fragmentation_selected_evaluable": selected_source_topology_assessable,
        "source_fragmentation_selected_pass": selected_source_fragmentation_pass,
        "magnification_selected_evaluable": magnification_selected_evaluable,
        "lens_r50_selected_evaluable": lens_r50_selected_evaluable,
        "selected_run_success": selected_run_success,
        "selected_run_non_evaluable": selected_run_non_evaluable,
        "any_run_success": any_run_success,
        "any_run_assessable": any_run_assessable,
        "selected_success_chi2": selected_success_chi2,
        "recovery_state_code": recovery_state_code,
        "source_n_comp_gt": source_n_comp_gt,
        "source_n_comp_runs": source_n_comp_runs,
        "source_component_evaluable_runs": source_component_evaluable_runs,
        "source_component_mismatch_runs": source_component_mismatch_runs,
        "selected_source_n_comp": selected_source_n_comp,
        "selected_source_component_mismatch": selected_source_component_mismatch,
        "selected_source_component_warning": selected_source_component_warning,
        # Active connected-source morphology diagnostics.  Delta f_frag has
        # canonical recovery authority; component count remains descriptive only.
        "source_topology_smoothing_sigma_pix": float(DEFAULT_SOURCE_COMPONENT_SMOOTHING_SIGMA_PIX),
        "source_topology_threshold_fraction_of_peak": float(DEFAULT_SOURCE_COMPONENT_THRESHOLD_FRACTION_OF_PEAK),
        "source_connected_component_count_gt": source_connected_component_count_gt,
        "source_connected_component_count_runs": source_connected_component_count_runs,
        "selected_source_connected_component_count": selected_source_connected_component_count,
        "source_significant_flux_fraction_gt": source_significant_flux_fraction_gt,
        "source_significant_flux_fraction_runs": source_significant_flux_fraction_runs,
        "selected_source_significant_flux_fraction": selected_source_significant_flux_fraction,
        "source_largest_significant_component_fraction_gt": source_largest_component_fraction_gt,
        "source_largest_significant_component_fraction_runs": source_largest_component_fraction_runs,
        "selected_source_largest_significant_component_fraction": selected_source_largest_component_fraction,
        "source_fragmented_significant_flux_fraction_gt": source_fragmentation_gt,
        "source_fragmented_significant_flux_fraction_runs": source_fragmentation_runs,
        "source_fragmented_significant_flux_fraction_delta_runs": source_fragmentation_delta_runs,
        "selected_source_fragmented_significant_flux_fraction": selected_source_fragmentation,
        "source_fragmented_significant_flux_fraction_delta_selected": source_fragmentation_delta_selected,
        "source_topology_gt_eligible": source_topology_gt_eligible,
        "source_topology_assessable_runs": source_topology_assessable_runs,
        "selected_source_topology_assessable": selected_source_topology_assessable,
        "source_mst_like_residual_selected": source_mst_like_residual_selected,
        "source_fragmentation_supported_runs": source_fragmentation_supported_runs,
        "source_component_warning_runs": source_component_warning_runs,
        "source_component_mismatch_unresolved_runs": source_component_mismatch_unresolved_runs,
        "legacy_20260923_recovery_gt_eligible": legacy_20260923_recovery_gt_eligible,
        "legacy_20260923_recovery_pass_runs": legacy_20260923_recovery_pass_runs,
        "legacy_20260923_selected_success_chi2": legacy_20260923_selected_success_chi2,
        "legacy_20260923_er_abs_frac_threshold": LEGACY_20260923_ER_RECOVERY_ABS_FRAC_THRESHOLD,
        "legacy_20260923_source_r50_abs_frac_threshold": LEGACY_20260923_SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD,
        "legacy_draft_success_selected": legacy_draft_success_selected,
        "legacy_catastrophic_failure_runs": legacy_catastrophic_failure_runs,
        "legacy_catastrophic_failure_selected": selected_legacy_catastrophic_failure,
        "n_er_evaluable_runs": None if er_evaluable_runs is None else np.sum(er_evaluable_runs, axis=0).astype(np.int64),
        "n_source_r50_evaluable_runs": None if source_r50_evaluable_runs is None else np.sum(source_r50_evaluable_runs, axis=0).astype(np.int64),
        "n_source_fragmentation_evaluable_runs": None if source_topology_assessable_runs is None else np.sum(source_topology_assessable_runs, axis=0).astype(np.int64),
        "n_magnification_evaluable_runs": None if magnification_evaluable_runs is None else np.sum(magnification_evaluable_runs, axis=0).astype(np.int64),
        "n_lens_r50_evaluable_runs": None if lens_r50_evaluable_runs is None else np.sum(lens_r50_evaluable_runs, axis=0).astype(np.int64),
        "n_recovery_assessable_runs": None if recovery_assessable_runs is None else np.sum(recovery_assessable_runs, axis=0).astype(np.int64),
        "n_er_recovery_pass": None if er_recovery_pass_runs is None else np.sum(er_recovery_pass_runs, axis=0).astype(np.int64),
        "n_source_r50_recovery_pass": None if source_r50_recovery_pass_runs is None else np.sum(source_r50_recovery_pass_runs, axis=0).astype(np.int64),
        "n_source_fragmentation_recovery_pass": None if source_fragmentation_pass_runs is None else np.sum(source_fragmentation_pass_runs, axis=0).astype(np.int64),
        "n_recovery_pass": None if recovery_pass_runs is None else np.sum(recovery_pass_runs, axis=0).astype(np.int64),
        "n_component_mismatch_runs": None if source_component_mismatch_runs is None else np.sum(source_component_mismatch_runs, axis=0).astype(np.int64),
        "er_run_relative_std": _relative_run_spread(
            er_runs, er_gt, evaluable_runs=er_evaluable_runs, gt_eligible=er_gt_eligible
        ),
        "source_r50_run_relative_std": _relative_run_spread(
            source_runs, source_gt, evaluable_runs=source_r50_evaluable_runs, gt_eligible=source_r50_gt_eligible
        ),
        "magnification_run_relative_std": _relative_run_spread(
            magnification_runs,
            magnification_gt,
            evaluable_runs=magnification_evaluable_runs,
            gt_eligible=magnification_gt_eligible,
        ),
        "lens_r50_run_relative_std": _relative_run_spread(
            light_runs, light_gt, evaluable_runs=lens_r50_evaluable_runs, gt_eligible=lens_r50_gt_eligible
        ),
        "arc_contrast_gt_log10_source_over_lens": arc_contrast_gt,
        "lens_light_ratio_gt_log10_prepsf_lens_over_intrinsic_source": light_ratio_pre,
        "peak_contrast_gt_log10_postpsf_source_over_lens": peak_contrast_post,
        "arc_source_fraction_gt": source_fraction_gt,
        "arc_source_fraction_selected": source_fraction_selected,
        "arc_source_fraction_error_selected": source_fraction_error,
        "deflected_source_arc_flux_gt": deflected_source_arc_flux_gt,
        "deflected_source_arc_flux_runs": deflected_source_arc_flux_runs,
        "deflected_source_arc_flux_selected": deflected_source_arc_flux_selected,
        "deflected_source_arc_flux_fractional_error_selected": deflected_source_arc_flux_fractional_error_selected,
        "deflected_source_arc_normalized_l1_error_runs": deflected_source_arc_normalized_l1_error_runs,
        "deflected_source_arc_normalized_l1_error_selected": deflected_source_arc_normalized_l1_error_selected,
    }
    if lens_scalar_metrics:
        for key, value in lens_scalar_metrics.items():
            metrics[f"lens_scalar_{key}"] = None if value is None else np.asarray(value)
    return metrics


def _finite(values, mask=None) -> np.ndarray:
    if values is None:
        return np.asarray([], dtype=float)
    arr = np.asarray(values, dtype=float).ravel()
    good = np.isfinite(arr)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.size != arr.size:
            raise ValueError(f"mask size {m.size} != value size {arr.size}")
        good &= m
    return arr[good]


def _interval_text(values, *, scale: float = 1.0, digits: int = 3, suffix: str = "") -> str:
    stats = _safe_stats(values)
    if stats["n"] == 0:
        return "unavailable"
    fmt = f"{{:.{int(digits)}f}}"
    return (
        f"{fmt.format(scale * stats['p50'])} "
        f"[{fmt.format(scale * stats['p16'])}, {fmt.format(scale * stats['p84'])}]{suffix}"
    )


def _binned_quantiles(x, y, n_bins: int = 14):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    if x.size < 2 or float(np.nanmax(x)) <= float(np.nanmin(x)):
        return None
    edges = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), int(n_bins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(int(n_bins), np.nan)
    lo = np.full(int(n_bins), np.nan)
    hi = np.full(int(n_bins), np.nan)
    n = np.zeros(int(n_bins), dtype=int)
    for i in range(int(n_bins)):
        sel = (x >= edges[i]) & ((x < edges[i + 1]) if i < int(n_bins) - 1 else (x <= edges[i + 1]))
        vals = y[sel]
        vals = vals[np.isfinite(vals)]
        n[i] = vals.size
        if vals.size:
            med[i] = np.median(vals)
            lo[i] = np.percentile(vals, 16)
            hi[i] = np.percentile(vals, 84)
    return edges, centers, med, lo, hi, n


def _recovery_column_specifications(metrics: Mapping[str, Any]):
    """The two radius columns use the same fractional criteria as classification."""
    if "source_r50_recovery_abs_log10_threshold" in metrics:
        raise ValueError('Saved mock metrics use the retired log-HLR criterion; rerun post_eval from saved bundles')
    er = float(metrics.get("er_recovery_abs_frac_threshold", ER_RECOVERY_ABS_FRAC_THRESHOLD))
    hlr = float(metrics.get("source_r50_recovery_abs_frac_threshold", SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD))
    return (
        dict(name="er_gt_vs_reconstruction", display=RADIUS_DISPLAY["er"], gt=metrics.get("er_gt"),
             rec=metrics.get("er_selected"), mask=metrics.get("er_selected_evaluable"),
             xlabel=r"Ground truth $\theta_{\rm E}$ [arcsec]",
             ylabel=r"Reconstructed $\theta_{\rm E}$ [arcsec]", title="Einstein radius",
             error_xlabel=r"$(\theta_{\rm E,rec}-\theta_{\rm E,GT})/\theta_{\rm E,GT}$",
             thresholds=(-er, er)),
        dict(name="source_r50_gt_vs_reconstruction", display=RADIUS_DISPLAY["hlr"], gt=metrics.get("source_r50_gt"),
             rec=metrics.get("source_r50_raw_selected"), mask=metrics.get("source_r50_selected_evaluable"),
             xlabel=r"Ground truth $r_{50}$ [arcsec]",
             ylabel=r"Reconstructed $r_{50}$ [arcsec]", title="Source half-light radius",
             error_xlabel=r"$(r_{50,\rm rec}-r_{50,\rm GT})/r_{50,\rm GT}$",
             thresholds=(-hlr, hlr)),
    )


def _draw_recovery_distribution_column(fig, spec, *, left, width, show_legend=True,
                                       show_error_row=True, joined=False):
    height = width * fig.get_figwidth() / fig.get_figheight()
    lower_height = 1.10  # Joined overview only; standalone columns retain their layout.
    upper_bottom = ((.65+lower_height if show_error_row else .52)/fig.get_figheight()
                    if joined else .455)
    upper = fig.add_axes((left, upper_bottom, width, height))
    colorbar = fig.add_axes((left+width+.0792/fig.get_figwidth(), upper_bottom,
                             .0864/fig.get_figwidth(), height))
    lower = (fig.add_axes((left, .65/fig.get_figheight() if joined else .13,
                          width, lower_height/fig.get_figheight() if joined else .225), sharex=upper)
             if show_error_row else None)
    gt, rec = _recovery_series(spec["gt"], spec["rec"], spec["mask"])
    gt, rec = gt[gt > 0], rec[gt > 0]
    display = spec["display"]
    draw_recovery_density(fig=fig, ax=upper, cax=colorbar, gt=gt, rec=rec,
        xlabel="", ylabel=spec["ylabel"], title=spec["title"],
        bounds=display["bounds"], ticks=display["ticks"], bin_edges=display["edges"],
        show_legend=show_legend)
    if joined:
        colorbar.set_title("Count", fontsize=9, pad=8)
        colorbar.tick_params(labelsize=8.5)
    if not show_error_row:
        upper.set_xlabel(spec['xlabel'])
        return upper, None
    upper.tick_params(labelbottom=False, bottom=not joined)
    plot_conditional_error(lower, gt, 100*(rec-gt)/gt, xlabel=spec["xlabel"],
        ylabel="Fractional error [%]", title="", xlim=display["bounds"],
        bin_edges=display["edges"], ticks=display["ticks"],
        ylim=display["error_bounds"], show_counts=True,
        thresholds=100*np.asarray(spec["thresholds"]))
    lower.set_yticks(np.linspace(*display["error_bounds"], 5))
    if joined:
        lower.tick_params(top=False)
        upper.spines['bottom'].set_visible(False)
        # Keep the count ticks below the colourbar without moving either axis.
        # Use multiples of ten for normal cohorts and integer steps for small ones.
        from matplotlib.ticker import FixedLocator
        count_ax = fig.axes[-1]
        tick_ceiling = .9 * count_ax.get_ylim()[1]
        step = 10 * int(tick_ceiling / 30)
        if step == 0:
            step = max(1, int(tick_ceiling / 3))
        count_ax.yaxis.set_major_locator(FixedLocator(
            step * np.arange(min(3, int(tick_ceiling / step)) + 1)))
        # Keep the remaining y-scale endpoint labels apart at the shared boundary.
        separate_joined_ticks(fig, (upper,0,'bottom',2), (colorbar,0,'bottom',2),
                              (lower,1,'top',-2))
    return upper, lower


@report_style
def _save_recovery_column(spec: Mapping[str, Any], out_path: Path):
    fig = plt.figure(figsize=(RECOVERY_COLUMN_WIDTH_IN, 6.4))
    axes = _draw_recovery_distribution_column(fig, spec, left=.16, width=.71)
    for i, ax in enumerate(axes):
        panel_label(ax, chr(97+i))
    legend = paper_legend(fig, handles=error_legend_handles(threshold=True, shaded=True, axes=axes), loc="lower center",
                        bbox_to_anchor=(.5, .017), ncol=2, fontsize=6.3, **legend_kwargs())
    finish_paper_figure(fig, title="Ground truth and reconstruction", axes=axes, legend=legend)
    png_path, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return png_path


def _magnification_coordinates(metrics):
    gt, rec = _recovery_series(metrics.get('effective_fov_magnification_gt'),
                               metrics.get('effective_fov_magnification_selected'),
                               metrics.get('magnification_selected_evaluable'))
    positive = (gt > 0) & (rec > 0)
    return np.log10(gt[positive]), np.log10(rec[positive])


def _arc_flux_contrast_display(metrics):
    values = metrics.get("arc_contrast_gt_log10_source_over_lens")
    if values is None:
        return data_coordinate_display([], n_bins=12)
    values, _ = _recovery_series(values, values, metrics.get("recovery_gt_eligible"))
    return data_coordinate_display(values, n_bins=12)


@report_style
def _save_magnification_recovery(metrics: Mapping[str, Any], out_path: Path):
    """Positive magnification spans decades; the paired histogram retains tails."""
    gt, rec = _magnification_coordinates(metrics)
    display = data_coordinate_display(gt, rec, n_bins=20)
    fig = plt.figure(figsize=(SUPPLEMENTARY_COLUMN_WIDTH_IN, 5.4))
    upper = fig.add_axes((.19, .46, .65, .65*fig.get_figwidth()/fig.get_figheight()))
    cax = fig.add_axes((.87, .46, .022, .65*fig.get_figwidth()/fig.get_figheight()))
    lower = fig.add_axes((.19, .15, .65, .21))
    draw_recovery_density(fig=fig, ax=upper, cax=cax, gt=gt, rec=rec,
                          xlabel=r"$\log_{10}\mu_{\rm GT}$", ylabel=r"$\log_{10}\mu_{\rm rec}$",
                          title='Finite-FOV magnification', show_legend=False,
                          bounds=display['bounds'], bin_edges=display['edges'], ticks=display['ticks'])
    plot_error_histogram(lower, rec-gt, xlabel=r"$\log_{10}(\mu_{\rm rec}/\mu_{\rm GT})$")
    lower.set_ylabel('Number of systems')
    for i, ax in enumerate((upper, lower)):
        panel_label(ax, chr(97+i))
    handles, labels = upper.get_legend_handles_labels()
    if handles:
        upper.legend(handles, labels, loc='upper left', fontsize=7.5, **legend_kwargs())
    legend = paper_legend(fig, handles=error_legend_handles(), loc='lower center', bbox_to_anchor=(.5,.025),
                        ncol=1, fontsize=8, **legend_kwargs())
    finish_paper_figure(fig, title='Recovery of finite-FOV magnification', axes=[upper, lower], legend=legend)
    result, _ = save_analytic_figure(fig, out_path); plt.close(fig); return result


@report_style
def _save_magnification_bias(metrics: Mapping[str, Any], out_path: Path):
    gt, rec = _magnification_coordinates(metrics)
    display = data_coordinate_display(gt, rec, n_bins=20)
    fig, ax = plt.subplots(figsize=(SUPPLEMENTARY_COLUMN_WIDTH_IN, 3.5))
    fig.subplots_adjust(left=.21, right=.82, bottom=.31, top=.78)
    plot_conditional_error(ax, gt, rec-gt, xlabel=r"$\log_{10}\mu_{\rm GT}$",
                           ylabel=r"$\log_{10}(\mu_{\rm rec}/\mu_{\rm GT})$", title='',
                           xlim=display['bounds'], bin_edges=display['edges'], ticks=display['ticks'], show_counts=True)
    legend = paper_legend(fig, handles=error_legend_handles(shaded=True, axes=[ax]), loc='lower center', bbox_to_anchor=(.5,.02),
                        ncol=1, fontsize=8, **legend_kwargs())
    finish_paper_figure(fig, title='Conditional magnification bias', axes=[ax], legend=legend)
    result, _ = save_analytic_figure(fig, out_path); plt.close(fig); return result


@report_style
def _save_recovery_overview(metrics: Mapping[str, Any], out_path: Path, *, show_error_row=True):
    specs = _recovery_column_specifications(metrics)[::-1]
    fig = plt.figure(figsize=(PAPER_WIDTH_IN, RECOVERY_FIGURE_HEIGHT_IN if show_error_row else 3.65))
    axes = []
    for i, (left, spec) in enumerate(zip((.08, .565), specs)):
        upper, lower = _draw_recovery_distribution_column(fig, spec, left=left,
            width=.355, show_legend=(i == 0), show_error_row=show_error_row, joined=True)
        panel_label(upper, chr(97+i), x=.015, ha='left')
        axes.append(upper)
        if lower is not None:
            if i == 0:
                fig.axes[-1].set_ylabel('')
            else:
                lower.set_ylabel('')
                fig.axes[-1].yaxis.label.set_fontsize(lower.yaxis.label.get_fontsize())
            # Lower letters live inside their own panel, clear of the shared edge.
            panel_label(lower, chr(99+i), x=.025, y=.95, ha='left', va='top')
            axes.append(lower)
    legend = None
    if show_error_row:
        available = {handle.get_label(): handle for handle in
                     error_legend_handles(threshold=True, shaded=True, axes=axes)}
        # Scientific keys first, then the two population-background keys.
        legend_order = ("Median", PERCENTILE_LABEL, "Recovery boundary", SYSTEM_COUNT_LABEL, LOW_SUPPORT_LABEL)
        handles = [available[label] for label in legend_order if label in available]
        legend = paper_legend(fig, handles=handles, loc="lower center",
                            bbox_to_anchor=(.51, .017), ncol=2, fontsize=6.9, **legend_kwargs())
    finish_paper_figure(fig, title="Mock: Einstein-radius and source-size recovery",
                        axes=axes, legend=legend)
    png_path, _ = save_analytic_figure(fig, out_path, bottom_legend=legend, trim_top=True)
    plt.close(fig)
    return png_path


def _selected_signed_errors(metrics: Mapping[str, Any]):
    """Report-only signed coordinates, independent of canonical pass thresholds."""
    specs = (
        ("er_gt", "er_selected", "er_selected_evaluable"),
        ("source_r50_gt", "source_r50_raw_selected", "source_r50_selected_evaluable"),
    )
    values = []
    for gt_key, rec_key, mask_key in specs:
        gt = np.asarray(metrics.get(gt_key) if metrics.get(gt_key) is not None else [], dtype=float).ravel()
        rec = np.asarray(metrics.get(rec_key) if metrics.get(rec_key) is not None else [], dtype=float).ravel()
        if gt.shape != rec.shape:
            raise ValueError(f"{gt_key}/{rec_key} length mismatch")
        mask = np.asarray(metrics.get(mask_key) if metrics.get(mask_key) is not None else np.zeros(gt.shape, bool), dtype=bool).ravel()
        if mask.shape != gt.shape:
            raise ValueError(f"{mask_key} length mismatch")
        valid = mask & np.isfinite(gt) & np.isfinite(rec) & (gt > 0)
        values.append((rec[valid] - gt[valid]) / gt[valid])
    delta = metrics.get("source_fragmented_significant_flux_fraction_delta_selected")
    mask = metrics.get("source_fragmentation_selected_evaluable")
    frag = np.asarray(delta if delta is not None else [], dtype=float).ravel()
    valid = np.asarray(mask if mask is not None else np.zeros(frag.shape, bool), dtype=bool).ravel()
    if valid.shape != frag.shape:
        raise ValueError("fragmentation selection mask length mismatch")
    values.append(frag[valid & np.isfinite(frag)])
    return values


RELIABILITY_LABELS = ("Pass ER", "Pass ER + HLR", "Pass ER + HLR + fragmentation")


def _integer_recovery_counts(metrics: Mapping[str, Any]):
    """Nested success counts on a common, fully assessable repeated-run cohort.

    Invalid scalar results are reported as assessment exclusions, never recoded
    as failed or unpublished runs. Existing canonical metrics remain unchanged.
    """
    required = ("er_recovery_pass_runs", "source_r50_recovery_pass_runs",
                "source_fragmentation_recovery_pass_runs", "er_evaluable_runs",
                "source_r50_evaluable_runs", "source_fragmentation_evaluable_runs")
    if any(metrics.get(key) is None for key in required):
        return None
    er, hlr, frag, er_ok, hlr_ok, frag_ok = (np.asarray(metrics[key], dtype=bool) for key in required)
    if er.ndim != 2 or er.shape[0] == 0 or any(a.shape != er.shape for a in (hlr, frag, er_ok, hlr_ok, frag_ok)):
        raise ValueError("recovery pass/evaluable matrices must share nonempty [runs, images] shape")
    eligible = np.asarray(metrics.get("recovery_gt_eligible", np.ones(er.shape[1], bool)), dtype=bool).ravel()
    if eligible.size != er.shape[1]:
        raise ValueError("recovery GT eligibility length mismatch")
    common = er_ok & hlr_ok & frag_ok
    available = common.sum(axis=0)
    keep = eligible & (available == er.shape[0])
    categories = (er, er & hlr, er & hlr & frag)
    return dict(categories=np.asarray([np.sum(mask & common, axis=0)[keep] for mask in categories]),
                available=available[keep], sample_indices=np.flatnonzero(keep),
                assessed_run_counts=available, max_runs=er.shape[0], eligible=int(eligible.sum()),
                incomplete=int(np.count_nonzero(eligible & (available > 0) & ~keep)),
                missing=int(np.count_nonzero(eligible & (available == 0))),
                unassessable_by_metric={name: int(np.count_nonzero(eligible & ~ok.all(axis=0)))
                    for name, ok in zip(("er", "hlr", "fragmentation"), (er_ok, hlr_ok, frag_ok))})


def _reliability_curves(counts):
    """At-least-k fractions and exact finite-ensemble restart-subset averages."""
    from math import comb
    runs = counts["max_runs"]
    x = np.arange(1, runs+1)
    values = counts["categories"]
    if not values.shape[1]:
        empty = np.full((3, runs), np.nan)
        return x, empty, empty.copy()
    survival = np.asarray([(row[:, None] >= x).mean(axis=0) for row in values])
    budget = np.asarray([[np.mean([1-(comb(runs-int(k), int(m)) if runs-int(k) >= m else 0)
                                    /comb(runs, int(m)) for k in row])
                          for m in x] for row in values])
    return x, survival, budget


@report_style
def _save_recovery_count_distributions(metrics: Mapping[str, Any], out_path: Path):
    """Exact-count distributions are supplementary, with nested criteria."""
    counts = _integer_recovery_counts(metrics)
    if counts is None:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(PAPER_WIDTH_IN, 2.8), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.27, top=.76, wspace=.15)
    x = np.arange(counts["max_runs"]+1)
    for ax, values, color, label in zip(axes, counts['categories'], RECOVERY_CURVE_COLORS[::-1], RELIABILITY_LABELS):
        ax.bar(x, np.bincount(values, minlength=x.size), width=.65, color=color)
        if not values.size:
            ax.text(.5, .5, "No evaluable systems", transform=ax.transAxes, ha="center", fontsize=6)
        ax.set(title=label, xlabel="Successful runs", xlim=(-.6, x[-1]+.6))
        ax.set_xticks(x if counts['max_runs'] <= 10 else np.unique(np.r_[x[::max(1, counts['max_runs']//5)], x[-1]]))
        style_axis(ax)
    axes[0].set_ylabel("Number of systems")
    finish_paper_figure(fig, title="Distribution of repeated-run recovery", axes=axes)
    result, _ = save_analytic_figure(fig, out_path); plt.close(fig)
    return result


@report_style
def _save_recovery_count_cdf(metrics: Mapping[str, Any], out_path: Path):
    """Supplementary ordinary CDF, explicitly distinct from restart benefit."""
    from matplotlib.ticker import PercentFormatter
    counts = _integer_recovery_counts(metrics)
    if counts is None:
        return None
    fig, ax = plt.subplots(figsize=(SUPPLEMENTARY_COLUMN_WIDTH_IN, 2.8))
    fig.subplots_adjust(left=.19, right=.97, bottom=.31, top=.78)
    x = np.arange(counts['max_runs']+1)
    for row, color, label in zip(counts['categories'], RECOVERY_CURVE_COLORS[::-1], RELIABILITY_LABELS):
        if row.size:
            ax.step(x, np.cumsum(np.bincount(row, minlength=x.size))/row.size,
                    where="post", color=color, label=label)
    ax.set(xlabel="Successful runs, k", ylabel="Systems with K ≤ k", ylim=(0, 1.02),
           xlim=(0, counts['max_runs']+.2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xticks(x if counts['max_runs'] <= 10 else np.unique(np.r_[x[::max(1, counts['max_runs']//5)], x[-1]]))
    style_axis(ax)
    if ax.lines:
        ax.legend(loc="lower right", fontsize=6, **legend_kwargs())
    else:
        ax.text(.5, .5, "No evaluable systems", transform=ax.transAxes, ha="center", fontsize=7)
    finish_paper_figure(fig, title="Cumulative recovery-count distribution", axes=[ax])
    result, _ = save_analytic_figure(fig, out_path); plt.close(fig)
    return result


@report_style
def _save_recovery_reliability(metrics, out_path):
    from matplotlib.ticker import PercentFormatter
    counts = _integer_recovery_counts(metrics)
    if counts is None:
        return None
    x, survival, _ = _reliability_curves(counts)
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    fig.subplots_adjust(left=.14, right=.98, bottom=.27, top=.78)
    for row, color, style, label in zip(survival, RECOVERY_CURVE_COLORS[::-1], ("-.", "--", "-"), RELIABILITY_LABELS):
        ax.plot(x, row, color=color, linestyle=style, marker="o", markersize=3, label=label)
    ax.set(xlabel="At least k successful runs", ylabel="Fraction of systems",
           ylim=(-.02, 1.02), xlim=(.8, counts['max_runs']+.2))
    ax.set_xticks(x if counts['max_runs'] <= 10 else np.unique(np.r_[x[::max(1, counts['max_runs']//5)], x[-1]]))
    ax.yaxis.set_major_formatter(PercentFormatter(1)); style_axis(ax)
    if not counts['available'].size:
        ax.text(.5, .5, "No evaluable systems", ha="center", transform=ax.transAxes, fontsize=7)
    legend = paper_legend(fig, *ax.get_legend_handles_labels(), loc="lower center",
                        bbox_to_anchor=(.5, .07), ncol=3, fontsize=7, **legend_kwargs())
    finish_paper_figure(fig, title="Mock: recovery across repeated runs", axes=[ax], legend=legend)
    result, _ = save_analytic_figure(fig, out_path, trim_top=True); plt.close(fig)
    return result


@report_style
def _save_signed_error_distributions(metrics: Mapping[str, Any], out_path: Path, *, full_range=False):
    values = _selected_signed_errors(metrics)
    specs = _recovery_column_specifications(metrics)
    frag_limit = float(metrics.get("source_fragmentation_delta_failure_threshold", SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD))
    fig, axes = plt.subplots(1, 3, figsize=(SUPPLEMENTARY_WIDTH_IN, 3.3))
    fig.subplots_adjust(left=.075, right=.985, top=.80, bottom=.255, wspace=.25)
    labels = [spec["error_xlabel"] for spec in specs] + [r"$f_{\rm frag,rec}-f_{\rm frag,GT}$"]
    thresholds = [spec["thresholds"] for spec in specs] + [(frag_limit,)]
    for i, (ax, data, label, threshold, title) in enumerate(zip(axes, values, labels, thresholds,
            ("Einstein-radius error", "Source-size error", "Fragmentation error"))):
        plot_error_histogram(ax, 100*data if i < 2 else data,
            xlabel="Fractional error [%]" if i < 2 else label, title=title,
            thresholds=100*np.asarray(threshold) if i < 2 else threshold,
            extent=None if full_range else (specs[i]["display"]["error_bounds"] if i < 2 else FRAGMENTATION_ERROR_BOUNDS),
            allow_overflow=not full_range)
        if i < 2 and not full_range:
            ax.set_xticks(np.linspace(*specs[i]["display"]["error_bounds"], 5))
        elif not full_range:
            ax.set_xticks(np.linspace(*FRAGMENTATION_ERROR_BOUNDS, 5))
        panel_label(ax, chr(97+i))
    axes[0].set_ylabel("Number of systems")
    legend = paper_legend(fig, handles=error_legend_handles(threshold=True), loc="lower center",
                        bbox_to_anchor=(.5, .035), ncol=3, fontsize=8, **legend_kwargs())
    finish_paper_figure(fig, title="Signed reconstruction errors", axes=axes, legend=legend)
    result, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return result


@report_style
def _save_fragmentation_comparison(metrics: Mapping[str, Any], out_path: Path):
    gt = np.asarray(metrics.get("source_fragmented_significant_flux_fraction_gt") if metrics.get("source_fragmented_significant_flux_fraction_gt") is not None else [], dtype=float).ravel()
    rec = np.asarray(metrics.get("selected_source_fragmented_significant_flux_fraction") if metrics.get("selected_source_fragmented_significant_flux_fraction") is not None else [], dtype=float).ravel()
    if gt.shape != rec.shape:
        raise ValueError("fragmentation GT/reconstruction length mismatch")
    mask = np.asarray(metrics.get("source_fragmentation_selected_evaluable") if metrics.get("source_fragmentation_selected_evaluable") is not None else np.zeros(gt.shape, bool), dtype=bool).ravel()
    if mask.shape != gt.shape:
        raise ValueError("fragmentation evaluability length mismatch")
    valid = mask & np.isfinite(gt) & np.isfinite(rec)
    fig, axes = plt.subplots(1, 2, figsize=(PAPER_WIDTH_IN, 3.3))
    fig.subplots_adjust(left=.085, right=.985, top=.80, bottom=.255, wspace=.25)
    edges = np.linspace(0, 1, 41)
    for values, color, label in zip((gt[valid], rec[valid]), RECOVERY_CURVE_COLORS[:2],
                                     ("Ground truth", "Reconstruction")):
        counts, _ = np.histogram(values, bins=edges)
        axes[0].stairs(counts, edges, fill=True, facecolor=color, edgecolor="none", alpha=.12, zorder=2)
        axes[0].stairs(counts, edges, color=color, lw=1.1, label=label, zorder=3)
    axes[0].set(xlim=(0, 1), xlabel=r"Fragmentation $f_{\rm frag}$", ylabel="Number of systems",
                title="Fragmentation distribution", ylim=(0, None))
    axes[0].legend(loc="upper right", fontsize=6.9, **legend_kwargs())
    style_axis(axes[0])
    if not np.any(valid):
        axes[0].text(.5, .5, "unavailable", ha="center", va="center", transform=axes[0].transAxes)
    threshold = float(metrics.get("source_fragmentation_delta_failure_threshold", SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD))
    plot_error_histogram(axes[1], rec[valid]-gt[valid], thresholds=(threshold,),
                         xlabel=r"$f_{\rm frag,rec}-f_{\rm frag,GT}$", title="Fragmentation error",
                         extent=FRAGMENTATION_ERROR_BOUNDS, allow_overflow=True)
    axes[1].set_xticks(np.linspace(*FRAGMENTATION_ERROR_BOUNDS, 5))
    axes[1].set_ylabel("Number of systems")
    for i, ax in enumerate(axes):
        panel_label(ax, chr(97+i))
    legend = paper_legend(fig, handles=error_legend_handles(threshold=True), loc="lower center",
                        bbox_to_anchor=(.52, .035), ncol=3, fontsize=6.9, **legend_kwargs())
    finish_paper_figure(fig, title="Source fragmentation", axes=axes, legend=legend)
    result, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return result


def plot_recovery_axis(
    ax,
    gt,
    rec,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    large_threshold: int = DEFAULT_LARGE_POPULATION_THRESHOLD,
    mask=None,
):
    gt = np.asarray(gt if gt is not None else [], dtype=float).ravel()
    rec = np.asarray(rec if rec is not None else [], dtype=float).ravel()
    if gt.size != rec.size:
        raise ValueError(f"GT/reconstruction size mismatch: {gt.size} vs {rec.size}")
    good = np.isfinite(gt) & np.isfinite(rec)
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.size != gt.size:
            raise ValueError(f"recovery mask size {m.size} != data size {gt.size}")
        good &= m
    x, y = gt[good], rec[good]
    if x.size == 0:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return None
    if x.size >= int(large_threshold):
        style_density(ax)
        artist = ax.hexbin(x, y, gridsize=38, mincnt=1, vmin=0, cmap=DENSITY_CMAP, rasterized=True)
        binned = _binned_quantiles(x, y, n_bins=min(16, max(6, int(np.sqrt(x.size) // 4))))
        if binned is not None:
            _, centers, med, lo, hi, n = binned
            ok = np.isfinite(med) & (n > 0)
            if np.any(ok):
                ax.plot(centers, np.where(ok, med, np.nan), color=MEDIAN_COLOR, linestyle="--", linewidth=1.15, label="Median")
                density_line(ax, centers, np.where(ok, lo, np.nan), linestyle=":", label=PERCENTILE_LABEL)
                density_line(ax, centers, np.where(ok, hi, np.nan), linestyle=":")
    else:
        artist = ax.scatter(x, y, s=18, alpha=0.72, color=RECOVERY_CURVE_COLORS[0])
    lo = float(min(np.nanmin(x), np.nanmin(y)))
    hi = float(max(np.nanmax(x), np.nanmax(y)))
    span = max(hi - lo, 1.0e-6)
    lo -= 0.04 * span
    hi += 0.04 * span
    if x.size >= int(large_threshold):
        density_line(ax, [lo, hi], [lo, hi], label="One-to-one")
    else:
        ax.plot([lo, hi], [lo, hi], color=ZERO_COLOR, linestyle="--", linewidth=1.0, label="One-to-one")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    if x.size >= int(large_threshold) and binned is not None:
        draw_gt_bin_support(ax, x, binned[0])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if x.size < int(large_threshold):
        style_axis(ax, both=True)
    err = _fractional_error(y, x)
    text = _interval_text(err, scale=100.0, digits=1, suffix="%")
    ax.text(0.03, 0.97, f"Δ/GT: {text}\nN={x.size}", transform=ax.transAxes,
            ha="left", va="top", fontsize=7,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.9))
    if x.size >= int(large_threshold):
        ax.legend(loc="lower right", fontsize=6.4, **legend_kwargs())
    return artist


def _wilson_interval(k, n, z=1.0):
    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        den = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / den
        half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return center, center - half, center + half


def plot_recovery_difficulty_axis(
    ax,
    x,
    metrics: Mapping[str, Any],
    *,
    xlabel: str,
    title: str,
    n_bins: int = 12,
    count_axis=None,
    show_legend: bool = True,
    display=None,
):
    """Plot nested any-of-R recovery fractions against one difficulty axis.

    The three curves share the same GT-eligible, fully assessable repeated-run
    cohort in every bin and are nested by construction:

    full ER+R50+fragmentation ⊂ ER+R50 scalar recovery ⊂ ER recovered.
    """
    eligible = np.asarray(metrics.get("recovery_gt_eligible", []), dtype=bool).ravel()
    unavailable = x is None
    x = np.asarray(x if x is not None else [], dtype=float).ravel()
    if not unavailable and eligible.size != x.size:
        raise ValueError("difficulty-axis arrays must have one value per sample")
    good = np.zeros(0, dtype=bool) if unavailable else np.isfinite(x) & eligible
    if np.count_nonzero(good) < 2:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Recovery fraction")
        if display is not None:
            apply_display_axis(ax, display)
        return

    # Diagnostic reliability cohort: the same fully assessable systems used by
    # repeated-run counts. Do not change canonical selected-run success metrics.
    counts_payload = _integer_recovery_counts(metrics)
    required = ("er_recovery_pass_runs", "source_r50_recovery_pass_runs", "source_fragmentation_recovery_pass_runs")
    if counts_payload is None:
        ax.text(.5, .5, "Per-run assessment unavailable", ha="center", transform=ax.transAxes)
        return
    er, hlr, frag = (np.asarray(metrics[key], dtype=bool) for key in required)
    assessment = np.logical_and.reduce([np.asarray(metrics[key], dtype=bool)
        for key in ("er_evaluable_runs", "source_r50_evaluable_runs", "source_fragmentation_evaluable_runs")])
    good &= assessment.all(axis=0)
    curves = ((np.any(er & hlr & frag & assessment, axis=0), RELIABILITY_LABELS[2]),
              (np.any(er & hlr & assessment, axis=0), RELIABILITY_LABELS[1]),
              (np.any(er & assessment, axis=0), RELIABILITY_LABELS[0]))
    x_good = x[good]
    if display is not None:
        edges = display["edges"]
    elif x_good.size:
        low, high = float(x_good.min()), float(x_good.max())
        if low == high:
            low, high = low-.5, high+.5
        edges = np.linspace(low, high, int(n_bins)+1)
    else:
        edges = np.linspace(0, 1, int(n_bins)+1)
    centers = .5*(edges[:-1]+edges[1:])
    bin_masks = [good & (x >= low) & ((x < high) if i < len(edges)-2 else (x <= high))
                 for i, (low, high) in enumerate(zip(edges[:-1], edges[1:]))]
    counts = np.asarray([np.count_nonzero(sel) for sel in bin_masks])
    for color, linestyle, (mask, label) in zip(RECOVERY_CURVE_COLORS, ("-", "--", "-."), curves):
        k = np.asarray([np.count_nonzero(sel & mask) for sel in bin_masks])
        supported = counts > 0
        point, low, high = (np.full(len(counts), np.nan) for _ in range(3))
        if supported.any():
            _, low[supported], high[supported] = _wilson_interval(k[supported], counts[supported])
            point[supported] = k[supported]/counts[supported]
        ax.plot(centers, point, marker="o", markersize=TREND_MARKER_SIZE, markeredgewidth=0, linewidth=1.15,
                linestyle=linestyle, color=color, label=label)
        ax.fill_between(centers, low, high, color=color, alpha=.12)
    if display is not None:
        apply_display_axis(ax, display)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Recovery fraction")
    ax.set_title(title)
    style_axis(ax)
    ax2 = ax.twinx() if count_axis is None else count_axis
    draw_system_counts(ax2, counts, edges)
    ax.set_zorder(1)
    ax.patch.set_visible(False)
    if display is None and edges[0] != edges[-1]:
        ax.set_xlim(edges[0], edges[-1])
    draw_gt_bin_support(ax, x_good, edges)
    if show_legend:
        handles, _ = ax.get_legend_handles_labels()
        handles = [h for h in handles if h.get_label() != LOW_SUPPORT_LABEL]
        ax.legend(handles=handles + background_legend_handles([ax]), fontsize=7, loc="best", **legend_kwargs())


@report_style
def _save_robustness_overview(metrics: Mapping[str, Any], out_path: Path):
    """The existing nested-recovery owner supplies all three paper panels."""
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    fig, axes = plt.subplots(1, 3, figsize=(PAPER_WIDTH_IN, 3.0), sharey=True)
    fig.subplots_adjust(left=.075, right=.925, top=.79, bottom=.25, wspace=.08)
    specs = (
        ("source_r50_gt", r"Ground truth $r_{50}$ [arcsec]", "Source half-light radius"),
        ("er_gt", r"Ground truth $\theta_{\rm E}$ [arcsec]", "Einstein radius"),
        ("peak_contrast_gt_log10_postpsf_source_over_lens",
         r"Ground truth $\log_{10}(P_{\rm src}/P_{\rm lens})$", "Source/lens peak contrast"),
    )
    count_axes = []
    for i, (ax, (key, xlabel, title)) in enumerate(zip(axes, specs)):
        count_axis = ax.twinx()
        count_axes.append(count_axis)
        plot_recovery_difficulty_axis(ax, metrics.get(key), metrics, xlabel=xlabel,
                                      title=title, n_bins=10, count_axis=count_axis,
                                      show_legend=False, display=RADIUS_DISPLAY[("hlr", "er", "contrast")[i]])
        # This compact triptych has narrow gutters: keep letters over their
        # own data box and reserve a local 19 pt slot before each subtitle.
        panel_label(ax, chr(97+i), x=0., ha='left', offset_points=(0., 10.))
        title_x = (19./72.) / (fig.get_figwidth() * ax.get_position().width)
        if i == 1:
            ax.set_title(title, x=.5, ha='center', pad=10)
        else:
            ax.set_title(title, x=title_x, ha='left', pad=10)
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        if i:
            ax.set_ylabel("")
            ax.tick_params(left=False)
        if i < 2:
            count_axis.set_ylabel("")
            count_axis.tick_params(right=False, labelright=False)
    share_system_count_axes(count_axes)
    count_axes[-1].yaxis.label.set_fontsize(axes[0].yaxis.label.get_fontsize())
    handles, _ = axes[0].get_legend_handles_labels()
    # An unavailable first panel must not hide the keys for available panels.
    if not handles:
        for ax in axes[1:]:
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                break
    handles = [handle for handle in handles if handle.get_label() != LOW_SUPPORT_LABEL]
    handles += background_legend_handles(axes)
    legend = paper_legend(fig, handles=handles, loc="lower center", bbox_to_anchor=(.5, .035),
                        ncol=3, fontsize=6.9, **legend_kwargs())
    finish_paper_figure(fig, title="Recovery in at least one run across the mock population",
                        axes=axes, legend=legend)
    result, _ = save_analytic_figure(fig, out_path, bbox_inches="tight")
    plt.close(fig)
    return result

def plot_repeatability_axis(ax, metrics: Mapping[str, Any], *, title: str = "Stochastic repeatability"):
    series = (
        ("er_run_relative_std", "Einstein radius"),
        ("source_r50_run_relative_std", "Source HLR"),
    )
    drew = False
    largest = 0.
    for color, linestyle, (key, label) in zip(RECOVERY_CURVE_COLORS, ("-", "--"), series):
        arr = _finite(metrics.get(key))
        if arr.size == 0:
            continue
        arr = np.sort(arr)
        largest = max(largest, float(arr[-1]))
        cdf = np.arange(1, arr.size + 1, dtype=float) / arr.size
        ax.plot(arr, cdf, linewidth=1.3, color=color, linestyle=linestyle, label=label)
        drew = True
    if not drew:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Run-to-run standard deviation / GT\n(at least two evaluable runs)")
    ax.set_ylabel("Cumulative fraction")
    ax.set_ylim(0.0, 1.02)
    set_numeric_x_axis(ax, bounds=(0., max(.05, 1.05*largest)))
    ax.set_title(title)
    style_axis(ax)
    if drew:
        ax.legend(fontsize=7, loc="lower right", **legend_kwargs())

def plot_chi2_axis(ax, metrics: Mapping[str, Any], *, title: str = "Image-plane fit"):
    eligible = np.asarray(metrics.get("base_gt_eligible", []), dtype=bool).ravel()
    all_raw = metrics.get("chi2_norm_all")
    best_raw = metrics.get("chi2_norm_selected")
    all_vals = np.asarray([], dtype=float)
    best_vals = np.asarray([], dtype=float)
    if all_raw is not None:
        arr = np.asarray(all_raw, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == eligible.size:
            all_vals = arr[:, eligible]
            all_vals = all_vals[np.isfinite(all_vals)]
    if best_raw is not None:
        best_vals = _finite(best_raw, mask=eligible)
    both = np.concatenate([a for a in (all_vals, best_vals) if a.size]) if (all_vals.size or best_vals.size) else np.asarray([])
    if both.size:
        hi = float(np.percentile(both, 99)) if both.size > 10 else float(np.max(both))
        hi = max(hi, 1.25)
        bins = np.linspace(0.0, hi, min(50, max(12, int(np.sqrt(both.size)))))
        set_numeric_x_axis(ax, bounds=(bins[0], bins[-1]))
        for values, color, label in zip((all_vals, best_vals), RECOVERY_CURVE_COLORS,
                                         ("All runs", "Selected run")):
            if values.size:
                counts, edges = np.histogram(values, bins=bins)
                ax.stairs(counts, edges, fill=True, facecolor=color, edgecolor="none", alpha=.12)
                ax.stairs(counts, edges, color=color, linewidth=1.1, label=label)
        ax.axvline(1.0, color=ZERO_COLOR, linestyle="-", linewidth=1.0, label="Noise reference")
        outside = int(np.count_nonzero((both < bins[0]) | (both > bins[-1])))
        if outside:
            ax.text(.98, .97, f"{outside} values outside display", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7)
    else:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(r"Image-plane $\chi^2/N_{\rm valid}$")
    ax.set_ylabel("Number of reconstructions")
    ax.set_title(title)
    style_axis(ax)
    if both.size:
        ax.legend(fontsize=7, **legend_kwargs())

def plot_flux_ownership_axis(ax, metrics: Mapping[str, Any], *, large_threshold: int = DEFAULT_LARGE_POPULATION_THRESHOLD):
    return plot_recovery_axis(
        ax,
        metrics.get("arc_source_fraction_gt"),
        metrics.get("arc_source_fraction_selected"),
        xlabel=r"Ground truth source flux fraction in arc",
        ylabel=r"reconstructed source flux fraction in arc",
        title="Arc flux ownership",
        large_threshold=large_threshold,
        mask=metrics.get("base_gt_eligible"),
    )

@report_style
def _save_standalone_panel(plotter, out_path: Path, *, figsize=(SUPPLEMENTARY_COLUMN_WIDTH_IN, 3.6)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=.17, right=.86, top=.80, bottom=.26)
    artist = plotter(ax)
    title = ax.get_title()
    ax.set_title("")
    if artist is not None and artist.__class__.__name__ == "PolyCollection":
        fig.colorbar(artist, ax=ax, label="Number of systems", pad=.02, fraction=.045)
    handles, labels = ax.get_legend_handles_labels()
    # Difficulty plots also carry the count key on their twin axis.
    if len(fig.axes) > 1 and artist is None:
        extra, names = fig.axes[1].get_legend_handles_labels()
        handles += extra
        labels += names
    old = ax.get_legend()
    legend = None
    if old is not None:
        # Preserve explicit proxy handles (e.g. fragmentation hatch keys).
        handles, labels = old.legend_handles, [text.get_text() for text in old.texts]
        old.remove()
    if handles:
        legend = paper_legend(fig, handles, labels, loc="lower center", bbox_to_anchor=(.5, .02),
                            ncol=min(2, len(handles)), fontsize=8, **legend_kwargs())
    finish_paper_figure(fig, title=title, axes=[ax], legend=legend)
    png_path, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return png_path



def _plot_success_2d(metrics: Mapping[str, Any], out_path: Path, *, min_count: int = MINIMUM_BIN_SYSTEMS):
    x = np.asarray(metrics.get("source_r50_gt") if metrics.get("source_r50_gt") is not None else [], dtype=float)
    y = np.asarray(metrics.get("arc_contrast_gt_log10_source_over_lens") if metrics.get("arc_contrast_gt_log10_source_over_lens") is not None else [], dtype=float)
    success = np.asarray(metrics.get("selected_run_success", []), dtype=bool)
    eligible = np.asarray(metrics.get("recovery_gt_eligible", []), dtype=bool)
    if not (x.size == y.size == success.size == eligible.size):
        return None
    good = np.isfinite(x) & np.isfinite(y) & eligible
    x, y, success = x[good], y[good], success[good]
    if x.size < 20:
        return None
    xedges = RADIUS_DISPLAY["hlr"]["edges"]
    nx = len(xedges)-1
    yedges = _arc_flux_contrast_display(metrics)["edges"]
    ny = len(yedges)-1
    count = np.zeros((ny, nx), dtype=int)
    succ = np.zeros((ny, nx), dtype=float)
    for iy in range(ny):
        for ix in range(nx):
            sel = (
                (x >= xedges[ix])
                & ((x < xedges[ix + 1]) if ix < nx - 1 else (x <= xedges[ix + 1]))
                & (y >= yedges[iy])
                & ((y < yedges[iy + 1]) if iy < ny - 1 else (y <= yedges[iy + 1]))
            )
            count[iy, ix] = int(np.count_nonzero(sel))
            succ[iy, ix] = float(np.mean(success[sel])) if count[iy, ix] else np.nan
    masked = np.ma.masked_where(count < int(min_count), succ)
    fig = plt.figure(figsize=(SUPPLEMENTARY_COLUMN_WIDTH_IN, 3.6))
    height = .56*fig.get_figwidth()/fig.get_figheight()
    ax = fig.add_axes((.20, .23, .56, height))
    cax = fig.add_axes((.80, .23, .025, height))
    ax.set_facecolor("#ECEFF2")  # Masked support is unavailable, not zero recovery.
    ax.set_box_aspect(1)
    mesh = ax.pcolormesh(xedges, yedges, masked, vmin=0.0, vmax=1.0, shading="auto", cmap=DENSITY_CMAP)
    fig.colorbar(mesh, cax=cax, label="Full-recovery fraction")
    apply_display_axis(ax, RADIUS_DISPLAY["hlr"])
    ax.set_xlabel(r"Ground truth source $r_{50}$ [arcsec]")
    ax.set_ylabel(r"Ground truth log$_{10}(F_{src}/F_{lens})$ in arc")
    fig.text(.5, .025, f"Cells with fewer than {min_count} systems are masked",
             ha="center", fontsize=8)
    finish_paper_figure(fig, title="Recovery across source size\nand arc contrast", axes=[ax])
    png_path, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return png_path

def plot_recovery_state_axis(ax, metrics: Mapping[str, Any], *, title: str = "Selected-run recovery composition"):
    """Plot four ER/R50 recovery bars, split by fragmentation pass/failure.

    The four bar heights are mutually exclusive fractions of assessable
    GT-eligible selected runs and therefore sum to one.  Each bar retains the
    exact third criterion by stacking fragmentation-pass systems as a solid
    segment and fragmentation-failure systems as a hatched segment.  This
    exposes the exact 000--111 populations without presenting eight unrelated
    categories or one dense eight-segment bar.
    """
    eligible = np.asarray(metrics.get("recovery_gt_eligible", []), dtype=bool).ravel()
    criteria = np.asarray(metrics.get("recovery_criteria_code_selected", []), dtype=int).ravel()
    if eligible.size == 0 or criteria.size != eligible.size:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    assessable = eligible & (criteria >= 0) & (criteria <= 7)
    n_eligible = int(np.count_nonzero(eligible))
    n_assessable = int(np.count_nonzero(assessable))
    n_non_evaluable = int(np.count_nonzero(eligible & ~assessable))
    if n_assessable <= 0:
        ax.text(0.5, 0.5, "no assessable selected runs", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title)
        return

    x = np.arange(len(RECOVERY_CRITERIA_SCALAR_GROUPS), dtype=float)
    display_labels = [
        "ER + HLR\nrecovered",
        "ER only",
        "HLR only",
        "Neither",
    ]
    labels = []
    for group_index, (label, frag_pass_code, frag_fail_code) in enumerate(RECOVERY_CRITERIA_SCALAR_GROUPS):
        color = CATEGORY_COLORS[group_index]
        labels.append(display_labels[group_index])
        pass_count = int(np.count_nonzero(assessable & (criteria == int(frag_pass_code))))
        fail_count = int(np.count_nonzero(assessable & (criteria == int(frag_fail_code))))
        pass_height = float(pass_count) / float(n_assessable)
        fail_height = float(fail_count) / float(n_assessable)
        total_height = pass_height + fail_height

        ax.bar(
            x[group_index], pass_height, width=0.56,
            color=color, edgecolor="black", linewidth=0.45,
        )
        ax.bar(
            x[group_index], fail_height, bottom=pass_height, width=0.56,
            color=color, edgecolor="black", linewidth=0.45, hatch="///",
        )
        if pass_count > 0 and pass_height >= 0.035:
            ax.text(x[group_index], 0.5 * pass_height, f"{pass_count}", ha="center", va="center", fontsize=8)
        if fail_count > 0 and fail_height >= 0.035:
            ax.text(
                x[group_index], pass_height + 0.5 * fail_height, f"{fail_count}",
                ha="center", va="center", fontsize=8,
            )
        if total_height > 0:
            ax.text(
                x[group_index], min(0.985, total_height + 0.025),
                f"{100.0 * total_height:.1f}%/{100.0 * pass_height:.1f}%",
                ha="center", va="bottom", fontsize=6.5,
            )

    ax.set_xticks(x, labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Fraction of assessable\nGT-eligible systems")
    ax.set_title(title, pad=14)
    style_axis(ax)
    ax.text(
        0.02, 0.98, f"N={n_assessable}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    ax.legend(
        handles=[
            Patch(facecolor="white", edgecolor="black", label="Fragmentation pass"),
            Patch(facecolor="white", edgecolor="black", hatch="///", label="Fragmentation mismatch"),
        ],
        fontsize=6.7, loc="upper right", **legend_kwargs(),
    )


def _recovery_state_counts(metrics: Mapping[str, Any]) -> Dict[int, int]:
    state = np.asarray(metrics.get("recovery_state_code", []), dtype=int).ravel()
    eligible = np.asarray(metrics.get("recovery_gt_eligible", []), dtype=bool).ravel()
    if state.size != eligible.size:
        return {}
    return {code: int(np.count_nonzero(eligible & (state == code))) for code in ALL_RECOVERY_STATE_CODES}


def _plot_recovery_state_overview(metrics: Mapping[str, Any], out_path: Path):
    """Canonical mutually exclusive states plus criterion-level selected-run passes."""
    eligible = np.asarray(metrics.get("recovery_gt_eligible", []), dtype=bool).ravel()
    if eligible.size == 0:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(SUPPLEMENTARY_WIDTH_IN, 4.1))
    fig.subplots_adjust(left=.11, right=.98, top=.79, bottom=.28, wspace=.32)
    plot_recovery_state_axis(axes[0], metrics)
    key = axes[0].get_legend()
    legend = None
    if key is not None:
        legend = paper_legend(fig, key.legend_handles, [t.get_text() for t in key.texts],
                            loc="lower center", bbox_to_anchor=(.5, .02), ncol=2,
                            fontsize=8, **legend_kwargs())
        key.remove()

    er_pass = np.asarray(metrics.get("er_selected_pass", np.zeros_like(eligible)), dtype=bool).ravel()
    r50_pass = np.asarray(metrics.get("source_r50_selected_pass", np.zeros_like(eligible)), dtype=bool).ravel()
    frag_pass = np.asarray(metrics.get("source_fragmentation_selected_pass", np.zeros_like(eligible)), dtype=bool).ravel()
    full_pass = np.asarray(metrics.get("selected_run_success", np.zeros_like(eligible)), dtype=bool).ravel()
    labels = ["ER", "Source\nHLR", "Fragmen-\ntation", "All three"]
    masks = [eligible & er_pass, eligible & r50_pass, eligible & frag_pass, eligible & full_pass]
    counts = np.asarray([np.count_nonzero(mask) for mask in masks], dtype=int)
    denom = max(1, int(np.count_nonzero(eligible)))
    fractions = counts.astype(float) / float(denom)
    x = np.arange(len(labels))
    bars = axes[1].bar(x, fractions, width=.56, color=CATEGORY_COLORS[:4],
                             edgecolor="white", linewidth=.45)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0.0, 1.17)
    axes[1].set_yticks(np.linspace(0, 1, 6))
    axes[1].set_ylabel("Fraction of GT-eligible systems")
    axes[1].set_title("Selected-run criterion passes")
    style_axis(axes[1])
    for bar, count, frac in zip(bars, counts, fractions):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            float(frac) + 0.025,
            f"{int(count)}\n({100.0 * float(frac):.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for i, ax in enumerate(axes):
        panel_label(ax, chr(97+i))
    finish_paper_figure(fig, title="Mock: selected-run recovery categories",
                        axes=axes, legend=legend)
    png_path, _ = save_analytic_figure(fig, out_path, bottom_legend=legend, trim_top=True)
    plt.close(fig)
    return png_path

def _vector_or_default(
    metrics: Mapping[str, Any],
    key: str,
    size: int,
    *,
    dtype=float,
    default=np.nan,
) -> np.ndarray:
    value = metrics.get(key)
    if value is None:
        return np.full(size, default, dtype=dtype)
    arr = np.asarray(value, dtype=dtype).ravel()
    if arr.size != size:
        return np.full(size, default, dtype=dtype)
    return arr


def _empirical_percentile_rank(values, reference) -> np.ndarray:
    """Map values to the inverse empirical percentile curve on a 0--100 scale.

    The interpolation convention matches ``np.percentile`` for the finite
    reference sample, so ``rank <= p`` is consistent with comparing a value to
    the persisted percentile-``p`` reference envelope (up to duplicate-value
    plateaus).
    """
    values = np.asarray(values, dtype=float).ravel()
    ref = np.sort(np.asarray(reference, dtype=float).ravel())
    ref = ref[np.isfinite(ref)]
    out = np.full(values.shape, np.nan, dtype=float)
    if ref.size == 0:
        return out
    finite = np.isfinite(values)
    if ref.size == 1:
        out[finite] = np.where(values[finite] <= ref[0], 0.0, 100.0)
        return out
    percentile_grid = np.linspace(0.0, 100.0, ref.size)
    unique_ref, first = np.unique(ref, return_index=True)
    # For a duplicate plateau use the largest percentile occupied by that
    # value, matching an inclusive ``value <= threshold`` envelope.
    last = np.r_[first[1:] - 1, ref.size - 1]
    unique_percentile = percentile_grid[last]
    out[finite] = np.interp(
        values[finite],
        unique_ref,
        unique_percentile,
        left=0.0,
        right=100.0,
    )
    return out


def build_recovery_structure_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    """Return canonical selected-run scalar/source/mass interpretation fields.

    This helper is the single owner of the derived structural coordinates used
    by the population figure, TSVs, and QC routing.  It never changes canonical
    run selection or recovery state.  Mass consistency is represented only by
    an empirical percentile coordinate relative to the joint-recovery
    population; no percentile is promoted to a pass/fail threshold.
    """
    out: Dict[str, Any] = dict(metrics)
    sample_ids = np.asarray(out.get("sample_ids", []), dtype=np.int64).ravel()
    n = sample_ids.size
    if n == 0:
        return out

    eligible = _vector_or_default(out, "recovery_gt_eligible", n, dtype=bool, default=False)
    state = _vector_or_default(out, "recovery_state_code", n, dtype=int, default=-1)
    topology_assessable = _vector_or_default(
        out, "selected_source_topology_assessable", n, dtype=bool, default=False
    )
    ncomp_gt = _vector_or_default(
        out, "source_connected_component_count_gt", n, dtype=int, default=-1
    )
    ncomp_rec = _vector_or_default(
        out, "selected_source_connected_component_count", n, dtype=int, default=-1
    )
    topology_assessable &= (ncomp_gt >= 0) & (ncomp_rec >= 0)
    relation = np.full(n, -1, dtype=np.int8)
    relation[topology_assessable & (ncomp_rec == ncomp_gt)] = 0
    relation[topology_assessable & (ncomp_rec > ncomp_gt)] = 1
    relation[topology_assessable & (ncomp_rec < ncomp_gt)] = 2

    shape_error = np.abs(_vector_or_default(
        out, "lens_scalar_effective_epl_shape_tensor_error_best", n, dtype=float
    ))
    slope_error = np.abs(_vector_or_default(
        out, "lens_scalar_effective_epl_gamma_prime_error_best", n, dtype=float
    ))
    center_error = _vector_or_default(
        out, "lens_scalar_mass_center_error_over_gt_er_best", n, dtype=float
    )
    epl_mismatch_gt = _vector_or_default(
        out, "lens_scalar_effective_epl_mismatch_gt", n, dtype=float
    )
    epl_mismatch_rec = _vector_or_default(
        out, "lens_scalar_effective_epl_mismatch_best", n, dtype=float
    )
    mass_assessable = (
        eligible
        & np.isfinite(shape_error)
        & np.isfinite(slope_error)
        & np.isfinite(center_error)
        & (center_error >= 0.0)
    )
    er_selected_pass = _vector_or_default(out, "er_selected_pass", n, dtype=bool, default=False)
    source_selected_pass = _vector_or_default(out, "source_r50_selected_pass", n, dtype=bool, default=False)
    scalar_joint_reference = mass_assessable & er_selected_pass & source_selected_pass

    shape_percentile = _empirical_percentile_rank(shape_error, shape_error[scalar_joint_reference])
    slope_percentile = _empirical_percentile_rank(slope_error, slope_error[scalar_joint_reference])
    center_percentile = _empirical_percentile_rank(center_error, center_error[scalar_joint_reference])
    mass_percentile = np.full(n, np.nan, dtype=float)
    if np.any(scalar_joint_reference):
        stacked = np.stack([shape_percentile, slope_percentile, center_percentile], axis=0)
        all_finite = mass_assessable & np.isfinite(stacked).all(axis=0)
        mass_percentile[all_finite] = np.max(stacked[:, all_finite], axis=0)

    out.update({
        "selected_source_component_relation_code": relation,
        "selected_source_component_relation_assessable": topology_assessable,
        "selected_source_topology_agreement": topology_assessable & (relation == 0),
        "selected_source_added_components": topology_assessable & (relation == 1),
        "selected_source_missing_or_merged_components": topology_assessable & (relation == 2),
        "mass_shape_tensor_error_selected": shape_error,
        "mass_abs_gamma_prime_error_selected": slope_error,
        "mass_center_error_over_gt_er_selected": center_error,
        "effective_epl_mismatch_gt_selected": epl_mismatch_gt,
        "effective_epl_mismatch_rec_selected": epl_mismatch_rec,
        "mass_structure_assessable": mass_assessable,
        "mass_structure_scalar_joint_reference_mask": scalar_joint_reference,
        "mass_shape_scalar_joint_reference_percentile": shape_percentile,
        "mass_slope_scalar_joint_reference_percentile": slope_percentile,
        "mass_center_scalar_joint_reference_percentile": center_percentile,
        "mass_structure_scalar_joint_reference_percentile": mass_percentile,
        "recovery_structure_metrics_ready": True,
    })
    return out


def _state_summary_triplet(values, mask):
    arr = np.asarray(values, dtype=float).ravel()
    mask = np.asarray(mask, dtype=bool).ravel()
    if arr.size != mask.size:
        return 0, np.nan, np.nan, np.nan
    arr = arr[mask & np.isfinite(arr)]
    if arr.size == 0:
        return 0, np.nan, np.nan, np.nan
    return int(arr.size), float(np.median(arr)), float(np.percentile(arr, 16)), float(np.percentile(arr, 84))


def _source_relation_counts(metrics: Mapping[str, Any], state_code: int) -> Dict[str, Any]:
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)
    state = _vector_or_default(metrics, "recovery_state_code", n, dtype=int, default=-1)
    assessable = _vector_or_default(
        metrics, "selected_source_component_relation_assessable", n, dtype=bool, default=False
    )
    relation = _vector_or_default(
        metrics, "selected_source_component_relation_code", n, dtype=int, default=-1
    )
    base = eligible & (state == int(state_code))
    use = base & assessable
    denom = int(np.count_nonzero(use))
    counts = {
        label: int(np.count_nonzero(use & (relation == code)))
        for code, label in SOURCE_COMPONENT_RELATION_LABELS.items()
        if code >= 0
    }
    return {
        "systems": int(np.count_nonzero(base)),
        "assessable": denom,
        "counts": counts,
        "fractions": {
            label: (float(count / denom) if denom else np.nan)
            for label, count in counts.items()
        },
    }


def _mass_reference_curve_rows(metrics: Mapping[str, Any]) -> list[Dict[str, Any]]:
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)
    state = _vector_or_default(metrics, "recovery_state_code", n, dtype=int, default=-1)
    mass_assessable = _vector_or_default(metrics, "mass_structure_assessable", n, dtype=bool, default=False)
    topology_assessable = _vector_or_default(
        metrics, "selected_source_component_relation_assessable", n, dtype=bool, default=False
    )
    topology_same = _vector_or_default(
        metrics, "selected_source_topology_agreement", n, dtype=bool, default=False
    )
    mass_percentile = _vector_or_default(
        metrics, "mass_structure_scalar_joint_reference_percentile", n, dtype=float
    )
    shape = _vector_or_default(metrics, "mass_shape_tensor_error_selected", n, dtype=float)
    slope = _vector_or_default(metrics, "mass_abs_gamma_prime_error_selected", n, dtype=float)
    center = _vector_or_default(metrics, "mass_center_error_over_gt_er_selected", n, dtype=float)

    scalar_joint = _vector_or_default(
        metrics, "mass_structure_scalar_joint_reference_mask", n, dtype=bool, default=False
    )
    src_only = eligible & (state == 3) & mass_assessable & np.isfinite(mass_percentile)
    mismatch_common = (
        eligible
        & (state == 4)
        & mass_assessable
        & topology_assessable
        & np.isfinite(mass_percentile)
    )
    shape_ref = shape[scalar_joint & np.isfinite(shape)]
    slope_ref = slope[scalar_joint & np.isfinite(slope)]
    center_ref = center[scalar_joint & np.isfinite(center)]

    rows: list[Dict[str, Any]] = []
    for percentile in MASS_STRUCTURE_REFERENCE_PERCENTILES:
        p = float(percentile)
        src_denom = int(np.count_nonzero(src_only))
        mismatch_denom = int(np.count_nonzero(mismatch_common))
        src_mass = int(np.count_nonzero(src_only & (mass_percentile <= p)))
        mismatch_mass_mask = mismatch_common & (mass_percentile <= p)
        mismatch_mass = int(np.count_nonzero(mismatch_mass_mask))
        mismatch_both = int(np.count_nonzero(mismatch_mass_mask & topology_same))
        rows.append({
            "percentile": p,
            "scalar_joint_reference_n": int(np.count_nonzero(scalar_joint)),
            "shape_tensor_error_threshold": (
                float(np.percentile(shape_ref, p)) if shape_ref.size else np.nan
            ),
            "abs_gamma_prime_error_threshold": (
                float(np.percentile(slope_ref, p)) if slope_ref.size else np.nan
            ),
            "mass_center_error_over_gt_er_threshold": (
                float(np.percentile(center_ref, p)) if center_ref.size else np.nan
            ),
            "r50_only_n_mass_assessable": src_denom,
            "r50_only_mass_within_count": src_mass,
            "r50_only_mass_within_fraction": (
                float(src_mass / src_denom) if src_denom else np.nan
            ),
            "scalar_mismatch_n_common_assessable": mismatch_denom,
            "scalar_mismatch_mass_within_count": mismatch_mass,
            "scalar_mismatch_mass_within_fraction": (
                float(mismatch_mass / mismatch_denom) if mismatch_denom else np.nan
            ),
            "scalar_mismatch_mass_and_source_same_count": mismatch_both,
            "scalar_mismatch_mass_and_source_same_fraction": (
                float(mismatch_both / mismatch_denom) if mismatch_denom else np.nan
            ),
        })
    return rows


def _overflow_integer_values(values, *, min_value: int = -5, max_value: int = 5) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.asarray([], dtype=float)
    clipped = np.clip(np.rint(finite), float(min_value), float(max_value))
    return clipped.astype(float)


def _hist_fraction_weights(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values).ravel()
    if arr.size == 0:
        return np.asarray([], dtype=float)
    return np.full(arr.size, 1.0 / float(arr.size), dtype=float)


def _positive_display_limits(values, *, low_percentile: float = 0.5, high_percentile: float = 99.5):
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr) & (arr > 0.0)]
    if arr.size == 0:
        return None
    lo = float(np.percentile(arr, low_percentile))
    hi = float(np.percentile(arr, high_percentile))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return None
    lo = max(lo, np.finfo(float).tiny)
    if hi <= lo:
        hi = lo * 10.0
    return lo, hi


def _display_range_annotation(x, xlim, y=None, ylim=None) -> str:
    lines = []
    x = np.asarray(x, dtype=float).ravel()
    xfinite = x[np.isfinite(x)]
    if xfinite.size:
        lines.append(
            f"x<[{xlim[0]:.2g},{xlim[1]:.2g}] : {int(np.count_nonzero(xfinite < xlim[0]))}/{int(np.count_nonzero(xfinite > xlim[1]))}"
        )
    if y is not None and ylim is not None:
        y = np.asarray(y, dtype=float).ravel()
        yfinite = y[np.isfinite(y)]
        if yfinite.size:
            lines.append(
                f"y<[{ylim[0]:.2g},{ylim[1]:.2g}] : {int(np.count_nonzero(yfinite < ylim[0]))}/{int(np.count_nonzero(yfinite > ylim[1]))}"
            )
    return "\n".join(lines)


def _plot_binary_fraction_hist(ax, series, *, bins, xlabel: str, title: str, log_x: bool = False):
    drew = False
    for color, (values, label) in zip(RECOVERY_CURVE_COLORS, series):
        arr = np.asarray(values, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        counts, edges = np.histogram(arr, bins=bins, weights=_hist_fraction_weights(arr))
        ax.stairs(counts, edges, fill=True, facecolor=color, edgecolor="none", alpha=.12)
        ax.stairs(counts, edges, linewidth=1.1, color=color, label=f"{label} (N={arr.size})")
        drew = True
    if log_x:
        ax.set_xscale("log")
    set_numeric_x_axis(ax, bounds=(bins[0], bins[-1]))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("fraction within group")
    ax.set_title(title)
    style_axis(ax)
    if drew:
        ax.legend(fontsize=6.3, loc="best", **legend_kwargs())
    else:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)


def _plot_source_quality_distributions(metrics: Mapping[str, Any], out_path: Path):
    """Three source-quality distributions, separated by canonical full recovery."""
    metrics = build_recovery_structure_metrics(metrics)
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    if n == 0:
        return None
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)
    full = eligible & _vector_or_default(metrics, "selected_run_success", n, dtype=bool, default=False)
    failed = eligible & ~full
    assessable = _vector_or_default(
        metrics, "selected_source_component_relation_assessable", n, dtype=bool, default=False
    )
    n_gt = _vector_or_default(metrics, "source_connected_component_count_gt", n, dtype=int, default=-1)
    n_rec = _vector_or_default(metrics, "selected_source_connected_component_count", n, dtype=int, default=-1)
    delta_n = n_rec - n_gt
    delta_f = _vector_or_default(
        metrics, "source_fragmented_significant_flux_fraction_delta_selected", n, dtype=float
    )
    image_error = _vector_or_default(
        metrics, "deflected_source_arc_normalized_l1_error_selected", n, dtype=float
    )
    frag_threshold = float(
        metrics.get("source_fragmentation_delta_failure_threshold", SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD)
    )

    fig, axes = plt.subplots(1, 3, figsize=(SUPPLEMENTARY_WIDTH_IN, 3.8))

    fig.subplots_adjust(left=.08, right=.985, top=.79, bottom=.33, wspace=.34)

    # A: component-count diagnostic only; display tails use overflow bins.
    topology = assessable & (n_gt >= 0) & (n_rec >= 0)
    full_dn = _overflow_integer_values(delta_n[full & topology], min_value=-5, max_value=5)
    fail_dn = _overflow_integer_values(delta_n[failed & topology], min_value=-5, max_value=5)
    _plot_binary_fraction_hist(
        axes[0],
        ((full_dn, "full recovery"), (fail_dn, "canonical failure")),
        bins=np.arange(-5.5, 6.6, 1.0),
        xlabel=r"$\Delta N_{\rm comp}$",
        title="Component difference",
    )
    axes[0].axvline(0.0, color=ZERO_COLOR, linestyle="-", linewidth=1.0)
    axes[0].set_xticks([-5, -2, 0, 2, 5])
    axes[0].set_xticklabels(["≤−5", "−2", "0", "+2", "≥+5"])

    # B: canonical one-sided fragmentation coordinate.
    frag_bins = np.linspace(*FRAGMENTATION_ERROR_BOUNDS, 41)
    _plot_binary_fraction_hist(
        axes[1],
        ((delta_f[full], "full recovery"), (delta_f[failed], "canonical failure")),
        bins=frag_bins,
        xlabel=r"$\Delta f_{\rm frag}$",
        title="Fragmentation error",
    )
    axes[1].axvline(0.0, color=ZERO_COLOR, linestyle="-", linewidth=1.0)
    axes[1].axvline(frag_threshold, color=THRESHOLD_COLOR, linestyle="-.", linewidth=1.1, label=f"Recovery boundary: {frag_threshold:g}")
    set_numeric_x_axis(axes[1], bounds=FRAGMENTATION_ERROR_BOUNDS,
                       ticks=np.linspace(*FRAGMENTATION_ERROR_BOUNDS, 5))
    axes[1].legend(fontsize=6.3, loc="best", **legend_kwargs())

    # C: supplementary measurement-plane source-only fidelity.
    positive = eligible & np.isfinite(image_error) & (image_error > 0.0)
    pos_vals = image_error[positive]
    if pos_vals.size:
        lo = float(np.min(pos_vals))
        hi = float(np.max(pos_vals))
        if hi <= lo:
            hi = lo * 10.0
        l1_bins = np.geomspace(lo, hi, 36)
    else:
        l1_bins = np.geomspace(1.0e-4, 1.0, 36)
    _plot_binary_fraction_hist(
        axes[2],
        ((image_error[full & positive], "full recovery"), (image_error[failed & positive], "canonical failure")),
        bins=l1_bins,
        xlabel="source-only normalized L1",
        title="Source image fidelity",
        log_x=True,
    )
    if pos_vals.size:
        for percentile, linestyle in ((90, ":"), (95, "--"), (99, "-.")):
            threshold = float(np.percentile(pos_vals, percentile))
            axes[2].axvline(threshold, color=PERCENTILE_COLOR, linestyle=linestyle, linewidth=1.0, label=f"P{percentile}={threshold:.2g}")
        axes[2].legend(fontsize=6.3, loc="best", **legend_kwargs())

    populations = ((len(full_dn), len(fail_dn)),
                   (np.count_nonzero(full & np.isfinite(delta_f)), np.count_nonzero(failed & np.isfinite(delta_f))),
                   (np.count_nonzero(full & positive), np.count_nonzero(failed & positive)))
    for i, (ax, (n_full, n_failed)) in enumerate(zip(axes, populations)):
        key = ax.get_legend()
        if key is not None:
            key.remove()
        ax.set_xlabel(ax.get_xlabel()+f"\nN (full / failure): {n_full} / {n_failed}")
        panel_label(ax, chr(97+i))
    handles = [Line2D([], [], color=color, lw=1.1, label=label) for color, label in zip(
        RECOVERY_CURVE_COLORS, ('Full recovery', 'Canonical failure'))]
    handles.append(Line2D([], [], color=THRESHOLD_COLOR, linestyle='-.', label='Recovery boundary'))
    handles.extend(Line2D([], [], color=PERCENTILE_COLOR, linestyle=ls, label=f'P{p}')
                   for p, ls in ((90, ':'), (95, '--'), (99, '-.')))
    legend = paper_legend(fig, handles=handles, loc='lower center', bbox_to_anchor=(.5,.02),
                        ncol=3, fontsize=8, **legend_kwargs())
    finish_paper_figure(fig, title="Source-quality distributions", axes=axes, legend=legend)
    png_path, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return png_path


def _plot_measurement_plane_fidelity(metrics: Mapping[str, Any], out_path: Path):
    """Focused measurement-plane source-signal fidelity diagnostics."""
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    if n == 0:
        return None
    gt_flux = _vector_or_default(metrics, "deflected_source_arc_flux_gt", n, dtype=float)
    rec_flux = _vector_or_default(metrics, "deflected_source_arc_flux_selected", n, dtype=float)
    image_error = _vector_or_default(metrics, "deflected_source_arc_normalized_l1_error_selected", n, dtype=float)
    chi2 = _vector_or_default(metrics, "chi2_norm_selected", n, dtype=float)
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)

    ratio = np.full(n, np.nan, dtype=float)
    ratio_valid = eligible & np.isfinite(gt_flux) & np.isfinite(rec_flux) & (gt_flux > 0.0) & (rec_flux > 0.0)
    ratio[ratio_valid] = rec_flux[ratio_valid] / gt_flux[ratio_valid]
    positive_err = eligible & np.isfinite(image_error) & (image_error > 0.0)

    common = ratio_valid & positive_err
    common_fit = positive_err & np.isfinite(chi2) & (chi2 > 0)
    flux_limits = _positive_display_limits(np.r_[gt_flux[ratio_valid], rec_flux[ratio_valid]])
    ratio_limits = _positive_display_limits(ratio[common])
    chi2_limits = _positive_display_limits(chi2[common_fit])
    image_limits = _positive_display_limits(image_error[common | common_fit])
    specs = (
        (gt_flux[ratio_valid], rec_flux[ratio_valid], flux_limits, flux_limits,
         'Ground truth source arc flux', 'Reconstructed source arc flux', 'Arc-flux recovery'),
        (ratio[common], image_error[common], ratio_limits, image_limits,
         r'$F_{\rm src,rec}/F_{\rm src,GT}$', 'Source-only normalized L1', 'Flux and fidelity'),
        (chi2[common_fit], image_error[common_fit], chi2_limits, image_limits,
         r'Selected $\chi^2/N_{\rm valid}$', '', 'Fit and fidelity'),
    )
    fig = plt.figure(figsize=(SUPPLEMENTARY_WIDTH_IN, 3.6))
    axes, densities = [], []
    width = .22
    height = width*fig.get_figwidth()/fig.get_figheight()
    for i, (x, y, xlim, ylim, xlabel, ylabel, title) in enumerate(specs):
        left = .085+.30*i
        ax = fig.add_axes((left, .36, width, height))
        axes.append(ax)
        style_density(ax)
        if x.size and xlim is not None and ylim is not None:
            density = ax.hexbin(x, y, gridsize=44, mincnt=1, vmin=0, cmap=DENSITY_CMAP,
                                xscale='log', yscale='log', rasterized=True)
            densities.append(density)
            ax.set(xlim=xlim, ylim=ylim)
            style_log_ticks(ax)
            below_x, above_x = np.count_nonzero(x < xlim[0]), np.count_nonzero(x > xlim[1])
            below_y, above_y = np.count_nonzero(y < ylim[0]), np.count_nonzero(y > ylim[1])
            note = f'Outside view (low / high)\nx: {below_x} / {above_x}\ny: {below_y} / {above_y}'
        else:
            ax.text(.5, .5, 'unavailable', color='white', ha='center', transform=ax.transAxes)
            note = 'No evaluable systems'
        ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
        panel_label(ax, chr(97+i))
        fig.text(left+width/2, .20, note, ha='center', va='top', fontsize=8)
    if flux_limits is not None:
        density_line(axes[0], flux_limits, flux_limits)
    if image_limits is not None:
        density_line(axes[1], [1, 1], image_limits)
        axes[2].set_ylim(image_limits)
        axes[2].tick_params(labelleft=False)
    if densities:
        maximum = max(float(density.get_array().max()) for density in densities)
        for density in densities:
            density.set_clim(0, max(1., maximum))
        cax = fig.add_axes((.94, .36, .014, height))
        count_colorbar(fig, densities[0], cax=cax)
    fig.text(.5, .025, 'Display windows: P0.5–P99.5; common count scale and source-fidelity y-range.',
             fontsize=8, ha='center')
    finish_paper_figure(fig, title='Measurement-plane fidelity of the source signal', axes=axes)
    png_path, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return png_path


def _plot_measurement_sensitivity_curve(
    ax,
    x,
    eligible,
    success,
    cleaned_keep,
    *,
    xlabel: str,
    title: str,
    n_bins: int = 12,
    display=None,
):
    x = np.asarray(x if x is not None else [], dtype=float).ravel()
    eligible = np.asarray(eligible, dtype=bool).ravel()
    success = np.asarray(success, dtype=bool).ravel()
    cleaned_keep = np.asarray(cleaned_keep, dtype=bool).ravel()
    if not (x.size == eligible.size == success.size == cleaned_keep.size):
        raise ValueError("measurement-sensitivity curve arrays must have one value per sample")
    good = np.isfinite(x) & eligible
    if np.count_nonzero(good) < 2:
        ax.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("full-recovery fraction")
        ax.set_title(title)
        return
    x_good = x[good]
    edges = (display["edges"] if display is not None else
             np.linspace(float(np.nanmin(x_good)), float(np.nanmax(x_good)), int(n_bins) + 1))
    n_bins = len(edges)-1
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts_all = np.zeros(int(n_bins), dtype=int)
    counts_clean = np.zeros(int(n_bins), dtype=int)
    masks = []
    for i in range(int(n_bins)):
        sel = good & (x >= edges[i]) & ((x < edges[i + 1]) if i < int(n_bins) - 1 else (x <= edges[i + 1]))
        masks.append(sel)
        counts_all[i] = int(np.count_nonzero(sel))
        counts_clean[i] = int(np.count_nonzero(sel & cleaned_keep))
    for color, linestyle, (keep_mask, counts, label) in zip(RECOVERY_CURVE_COLORS, ("-", "--"), (
        (np.ones_like(cleaned_keep, dtype=bool), counts_all, "All evaluable systems"),
        (cleaned_keep, counts_clean, "Excluding worst 5% source-only nL1"),
    )):
        k = np.asarray([np.count_nonzero(sel & success & keep_mask) for sel in masks], dtype=int)
        ok = counts > 0
        point, lo, hi = (np.full(len(counts), np.nan) for _ in range(3))
        if ok.any():
            _, lo[ok], hi[ok] = _wilson_interval(k[ok], counts[ok])
            point[ok] = k[ok]/counts[ok]
        ax.plot(centers, point, marker="o", markersize=TREND_MARKER_SIZE, markeredgewidth=0, linewidth=1.15, color=color, linestyle=linestyle, label=label)
        ax.fill_between(centers, lo, hi, color=color, alpha=0.12)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("full-recovery fraction")
    ax.set_title(title)
    style_axis(ax)
    if display is not None:
        apply_display_axis(ax, display)
    ax2 = ax.twinx()
    draw_system_counts(ax2, counts_all, edges)
    ax.set_zorder(1)
    ax.patch.set_visible(False)
    draw_gt_bin_support(ax, x_good, edges)
    handles, _ = ax.get_legend_handles_labels()
    handles = [h for h in handles if h.get_label() != LOW_SUPPORT_LABEL]
    ax.legend(handles=handles + background_legend_handles([ax]), fontsize=6.5, loc="best", **legend_kwargs())


def _plot_measurement_fidelity_sensitivity(metrics: Mapping[str, Any], out_path: Path):
    """Sensitivity of canonical recovery to the supplementary nL1 review tail."""
    metrics = build_recovery_structure_metrics(metrics)
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    if n == 0:
        return None
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)
    state = _vector_or_default(metrics, "recovery_state_code", n, dtype=int, default=-1)
    success = eligible & _vector_or_default(metrics, "selected_run_success", n, dtype=bool, default=False)
    image_error = _vector_or_default(metrics, "deflected_source_arc_normalized_l1_error_selected", n, dtype=float)
    values = image_error[eligible & np.isfinite(image_error)]
    threshold = float(np.percentile(values, 95.0)) if values.size else np.nan
    review = eligible & np.isfinite(image_error) & np.isfinite(threshold) & (image_error >= threshold)
    cleaned_keep = eligible & ~review

    fig, axes = plt.subplots(2, 2, figsize=(SUPPLEMENTARY_WIDTH_IN, 6.7))

    fig.subplots_adjust(left=.09, right=.90, top=.86, bottom=.18, wspace=.42, hspace=.72)

    codes = list(ALL_RECOVERY_STATE_CODES)
    state_labels = [
        "Full",
        "Scalar +\nfrag. fail",
        "ER rec /\nHLR fail",
        "HLR rec /\nER fail",
        "Scalar\nmismatch",
        "Non-\nevaluable",
    ]
    denom = np.asarray([np.count_nonzero(eligible & (state == code)) for code in codes], dtype=int)
    flagged = np.asarray([np.count_nonzero(eligible & (state == code) & review) for code in codes], dtype=int)
    fractions = np.divide(flagged, denom, out=np.full(len(codes), np.nan, dtype=float), where=denom > 0)
    x = np.arange(len(codes))
    bars = axes[0, 0].bar(x, fractions, width=.56, color=CATEGORY_COLORS, edgecolor="white", linewidth=.45)
    axes[0, 0].set_xticks(x, state_labels, rotation=0, ha="center", fontsize=6.5)
    axes[0, 0].set_ylim(0.0, 1.0)
    axes[0, 0].set_ylabel("fraction of state")
    axes[0, 0].set_title("Source-fidelity review tail")
    style_axis(axes[0, 0])
    for bar, count, total in zip(bars, flagged, denom):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2.0,
            min(0.98, float(bar.get_height()) + 0.025) if np.isfinite(bar.get_height()) else 0.02,
            f"{int(count)}/\n{int(total)}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[0, 0].text(
        0.02,
        0.98,
        ("Threshold unavailable" if not np.isfinite(threshold) else f"P95 nL1 = {threshold:.3g}"),
        transform=axes[0, 0].transAxes,
        va="top",
        fontsize=8,
    )

    _plot_measurement_sensitivity_curve(
        axes[0, 1],
        _vector_or_default(metrics, "er_gt", n, dtype=float),
        eligible,
        success,
        cleaned_keep,
        xlabel=r"Ground truth $\theta_{\rm E}$ [arcsec]",
        title="Einstein radius",
        display=RADIUS_DISPLAY["er"],
    )
    _plot_measurement_sensitivity_curve(
        axes[1, 0],
        _vector_or_default(metrics, "source_r50_gt", n, dtype=float),
        eligible,
        success,
        cleaned_keep,
        xlabel=r"Ground truth source $r_{50}$ [arcsec]",
        title="Source half-light radius",
        display=RADIUS_DISPLAY["hlr"],
    )
    _plot_measurement_sensitivity_curve(
        axes[1, 1],
        _vector_or_default(metrics, "arc_contrast_gt_log10_source_over_lens", n, dtype=float),
        eligible,
        success,
        cleaned_keep,
        xlabel=r"Ground truth log$_{10}(F_{src}/F_{lens})$ in arc",
        title="Arc-region flux contrast",
        display=_arc_flux_contrast_display(metrics),
    )

    unique = {}
    for ax in axes.ravel():
        key = ax.get_legend()
        if key is not None:
            for handle, text in zip(key.legend_handles, key.texts):
                label = text.get_text()
                if label not in (SYSTEM_COUNT_LABEL, LOW_SUPPORT_LABEL):
                    unique.setdefault(label, handle)
            key.remove()
    handles = list(unique.values()) + background_legend_handles(axes.ravel())
    labels = list(unique) + [h.get_label() for h in handles[len(unique):]]
    legend = paper_legend(fig, handles, labels, loc="lower center", bbox_to_anchor=(.5, .025),
                        ncol=3, fontsize=8, **legend_kwargs()) if handles else None
    for i, ax in enumerate(axes.ravel()):
        panel_label(ax, chr(97+i))
    finish_paper_figure(fig, title="Sensitivity to the source-fidelity review tail", axes=axes.ravel(), legend=legend)
    png_path, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return png_path


def _format_tsv_value(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return "nan" if not np.isfinite(value) else f"{float(value):.10g}"
    return str(value)


def _write_rows_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return str(path)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(str(key))
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(fields) + "\n")
        for row in rows:
            handle.write("\t".join(_format_tsv_value(row.get(field, "")) for field in fields) + "\n")
    return str(path)


def _write_recovery_structure_per_system(metrics: Mapping[str, Any], out_path: Path) -> str:
    metrics = build_recovery_structure_metrics(metrics)
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    state = _vector_or_default(metrics, "recovery_state_code", n, dtype=int, default=-1)
    selected = _vector_or_default(metrics, "selected_run_idx", n, dtype=int, default=-1)
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)
    relation = _vector_or_default(metrics, "selected_source_component_relation_code", n, dtype=int, default=-1)

    def v(key, dtype=float, default=np.nan):
        return _vector_or_default(metrics, key, n, dtype=dtype, default=default)

    fields = {
        "recovery_criteria_code": v("recovery_criteria_code_selected", dtype=int, default=-1),
        "er_pass": v("er_selected_pass", dtype=bool, default=False),
        "source_r50_pass": v("source_r50_selected_pass", dtype=bool, default=False),
        "fragmentation_pass": v("source_fragmentation_selected_pass", dtype=bool, default=False),
        "full_recovery": v("selected_run_success", dtype=bool, default=False),
        "er_fractional_error": v("er_fractional_error_selected"),
        "source_r50_log10_ratio": v("source_r50_log10_ratio_selected"),
        "chi2_per_valid": v("chi2_norm_selected"),
        "source_topology_assessable": v("selected_source_component_relation_assessable", dtype=bool, default=False),
        "source_n_comp_gt": v("source_connected_component_count_gt", dtype=int, default=-1),
        "source_n_comp_rec": v("selected_source_connected_component_count", dtype=int, default=-1),
        "source_f_frag_gt": v("source_fragmented_significant_flux_fraction_gt"),
        "source_f_frag_rec": v("selected_source_fragmented_significant_flux_fraction"),
        "source_delta_f_frag": v("source_fragmented_significant_flux_fraction_delta_selected"),
        "mass_structure_assessable": v("mass_structure_assessable", dtype=bool, default=False),
        "mass_shape_tensor_error": v("mass_shape_tensor_error_selected"),
        "mass_abs_gamma_prime_error": v("mass_abs_gamma_prime_error_selected"),
        "mass_center_error_over_gt_er": v("mass_center_error_over_gt_er_selected"),
        "mass_scalar_joint_reference_percentile": v("mass_structure_scalar_joint_reference_percentile"),
        "effective_epl_mismatch_gt": v("lens_scalar_effective_epl_mismatch_gt"),
        "effective_epl_mismatch_rec": v("lens_scalar_effective_epl_mismatch_best"),
        "arc_source_fraction_error": v("arc_source_fraction_error_selected"),
        "deflected_source_arc_flux_gt": v("deflected_source_arc_flux_gt"),
        "deflected_source_arc_flux_rec": v("deflected_source_arc_flux_selected"),
        "deflected_source_arc_flux_fractional_error": v("deflected_source_arc_flux_fractional_error_selected"),
        "deflected_source_arc_normalized_l1_error": v("deflected_source_arc_normalized_l1_error_selected"),
    }
    rows = []
    for i in range(n):
        row: Dict[str, Any] = {
            "sample_id": int(sample_ids[i]),
            "selected_run": int(selected[i]),
            "recovery_state": RECOVERY_STATE_SLUGS.get(int(state[i]), "unknown"),
            "recovery_gt_eligible": bool(eligible[i]),
            "source_component_relation": SOURCE_COMPONENT_RELATION_LABELS.get(int(relation[i]), "unavailable"),
        }
        for key, values in fields.items():
            row[key] = values[i]
        rows.append(row)
    return _write_rows_tsv(out_path, rows)


def _write_source_topology_by_state(metrics: Mapping[str, Any], out_path: Path) -> str:
    metrics = build_recovery_structure_metrics(metrics)
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)
    state = _vector_or_default(metrics, "recovery_state_code", n, dtype=int, default=-1)
    assessable = _vector_or_default(
        metrics, "selected_source_component_relation_assessable", n, dtype=bool, default=False
    )
    relation = _vector_or_default(metrics, "selected_source_component_relation_code", n, dtype=int, default=-1)
    frag_delta = _vector_or_default(
        metrics, "source_fragmented_significant_flux_fraction_delta_selected", n, dtype=float
    )
    rows = []
    for code in ALL_RECOVERY_STATE_CODES:
        base = eligible & (state == code)
        use = base & assessable
        denom = int(np.count_nonzero(use))
        n_delta, median, p16, p84 = _state_summary_triplet(frag_delta, use)
        row: Dict[str, Any] = {
            "recovery_state": RECOVERY_STATE_SLUGS[code],
            "n_systems": int(np.count_nonzero(base)),
            "n_topology_assessable": denom,
            "delta_f_frag_n": n_delta,
            "delta_f_frag_median": median,
            "delta_f_frag_p16": p16,
            "delta_f_frag_p84": p84,
        }
        for rel_code, label in SOURCE_COMPONENT_RELATION_LABELS.items():
            if rel_code < 0:
                continue
            count = int(np.count_nonzero(use & (relation == rel_code)))
            row[f"{label}_count"] = count
            row[f"{label}_fraction"] = float(count / denom) if denom else np.nan
        rows.append(row)
    return _write_rows_tsv(out_path, rows)


def _write_mass_structure_reference_curve(metrics: Mapping[str, Any], out_path: Path) -> str:
    metrics = build_recovery_structure_metrics(metrics)
    return _write_rows_tsv(out_path, _mass_reference_curve_rows(metrics))


def _write_deflected_source_recovery_table(metrics: Mapping[str, Any], out_path: Path) -> str:
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=int).ravel()
    n = sample_ids.size
    eligible = _vector_or_default(metrics, "recovery_gt_eligible", n, dtype=bool, default=False)
    state = _vector_or_default(metrics, "recovery_state_code", n, dtype=int, default=-1)
    flux_error = _vector_or_default(
        metrics, "deflected_source_arc_flux_fractional_error_selected", n, dtype=float
    )
    image_error = _vector_or_default(
        metrics, "deflected_source_arc_normalized_l1_error_selected", n, dtype=float
    )
    rows = []
    for code in ALL_RECOVERY_STATE_CODES:
        base = eligible & (state == code)
        n_flux, flux_med, flux_p16, flux_p84 = _state_summary_triplet(flux_error, base)
        n_image, image_med, image_p16, image_p84 = _state_summary_triplet(image_error, base)
        rows.append({
            "recovery_state": RECOVERY_STATE_SLUGS[code],
            "n_systems": int(np.count_nonzero(base)),
            "arc_flux_fractional_error_n": n_flux,
            "arc_flux_fractional_error_median": flux_med,
            "arc_flux_fractional_error_p16": flux_p16,
            "arc_flux_fractional_error_p84": flux_p84,
            "normalized_l1_image_error_n": n_image,
            "normalized_l1_image_error_median": image_med,
            "normalized_l1_image_error_p16": image_p16,
            "normalized_l1_image_error_p84": image_p84,
        })
    return _write_rows_tsv(out_path, rows)


def _write_recovery_structure_tables(
    metrics: Mapping[str, Any],
    diagnostics_dir: Path,
    *,
    artifact_recorder=None,
) -> Dict[str, str]:
    """Persist structural tables and register each completed file immediately."""
    diagnostics_dir = Path(diagnostics_dir)
    outputs: Dict[str, str] = {}
    writers = (
        ("recovery_structure_per_system", _write_recovery_structure_per_system),
        ("source_topology_by_state", _write_source_topology_by_state),
        ("mass_structure_reference_curve", _write_mass_structure_reference_curve),
        ("deflected_source_recovery", _write_deflected_source_recovery_table),
    )
    for key, writer in writers:
        path = writer(metrics, diagnostics_dir / f"{key}.tsv")
        outputs[key] = path
        if artifact_recorder is not None:
            artifact_recorder(path)
    return outputs




def _write_recovery_per_system_table(metrics: Mapping[str, Any], out_path: Path):
    """Write canonical oracle-selected recovery fields before diagnostics."""
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=np.int64).ravel()
    n = sample_ids.size
    oracle = np.asarray(metrics.get("selected_run_idx", np.full(n, -1)), dtype=np.int64).ravel()
    chi2 = np.asarray(metrics.get("chi2_best_run_idx", np.full(n, -1)), dtype=np.int64).ravel()
    state = np.asarray(metrics.get("recovery_state_code", np.full(n, -1)), dtype=int).ravel()
    if not all(arr.size == n for arr in (oracle, chi2, state)):
        raise ValueError("per-system selector/state arrays must match sample count")

    columns = {
        "recovery_gt_eligible": metrics.get("recovery_gt_eligible"),
        "er_gt": metrics.get("er_gt"),
        "er_selected": metrics.get("er_selected"),
        "er_selected_frac_error": metrics.get("er_fractional_error_selected"),
        "er_selected_pass": metrics.get("er_selected_pass"),
        "lens_light_ratio_gt_log10_prepsf_lens_over_intrinsic_source": metrics.get("lens_light_ratio_gt_log10_prepsf_lens_over_intrinsic_source"),
        "peak_contrast_gt_log10_postpsf_source_over_lens": metrics.get("peak_contrast_gt_log10_postpsf_source_over_lens"),
        "source_r50_gt": metrics.get("source_r50_gt"),
        "source_r50_selected": metrics.get("source_r50_raw_selected"),
        "source_r50_selected_log10_ratio": metrics.get("source_r50_log10_ratio_selected"),
        "source_r50_selected_pass": metrics.get("source_r50_selected_pass"),
        "source_fragmentation_selected_pass": metrics.get("source_fragmentation_selected_pass"),
        "source_fragmentation_delta_failure_threshold": np.full(
            n,
            float(metrics.get("source_fragmentation_delta_failure_threshold", SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD)),
        ),
        "full_recovery": metrics.get("selected_run_success"),
        "recovery_criteria_code": metrics.get("recovery_criteria_code_selected"),
        "chi2_norm_selected": metrics.get("chi2_norm_selected"),
        # Supplementary run-selection audit.
        "chi2_best_recovery_criteria_code": metrics.get("chi2_best_recovery_criteria_code"),
        "oracle_recovery_criteria_code": metrics.get("recovery_criteria_code_selected"),
        "chi2_same_run_as_oracle": metrics.get("chi2_same_run_as_selected"),
        "chi2_recovery_miss": metrics.get("chi2_recovery_miss"),
        "chi2_norm_chi2_best": metrics.get("chi2_norm_chi2_best"),
        # Connected-component count and the remaining source-structure fields
        # are descriptive; Delta f_frag above is a canonical criterion.
        "source_topology_assessable": metrics.get("selected_source_topology_assessable"),
        "source_connected_component_count_gt": metrics.get("source_connected_component_count_gt"),
        "source_connected_component_count_selected": metrics.get("selected_source_connected_component_count"),
        "source_fragmented_significant_flux_fraction_gt": metrics.get("source_fragmented_significant_flux_fraction_gt"),
        "source_fragmented_significant_flux_fraction_selected": metrics.get("selected_source_fragmented_significant_flux_fraction"),
        "source_fragmented_significant_flux_fraction_delta": metrics.get("source_fragmented_significant_flux_fraction_delta_selected"),
        "source_significant_flux_fraction_gt": metrics.get("source_significant_flux_fraction_gt"),
        "source_significant_flux_fraction_selected": metrics.get("selected_source_significant_flux_fraction"),
        "source_largest_significant_component_fraction_gt": metrics.get("source_largest_significant_component_fraction_gt"),
        "source_largest_significant_component_fraction_selected": metrics.get("selected_source_largest_significant_component_fraction"),
        "magnification_gt": metrics.get("effective_fov_magnification_gt"),
        "magnification_selected": metrics.get("effective_fov_magnification_selected"),
        "magnification_selected_log10_ratio": metrics.get("magnification_log10_ratio_selected"),
        "source_mst_like_residual_selected": metrics.get("source_mst_like_residual_selected"),
        "mass_effective_epl_q_error": metrics.get("lens_scalar_effective_epl_q_error_best"),
        "mass_effective_epl_gamma_prime_error": metrics.get("lens_scalar_effective_epl_gamma_prime_error_best"),
        "mass_effective_epl_pa_error_deg": metrics.get("lens_scalar_effective_epl_pa_error_deg_best"),
        "mass_center_error_over_gt_er": metrics.get("lens_scalar_mass_center_error_over_gt_er_best"),
        # Historical astrodendro leaf-count heuristic retained for audit only.
        # It is not a connected-component definition and has no active QC or
        # recovery authority.
        "legacy_astrodendro_source_n_comp_gt": metrics.get("source_n_comp_gt"),
        "legacy_astrodendro_source_n_comp_selected": metrics.get("selected_source_n_comp"),
        "legacy_astrodendro_source_component_mismatch": metrics.get("selected_source_component_mismatch"),
        "legacy_astrodendro_n_component_mismatch_runs": metrics.get("n_component_mismatch_runs"),
    }
    normalized = {}
    for key, value in columns.items():
        if value is None:
            normalized[key] = np.full(n, np.nan)
        else:
            arr = np.asarray(value).ravel()
            if arr.size != n:
                raise ValueError(f"{key} size {arr.size} != sample count {n}")
            normalized[key] = arr
    integer_like = {
        "recovery_gt_eligible", "er_selected_pass", "source_r50_selected_pass", "source_fragmentation_selected_pass", "full_recovery", "recovery_criteria_code",
        "chi2_best_recovery_criteria_code", "oracle_recovery_criteria_code", "chi2_same_run_as_oracle", "chi2_recovery_miss",
        "source_topology_assessable", "source_connected_component_count_gt", "source_connected_component_count_selected",
        "legacy_astrodendro_source_n_comp_gt", "legacy_astrodendro_source_n_comp_selected",
        "legacy_astrodendro_source_component_mismatch", "legacy_astrodendro_n_component_mismatch_runs",
    }
    header = ["sample_id", "oracle_run", "chi2_best_run", "recovery_state", *columns.keys()]
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("\t".join(header) + "\n")
        for i, sid in enumerate(sample_ids):
            row = [str(int(sid)), str(int(oracle[i])), str(int(chi2[i])), RECOVERY_STATE_SLUGS.get(int(state[i]), "unknown")]
            for key in columns:
                value = normalized[key][i]
                row.append("" if not np.isfinite(value) else (str(int(value)) if key in integer_like else f"{float(value):.10g}"))
            handle.write("\t".join(row) + "\n")
    return str(out_path)

def _write_recovery_state_counts_table(metrics: Mapping[str, Any], out_path: Path):
    eligible = np.asarray(metrics.get("recovery_gt_eligible", []), dtype=bool).ravel()
    codes = np.asarray(metrics.get("recovery_state_code", []), dtype=int).ravel()
    if eligible.size != codes.size:
        raise ValueError("recovery_gt_eligible/recovery_state_code size mismatch")
    denom = int(np.count_nonzero(eligible))
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write("state_code\tstate_name\tcount\tfraction_of_recovery_gt_eligible\n")
        for code in ALL_RECOVERY_STATE_CODES:
            count = int(np.count_nonzero(eligible & (codes == code)))
            fraction = float(count / denom) if denom else float("nan")
            handle.write(
                f"{code}\t{RECOVERY_STATE_SLUGS[code]}\t{count}\t"
                f"{'' if not np.isfinite(fraction) else f'{fraction:.10g}'}\n"
            )
    return str(out_path)

def _write_recovery_criteria_counts_table(metrics: Mapping[str, Any], out_path: Path):
    eligible = np.asarray(metrics.get("recovery_gt_eligible", []), dtype=bool).ravel()
    codes = np.asarray(metrics.get("recovery_criteria_code_selected", []), dtype=int).ravel()
    if eligible.size != codes.size:
        raise ValueError("recovery_gt_eligible/recovery_criteria_code_selected size mismatch")
    denom = int(np.count_nonzero(eligible))
    rows = []
    for code in range(8):
        count = int(np.count_nonzero(eligible & (codes == code)))
        rows.append({
            "criteria_code": code,
            "criteria_bits": f"{code:03b}",
            "er_pass": bool(code & 4),
            "source_r50_pass": bool(code & 2),
            "fragmentation_pass": bool(code & 1),
            "count": count,
            "fraction_of_recovery_gt_eligible": (float(count / denom) if denom else np.nan),
        })
    non_evaluable = int(np.count_nonzero(eligible & (codes < 0)))
    rows.append({
        "criteria_code": -1,
        "criteria_bits": "non_evaluable",
        "er_pass": False,
        "source_r50_pass": False,
        "fragmentation_pass": False,
        "count": non_evaluable,
        "fraction_of_recovery_gt_eligible": (float(non_evaluable / denom) if denom else np.nan),
    })
    return _write_rows_tsv(out_path, rows)


def attach_selected_evaluator_psnr(metrics: Mapping[str, Any], results: Mapping[str, Any], *, num_runs: int):
    """Join cached evaluator PSNR to the canonical selected run for each mock system.

    The evaluator's PSNR-best convention is *not* the mock oracle selector.
    """
    selected = np.asarray(metrics["selected_run_idx"], dtype=int).ravel()
    count = selected.size
    if num_runs <= 0 or np.any(selected < 0) or np.any(selected >= num_runs):
        raise ValueError("Invalid mock selected-run indices for evaluator PSNR")
    payload = dict(metrics)
    for target in ("source", "convergence", "lens_light", "measurement"):
        target_metrics = results.get(target)
        if not isinstance(target_metrics, Mapping):
            continue
        values = next((value for key, value in target_metrics.items()
                       if str(key).lower() == "psnr"), None)
        if not isinstance(values, Mapping) or "sample" not in values:
            continue
        per_run = np.asarray(values["sample"], dtype=float)
        if per_run.size != num_runs * count:
            raise ValueError(f"Evaluator {target} PSNR does not match saved run/sample shape")
        per_run = per_run.reshape(num_runs, count)
        payload[f"psnr_{target}_selected"] = per_run[selected, np.arange(count)]
    return payload


def _recovery_category_scalar_rows(metrics: Mapping[str, Any]):
    """Selected-run scalar distributions in the eight canonical recovery categories.

    All three scalar summaries in one row use the same finite, paired cohort.
    Missing supplementary scalars are omitted, never treated as failed recovery.
    """
    ids = np.asarray(metrics.get("sample_ids", []))
    n = ids.size
    eligible = np.asarray(metrics.get("recovery_gt_eligible", np.zeros(n)), dtype=bool).ravel()
    codes = np.asarray(metrics.get("recovery_criteria_code_selected", np.full(n, -1)), dtype=int).ravel()
    if eligible.size != n or codes.size != n:
        raise ValueError("Recovery-category scalar vectors must match sample IDs")

    def vector(key):
        data = metrics.get(key)
        if data is None:
            return None
        arr = np.asarray(data, dtype=float).ravel()
        if arr.size != n:
            raise ValueError(f"Recovery-category statistic {key} has {arr.size} values, expected {n}")
        return arr

    pair_specs = (
        ("einstein_radius", "arcsec", "er_gt", "er_selected", "er_fractional_error_selected"),
        ("source_r50", "arcsec", "source_r50_gt", "source_r50_raw_selected", "source_r50_raw_fractional_error_selected"),
        ("effective_epl_q", "dimensionless", "lens_scalar_effective_epl_q_gt", "lens_scalar_effective_epl_q_best", None),
        ("effective_epl_gamma_prime", "dimensionless", "lens_scalar_effective_epl_gamma_prime_gt", "lens_scalar_effective_epl_gamma_prime_best", None),
        ("effective_epl_pa", "deg", "lens_scalar_effective_epl_pa_image_deg_gt", "lens_scalar_effective_epl_pa_image_deg_best", "lens_scalar_effective_epl_pa_error_deg_best"),
    )
    pa_eligible = metrics.get("lens_scalar_effective_epl_pa_eligible_best")
    if pa_eligible is not None:
        pa_eligible = np.asarray(pa_eligible, dtype=bool).ravel()
        if pa_eligible.size != n:
            raise ValueError("PA eligibility must match mock sample identities")
    rows = []
    for code in range(8):
        category = eligible & (codes == code)
        count = int(category.sum())
        for name, units, gt_key, rec_key, error_key in pair_specs:
            gt, rec = vector(gt_key), vector(rec_key)
            if gt is None or rec is None:
                continue
            delta = vector(error_key) if error_key is not None else rec - gt
            if delta is None:
                continue
            valid = category & np.isfinite(gt) & np.isfinite(rec) & np.isfinite(delta)
            if name == "effective_epl_pa":
                if pa_eligible is None:
                    continue
                valid &= pa_eligible
            row = dict(criteria_code=code, criteria_bits=f"{code:03b}",
                       er_pass=bool(code & 4), source_r50_pass=bool(code & 2),
                       fragmentation_pass=bool(code & 1),
                       category_n=count, parameter=name, units=units,
                       deviation_units="fraction" if name in ("einstein_radius", "source_r50") else units,
                       paired_n=int(valid.sum()))
            for label, values in (("gt", gt), ("reconstruction", rec), ("deviation", delta)):
                stats = _safe_stats(values[valid])
                for field in ("p16", "p50", "p84"):
                    row[f"{label}_{field}"] = stats[field]
            rows.append(row)
        for target in ("source", "convergence", "lens_light", "measurement"):
            values = vector(f"psnr_{target}_selected")
            if values is None:
                continue
            stats = _safe_stats(values[category])
            row = dict(criteria_code=code, criteria_bits=f"{code:03b}",
                       er_pass=bool(code & 4), source_r50_pass=bool(code & 2),
                       fragmentation_pass=bool(code & 1),
                       category_n=count, parameter=f"psnr_{target}", units="dB",
                       deviation_units="not_applicable", paired_n=stats["n"])
            for label in ("gt", "reconstruction", "deviation"):
                for field in ("p16", "p50", "p84"):
                    row[f"{label}_{field}"] = stats[field] if label == "reconstruction" else None
            rows.append(row)
    return rows



def _manuscript_recovery_absolute_error_rows(metrics: Mapping[str, Any]):
    """Seven PSNR-table groups, with percentiles of individual absolute errors.

    This is an aggregate view of the retained eight exact recovery codes.
    The rows intentionally overlap; membership is always evaluated on the
    canonical selected reconstruction, never on a second run selector.
    """
    ids = np.asarray(metrics.get("sample_ids", [])).ravel()
    n = ids.size
    codes = np.asarray(metrics.get("recovery_criteria_code_selected", np.full(n, -1)), dtype=int).ravel()
    eligible = np.asarray(metrics.get("recovery_gt_eligible", np.zeros(n)), dtype=bool).ravel()
    if codes.size != n or eligible.size != n or np.any((codes < -1) | (codes > 7)):
        raise ValueError("Manuscript category codes/eligibility must match samples")
    # These definitions mirror the manuscript PSNR category rows, not the
    # eight disjoint exact-code diagnostics.  Non-evaluable GT-eligible samples
    # remain in 'all'/'not_full' but never masquerade as an exact 000 code.
    categories = (
        ("all_selected", "All selected", eligible),
        ("full_recovery", "Full recovery", eligible & (codes == 7)),
        ("not_fully_recovered", "Not fully recovered", eligible & (codes != 7)),
        ("both_scalars_fragmentation_fail", "Both scalars; fragmentation fails", eligible & (codes == 6)),
        ("einstein_radius_only", "Einstein radius only", eligible & np.isin(codes, (4, 5))),
        ("source_size_only", "Source size only", eligible & np.isin(codes, (2, 3))),
        ("neither_scalar", "Neither scalar", eligible & np.isin(codes, (0, 1))),
    )
    pairs = (
        ("einstein_radius", "er_gt", "er_selected"),
        ("source_r50", "source_r50_gt", "source_r50_raw_selected"),
    )
    rows = []
    for slug, label, category in categories:
        for parameter, gt_key, rec_key in pairs:
            gt = metrics.get(gt_key)
            rec = metrics.get(rec_key)
            if gt is None or rec is None:
                raise ValueError(f"Missing selected-run scalar values for {parameter}: {gt_key}/{rec_key}")
            gt = np.asarray(gt, dtype=float).ravel()
            rec = np.asarray(rec, dtype=float).ravel()
            if gt.size != n or rec.size != n:
                raise ValueError(f"Selected scalar shapes differ from sample identities: {parameter}")
            valid = category & np.isfinite(gt) & (gt > 0) & np.isfinite(rec)
            errors = 100.0 * np.abs((rec[valid] - gt[valid]) / gt[valid])
            percentiles = np.percentile(errors, (16, 50, 84)) if errors.size else [None]*3
            rows.append(dict(grouping="seven_manuscript", category=slug,
                category_label=label, parameter=parameter, statistic="absolute_fractional_error",
                units="percent", category_n=int(np.count_nonzero(category)),
                paired_n=int(errors.size),
                absolute_fractional_error_p16=None if not errors.size else float(percentiles[0]),
                absolute_fractional_error_p50=None if not errors.size else float(percentiles[1]),
                absolute_fractional_error_p84=None if not errors.size else float(percentiles[2])))
    return rows

def _recovery_attempt_distribution(metrics: Mapping[str, Any], count_key: str, eligible_key: str):
    counts = metrics.get(count_key)
    eligible = metrics.get(eligible_key)
    num_runs = int(metrics.get("num_runs", 0))
    if counts is None or eligible is None or num_runs <= 0:
        return None
    counts = np.asarray(counts, dtype=int).ravel()
    eligible = np.asarray(eligible, dtype=bool).ravel()
    if counts.size != eligible.size:
        raise ValueError(f"{count_key}/{eligible_key} size mismatch")
    use = eligible & (counts >= 0) & (counts <= num_runs)
    denom = int(np.count_nonzero(use))
    if denom == 0:
        return {"eligible_systems": 0, "counts": {}, "fractions": {}}
    raw = {str(k): int(np.count_nonzero(use & (counts == k))) for k in range(num_runs + 1)}
    frac = {key: float(value / denom) for key, value in raw.items()}
    return {"eligible_systems": denom, "counts": raw, "fractions": frac}


def _build_summary(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    _recovery_column_specifications(metrics)  # Do not relabel saved log-HLR classifications.
    sample_ids = np.asarray(metrics.get("sample_ids", []), dtype=np.int64).ravel()
    n = sample_ids.size

    def bm(name):
        value = metrics.get(name)
        return np.zeros(n, dtype=bool) if value is None else np.asarray(value, dtype=bool).ravel()

    base = bm("base_gt_eligible")
    eligible = bm("recovery_gt_eligible")
    full = bm("selected_run_success")
    er_pass = bm("er_selected_pass")
    r50_pass = bm("source_r50_selected_pass")
    frag_pass = bm("source_fragmentation_selected_pass")
    state = np.asarray(metrics.get("recovery_state_code", np.full(n, -1)), dtype=int).ravel()
    chi2_miss = bm("chi2_recovery_miss")
    same_run = bm("chi2_same_run_as_selected")
    if not all(arr.size == n for arr in (base, eligible, full, er_pass, r50_pass, frag_pass, state, chi2_miss, same_run)):
        raise ValueError("summary population arrays must match sample count")

    denom = int(np.count_nonzero(eligible))
    state_counts = {
        RECOVERY_STATE_SLUGS[c]: int(np.count_nonzero(eligible & (state == c)))
        for c in ALL_RECOVERY_STATE_CODES
    }
    scalar_joint = eligible & er_pass & r50_pass
    summary = {
        "scalar_measurement_version": metrics.get("scalar_measurement_version"),
        "systems": int(n),
        "runs_per_system": int(metrics.get("num_runs", 0)),
        "run_selection_policy": str(metrics.get("run_selection_policy", CANONICAL_RUN_SELECTION_POLICY)),
        "definitions": {
            "run_selection": (
                "mock-only best-of-N lexicographic priority ER -> source R50 -> fragmentation; "
                "minimum chi2/N_valid breaks ties within the highest available 3-bit criteria code"
            ),
            "er_recovery_pass": f"abs((R_E_rec-R_E_GT)/R_E_GT) <= {float(metrics.get('er_recovery_abs_frac_threshold', ER_RECOVERY_ABS_FRAC_THRESHOLD)):.3g}",
            "source_r50_recovery_pass": f"abs((R50_rec-R50_GT)/R50_GT) <= {float(metrics.get('source_r50_recovery_abs_frac_threshold', SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD)):.3g}",
            "fragmentation_recovery_pass": (
                "Delta f_frag = f_frag_rec-f_frag_GT < "
                f"{float(metrics.get('source_fragmentation_delta_failure_threshold', SOURCE_FRAGMENTATION_DELTA_FAILURE_THRESHOLD)):.3g}"
            ),
            "full_recovery": "ER AND source-R50 AND fragmentation recovery on the same selected run",
            "lens_light_ratio": "log10(clean post-PSF lensed-source peak / foreground peak) in the measurement plane; unavailable without saved components or this metric",
            "historical_prepsf_ratio_audit": "log10(pre-PSF foreground peak / intrinsic-source peak), retained as a separate audit field",
            "supplementary": (
                "component count, normalized deflected-source L1, magnification, mass structure, and decomposition diagnostics "
                "do not alter canonical recovery state"
            ),
        },
        "populations": {
            "base_gt_eligible": int(np.count_nonzero(base)),
            "recovery_gt_eligible": denom,
            "full_recovery": int(np.count_nonzero(eligible & full)),
            "full_recovery_fraction": (float(np.count_nonzero(eligible & full) / denom) if denom else None),
            "scalar_joint_recovery": int(np.count_nonzero(scalar_joint)),
            "scalar_joint_recovery_fraction": (float(np.count_nonzero(scalar_joint) / denom) if denom else None),
            "er_recovered": int(np.count_nonzero(eligible & er_pass)),
            "er_recovered_fraction": (float(np.count_nonzero(eligible & er_pass) / denom) if denom else None),
            "source_r50_recovered": int(np.count_nonzero(eligible & r50_pass)),
            "source_r50_recovered_fraction": (float(np.count_nonzero(eligible & r50_pass) / denom) if denom else None),
            "fragmentation_recovered": int(np.count_nonzero(eligible & frag_pass)),
            "fragmentation_recovered_fraction": (float(np.count_nonzero(eligible & frag_pass) / denom) if denom else None),
            "at_least_one_scalar_recovered": int(np.count_nonzero(eligible & (er_pass | r50_pass))),
            "at_least_one_scalar_recovered_fraction": (float(np.count_nonzero(eligible & (er_pass | r50_pass)) / denom) if denom else None),
        },
        "recovery_states": {
            "counts": state_counts,
            "fractions_of_recovery_gt_eligible": {
                k: (float(v / denom) if denom else None) for k, v in state_counts.items()
            },
        },
        "selection_audit": {
            "gt_eligible": denom,
            "chi2_same_run_as_oracle": int(np.count_nonzero(eligible & same_run)),
            "chi2_different_run": int(np.count_nonzero(eligible & ~same_run)),
            "chi2_recovery_miss": int(np.count_nonzero(eligible & chi2_miss)),
            "chi2_full_recovery": int(np.count_nonzero(eligible & bm("selected_success_chi2"))),
            "oracle_full_recovery": int(np.count_nonzero(eligible & full)),
        },
        "repeated_run_recovery": {
            "einstein_radius": _recovery_attempt_distribution(metrics, "n_er_recovery_pass", "er_gt_eligible"),
            "source_r50": _recovery_attempt_distribution(metrics, "n_source_r50_recovery_pass", "source_r50_gt_eligible"),
            "fragmentation": _recovery_attempt_distribution(metrics, "n_source_fragmentation_recovery_pass", "source_fragmentation_gt_eligible"),
            "full": _recovery_attempt_distribution(metrics, "n_recovery_pass", "recovery_gt_eligible"),
        },
    }

    specs = {
        "einstein_radius_fractional_error": (metrics.get("er_fractional_error_selected"), metrics.get("er_selected_evaluable")),
        "source_r50_log10_ratio": (metrics.get("source_r50_log10_ratio_selected"), metrics.get("source_r50_selected_evaluable")),
        "source_r50_fractional_error": (metrics.get("source_r50_raw_fractional_error_selected"), metrics.get("source_r50_selected_evaluable")),
        "source_fragmentation_delta": (metrics.get("source_fragmented_significant_flux_fraction_delta_selected"), metrics.get("source_fragmentation_selected_evaluable")),
        "magnification_log10_ratio_supplementary": (metrics.get("magnification_log10_ratio_selected"), metrics.get("magnification_selected_evaluable")),
        "lens_r50_fractional_error_supplementary": (metrics.get("lens_r50_fractional_error_selected"), metrics.get("lens_r50_selected_evaluable")),
    }
    summary["accuracy_all_evaluable_selected"] = {
        key: _signed_and_absolute_stats(values, mask=mask) for key, (values, mask) in specs.items()
    }
    summary["recovery_category_scalar_statistics"] = {
        "definition": ("Eight exact selected-run recovery codes on the GT-evaluable cohort. "
                       "Scalar GT/reconstruction/deviation percentiles share finite paired samples; "
                       "ER and source-HLR deviations are signed fractional errors; "
                       "PA requires existing GT-q<0.85 eligibility and uses the saved signed axial difference. "
                       "PSNR uses evaluator-selected-run values (dB) where available; its percentiles "
                       "describe the distribution over systems, not uncertainty on a mean."),
        "rows": _recovery_category_scalar_rows(metrics),
        "manuscript_group_definition": ("Seven manuscript PSNR-table groups, with overlapping aggregate categories "
            "of the existing recovery codes. Percentiles use individual selected-run "
            "100*abs((reconstructed-GT)/GT), in percent, only for positive finite GT and finite "
            "reconstructions; no subgroup percentile aggregation."),
        "manuscript_rows": _manuscript_recovery_absolute_error_rows(metrics),
    }
    if metrics.get("mass_scalar_version") is not None:
        summary["mass_scalar_version"] = str(metrics["mass_scalar_version"])
    summary["lens_light_ratio_reporting"] = {
        "domain": "post_psf_measurement_source_over_foreground_peaks",
        "available_systems": int(np.isfinite(_vector_or_default(metrics, "peak_contrast_gt_log10_postpsf_source_over_lens", n, dtype=float)).sum()),
        "population_draw_domain": "psf_convolved_measurement",
        "historical_prepsf_ratio_retained_as_audit_only": True}
    summary["accuracy_conditional_on_full_recovery"] = {
        key: _signed_and_absolute_stats(
            values,
            mask=(np.asarray(mask, dtype=bool).ravel() & full) if mask is not None else None,
        )
        for key, (values, mask) in specs.items()
    }

    n_full = np.asarray(metrics.get("n_recovery_pass", np.full(n, -1)), dtype=int).ravel()
    unstable = (
        eligible & (n_full > 0) & (n_full < int(metrics.get("num_runs", 0)))
        if int(metrics.get("num_runs", 0)) > 1 else np.zeros(n, dtype=bool)
    )
    topo_assessable = bm("selected_source_topology_assessable")
    summary["secondary_qc"] = {
        "source_topology_assessable": int(np.count_nonzero(eligible & topo_assessable)),
        "stochastic_instability": int(np.count_nonzero(unstable)),
        "chi2_recovery_miss": int(np.count_nonzero(eligible & chi2_miss)),
        "note": (
            "Delta f_frag is canonical; component count, normalized deflected-source L1, "
            "mass structure, magnification, and decomposition remain supplementary"
        ),
    }
    frag_delta = metrics.get("source_fragmented_significant_flux_fraction_delta_selected")
    summary["source_topology_by_recovery_state"] = {
        RECOVERY_STATE_SLUGS[code]: _masked_stats(frag_delta, mask=(eligible & (state == code)))
        for code in ALL_RECOVERY_STATE_CODES
    }
    summary["image_plane_fit"] = {
        "normalized_chi2_selected": _masked_stats(metrics.get("chi2_norm_selected"), mask=base),
        "normalized_chi2_chi2_best": _masked_stats(metrics.get("chi2_norm_chi2_best"), mask=base),
        "residual_gt3sigma_fraction_selected": _masked_stats(metrics.get("residual_gt3sigma_fraction_selected"), mask=base),
        "arc_source_fraction_error_selected": _masked_stats(metrics.get("arc_source_fraction_error_selected"), mask=base),
    }
    summary["stochastic_repeatability"] = {
        "einstein_radius_relative_std": _masked_stats(metrics.get("er_run_relative_std"), mask=metrics.get("er_gt_eligible")),
        "source_r50_relative_std": _masked_stats(metrics.get("source_r50_run_relative_std"), mask=metrics.get("source_r50_gt_eligible")),
        "magnification_relative_std_supplementary": _masked_stats(metrics.get("magnification_run_relative_std"), mask=metrics.get("magnification_gt_eligible")),
        "lens_r50_relative_std_supplementary": _masked_stats(metrics.get("lens_r50_run_relative_std"), mask=metrics.get("lens_r50_gt_eligible")),
    }
    legacy_el = bm("legacy_20260923_recovery_gt_eligible")
    legacy_s = bm("legacy_20260923_selected_success_chi2")
    legacy_n = int(np.count_nonzero(legacy_el))
    legacy_success = int(np.count_nonzero(legacy_el & legacy_s))
    summary["legacy_20260923_comparison"] = {
        "gt_eligible": legacy_n,
        "success_chi2": legacy_success,
        "success_fraction": float(legacy_success / legacy_n) if legacy_n else None,
    }
    return summary


def _format_stat_triplet(stats: Mapping[str, Any], *, scale: float = 1.0, suffix: str = "") -> str:
    if not stats or stats.get("p50") is None:
        return "unavailable"
    return (
        f"{scale * float(stats['p50']):.3g} "
        f"[{scale * float(stats['p16']):.3g}, {scale * float(stats['p84']):.3g}]{suffix} "
        f"(N={int(stats.get('n', 0))})"
    )


def _write_summary_text(summary: Mapping[str, Any], out_path: Path, *, title: str):
    lines = [title, "=" * len(title), ""]
    lines += [
        f"Materialized systems: {summary.get('systems', 0)}",
        f"Runs/system: {summary.get('runs_per_system', 0)}",
        f"Canonical run selector: {summary.get('run_selection_policy', CANONICAL_RUN_SELECTION_POLICY)}",
        "Selection interpretation: mock-only best-of-N recovery; minimum-chi2 selection is supplementary audit only.",
    ]
    coverage = summary.get("evaluation_coverage", {}) or {}
    if coverage.get("label"):
        lines.insert(1, coverage["label"])
    pop = summary.get("populations", {}) or {}
    denom = int(pop.get("recovery_gt_eligible", 0))
    frac = pop.get("full_recovery_fraction")
    lines += ["", "Canonical ER + source-R50 + fragmentation recovery", f"  GT eligible: {denom}"]
    lines.append(
        "  Full recovery: unavailable" if frac is None else
        f"  Full recovery: {pop.get('full_recovery', 0)}/{denom} ({100 * float(frac):.1f}%)"
    )
    for key, label in (
        ("scalar_joint_recovery_fraction", "ER + HLR"),
        ("er_recovered_fraction", "ER"),
        ("source_r50_recovered_fraction", "Source R50 recovered"),
        ("fragmentation_recovered_fraction", "Fragmentation recovered"),
        ("at_least_one_scalar_recovered_fraction", "At least one scalar recovered"),
    ):
        value = pop.get(key)
        count_key = key.removesuffix("_fraction")
        lines.append(
            f"  {label}: unavailable" if value is None else
            f"  {label}: {pop.get(count_key, 0)}/{denom} ({100 * float(value):.1f}%)"
        )
    defs = summary.get("definitions", {}) or {}
    lines += [
        "", "Canonical definitions",
        f"  Run selection: {defs.get('run_selection', '')}",
        f"  ER: {defs.get('er_recovery_pass', '')}",
        f"  Source size: {defs.get('source_r50_recovery_pass', '')}",
        f"  Fragmentation: {defs.get('fragmentation_recovery_pass', '')}",
        f"  Full recovery: {defs.get('full_recovery', '')}",
        f"  Supplementary QC: {defs.get('supplementary', '')}",
        "", "Selected-run recovery states",
    ]
    rc = (summary.get("recovery_states") or {}).get("counts", {}) or {}
    for code in ALL_RECOVERY_STATE_CODES:
        lines.append(f"  {RECOVERY_STATE_LABELS[code]}: {rc.get(RECOVERY_STATE_SLUGS[code], 0)}")
    topo = summary.get("source_topology_by_recovery_state", {}) or {}
    secondary = summary.get("secondary_qc", {}) or {}
    lines += [
        "", "Source fragmentation and topology",
        f"  Assessable selected sources: {secondary.get('source_topology_assessable', 0)}/{denom}",
        "  Delta f_frag is canonical; connected-component count remains descriptive only.",
    ]
    for code in ALL_RECOVERY_STATE_CODES:
        stats = topo.get(RECOVERY_STATE_SLUGS[code], {}) or {}
        lines.append(
            f"  {RECOVERY_STATE_LABELS[code]} delta f_frag: "
            f"{_format_stat_triplet(stats)}"
        )

    selection = summary.get("selection_audit", {}) or {}
    lines += [
        "", "Minimum-chi2 selection audit (supplementary)",
        f"  same run as oracle: {selection.get('chi2_same_run_as_oracle', 0)}/{selection.get('gt_eligible', 0)}",
        f"  different run: {selection.get('chi2_different_run', 0)}/{selection.get('gt_eligible', 0)}",
        f"  chi2 selected lower recovery tier: {selection.get('chi2_recovery_miss', 0)}",
        f"  chi2 full recovery: {selection.get('chi2_full_recovery', 0)}/{selection.get('gt_eligible', 0)}",
        f"  oracle full recovery: {selection.get('oracle_full_recovery', 0)}/{selection.get('gt_eligible', 0)}",
    ]
    for section, heading in (
        ("accuracy_all_evaluable_selected", "All-evaluable oracle-selected accuracy"),
        ("accuracy_conditional_on_full_recovery", "Conditional-on-full-recovery accuracy"),
    ):
        lines += ["", heading]
        payload = summary.get(section, {}) or {}
        for key, label, scale, suffix in (
            ("einstein_radius_fractional_error", "  Einstein radius", 100.0, "%"),
            ("source_r50_log10_ratio", "  Source R50 log10 ratio", 1.0, " dex"),
            ("source_fragmentation_delta", "  Source fragmentation delta", 100.0, " percentage points"),
            ("magnification_log10_ratio_supplementary", "  Magnification log10 ratio (supplementary)", 1.0, " dex"),
            ("lens_r50_fractional_error_supplementary", "  Lens-light R50 (supplementary)", 100.0, "%"),
        ):
            item = payload.get(key, {}) or {}
            lines.append(f"{label} signed: {_format_stat_triplet(item.get('signed', {}), scale=scale, suffix=suffix)}")
            lines.append(f"{label} absolute: {_format_stat_triplet(item.get('absolute', {}), scale=scale, suffix=suffix)}")
    fit = summary.get("image_plane_fit", {}) or {}
    lines += [
        "", "Image-plane fit",
        f"  Selected chi2/Nvalid: {_format_stat_triplet(fit.get('normalized_chi2_selected', {}))}",
        f"  Minimum-chi2 chi2/Nvalid: {_format_stat_triplet(fit.get('normalized_chi2_chi2_best', {}))}",
        f"  Selected >3sigma residual fraction: {_format_stat_triplet(fit.get('residual_gt3sigma_fraction_selected', {}))}",
        f"  Selected arc source-fraction error: {_format_stat_triplet(fit.get('arc_source_fraction_error_selected', {}))}",
    ]
    lines += [
        "", "Secondary QC",
        f"  Stochastic instability: {secondary.get('stochastic_instability', 0)}",
        f"  Chi2 recovery miss: {secondary.get('chi2_recovery_miss', 0)}",
        f"  Note: {secondary.get('note', '')}",
    ]
    legacy = summary.get("legacy_20260923_comparison", {}) or {}
    if legacy.get("gt_eligible"):
        lines += [
            "", "Legacy 2026-09-23 comparison",
            f"  chi2-selected legacy success: {legacy.get('success_chi2', 0)}/{legacy.get('gt_eligible', 0)} "
            f"({100.0 * float(legacy.get('success_fraction', 0.0)):.1f}%)",
        ]
    reliability = summary.get('repeated_run_reliability')
    if reliability is not None:
        lines += ['', 'Repeated-run reliability (separate assessment cohort)',
                  f"  Fully assessable: {reliability['fully_assessable_systems']}/{reliability['gt_eligible_systems']}",
                  f"  Partially assessable: {reliability['partially_assessable_systems']}",
                  f"  No assessable runs: {reliability['no_assessable_runs']}",
                  '  Metric assessment exclusions are not unpublished inference runs.']
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _save_metrics_npz(metrics: Mapping[str, Any], out_path: Path):
    payload = {}
    for key, value in metrics.items():
        if value is None:
            continue
        if isinstance(value, (str, bytes, dict)):
            continue
        try:
            arr = np.asarray(value)
        except Exception:
            continue
        if arr.dtype == object:
            continue
        payload[key] = arr
    np.savez_compressed(out_path, **payload)


@report_style
def save_mock_evaluation_report(
    *,
    out_root,
    metrics: Mapping[str, Any],
    report_prefix: str,
    large_population: Optional[bool] = None,
    large_population_threshold: int = DEFAULT_LARGE_POPULATION_THRESHOLD,
    artifact_recorder=None,
    evaluation_coverage=None,
) -> Dict[str, Any]:
    """Write the canonical mock best-of-N ER+source-R50 report.

    Canonical run selection and recovery semantics are computed upstream in
    :func:`compute_mock_evaluation_metrics`.  This renderer only presents those
    authoritative arrays.  Image fit, continuous source topology, mass
    structure, finite-FOV magnification, and decomposition remain supplementary
    diagnostics and never change the selected run or recovery state.
    """
    _recovery_column_specifications(metrics)  # Reject obsolete recovery criteria before writing.
    metrics = build_recovery_structure_metrics(metrics)
    out_root = Path(out_root)
    def record(value):
        if artifact_recorder is not None and value is not None:
            artifact_recorder(value)

    report_dir = out_root / "report"
    panels_dir = report_dir / "panels"
    recovery_panels_dir = panels_dir / "recovery"
    robustness_panels_dir = panels_dir / "robustness"
    supplementary_dir = out_root / "supplementary"
    source_quality_dir = supplementary_dir / "source_quality"
    fidelity_dir = supplementary_dir / "fidelity"
    difficulty_dir = supplementary_dir / "difficulty"
    source_degeneracy_dir = supplementary_dir / "source_degeneracy"
    diagnostics_dir = out_root / "diagnostics"
    for path in (
        report_dir, recovery_panels_dir, robustness_panels_dir,
        source_quality_dir, fidelity_dir, difficulty_dir, source_degeneracy_dir,
        diagnostics_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)

    B = len(np.asarray(metrics.get("sample_ids", [])))
    if large_population is None:
        large_population = B >= int(large_population_threshold)
    prefix = str(report_prefix)
    has_recovery = metrics.get("recovery_gt_eligible") is not None and metrics.get("recovery_state_code") is not None

    recovery_count_result = _save_recovery_count_distributions(metrics, difficulty_dir / f"{prefix}_recovery_count_distributions.png")
    recovery_cdf_result = _save_recovery_count_cdf(metrics, difficulty_dir / f"{prefix}_recovery_count_cdf.png")
    reliability_result = _save_recovery_reliability(metrics, report_dir / f"{prefix}_recovery_reliability.png")
    record(reliability_result)
    error_tails_result = _save_signed_error_distributions(metrics, difficulty_dir / "signed_error_tails.png", full_range=True)
    record(error_tails_result)
    signed_errors_result = _save_signed_error_distributions(metrics, report_dir / f"{prefix}_signed_error_distributions.png")
    fragmentation_comparison_result = _save_fragmentation_comparison(metrics, source_quality_dir / "fragmentation_gt_reconstruction_distribution.png")
    for artifact in (recovery_count_result, recovery_cdf_result, signed_errors_result, fragmentation_comparison_result):
        record(artifact)

    recovery_overview_result = None
    recovery_density_only_result = None
    recovery_panel_paths: Dict[str, str] = {}
    if large_population:
        recovery_overview_result = _save_recovery_overview(
            metrics, report_dir / f"{prefix}_recovery_overview.png"
        )
        record(recovery_overview_result)
        recovery_density_only_result = _save_recovery_overview(
            metrics, report_dir / f"{prefix}_recovery_overview_density_only.png", show_error_row=False)
        record(recovery_density_only_result)
        specs = _recovery_column_specifications(metrics)
        for spec in specs:
            result = _save_recovery_column(
                spec, recovery_panels_dir / f"{spec['name']}.png"
            )
            recovery_panel_paths[str(spec["name"])] = result
            record(result)

    if has_recovery:
        supplementary_specs = [
            ("stochastic_repeatability", lambda ax: plot_repeatability_axis(ax, metrics)),
            ("selected_recovery_state", lambda ax: plot_recovery_state_axis(ax, metrics)),
            ("recovery_vs_arc_contrast", lambda ax: plot_recovery_difficulty_axis(
                ax, metrics.get("arc_contrast_gt_log10_source_over_lens"), metrics,
                xlabel=r"Ground truth $\log_{10}(F_{\rm src}/F_{\rm lens})$ in arcs", title="Arc-region flux contrast",
                display=_arc_flux_contrast_display(metrics))),
        ]
        panel_specs = [
            ("recovery_vs_source_r50", lambda ax: plot_recovery_difficulty_axis(
                ax, metrics.get("source_r50_gt"), metrics,
                xlabel=r"Ground truth $r_{50}$ [arcsec]", title="Source half-light radius", display=RADIUS_DISPLAY["hlr"])),
            ("recovery_vs_er", lambda ax: plot_recovery_difficulty_axis(
                ax, metrics.get("er_gt"), metrics,
                xlabel=r"Ground truth $\theta_{\rm E}$ [arcsec]", title="Einstein radius", display=RADIUS_DISPLAY["er"])),
            ("recovery_vs_lens_light_ratio", lambda ax: plot_recovery_difficulty_axis(
                ax, metrics.get("peak_contrast_gt_log10_postpsf_source_over_lens"), metrics,
                xlabel=r"Ground truth $\log_{10}(P_{\rm src}/P_{\rm lens})$", title="Source/lens peak contrast", display=RADIUS_DISPLAY["contrast"])),
        ]
        supplementary_panel_paths = {}
        for name, plotter in supplementary_specs:
            path = _save_standalone_panel(plotter, difficulty_dir / f"{name}.png",
                figsize=(SUPPLEMENTARY_WIDTH_IN, 3.8) if name in {"selected_recovery_state", "recovery_attempts"} else (SUPPLEMENTARY_COLUMN_WIDTH_IN, 3.6))
            supplementary_panel_paths[name] = path
            record(path)
    else:
        supplementary_panel_paths = {}
        panel_specs = [
            (
                "er_recovery",
                lambda ax: plot_recovery_axis(
                    ax, metrics.get("er_gt"), metrics.get("er_selected"),
                    mask=metrics.get("er_selected_evaluable"),
                    xlabel=r"Ground truth $\theta_{\rm E}$ [arcsec]", ylabel=r"Reconstructed $\theta_{\rm E}$ [arcsec]",
                    title="Einstein-radius recovery", large_threshold=large_population_threshold,
                ),
            ),
            (
                "source_r50_recovery",
                lambda ax: plot_recovery_axis(
                    ax, metrics.get("source_r50_gt"), metrics.get("source_r50_raw_selected"),
                    mask=metrics.get("source_r50_selected_evaluable"),
                    xlabel=r"Ground truth source $r_{50}$ [arcsec]", ylabel=r"Reconstructed source $r_{50}$ [arcsec]",
                    title="Source-size recovery", large_threshold=large_population_threshold,
                ),
            ),
            ("normalized_chi2", lambda ax: plot_chi2_axis(ax, metrics)),
            ("arc_flux_ownership", lambda ax: plot_flux_ownership_axis(ax, metrics, large_threshold=large_population_threshold)),
            ("stochastic_repeatability", lambda ax: plot_repeatability_axis(ax, metrics)),
            ("selected_recovery_state", lambda ax: plot_recovery_state_axis(ax, metrics)),
        ]

    individual_paths = dict(recovery_panel_paths)
    for name, plotter in panel_specs:
        individual_paths[name] = _save_standalone_panel(
            plotter,
            robustness_panels_dir / f"{name}.png",
            figsize=(SUPPLEMENTARY_WIDTH_IN, 3.8) if name in {"selected_recovery_state", "recovery_attempts"} else (SUPPLEMENTARY_COLUMN_WIDTH_IN, 3.6),
        )
        record(individual_paths[name])
    if has_recovery:
        # Retain normalized chi-square as a standalone fit diagnostic without
        # consuming a slot in the balanced 2x3 headline robustness figure.
        individual_paths["normalized_chi2"] = _save_standalone_panel(
            lambda ax: plot_chi2_axis(ax, metrics),
            robustness_panels_dir / "normalized_chi2.png",
            figsize=(SUPPLEMENTARY_COLUMN_WIDTH_IN, 3.6),
        )
        record(individual_paths["normalized_chi2"])

    overview_logical = report_dir / (
        f"{prefix}_robustness_overview.png" if large_population else f"{prefix}_summary.png"
    )
    if has_recovery:
        overview_png = _save_robustness_overview(metrics, overview_logical)
    else:
        fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.8))
        fig.subplots_adjust(left=.08, right=.95, bottom=.12, top=.86, wspace=.48, hspace=.65)
        for panel_index, (ax, (_, plotter)) in enumerate(zip(axes.ravel(), panel_specs)):
            artist = plotter(ax)
            panel_label(ax, chr(97 + panel_index))
            if artist is not None and artist.__class__.__name__ == "PolyCollection":
                fig.colorbar(artist, ax=ax, label="Number of systems", pad=0.02, fraction=0.046)
        finish_paper_figure(fig, title="Mock reconstruction diagnostics", axes=axes.ravel())
        overview_png, _ = save_analytic_figure(fig, overview_logical)
        plt.close(fig)
    record(overview_png)

    recovery_state_result = None
    if has_recovery:
        recovery_state_result = _plot_recovery_state_overview(
            metrics, report_dir / f"{prefix}_recovery_state.png"
        )
        record(recovery_state_result)

    fidelity_result = _plot_measurement_plane_fidelity(
        metrics, fidelity_dir / "measurement_plane_fidelity.png"
    )
    record(fidelity_result)

    success_2d_result = None
    if large_population:
        success_2d_result = _plot_success_2d(
            metrics, difficulty_dir / "full_recovery_difficulty_2d.png"
        )
        record(success_2d_result)

    source_quality_result = _plot_source_quality_distributions(
        metrics, source_quality_dir / "source_quality_distributions.png"
    )
    record(source_quality_result)

    measurement_sensitivity_result = _plot_measurement_fidelity_sensitivity(
        metrics, fidelity_dir / "measurement_fidelity_sensitivity.png"
    )
    record(measurement_sensitivity_result)

    magnification_result = _save_magnification_recovery(
        metrics, source_degeneracy_dir / "magnification_recovery.png"
    )
    record(magnification_result)
    magnification_bias_result = _save_magnification_bias(
        metrics, source_degeneracy_dir / "magnification_bias_vs_gt.png")
    record(magnification_bias_result)

    metrics_npz = diagnostics_dir / "mock_metrics.npz"
    _save_metrics_npz(metrics, metrics_npz)
    record(str(metrics_npz))
    recovery_table = diagnostics_dir / "recovery_per_system.tsv"
    _write_recovery_per_system_table(metrics, recovery_table)
    record(str(recovery_table))
    recovery_state_counts = diagnostics_dir / "recovery_state_counts.tsv"
    _write_recovery_state_counts_table(metrics, recovery_state_counts)
    record(str(recovery_state_counts))
    scalar_category_table = diagnostics_dir / "recovery_category_scalar_statistics.tsv"
    _write_rows_tsv(scalar_category_table,
                    [dict(grouping="eight_exact", **row) for row in _recovery_category_scalar_rows(metrics)]
                    + _manuscript_recovery_absolute_error_rows(metrics))
    record(str(scalar_category_table))
    recovery_criteria_counts = diagnostics_dir / "recovery_criteria_counts.tsv"
    _write_recovery_criteria_counts_table(metrics, recovery_criteria_counts)
    record(str(recovery_criteria_counts))
    structure_tables = _write_recovery_structure_tables(
        metrics, diagnostics_dir, artifact_recorder=artifact_recorder
    )

    summary = _build_summary(metrics)
    reliability_counts = _integer_recovery_counts(metrics)
    if reliability_counts is not None:
        x, at_least, restart = _reliability_curves(reliability_counts)
        summary["repeated_run_reliability"] = dict(
            definition="Nested same-run criteria; fully assessable common cohort only",
            fully_assessable_systems=int(reliability_counts['available'].size),
            gt_eligible_systems=reliability_counts['eligible'],
            partially_assessable_systems=reliability_counts['incomplete'],
            no_assessable_runs=reliability_counts['missing'],
            unassessable_by_metric=reliability_counts['unassessable_by_metric'],
            labels=list(RELIABILITY_LABELS), k_or_m=x.tolist(),
            at_least_k_fraction=[[float(v) if np.isfinite(v) else None for v in row] for row in at_least],
            restart_subset_success_fraction=[[float(v) if np.isfinite(v) else None for v in row] for row in restart])
    summary["postpsf_peak_contrast_available_systems"] = int(np.isfinite(np.asarray(metrics.get("peak_contrast_gt_log10_postpsf_source_over_lens", []), dtype=float)).sum())
    summary["figure_display"] = dict(minimum_bin_systems=MINIMUM_BIN_SYSTEMS,
        low_support_fraction=LOW_SUPPORT_FRACTION,
        low_support_policy="max(30, ceil(0.01 * finite eligible systems)); retain nonempty-bin estimates; hatch sparse regions",
        error_units="ER/HLR percent; fragmentation absolute difference",
        contrast_definition="log10(max(post-PSF lensed source)/max(post-PSF foreground))",
        radius_windows={key: {name: np.asarray(value).tolist() for name, value in spec.items()}
                        for key, spec in RADIUS_DISPLAY.items()})
    # View clipping is audited in data products, not written over the figures.
    display_audit = {}
    for spec in _recovery_column_specifications(metrics):
        gt, rec = _recovery_series(spec["gt"], spec["rec"], spec["mask"])
        gt, rec = gt[gt > 0], rec[gt > 0]
        bounds = spec["display"]["bounds"]
        display_audit[spec["name"]] = dict(
            gt=view_counts(gt, bounds), reconstruction=view_counts(rec, bounds),
            paired_outside=int(np.count_nonzero((gt < bounds[0]) | (gt > bounds[1]) |
                                               (rec < bounds[0]) | (rec > bounds[1]))),
            fractional_error_percent=view_counts(100*(rec-gt)/gt, spec["display"]["error_bounds"]),
            selected_systems_per_bin=np.histogram(gt, spec["display"]["edges"])[0].tolist(),
            bin_support=gt_bin_support(gt, spec["display"]["edges"]))
    display_audit["fragmentation_error"] = view_counts(_selected_signed_errors(metrics)[2], FRAGMENTATION_ERROR_BOUNDS)
    if reliability_counts is not None:
        indices = reliability_counts["sample_indices"]
        for key, coordinate in (("hlr", "source_r50_gt"), ("er", "er_gt"),
                                ("contrast", "peak_contrast_gt_log10_postpsf_source_over_lens")):
            values = metrics.get(coordinate)
            if values is not None:
                values = np.asarray(values)[indices]
                display_audit["robustness_"+key] = dict(
                    **view_counts(values, RADIUS_DISPLAY[key]["bounds"]),
                    systems_per_bin=np.histogram(values[np.isfinite(values)], RADIUS_DISPLAY[key]["edges"])[0].tolist(),
                    bin_support=gt_bin_support(values, RADIUS_DISPLAY[key]["edges"]))
    summary["figure_display"].update(fragmentation_error_bounds=list(FRAGMENTATION_ERROR_BOUNDS),
                                    view_counts=display_audit)
    magnification_gt, magnification_rec = _magnification_coordinates(metrics)
    summary["figure_display"]["additional_coordinates"] = {
        key: {name: np.asarray(value).tolist() for name, value in display.items()}
        for key, display in (
            ("log10_magnification", data_coordinate_display(magnification_gt, magnification_rec, n_bins=20)),
            ("arc_log10_source_over_lens_flux", _arc_flux_contrast_display(metrics)))}
    if evaluation_coverage is not None:
        summary["evaluation_coverage"] = dict(evaluation_coverage)
    if reliability_counts is not None:
        rows = []
        ids = np.asarray(metrics.get('sample_ids', np.arange(len(reliability_counts['assessed_run_counts']))))
        complete_index = {int(index): position for position, index in enumerate(reliability_counts['sample_indices'])}
        eligible = np.asarray(metrics.get('recovery_gt_eligible', np.ones(len(ids), bool)), dtype=bool)
        for index, sample_id in enumerate(ids):
            position = complete_index.get(index)
            rows.append(dict(sample_id=int(sample_id), gt_eligible=bool(eligible[index]),
                fully_assessable=position is not None,
                jointly_assessable_runs=int(reliability_counts['assessed_run_counts'][index]),
                **{name: '' if position is None else int(reliability_counts['categories'][j, position])
                   for j, name in enumerate(('k_er', 'k_er_hlr', 'k_er_hlr_fragmentation'))}))
        reliability_table = diagnostics_dir / 'repeated_run_reliability.tsv'
        _write_rows_tsv(reliability_table, rows)
        record(str(reliability_table))
    summary_json = report_dir / f"{prefix}_summary.json"
    summary_txt = report_dir / f"{prefix}_summary.txt"
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_summary_text(summary, summary_txt, title=("Mock population evaluation" if large_population else "Mock batch evaluation"))
    record(str(summary_json))
    record(str(summary_txt))

    return {
        "overview": overview_png,
        "recovery_overview": recovery_overview_result,
        "recovery_overview_density_only": recovery_density_only_result,
        "recovery_count_distributions": recovery_count_result,
        "recovery_count_cdf": recovery_cdf_result,
        "recovery_reliability": reliability_result,
        "signed_error_distributions": signed_errors_result,
        "signed_error_tails": error_tails_result,
        "recovery_state": recovery_state_result,
        "summary_txt": str(summary_txt),
        "summary_json": str(summary_json),
        "panels": individual_paths,
        "supplementary": {
            "reporting_diagnostics": supplementary_panel_paths,
            "source_quality_distributions": source_quality_result,
            "fragmentation_distribution": fragmentation_comparison_result,
            "measurement_plane_fidelity": fidelity_result,
            "measurement_fidelity_sensitivity": measurement_sensitivity_result,
            "full_recovery_difficulty_2d": success_2d_result,
            "magnification_recovery": magnification_result,
            "magnification_bias_vs_gt": magnification_bias_result,
        },
        "diagnostics": {
            "metrics_npz": str(metrics_npz),
            "recovery_per_system": str(recovery_table),
            "recovery_state_counts": str(recovery_state_counts),
            "recovery_criteria_counts": str(recovery_criteria_counts),
            "recovery_category_scalar_statistics": str(scalar_category_table),
            **structure_tables,
        },
        "large_population": bool(large_population),
        "summary": summary,
    }


def replot_saved_mock_evaluation(*, input_root, output_root, report_prefix="mock_population"):
    """Render saved scalar/radial reports, preserving measurements and selection.

    This is not canonical-bundle evaluation. Missing physical peak-contrast
    components remain unavailable; historical coordinates are never substituted.
    The source tree is read-only and the output must have its own identity.
    """
    import hashlib
    import io
    from utils.mock_lens_scalar_evaluation import render_saved_mass_calibration
    from utils.mock_figure_cohort import mass_structure_plot_cohort
    from utils.post_eval_artifacts import PostEvalArtifactTracker
    from utils.post_eval_figure_io import evaluation_figure_context

    source, destination = Path(input_root).resolve(), Path(output_root).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Saved-metrics rendering requires an output outside the input tree")
    if not report_prefix or Path(report_prefix).name != report_prefix:
        raise ValueError("report_prefix must be a filename prefix")
    hashes = {}

    def source_bytes(relative):
        data = (source/relative).read_bytes()
        hashes[relative] = hashlib.sha256(data).hexdigest()
        return data

    summary = json.loads(source_bytes(f"report/{report_prefix}_summary.json"))
    if summary.get("scalar_measurement_version") != SCALAR_MEASUREMENT_VERSION:
        raise ValueError("Saved scalar measurement version does not match this renderer; regenerate both GT and reconstruction scalars")
    with np.load(io.BytesIO(source_bytes("diagnostics/mock_metrics.npz")), allow_pickle=False) as stored:
        metrics = {key: stored[key] for key in stored.files}
    n = len(metrics["sample_ids"])
    if len(np.unique(metrics["sample_ids"])) != n or int(summary["systems"]) != n:
        raise ValueError("Saved summary and metric sample identities disagree")
    runs = int(metrics["num_runs"])
    if runs != int(summary["runs_per_system"]):
        raise ValueError("Saved summary and metric run counts disagree")
    selected = np.asarray(metrics["selected_run_idx"]).copy()
    if selected.shape != (n,) or np.any((selected < 0) | (selected >= runs)):
        raise ValueError("Invalid saved selected-run identities")
    metrics["run_selection_policy"] = summary["run_selection_policy"]
    metrics["scalar_measurement_version"] = summary["scalar_measurement_version"]
    _integer_recovery_counts(metrics)  # Validate shared run/sample assessment shapes before writing.
    mass = json.loads(source_bytes("diagnostics/mass/lens_scalar_diagnostics.json"))
    keep = np.asarray(metrics["recovery_gt_eligible"], dtype=bool)
    if int(mass["kept_systems"]) != int(keep.sum()) or int(mass["total_systems"]) != n:
        raise ValueError("Saved mass diagnostics and aggregate cohort disagree")
    plot_keep, plot_cohort = mass_structure_plot_cohort(metrics["sample_ids"], selected,
        keep, metrics["selected_run_success"])
    pa_cut = float(mass["pa_selection"]["gt_axis_ratio_max_exclusive"])
    window_source = "supplementary/structure/mass_calibration/windows"
    window_bytes = {}
    if (source/window_source/"window_fits.tsv").is_file():
        from utils.lens_mass_scalars import load_mass_window_rows
        window_rows = load_mass_window_rows(source/window_source/"window_fits.tsv")
        for name in ("window_fits.tsv", "window_definitions.json"):
            window_bytes[name] = source_bytes(f"{window_source}/{name}")
        selected_by_id = {str(int(sid)): int(run) for sid, run in zip(metrics["sample_ids"], selected)}
        if {r["system_id"] for r in window_rows if r["role"] == "gt"} != set(selected_by_id):
            raise ValueError("Saved mass-window sample identities disagree with metrics")
        for row in window_rows:
            if row["role"] == "reconstruction" and row["selected"] and int(row["run_id"]) != selected_by_id[row["system_id"]]:
                raise ValueError("Saved mass-window selected runs disagree with metrics")
    radial_saved = {}
    if mass.get('compute_radial_structure', False):
        from utils.mock_radial_mass import load_saved_profiles
        for name, run_ids, er_key in (
            ('radial_mass_profiles.npz', selected, 'er_selected'),
            ('radial_mass_profiles_ground_truth.npz', np.full(n, -1, dtype=int), 'er_gt'),
        ):
            relative = 'supplementary/structure/mass_calibration/'+name
            data = source_bytes(relative)  # Required if the saved report claims radial measurements.
            arrays = load_saved_profiles(data, sample_ids=metrics['sample_ids'], selected_runs=run_ids,
                                         keep=keep, einstein_radii=metrics[er_key])
            radial_saved[name] = (relative, data, arrays)
        if str(radial_saved['radial_mass_profiles.npz'][2]['settings_json']) != str(
                radial_saved['radial_mass_profiles_ground_truth.npz'][2]['settings_json']):
            raise ValueError('Saved GT/reconstruction radial settings differ')
    coverage = summary.get("evaluation_coverage")
    label = coverage.get("label") if coverage is not None else None
    if coverage and coverage.get("provisional") and not label:
        raise ValueError("Provisional saved results require an explicit coverage label")
    contrast_key = "peak_contrast_gt_log10_postpsf_source_over_lens"
    limits = []
    if contrast_key not in metrics:
        limits.append("Post-PSF peak contrast unavailable: saved export contains neither that metric nor clean measurement components; panel left unavailable")
    if not mass.get("compute_radial_structure", False):
        limits.append("No effective radial profiles were computed in the source evaluation; none were reconstructed from scalars")
    provenance = dict(mode="saved_scalar_rerender", input_root=str(source),
        source_sha256=hashes, systems=n, runs=runs, coverage=coverage,
        mass_structure_plot_cohort=plot_cohort,
        renderer_sha256={name: hashlib.sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest()
            for name in ('utils/mock_evaluation_report.py', 'utils/mock_lens_scalar_evaluation.py',
                         'utils/mock_reporting_plotting.py', 'utils/post_eval_figure_io.py',
                         'utils/mock_radial_mass.py', 'utils/radial_mass_reporting.py', 'utils/mock_figure_cohort.py', 'utils/mass_window_reporting.py',
                         'scripts/post_eval/replot_saved_mock_metrics.py')},
        limitations=limits, selection_preserved=True, scalar_measurements_recomputed=False)
    marker = destination/"provenance/saved_metrics_render.json"
    if destination.exists() and any(destination.iterdir()):
        if not marker.is_file() or json.loads(marker.read_text()).get("source_sha256") != hashes:
            raise ValueError("Nonempty replot output does not belong to these saved inputs; choose a new output root")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(provenance, indent=2)+"\n")
    tracker = PostEvalArtifactTracker.start(destination)
    tracker.record_file(marker)
    with evaluation_figure_context(label):
        report = save_mock_evaluation_report(out_root=destination, metrics=metrics,
            report_prefix=report_prefix, artifact_recorder=tracker.record_result,
            evaluation_coverage=coverage)
        mass_figures = render_saved_mass_calibration(
            out_dir=destination/"supplementary/structure/mass_calibration", metrics=metrics,
            pa_max_gt_axis_ratio=pa_cut, artifact_recorder=tracker.record_result,
            display_audit_path=destination/"diagnostics/mass/figure_display.json")
        if radial_saved:
            from utils.mock_radial_mass import render_mock_radial_figures
            for relative, data, arrays in radial_saved.values():
                path = destination/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                tracker.record_file(path)
            mass_figures['radial'] = render_mock_radial_figures(
                destination/'supplementary/structure/mass_calibration',
                radial_saved['radial_mass_profiles.npz'][2],
                radial_saved['radial_mass_profiles_ground_truth.npz'][2],
                plot_keep_mask=plot_keep, artifact_recorder=tracker.record_file)
        if window_bytes:
            from utils.mass_window_reporting import render_mock_mass_windows
            window_destination = destination/window_source
            window_destination.mkdir(parents=True, exist_ok=True)
            for name, data in window_bytes.items():
                path = window_destination/name
                path.write_bytes(data)
                tracker.record_file(path)
            mass_figures["windows"] = render_mock_mass_windows(window_rows, window_destination,
                plot_sample_ids=np.asarray(metrics["sample_ids"])[plot_keep],
                pa_max_gt_axis_ratio=pa_cut, artifact_recorder=tracker.record_result)
    tracker.commit()
    # Renderer calls may enrich a new mapping but must never change the saved selector.
    if not np.array_equal(metrics["selected_run_idx"], selected):
        raise RuntimeError("Saved selected-run identities changed during rendering")
    return dict(report=report, mass_calibration=mass_figures, provenance=provenance)
