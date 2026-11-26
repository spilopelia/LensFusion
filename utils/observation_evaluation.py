"""Human-facing evaluation for repeated observation-inference candidates.

Observation ``num_runs`` entries are multi-start groups for the same measured
image.  The module therefore writes both a root-level combined view and one
view per run while retaining the run/source-initializer identity of every
candidate.  Ranking uses ``abs(chi2 - nu)``; the signed ``chi2 - nu`` value is
stored separately for interpretation.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

from utils.lensing_quantities import SCALAR_MEASUREMENT_VERSION
from utils.measurement_metrics import measurement_chi2_torch
from utils.plot_orientation import imshow_tensor
from utils.production_report import build_production_report
from utils.spatial import map_center_yx_between_grids
from utils.utils import (
    einstein_radius_hard,
    half_light_radius,
    plot_observation_chi2_ranked_grid,
)


def resolve_source_init_values_from_config(args, runs: int) -> List[float]:
    """Resolve the source initializer used by each multi-start run."""

    def get(obj, key, default=None):
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        try:
            return obj.get(key, default)
        except Exception:
            return getattr(obj, key, default)

    amplitudes = get(get(get(args, "task", None), "operator", None), "amplitudes", None)
    source_cfg = get(amplitudes, "source", None)
    init_cfg = get(source_cfg, "init", None)
    init_mode = str(get(init_cfg, "mode", "constant") or "constant").strip().lower()

    def reference_scalar(value, *, context: str) -> float:
        """Collapse a scalar/per-plane initializer to the legacy run label."""
        if value is None:
            raise ValueError(f"{context} must be numeric, got null")
        if isinstance(value, (str, bytes)):
            try:
                return float(value)
            except Exception as exc:
                raise ValueError(f"{context} must be numeric, got {value!r}") from exc
        try:
            values = list(value)
        except TypeError:
            try:
                return float(value)
            except Exception as exc:
                raise ValueError(f"{context} must be numeric, got {value!r}") from exc
        except Exception as exc:
            raise ValueError(f"{context} must be a scalar or non-empty numeric sequence") from exc
        if not values:
            raise ValueError(f"{context} must be a non-empty numeric sequence")
        # The observation-evaluation schema has one scalar multi-start label per
        # run. For source-plane inference use the reference/inner plane value;
        # plane-resolved amplitudes are persisted in source-plane diagnostics.
        try:
            return float(values[0])
        except Exception as exc:
            raise ValueError(f"{context}[0] must be numeric, got {values[0]!r}") from exc

    if init_mode == "per_source_plane":
        default = reference_scalar(
            get(init_cfg, "values", None),
            context="task.operator.amplitudes.source.init.values",
        )
    elif init_mode == "lower_bound":
        bounds_cfg = get(source_cfg, "bounds", None)
        bounds_mode = str(get(bounds_cfg, "mode", "") or "").strip().lower()
        if bounds_mode != "absolute":
            raise ValueError(
                "task.operator.amplitudes.source.init.mode='lower_bound' requires "
                "task.operator.amplitudes.source.bounds.mode='absolute'"
            )
        default = reference_scalar(
            get(bounds_cfg, "min", None),
            context="task.operator.amplitudes.source.bounds.min",
        )
    elif init_mode == "constant":
        value = get(init_cfg, "value", None)
        # Preserve the historical legacy-config behavior when the entire source
        # initializer is absent, while rejecting an explicitly malformed modern
        # constant initializer. Current parsed configurations always provide it.
        if init_cfg is None and value is None:
            default = float("nan")
        else:
            default = reference_scalar(
                value,
                context="task.operator.amplitudes.source.init.value",
            )
    else:
        raise ValueError(
            "Unsupported source amplitude initializer for observation evaluation: "
            f"mode={init_mode!r}. Expected 'constant', 'lower_bound', or 'per_source_plane'."
        )
    sweeps = get(args, "amplitude_init_sweeps", None)
    source_sweep = get(sweeps, "source", None)
    enabled = bool(get(source_sweep, "enabled", False))
    mode = str(get(source_sweep, "mode", "")).strip().lower()
    values = get(source_sweep, "values", None)
    if enabled:
        if mode != "cycle" or not isinstance(values, (list, tuple)) or not values:
            try:
                values = list(values)
            except Exception as exc:
                raise ValueError(
                    "Enabled source amplitude sweep must use cycle mode with scalar values"
                ) from exc
        if mode != "cycle" or not values:
            raise ValueError(
                "Enabled source amplitude sweep must use cycle mode with scalar values"
            )
        return [float(values[index % len(values)]) for index in range(int(runs))]
    return [float(default) for _ in range(int(runs))]


def _finite_percentiles(values: np.ndarray, percentiles: Sequence[float]) -> np.ndarray:
    """Return column-wise percentiles without all-NaN warnings."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return np.full(len(percentiles), np.nan, dtype=np.float64)
        return np.percentile(finite, percentiles)
    result = np.full((len(percentiles), arr.shape[1]), np.nan, dtype=np.float64)
    for column in range(arr.shape[1]):
        finite = arr[:, column]
        finite = finite[np.isfinite(finite)]
        if finite.size:
            result[:, column] = np.percentile(finite, percentiles)
    return result


def _finite_median(values: np.ndarray) -> np.ndarray:
    return _finite_percentiles(values, [50.0])[0]


def _as_cpu_tensor(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if value is None:
        return None
    return torch.as_tensor(value).detach().cpu()


def _plain_production_config(value):
    if value is None:
        return None
    try:
        from omegaconf import OmegaConf
        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:
        pass
    if isinstance(value, dict):
        return {key: _plain_production_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_production_config(item) for item in value]
    return value


def _cpu_mapping(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return {key: _cpu_mapping(item) for key, item in value.items()}
    if torch.is_tensor(value):
        return value.detach().cpu()
    return value


def _collapse_channels(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``[N,H,W]`` non-negative maps from ``[N,C,H,W]`` or ``[N,H,W]``."""
    t = torch.as_tensor(tensor, dtype=torch.float32)
    if t.ndim == 4:
        return t.clamp_min(0).sum(dim=1)
    if t.ndim == 3:
        return t.clamp_min(0)
    raise ValueError(f"Expected [N,C,H,W] or [N,H,W], got {tuple(t.shape)}")


def _robust_er_acceptance(
    er: np.ndarray, sigma_cut: float = 4.0
) -> Tuple[np.ndarray, List[str]]:
    """Return conservative robust-Einstein-radius acceptance flags."""
    er = np.asarray(er, dtype=float)
    finite = np.isfinite(er)
    accepted = finite.copy()
    reasons = ["" if ok else "nonfinite_einstein_radius" for ok in finite]
    values = er[finite]
    if values.size < 5:
        return accepted, reasons
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_sigma = 1.4826 * mad
    if not np.isfinite(robust_sigma) or robust_sigma <= 0:
        return accepted, reasons
    outlier = finite & (np.abs(er - median) > float(sigma_cut) * robust_sigma)
    accepted[outlier] = False
    for idx in np.flatnonzero(outlier):
        reasons[int(idx)] = "einstein_radius_outlier"
    return accepted, reasons


def _rank_metric(metric: np.ndarray, accepted: np.ndarray) -> np.ndarray:
    metric = np.asarray(metric, dtype=float)
    accepted = np.asarray(accepted, dtype=bool)
    ranks = np.full(metric.shape, -1, dtype=int)
    indices = np.flatnonzero(accepted & np.isfinite(metric))
    indices = indices[np.argsort(metric[indices], kind="stable")]
    ranks[indices] = np.arange(1, indices.size + 1, dtype=int)
    return ranks


def _rank_metric_within_run(
    metric: np.ndarray, accepted: np.ndarray, run_ids: np.ndarray
) -> np.ndarray:
    metric = np.asarray(metric, dtype=float)
    accepted = np.asarray(accepted, dtype=bool)
    run_ids = np.asarray(run_ids, dtype=int)
    ranks = np.full(metric.shape, -1, dtype=int)
    for run_id in np.unique(run_ids):
        selected = run_ids == run_id
        local = _rank_metric(metric, accepted & selected)
        ranks[local > 0] = local[local > 0]
    return ranks


def _write_tsv(
    path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def _profile_centers(
    images: np.ndarray, center_yx: Optional[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    centers: List[Tuple[float, float]] = []
    height, width = images.shape[-2:]
    for image in images:
        if center_yx is None:
            safe = np.where(np.isfinite(image), image, -np.inf)
            if np.isfinite(safe).any():
                peak = int(np.argmax(safe))
                cy, cx = divmod(peak, width)
                centers.append((float(cy), float(cx)))
            else:
                centers.append((0.5 * (height - 1), 0.5 * (width - 1)))
        else:
            centers.append((float(center_yx[0]), float(center_yx[1])))
    return centers


def _radial_profile_batch(
    maps: torch.Tensor,
    pixel_scale: float,
    *,
    bins: int = 80,
    center_yx: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return common-radius profiles around the actual center used per map."""
    images = _collapse_channels(maps).detach().cpu().numpy().astype(np.float64)
    n, height, width = images.shape
    centers_yx = _profile_centers(images, center_yx)
    corners = np.asarray(
        [
            (0.0, 0.0),
            (0.0, width - 1.0),
            (height - 1.0, 0.0),
            (height - 1.0, width - 1.0),
        ],
        dtype=np.float64,
    )
    max_radius_pix = 0.0
    for cy, cx in centers_yx:
        distances = np.hypot(corners[:, 0] - cy, corners[:, 1] - cx)
        max_radius_pix = max(max_radius_pix, float(np.max(distances)))
    max_radius = max_radius_pix * float(pixel_scale)
    if not np.isfinite(max_radius) or max_radius <= 0:
        max_radius = float(pixel_scale)
    edges = np.linspace(0.0, max_radius, int(bins) + 1)
    radius_centers = 0.5 * (edges[:-1] + edges[1:])
    yy, xx = np.mgrid[:height, :width]
    profiles = np.full((n, int(bins)), np.nan, dtype=np.float64)
    for index, (image, center) in enumerate(zip(images, centers_yx)):
        safe = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        cy, cx = center
        radius = np.hypot(yy - cy, xx - cx) * float(pixel_scale)
        bin_index = np.digitize(radius.ravel(), edges, right=False) - 1
        values = safe.ravel()
        for bin_id in range(int(bins)):
            selected = bin_index == bin_id
            if np.any(selected):
                profiles[index, bin_id] = float(np.mean(values[selected]))
    return radius_centers, profiles


def _positive_for_log(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(values) & (values > 0), values, np.nan)


def _plot_profile_summary(
    path: Path,
    maps: torch.Tensor,
    accepted: np.ndarray,
    run_ids: np.ndarray,
    init_values: Sequence[float],
    pixel_scale: float,
    title: str,
    *,
    center_yx: Optional[Tuple[float, float]] = None,
    include_pooled: bool = True,
    include_run_medians: bool = True,
    reference_maps: Optional[torch.Tensor] = None,
    reference_label: str = "full lens-light reference",
) -> None:
    """Plot only latent-profile distributions; ranking scores never enter here."""
    radius, profiles = _radial_profile_batch(
        maps, pixel_scale, center_yx=center_yx
    )
    finite_columns = np.any(np.isfinite(profiles), axis=0)
    radius = radius[finite_columns]
    profiles = profiles[:, finite_columns]
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    accepted_idx = np.flatnonzero(accepted)
    if include_pooled and accepted_idx.size:
        pooled = profiles[accepted_idx]
        p16, median, p84 = _finite_percentiles(pooled, [16, 50, 84])
        ax.fill_between(
            radius,
            _positive_for_log(p16),
            _positive_for_log(p84),
            alpha=0.18,
            label="16-84%",
        )
        ax.plot(
            radius,
            _positive_for_log(median),
            linewidth=2.2,
            label="median",
        )
    if include_run_medians:
        for run_id in np.unique(run_ids):
            idx = np.flatnonzero(accepted & (run_ids == run_id))
            if not idx.size:
                continue
            label = f"run {int(run_id)} median (init {init_values[int(run_id)]:g})"
            ax.plot(
                radius,
                _positive_for_log(_finite_median(profiles[idx])),
                linewidth=1.3,
                label=label,
            )

    reference_profile = None
    if reference_maps is not None:
        reference = _as_cpu_tensor(reference_maps)
        if reference.ndim == 3:
            reference = reference.unsqueeze(0)
        if reference.ndim != 4:
            raise ValueError(
                f"reference_maps must be [B,C,H,W] or [C,H,W], got {tuple(reference.shape)}"
            )
        if tuple(reference.shape[-2:]) != tuple(maps.shape[-2:]):
            raise ValueError(
                "Reference radial-profile spatial shape does not match reconstructed maps: "
                f"{tuple(reference.shape[-2:])} versus {tuple(maps.shape[-2:])}"
            )
        reference_radius, reference_profiles = _radial_profile_batch(
            reference, pixel_scale, center_yx=center_yx
        )
        reference_profile = _finite_median(reference_profiles)
        ax.plot(
            reference_radius,
            _positive_for_log(reference_profile),
            linewidth=2.2,
            linestyle=":",
            label=str(reference_label),
        )

    positive_found = bool(np.any(np.isfinite(profiles) & (profiles > 0)))
    if reference_profile is not None:
        positive_found = positive_found or bool(
            np.any(np.isfinite(reference_profile) & (reference_profile > 0))
        )
    if positive_found:
        ax.set_yscale("log")
    else:
        ax.text(
            0.5,
            0.5,
            "No positive finite radial bins",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
    ax.set_xlabel("radius [arcsec]")
    ax.set_ylabel("azimuthal mean")
    center_text = (
        "per-map source peak"
        if center_yx is None
        else f"center=(y={center_yx[0]:.2f}, x={center_yx[1]:.2f}) px"
    )
    ax.set_title(f"{title}\n{center_text}")
    ax.grid(alpha=0.25)
    if accepted_idx.size or reference_maps is not None:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _scalar_summary_rows(
    run_ids: np.ndarray,
    batch_ids: np.ndarray,
    init_values: Sequence[float],
    accepted: np.ndarray,
    chi2: np.ndarray,
    chi2_minus_nu: np.ndarray,
    abs_chi2_minus_nu: np.ndarray,
    metrics: Dict[str, np.ndarray],
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for run_id in np.unique(run_ids):
        idx = np.flatnonzero(accepted & (run_ids == run_id))
        row: Dict[str, object] = {
            "group": f"run{int(run_id):04d}",
            "source_init_amplitude": float(init_values[int(run_id)]),
            "accepted_count": int(idx.size),
            "best_sample_id": "",
            "best_chi2": np.nan,
            "best_chi2_minus_nu": np.nan,
            "best_abs_chi2_minus_nu": np.nan,
        }
        if idx.size:
            best = int(idx[np.argmin(abs_chi2_minus_nu[idx])])
            row["best_sample_id"] = (
                f"run{int(run_id):04d}_sample{int(batch_ids[best]):04d}"
            )
            row["best_chi2"] = float(chi2[best])
            row["best_chi2_minus_nu"] = float(chi2_minus_nu[best])
            row["best_abs_chi2_minus_nu"] = float(abs_chi2_minus_nu[best])
        for name, values in metrics.items():
            if idx.size:
                p16, med, p84 = _finite_percentiles(values[idx], [16, 50, 84])
            else:
                p16 = med = p84 = np.nan
            row[f"{name}_p16"] = float(p16)
            row[f"{name}_median"] = float(med)
            row[f"{name}_p84"] = float(p84)
        rows.append(row)

    idx = np.flatnonzero(accepted)
    pooled: Dict[str, object] = {
        "group": "pooled_multi_start",
        "source_init_amplitude": "multiple",
        "accepted_count": int(idx.size),
        "best_sample_id": "",
        "best_chi2": np.nan,
        "best_chi2_minus_nu": np.nan,
        "best_abs_chi2_minus_nu": np.nan,
    }
    if idx.size:
        best = int(idx[np.argmin(abs_chi2_minus_nu[idx])])
        pooled["best_sample_id"] = (
            f"run{int(run_ids[best]):04d}_sample{int(batch_ids[best]):04d}"
        )
        pooled["best_chi2"] = float(chi2[best])
        pooled["best_chi2_minus_nu"] = float(chi2_minus_nu[best])
        pooled["best_abs_chi2_minus_nu"] = float(abs_chi2_minus_nu[best])
    for name, values in metrics.items():
        if idx.size:
            p16, med, p84 = _finite_percentiles(values[idx], [16, 50, 84])
        else:
            p16 = med = p84 = np.nan
        pooled[f"{name}_p16"] = float(p16)
        pooled[f"{name}_median"] = float(med)
        pooled[f"{name}_p84"] = float(p84)
    rows.append(pooled)
    return rows


def _expand_observation_batch(y_n: torch.Tensor, batch: int) -> torch.Tensor:
    y = torch.as_tensor(y_n).detach().cpu()
    if y.ndim == 3:
        y = y.unsqueeze(0)
    if y.ndim != 4:
        raise ValueError(
            f"Expected observation y_n [B,C,H,W] or [C,H,W], got {tuple(y.shape)}"
        )
    if y.shape[0] == 1:
        return y.expand(int(batch), -1, -1, -1)
    if y.shape[0] == int(batch):
        return y
    raise ValueError(
        f"Observation batch has {y.shape[0]} items but evaluation batch has {batch}"
    )



def _source_grid_geometry_metrics(
    *,
    source_image: torch.Tensor,
    source_fov: float,
    source_grid_center=(0.0, 0.0),
    outer_pixels: int = 5,
) -> Dict[str, object]:
    """Return source-window geometry metrics from one physical source reconstruction."""

    src = torch.as_tensor(source_image).detach().float().cpu()
    if src.ndim == 3:
        src2d = src.clamp_min(0).sum(dim=0).numpy()
    elif src.ndim == 2:
        src2d = src.clamp_min(0).numpy()
    else:
        raise ValueError(
            f"source-grid diagnostic expects [C,H,W] or [H,W], got {tuple(src.shape)}"
        )
    H, W = src2d.shape
    if H != W or H < 2:
        raise ValueError(
            f"source-grid diagnostic requires a square grid >=2 pixels, got {(H, W)}"
        )

    fov = float(source_fov)
    cx, cy = float(source_grid_center[0]), float(source_grid_center[1])
    scale_x = fov / float(W - 1)
    scale_y = fov / float(H - 1)
    x_coords = cx + (np.arange(W, dtype=float) - 0.5 * (W - 1)) * scale_x
    y_coords = cy + (np.arange(H, dtype=float) - 0.5 * (H - 1)) * scale_y
    total = float(np.sum(src2d))
    if total > 0.0:
        flux_x = float(np.sum(src2d * x_coords[None, :]) / total)
        flux_y = float(np.sum(src2d * y_coords[:, None]) / total)
    else:
        flux_x, flux_y = cx, cy

    k = int(max(1, min(int(outer_pixels), H // 2, W // 2)))
    edge_mask = np.zeros((H, W), dtype=bool)
    edge_mask[:k, :] = True
    edge_mask[-k:, :] = True
    edge_mask[:, :k] = True
    edge_mask[:, -k:] = True
    outer_flux_fraction = (
        float(np.sum(src2d[edge_mask]) / total) if total > 0.0 else 0.0
    )

    peak = float(np.max(src2d))
    support = src2d > (0.01 * peak if peak > 0.0 else np.inf)
    if np.any(support):
        yy, xx = np.nonzero(support)
        edge_margin_pixels = float(
            np.min(np.minimum.reduce([xx, W - 1 - xx, yy, H - 1 - yy]))
        )
    else:
        edge_margin_pixels = float("nan")
    edge_margin_arcsec = (
        edge_margin_pixels * min(scale_x, scale_y)
        if np.isfinite(edge_margin_pixels)
        else float("nan")
    )

    half = 0.5 * fov
    active_extent = (cx - half, cx + half, cy - half, cy + half)
    legacy_extent = (-half, half, -half, half)
    centroid_dx = flux_x - cx
    centroid_dy = flux_y - cy
    centroid_dr = float(np.hypot(centroid_dx, centroid_dy))
    shift_dr = float(np.hypot(cx, cy))

    return {
        "source": src2d,
        "source_fov_arcsec": fov,
        "source_grid_center_x_arcsec": cx,
        "source_grid_center_y_arcsec": cy,
        "source_pixel_scale_x_arcsec": scale_x,
        "source_pixel_scale_y_arcsec": scale_y,
        "source_flux_centroid_x_arcsec": flux_x,
        "source_flux_centroid_y_arcsec": flux_y,
        "flux_centroid_offset_x_arcsec": centroid_dx,
        "flux_centroid_offset_y_arcsec": centroid_dy,
        "flux_centroid_offset_radius_arcsec": centroid_dr,
        "legacy_grid_center_x_arcsec": 0.0,
        "legacy_grid_center_y_arcsec": 0.0,
        "grid_shift_x_arcsec": cx,
        "grid_shift_y_arcsec": cy,
        "grid_shift_radius_arcsec": shift_dr,
        "active_extent_x_min_arcsec": active_extent[0],
        "active_extent_x_max_arcsec": active_extent[1],
        "active_extent_y_min_arcsec": active_extent[2],
        "active_extent_y_max_arcsec": active_extent[3],
        "legacy_extent_x_min_arcsec": legacy_extent[0],
        "legacy_extent_x_max_arcsec": legacy_extent[1],
        "legacy_extent_y_min_arcsec": legacy_extent[2],
        "legacy_extent_y_max_arcsec": legacy_extent[3],
        "outer_pixels": k,
        "outer_flux_fraction": outer_flux_fraction,
        "support_edge_margin_pixels": edge_margin_pixels,
        "support_edge_margin_arcsec": edge_margin_arcsec,
    }


def _save_source_grid_geometry_diagnostic(
    *,
    output_dir: Path,
    source_image: torch.Tensor,
    source_fov: float,
    source_grid_center=(0.0, 0.0),
    sample_label: str,
    outer_pixels: int = 5,
) -> Dict[str, object]:
    """Save one final source-window diagnostic and return its scalar metrics.

    The left panel shows the reconstruction in its active physical source frame.
    The right panel compares the active finite source window against the legacy
    zero-centred window without re-rendering or translating the source.
    """

    metrics = _source_grid_geometry_metrics(
        source_image=source_image,
        source_fov=source_fov,
        source_grid_center=source_grid_center,
        outer_pixels=outer_pixels,
    )
    src2d = metrics["source"]
    fov = float(metrics["source_fov_arcsec"])
    cx = float(metrics["source_grid_center_x_arcsec"])
    cy = float(metrics["source_grid_center_y_arcsec"])
    flux_x = float(metrics["source_flux_centroid_x_arcsec"])
    flux_y = float(metrics["source_flux_centroid_y_arcsec"])
    centroid_dx = float(metrics["flux_centroid_offset_x_arcsec"])
    centroid_dy = float(metrics["flux_centroid_offset_y_arcsec"])
    k = int(metrics["outer_pixels"])
    outer_flux_fraction = float(metrics["outer_flux_fraction"])
    active_extent = (
        float(metrics["active_extent_x_min_arcsec"]),
        float(metrics["active_extent_x_max_arcsec"]),
        float(metrics["active_extent_y_min_arcsec"]),
        float(metrics["active_extent_y_max_arcsec"]),
    )
    legacy_extent = (
        float(metrics["legacy_extent_x_min_arcsec"]),
        float(metrics["legacy_extent_x_max_arcsec"]),
        float(metrics["legacy_extent_y_min_arcsec"]),
        float(metrics["legacy_extent_y_max_arcsec"]),
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_src, ax_geo) = plt.subplots(1, 2, figsize=(12.0, 5.8))
    positive = src2d[src2d > 0]
    if positive.size:
        from matplotlib.colors import LogNorm

        vmin = max(
            float(np.percentile(positive, 1)),
            float(np.max(positive)) * 1.0e-4,
            1.0e-12,
        )
        vmax = max(float(np.max(positive)), np.nextafter(vmin, np.inf))
        imshow_tensor(
            ax_src,
            src2d,
            physical_extent=active_extent,
            cmap="gray",
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
    else:
        imshow_tensor(ax_src, src2d, physical_extent=active_extent, cmap="gray")
    ax_src.scatter([cx], [cy], marker="+", s=120, label="source-grid center")
    ax_src.scatter([flux_x], [flux_y], marker="x", s=90, label="flux centroid")
    ax_src.set_xlabel("source x [arcsec]")
    ax_src.set_ylabel("source y [arcsec; +y is increasing tensor row]")
    ax_src.set_title(
        "Active source window\n"
        f"centroid-grid=({centroid_dx:+.3f}, {centroid_dy:+.3f}) arcsec | "
        f"outer-{k}px flux={outer_flux_fraction:.3f}"
    )
    ax_src.legend(loc="best", fontsize=8)

    def add_window(ax, extent, *, linestyle, label, linewidth=2.0):
        xmin, xmax, ymin, ymax = extent
        patch = Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            fill=False,
            linestyle=linestyle,
            linewidth=linewidth,
            label=label,
        )
        ax.add_patch(patch)

    add_window(ax_geo, legacy_extent, linestyle="--", label="legacy zero-centred window")
    add_window(ax_geo, active_extent, linestyle="-", label="active shifted window")
    ax_geo.scatter([0.0], [0.0], marker="+", s=90, label="legacy center")
    ax_geo.scatter([cx], [cy], marker="+", s=120, label="active center")
    ax_geo.scatter([flux_x], [flux_y], marker="x", s=90, label="flux centroid")
    if not (np.isclose(cx, 0.0) and np.isclose(cy, 0.0)):
        ax_geo.annotate(
            "",
            xy=(cx, cy),
            xytext=(0.0, 0.0),
            arrowprops={"arrowstyle": "->", "linewidth": 1.5},
        )

    x_min = min(active_extent[0], legacy_extent[0], flux_x)
    x_max = max(active_extent[1], legacy_extent[1], flux_x)
    y_min = min(active_extent[2], legacy_extent[2], flux_y)
    y_max = max(active_extent[3], legacy_extent[3], flux_y)
    span = max(x_max - x_min, y_max - y_min, 1.0e-6)
    pad = 0.06 * span
    ax_geo.set_xlim(x_min - pad, x_max + pad)
    # +y follows increasing tensor row/down, matching the active source panel.
    ax_geo.set_ylim(y_max + pad, y_min - pad)
    ax_geo.set_aspect("equal", adjustable="box")
    ax_geo.set_xlabel("source x [arcsec]")
    ax_geo.set_ylabel("source y [arcsec; +y down]")
    ax_geo.set_title(
        "Finite-window placement\n"
        f"legacy=(0,0) → active=({cx:+.3f},{cy:+.3f}) arcsec"
    )
    ax_geo.legend(loc="best", fontsize=8)

    fig.suptitle(
        f"Source-grid geometry: {sample_label}\n"
        f"grid center=({cx:+.3f}, {cy:+.3f}) arcsec | "
        f"flux centroid=({flux_x:+.3f}, {flux_y:+.3f}) arcsec | FoV={fov:.3f} arcsec"
    )
    fig.tight_layout()
    fig.savefig(output_dir / "source_grid_geometry_final.png", dpi=160)
    plt.close(fig)

    npz_payload = dict(metrics)
    npz_payload["sample_label"] = str(sample_label)
    np.savez_compressed(
        output_dir / "source_grid_geometry_final.npz",
        **npz_payload,
    )
    return metrics

def _expand_optional_batch(value, batch: int):
    if value is None:
        return None
    tensor = torch.as_tensor(value).detach().cpu()
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        return tensor.expand(int(batch), -1, -1, -1)
    return tensor


def _select_scope_value(value, indices: np.ndarray, total: int):
    if value is None:
        return None
    tensor = torch.as_tensor(value).detach().cpu()
    if tensor.ndim > 0 and tensor.shape[0] == int(total):
        return tensor[torch.as_tensor(indices, dtype=torch.long)]
    return tensor


def _save_ranked_grids_for_scope(
    *,
    output_dir: Path,
    candidate_indices: np.ndarray,
    run_ids: np.ndarray,
    batch_ids: np.ndarray,
    rank_global: np.ndarray,
    rank_in_run: np.ndarray,
    source_init_values: Sequence[float],
    y_target_flat: torch.Tensor,
    sigma_flat,
    mask_flat,
    src_flat: torch.Tensor,
    conv_flat: torch.Tensor,
    light_flat: Optional[torch.Tensor],
    yhat_flat: torch.Tensor,
    ysrc_flat: Optional[torch.Tensor],
    chi2: np.ndarray,
    chi2_per_valid: np.ndarray,
    nvalid: np.ndarray,
    top_k: int,
    sampler_label: str,
    panel_mode: str,
    source_fov: float,
    source_grid_center=(0.0, 0.0),
    convergence_fov: float,
    lens_light_fov: float,
    measurement_fov: float,
    use_global_rank: bool,
    source_plane_labels=None,
    display_y_flat=None,
    yhat_display_flat=None,
    display_mask_flat=None,
) -> None:
    indices = np.asarray(candidate_indices, dtype=int)
    if indices.size == 0:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    n_rows = min(int(top_k), int(indices.size))
    if n_rows <= 0:
        return

    source_scope = src_flat[indices]
    convergence_scope = conv_flat[indices]
    light_scope = None if light_flat is None else light_flat[indices]
    yhat_scope = yhat_flat[indices]
    ysrc_scope = None if ysrc_flat is None else ysrc_flat[indices]
    target_scope = y_target_flat[indices]
    sigma_scope = _select_scope_value(sigma_flat, indices, len(chi2))
    mask_scope = _select_scope_value(mask_flat, indices, len(chi2))
    display_scope = target_scope if display_y_flat is None else display_y_flat[indices]
    yhat_display_scope = yhat_scope if yhat_display_flat is None else yhat_display_flat[indices]
    display_mask_scope = (
        mask_scope
        if display_mask_flat is None
        else _select_scope_value(display_mask_flat, indices, len(chi2))
    )
    chi2_scope = chi2[indices]
    chi2_per_valid_scope = chi2_per_valid[indices]
    nvalid_scope = nvalid[indices]

    selected_rank = rank_global if use_global_rank else rank_in_run
    row_labels_top = {}
    local_abs_metric = np.abs(chi2_scope - nvalid_scope.astype(float))
    local_order = np.argsort(local_abs_metric, kind="stable")
    local_inverse_rank = np.empty_like(local_order)
    local_inverse_rank[local_order] = np.arange(local_order.size)
    row_labels_percentile = {}
    for local_index, global_index in enumerate(indices):
        metadata = (
            f"run {int(run_ids[global_index])} / sample {int(batch_ids[global_index])}\n"
            f"init {float(source_init_values[int(run_ids[global_index])]):g}"
        )
        row_labels_top[local_index] = (
            f"#{int(selected_rank[global_index])}\n{metadata}"
        )
        percentile = int(
            np.clip(
                round(100.0 * (float(local_inverse_rank[local_index]) + 1.0) / float(max(indices.size, 1))),
                1,
                100,
            )
        )
        row_labels_percentile[local_index] = f"{percentile}\n{metadata}"

    common = dict(
        root=output_dir,
        y_n=target_scope,
        full_src_samples=source_scope.unsqueeze(0),
        full_conv_samples=convergence_scope.unsqueeze(0),
        full_lens_light_samples=(
            None if light_scope is None else light_scope.unsqueeze(0)
        ),
        full_y_samples=yhat_scope.unsqueeze(0),
        full_y_source_only_samples=(
            None if ysrc_scope is None else ysrc_scope.unsqueeze(0)
        ),
        sigma=sigma_scope,
        eval_mask=mask_scope,
        source_plane_labels=source_plane_labels,
        display_y_n=display_scope,
        full_y_display_samples=yhat_display_scope.unsqueeze(0),
        display_valid_mask=display_mask_scope,
        best_run_per_sample=np.zeros(indices.size, dtype=int),
        chi2_per_sample=chi2_scope,
        chi2_per_valid_sample=chi2_per_valid_scope,
        valid_pixel_count_per_sample=nvalid_scope,
        n_samples=n_rows,
        ascending=True,
        rank_by="abs_chi2_minus_nu",
        sampler_label=sampler_label,
        panel_mode=panel_mode,
        fov_source_arcsec=source_fov,
        source_grid_center=source_grid_center,
        fov_conv_arcsec=convergence_fov,
        fov_light_arcsec=lens_light_fov,
        fov_meas_arcsec=measurement_fov,
    )
    plot_observation_chi2_ranked_grid(
        **common,
        row_labels=row_labels_top,
        rank_column_title="Rank",
        rank_mode="top",
        out_name="ranked_grid_top10.png",
    )
    plot_observation_chi2_ranked_grid(
        **common,
        row_labels=row_labels_percentile,
        rank_column_title="Percentile",
        rank_mode="percentile",
        out_name="ranked_grid_percentile.png",
    )


def save_observation_evaluation(
    *,
    root: Path,
    y_n: torch.Tensor,
    sigma,
    eval_mask,
    full_y_samples: torch.Tensor,
    full_y_source_only_samples: Optional[torch.Tensor],
    full_y_source_only_pre_psf_samples: Optional[torch.Tensor] = None,
    full_source_samples: torch.Tensor,
    full_convergence_samples: torch.Tensor,
    full_lens_light_samples: Optional[torch.Tensor],
    full_source_amplitudes: Optional[torch.Tensor],
    full_lens_light_amplitudes: Optional[torch.Tensor],
    source_init_values: Sequence[float],
    source_pixel_scale: float,
    convergence_pixel_scale: float,
    lens_light_pixel_scale: float,
    source_fov: float,
    source_grid_center=(0.0, 0.0),
    convergence_fov: float,
    lens_light_fov: float,
    measurement_fov: float,
    panel_mode: str,
    sampler_label: str,
    top_k: int = 10,
    output_dir: Optional[Path] = None,
    excluded_sample_ids: Optional[Iterable[str]] = None,
    write_cache: bool = True,
    copy_notebook: bool = True,
    measurement_center_yx: Optional[Tuple[float, float]] = None,
    measurement_shape_hw: Optional[Tuple[int, int]] = None,
    canonical_state: Optional[str] = None,
    lens_light_reference: Optional[torch.Tensor] = None,
    lens_light_reference_label: str = "full lens-light reference",
    source_plane_labels=None,
    display_y_n=None,
    full_y_display_samples=None,
    display_valid_mask=None,
    production_config=None,
    observation_meta=None,
    lens_light_reference_geometry=None,
    lens_light_reference_measurement=None,
    production_arc_mask=None,
    observation_arc_mask_correction=None,
    component_ownership=None,
    final_state_coherence=None,
    build_production: bool = True,
    intensity_endpoint_statistics=None,
    per_run_figures: bool = True,
) -> Dict[str, object]:
    """Evaluate a physical-system ensemble, preserving every logical run.

    per_run_figures controls redundant run-scoped figures only; ranking, source
    geometry, scalar tables and the complete production cache remain exhaustive.
    """
    root = Path(root)
    automatic = output_dir is None
    evaluation_dir = root / "evaluation" if automatic else Path(output_dir)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    root_scope_dir = root if automatic else evaluation_dir
    if intensity_endpoint_statistics is None:
        from utils.intensity_diagnostics import load_endpoints
        from utils.postprocess_guard import run_nonfatal_postprocess

        intensity_endpoint_statistics = run_nonfatal_postprocess(
            load_endpoints, root, root=root, stage="evaluation.intensity_statistics", default=None
        )

    src = _as_cpu_tensor(full_source_samples)
    conv = _as_cpu_tensor(full_convergence_samples)
    light = _as_cpu_tensor(full_lens_light_samples)
    yhat = _as_cpu_tensor(full_y_samples)
    ysrc = _as_cpu_tensor(full_y_source_only_samples)
    ysrc_pre_psf = _as_cpu_tensor(full_y_source_only_pre_psf_samples)
    display_y = _as_cpu_tensor(display_y_n)
    yhat_display = _as_cpu_tensor(full_y_display_samples)
    display_mask = _as_cpu_tensor(display_valid_mask)
    amp_source = _as_cpu_tensor(full_source_amplitudes)
    amp_lens_light = _as_cpu_tensor(full_lens_light_amplitudes)
    lens_reference = _as_cpu_tensor(lens_light_reference)
    if lens_reference is not None:
        if lens_reference.ndim == 3:
            lens_reference = lens_reference.unsqueeze(0)
        if lens_reference.ndim != 4:
            raise ValueError(
                f"lens_light_reference must be [B,C,H,W] or [C,H,W], got {tuple(lens_reference.shape)}"
            )
    if yhat is None or src is None or conv is None:
        raise ValueError(
            "Observation evaluation requires source, convergence, and forward samples"
        )
    if yhat.ndim != 5:
        raise ValueError(
            f"Expected full_y_samples [R,B,C,H,W], got {tuple(yhat.shape)}"
        )
    for name, tensor in (
        ("full_source_samples", src),
        ("full_convergence_samples", conv),
        ("full_lens_light_samples", light),
        ("full_y_source_only_samples", ysrc),
        ("full_y_source_only_pre_psf_samples", ysrc_pre_psf),
    ):
        if tensor is not None and tensor.ndim != 5:
            raise ValueError(
                f"Expected {name} [R,B,C,H,W], got {tuple(tensor.shape)}. "
                "This usually indicates that run/batch amplitude broadcasting "
                "introduced an extra candidate dimension before evaluation."
            )
    for name, tensor in (
        ("full_source_amplitudes", amp_source),
        ("full_lens_light_amplitudes", amp_lens_light),
    ):
        if tensor is not None and tensor.ndim != 5:
            raise ValueError(
                f"Expected {name} [R,B,C,1,1], got {tuple(tensor.shape)}"
            )

    runs, batch = int(yhat.shape[0]), int(yhat.shape[1])
    if display_y is None:
        display_y = _as_cpu_tensor(y_n)
    # Display observations follow the same singleton-batch semantics as the
    # likelihood observation below: [C,H,W] or [1,C,H,W] is one measured image
    # shared by all candidates, while [B,C,H,W] is already candidate-aligned.
    display_y = _expand_observation_batch(display_y, batch)
    if yhat_display is None:
        yhat_display = yhat
    if yhat_display.ndim != 5 or tuple(yhat_display.shape[:2]) != (runs, batch):
        raise ValueError(
            f"full_y_display_samples must resolve to [R,B,C,H,W], got {tuple(yhat_display.shape)}"
        )
    if display_mask is not None:
        if display_mask.ndim == 3:
            display_mask = display_mask.unsqueeze(0).expand(batch, -1, -1, -1).clone()
        if display_mask.ndim != 4 or int(display_mask.shape[0]) != batch:
            raise ValueError(
                f"display_valid_mask must resolve to [B,C,H,W], got {tuple(display_mask.shape)}"
            )
    if source_plane_labels is not None:
        source_plane_labels = [str(v) for v in source_plane_labels]
        if len(source_plane_labels) != int(src.shape[2]):
            raise ValueError(
                f"source_plane_labels P={len(source_plane_labels)} do not match source sample channels C={int(src.shape[2])}"
            )
    if len(source_init_values) != runs:
        raise ValueError(
            f"source_init_values length {len(source_init_values)} does not match runs={runs}"
        )
    for name, tensor in (
        ("full_source_samples", src),
        ("full_convergence_samples", conv),
        ("full_lens_light_samples", light),
        ("full_y_source_only_samples", ysrc),
        ("full_y_source_only_pre_psf_samples", ysrc_pre_psf),
        ("full_source_amplitudes", amp_source),
        ("full_lens_light_amplitudes", amp_lens_light),
    ):
        if tensor is not None and tuple(tensor.shape[:2]) != (runs, batch):
            raise ValueError(
                f"{name} first dimensions must be [R={runs},B={batch}], "
                f"got {tuple(tensor.shape[:2])}"
            )

    y_observation = _expand_observation_batch(y_n, batch)
    sigma_batch = _expand_optional_batch(sigma, batch)
    mask_batch = _expand_optional_batch(eval_mask, batch)
    y_target_flat = y_observation.unsqueeze(0).expand(
        runs, -1, -1, -1, -1
    ).reshape(runs * batch, *y_observation.shape[1:])
    sigma_flat = sigma_batch
    if sigma_batch is not None and sigma_batch.ndim == 4:
        sigma_flat = sigma_batch.unsqueeze(0).expand(
            runs, -1, -1, -1, -1
        ).reshape(runs * batch, *sigma_batch.shape[1:])
    mask_flat = mask_batch
    if mask_batch is not None and mask_batch.ndim == 4:
        mask_flat = mask_batch.unsqueeze(0).expand(
            runs, -1, -1, -1, -1
        ).reshape(runs * batch, *mask_batch.shape[1:])

    display_y_flat = display_y.unsqueeze(0).expand(
        runs, -1, -1, -1, -1
    ).reshape(runs * batch, *display_y.shape[1:])
    flat_y_display = yhat_display.reshape(runs * batch, *yhat_display.shape[2:])
    display_mask_flat = display_mask
    if display_mask is not None:
        display_mask_flat = display_mask.unsqueeze(0).expand(
            runs, -1, -1, -1, -1
        ).reshape(runs * batch, *display_mask.shape[1:])

    flat_y = yhat.reshape(runs * batch, *yhat.shape[2:])
    flat_ysrc_pre_psf = (
        None
        if ysrc_pre_psf is None
        else ysrc_pre_psf.reshape(runs * batch, *ysrc_pre_psf.shape[2:])
    )
    flat_src = src.reshape(runs * batch, *src.shape[2:])
    flat_conv = conv.reshape(runs * batch, *conv.shape[2:])
    flat_light = (
        None if light is None else light.reshape(runs * batch, *light.shape[2:])
    )
    flat_ysrc = (
        None if ysrc is None else ysrc.reshape(runs * batch, *ysrc.shape[2:])
    )
    flat_amp_source = (
        None
        if amp_source is None
        else amp_source.reshape(runs * batch, *amp_source.shape[2:])
    )
    flat_amp_lens_light = (
        None
        if amp_lens_light is None
        else amp_lens_light.reshape(runs * batch, *amp_lens_light.shape[2:])
    )

    chi2_t, nvalid_t, chi2_per_valid_t = measurement_chi2_torch(
        flat_y, y_target_flat, sigma_flat, mask_flat
    )
    chi2 = chi2_t.numpy().astype(float)
    nvalid = nvalid_t.numpy().astype(int)
    chi2_per_valid = chi2_per_valid_t.numpy().astype(float)
    chi2_minus_nu = chi2 - nvalid.astype(float)
    abs_chi2_minus_nu = np.abs(chi2_minus_nu)

    er = einstein_radius_hard(
        _collapse_channels(flat_conv), convergence_pixel_scale
    ).numpy().astype(float)
    source_hlr = half_light_radius(
        _collapse_channels(flat_src), source_pixel_scale
    ).numpy().astype(float)
    lens_hlr = (
        np.full(runs * batch, np.nan, dtype=float)
        if flat_light is None
        else half_light_radius(
            _collapse_channels(flat_light), lens_light_pixel_scale
        ).numpy().astype(float)
    )
    source_amplitude = (
        np.full(runs * batch, np.nan, dtype=float)
        if flat_amp_source is None
        else flat_amp_source.reshape(runs * batch, -1)
        .mean(dim=1)
        .numpy()
        .astype(float)
    )
    lens_light_amplitude = (
        np.full(runs * batch, np.nan, dtype=float)
        if flat_amp_lens_light is None
        else flat_amp_lens_light.reshape(runs * batch, -1)
        .mean(dim=1)
        .numpy()
        .astype(float)
    )

    run_ids = np.repeat(np.arange(runs, dtype=int), batch)
    batch_ids = np.tile(np.arange(batch, dtype=int), runs)
    sample_ids = np.asarray(
        [
            f"run{run_id:04d}_sample{sample_id:04d}"
            for run_id, sample_id in zip(run_ids, batch_ids)
        ]
    )
    accepted, reasons = _robust_er_acceptance(er)
    excluded = set(excluded_sample_ids or [])
    for index, sample_id in enumerate(sample_ids):
        if sample_id in excluded:
            accepted[index] = False
            reasons[index] = "manual_exclusion"
    finite_required = (
        np.isfinite(chi2)
        & np.isfinite(chi2_per_valid)
        & np.isfinite(abs_chi2_minus_nu)
    )
    for index in np.flatnonzero(~finite_required):
        accepted[index] = False
        reasons[int(index)] = "nonfinite_chi2"

    rank_in_run = _rank_metric_within_run(
        abs_chi2_minus_nu, accepted, run_ids
    )
    rank_global = _rank_metric(abs_chi2_minus_nu, accepted)
    rows: List[Dict[str, object]] = []
    for index in range(runs * batch):
        rows.append(
            {
                "rank_abs_chi2_minus_nu_global": (
                    "" if rank_global[index] < 0 else int(rank_global[index])
                ),
                "rank_abs_chi2_minus_nu_in_run": (
                    "" if rank_in_run[index] < 0 else int(rank_in_run[index])
                ),
                "run_id": int(run_ids[index]),
                "sample_id": str(sample_ids[index]),
                "source_init_amplitude": float(
                    source_init_values[int(run_ids[index])]
                ),
                "accepted": bool(accepted[index]),
                "rejection_reason": reasons[index],
                "chi2": float(chi2[index]),
                "nu": int(nvalid[index]),
                "chi2_minus_nu": float(chi2_minus_nu[index]),
                "abs_chi2_minus_nu": float(abs_chi2_minus_nu[index]),
                "chi2_per_valid_pixel": float(chi2_per_valid[index]),
                "einstein_radius": float(er[index]),
                "source_hlr": float(source_hlr[index]),
                "lens_light_hlr": float(lens_hlr[index]),
                "source_amplitude": float(source_amplitude[index]),
                "lens_light_amplitude": float(lens_light_amplitude[index]),
            }
        )
    # Preserve canonical run/sample order for the additive production catalogue.
    # The historical chi2 table below remains sorted exactly as before.
    candidate_rows = [dict(row) for row in rows]
    rows.sort(
        key=lambda row: (
            not bool(row["accepted"]),
            int(row["rank_abs_chi2_minus_nu_global"])
            if row["rank_abs_chi2_minus_nu_global"] != ""
            else 10**9,
            str(row["sample_id"]),
        )
    )
    ranking_fields = list(rows[0].keys()) if rows else []
    ranking_path = (
        root / "chi2_ranking.tsv"
        if automatic
        else evaluation_dir / "chi2_ranking.tsv"
    )
    _write_tsv(ranking_path, rows, ranking_fields)

    if observation_arc_mask_correction is not None:
        from utils.observation_arc_mask import save_arc_mask_diagnostic
        from utils.postprocess_guard import run_nonfatal_postprocess
        run_nonfatal_postprocess(
            save_arc_mask_diagnostic, observation_arc_mask_correction,
            root_scope_dir / "diagnostics" / "observation_arc_mask",
            root=root, stage="evaluation.arc_mask_correction",
        )

    source_geometry_root = root / "diagnostics" / "source_grid_geometry"
    source_geometry_rows: List[Dict[str, object]] = []
    for index in range(runs * batch):
        run_id = int(run_ids[index])
        sample_id = int(batch_ids[index])
        sample_label = str(sample_ids[index])
        sample_dir = (
            source_geometry_root
            / f"sample{sample_id:05d}"
            / f"run{run_id:04d}"
        )
        geometry_metrics = _save_source_grid_geometry_diagnostic(
            output_dir=sample_dir,
            source_image=flat_src[index],
            source_fov=source_fov,
            source_grid_center=source_grid_center,
            sample_label=sample_label,
        )
        scalar_metrics = {
            key: value
            for key, value in geometry_metrics.items()
            if key != "source"
        }
        source_geometry_rows.append(
            {
                "sample_id": sample_label,
                "run_id": run_id,
                "sample_index": sample_id,
                "accepted": bool(accepted[index]),
                "rejection_reason": reasons[index],
                **scalar_metrics,
            }
        )
    if source_geometry_rows:
        _write_tsv(
            source_geometry_root / "source_grid_geometry_summary.tsv",
            source_geometry_rows,
            list(source_geometry_rows[0].keys()),
        )

    accepted_global = np.flatnonzero(accepted)
    if accepted_global.size:
        representative = int(accepted_global[np.argmin(abs_chi2_minus_nu[accepted_global])])
        representative_dir = source_geometry_root / "representative"
        _save_source_grid_geometry_diagnostic(
            output_dir=representative_dir,
            source_image=flat_src[representative],
            source_fov=source_fov,
            source_grid_center=source_grid_center,
            sample_label=str(sample_ids[representative]),
        )
        # Preserve the historical root-level filenames as explicit representative
        # aliases while the sample/run-scoped artifacts above are canonical.
        for name in ("source_grid_geometry_final.png", "source_grid_geometry_final.npz"):
            shutil.copy2(representative_dir / name, source_geometry_root / name)
    _save_ranked_grids_for_scope(
        output_dir=root_scope_dir,
        candidate_indices=accepted_global,
        run_ids=run_ids,
        batch_ids=batch_ids,
        rank_global=rank_global,
        rank_in_run=rank_in_run,
        source_init_values=source_init_values,
        y_target_flat=y_target_flat,
        sigma_flat=sigma_flat,
        mask_flat=mask_flat,
        src_flat=flat_src,
        conv_flat=flat_conv,
        light_flat=flat_light,
        yhat_flat=flat_y,
        ysrc_flat=flat_ysrc,
        chi2=chi2,
        chi2_per_valid=chi2_per_valid,
        nvalid=nvalid,
        top_k=top_k,
        sampler_label=sampler_label,
        panel_mode=panel_mode,
        source_fov=source_fov,
        source_grid_center=source_grid_center,
        convergence_fov=convergence_fov,
        lens_light_fov=lens_light_fov,
        measurement_fov=measurement_fov,
        use_global_rank=True,
        source_plane_labels=source_plane_labels,
        display_y_flat=display_y_flat,
        yhat_display_flat=flat_y_display,
        display_mask_flat=display_mask_flat,
    )

    for run_id in (range(runs) if per_run_figures else ()):
        run_dir = evaluation_dir / f"run{run_id:04d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_indices = np.flatnonzero(accepted & (run_ids == run_id))
        _save_ranked_grids_for_scope(
            output_dir=run_dir,
            candidate_indices=run_indices,
            run_ids=run_ids,
            batch_ids=batch_ids,
            rank_global=rank_global,
            rank_in_run=rank_in_run,
            source_init_values=source_init_values,
            y_target_flat=y_target_flat,
            sigma_flat=sigma_flat,
            mask_flat=mask_flat,
            src_flat=flat_src,
            conv_flat=flat_conv,
            light_flat=flat_light,
            yhat_flat=flat_y,
            ysrc_flat=flat_ysrc,
            chi2=chi2,
            chi2_per_valid=chi2_per_valid,
            nvalid=nvalid,
            top_k=top_k,
            sampler_label=sampler_label,
            panel_mode=panel_mode,
            source_fov=source_fov,
            convergence_fov=convergence_fov,
            lens_light_fov=lens_light_fov,
            measurement_fov=measurement_fov,
            use_global_rank=False,
            source_plane_labels=source_plane_labels,
            display_y_flat=display_y_flat,
            yhat_display_flat=flat_y_display,
            display_mask_flat=display_mask_flat,
        )

    scalar_metrics = {
        "einstein_radius": er,
        "source_hlr": source_hlr,
        "lens_light_hlr": lens_hlr,
        "source_amplitude": source_amplitude,
        "lens_light_amplitude": lens_light_amplitude,
    }
    summary_rows = _scalar_summary_rows(
        run_ids,
        batch_ids,
        source_init_values,
        accepted,
        chi2,
        chi2_minus_nu,
        abs_chi2_minus_nu,
        scalar_metrics,
    )
    summary_fields = list(summary_rows[0].keys()) if summary_rows else []
    _write_tsv(evaluation_dir / "scalar_summary.tsv", summary_rows, summary_fields)

    convergence_center = None
    lens_light_center = None
    if measurement_center_yx is not None and measurement_shape_hw is not None:
        measurement_pixel_scale = float(measurement_fov) / float(measurement_shape_hw[-1] - 1)
        convergence_center = map_center_yx_between_grids(
            measurement_center_yx,
            measurement_shape_hw,
            tuple(flat_conv.shape[-2:]),
            source_pixel_scale=measurement_pixel_scale,
            target_pixel_scale=convergence_pixel_scale,
        )
        if flat_light is not None:
            lens_light_center = map_center_yx_between_grids(
                measurement_center_yx,
                measurement_shape_hw,
                tuple(flat_light.shape[-2:]),
                source_pixel_scale=measurement_pixel_scale,
                target_pixel_scale=lens_light_pixel_scale,
            )

    _plot_profile_summary(
        root_scope_dir / "source_radial_profiles.png",
        flat_src,
        accepted,
        run_ids,
        source_init_values,
        source_pixel_scale,
        "Observation source radial profiles",
        center_yx=None,
        include_pooled=True,
        include_run_medians=True,
    )
    _plot_profile_summary(
        root_scope_dir / "convergence_radial_profiles.png",
        flat_conv,
        accepted,
        run_ids,
        source_init_values,
        convergence_pixel_scale,
        "Observation convergence radial profiles",
        center_yx=convergence_center,
        include_pooled=True,
        include_run_medians=True,
    )
    if flat_light is not None:
        _plot_profile_summary(
            root_scope_dir / "lens_light_radial_profiles.png",
            flat_light,
            accepted,
            run_ids,
            source_init_values,
            lens_light_pixel_scale,
            "Observation lens-light radial profiles",
            center_yx=lens_light_center,
            include_pooled=True,
            include_run_medians=True,
            reference_maps=lens_reference,
            reference_label=lens_light_reference_label,
        )

    for run_id in range(runs):
        run_flat = np.arange(run_id * batch, (run_id + 1) * batch, dtype=int)
        accepted_run = accepted[run_flat]
        run_dir = evaluation_dir / f"run{run_id:04d}"
        local_run_ids = np.zeros(batch, dtype=int)
        local_init_values = [float(source_init_values[run_id])]
        if per_run_figures:
            _plot_profile_summary(
                run_dir / "source_radial_profiles.png",
                src[run_id],
                accepted_run,
                local_run_ids,
                local_init_values,
                source_pixel_scale,
                f"Run {run_id} source radial profiles",
                center_yx=None,
                include_pooled=True,
                include_run_medians=False,
            )
            _plot_profile_summary(
                run_dir / "convergence_radial_profiles.png",
                conv[run_id],
                accepted_run,
                local_run_ids,
                local_init_values,
                convergence_pixel_scale,
                f"Run {run_id} convergence radial profiles",
                center_yx=convergence_center,
                include_pooled=True,
                include_run_medians=False,
            )
            if light is not None:
                _plot_profile_summary(
                    run_dir / "lens_light_radial_profiles.png",
                    light[run_id],
                    accepted_run,
                    local_run_ids,
                    local_init_values,
                    lens_light_pixel_scale,
                    f"Run {run_id} lens-light radial profiles",
                    center_yx=lens_light_center,
                    include_pooled=True,
                    include_run_medians=False,
                    reference_maps=lens_reference,
                    reference_label=lens_light_reference_label,
                )
        run_summary = [
            row for row in summary_rows if row["group"] == f"run{run_id:04d}"
        ]
        if run_summary:
            _write_tsv(
                run_dir / "scalar_summary.tsv",
                run_summary,
                list(run_summary[0].keys()),
            )

    cache_path = evaluation_dir / "evaluation_data.pt" if not automatic else root / "evaluation" / "evaluation_data.pt"
    if write_cache:
        from utils.evaluation_cache_contract import build_evaluation_cache_contract

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_payload = {
                "per_run_figures": bool(per_run_figures),
                "y_n": y_observation[0:1],
                "sigma": sigma_batch,
                "eval_mask": mask_batch,
                "full_y_samples": yhat,
                "full_y_source_only_samples": ysrc,
                "full_y_source_only_pre_psf_samples": ysrc_pre_psf,
                "full_source_samples": src,
                "full_convergence_samples": conv,
                "full_lens_light_samples": light,
                "intensity_endpoint_statistics": intensity_endpoint_statistics,
                "full_source_amplitudes": amp_source,
                "full_lens_light_amplitudes": amp_lens_light,
                "lens_light_reference": lens_reference,
                "lens_light_reference_label": str(lens_light_reference_label),
                "source_init_values": list(map(float, source_init_values)),
                "pixel_scales": {
                    "source": float(source_pixel_scale),
                    "convergence": float(convergence_pixel_scale),
                    "lens_light": float(lens_light_pixel_scale),
                },
                "fovs": {
                    "source": float(source_fov),
                    "convergence": float(convergence_fov),
                    "lens_light": float(lens_light_fov),
                    "measurement": float(measurement_fov),
                },
                "grid_geometry": {
                    "schema_version": 1,
                    "semantics": "resolved_pixel_scale",
                    "measurement": {
                        "pixels": int(y_observation.shape[-1]),
                        "pixel_scale_arcsec": float(measurement_fov) / float(max(int(y_observation.shape[-1]) - 1, 1)),
                        "center_span_arcsec": float(measurement_fov),
                        "footprint_span_arcsec": float(y_observation.shape[-1]) * float(measurement_fov) / float(max(int(y_observation.shape[-1]) - 1, 1)),
                    },
                    "source": {
                        "pixels": int(src.shape[-1]),
                        "pixel_scale_arcsec": float(source_pixel_scale),
                        "center_x_arcsec": float(source_grid_center[0]),
                        "center_y_arcsec": float(source_grid_center[1]),
                        "center_span_arcsec": float(src.shape[-1] - 1) * float(source_pixel_scale),
                        "footprint_span_arcsec": float(src.shape[-1]) * float(source_pixel_scale),
                    },
                    "convergence": {
                        "pixels": int(conv.shape[-1]),
                        "pixel_scale_arcsec": float(convergence_pixel_scale),
                        "center_span_arcsec": float(conv.shape[-1] - 1) * float(convergence_pixel_scale),
                        "footprint_span_arcsec": float(conv.shape[-1]) * float(convergence_pixel_scale),
                    },
                    "lens_light": {
                        "pixels": int(src.shape[-1] if light is None else light.shape[-1]),
                        "pixel_scale_arcsec": float(lens_light_pixel_scale),
                        "center_span_arcsec": float((src.shape[-1] if light is None else light.shape[-1]) - 1) * float(lens_light_pixel_scale),
                        "footprint_span_arcsec": float(src.shape[-1] if light is None else light.shape[-1]) * float(lens_light_pixel_scale),
                    },
                },
                "source_grid_center": [
                    float(source_grid_center[0]),
                    float(source_grid_center[1]),
                ],
                "panel_mode": str(panel_mode),
                "sampler_label": str(sampler_label),
                "measurement_center_yx": measurement_center_yx,
                "measurement_shape_hw": measurement_shape_hw,
                "sample_maps_are_amplitude_scaled_physical": True,
                "scalar_measurement_version": SCALAR_MEASUREMENT_VERSION,
                "ranking_metric": "abs_chi2_minus_nu",
                "chi2_definition": "raw_sum_over_valid_pixels",
                "nu_definition": "valid_image_plane_likelihood_elements",
                "canonical_state": canonical_state,
                "production_config": _plain_production_config(production_config),
                "observation_meta": _plain_production_config(observation_meta),
                "production_candidate_rows": candidate_rows,
                "production_source_geometry_rows": source_geometry_rows,
                "lens_light_reference_geometry": _cpu_mapping(lens_light_reference_geometry),
                "lens_light_reference_measurement": _as_cpu_tensor(lens_light_reference_measurement),
                "production_arc_mask": _as_cpu_tensor(production_arc_mask),
                "observation_arc_mask_correction": (
                    None if observation_arc_mask_correction is None else {
                        "metadata": observation_arc_mask_correction["metadata"],
                        "original": _as_cpu_tensor(observation_arc_mask_correction["original"]),
                        "effective": _as_cpu_tensor(observation_arc_mask_correction["effective"]),
                    }
                ),
                "component_ownership": _plain_production_config(component_ownership),
                "final_state_coherence": _plain_production_config(final_state_coherence),
            }
        cache_payload["evaluation_cache_contract"] = build_evaluation_cache_contract(cache_payload)
        torch.save(cache_payload, cache_path)


    production_result = None
    if automatic and production_config is not None and bool(build_production):
        multi_source = source_plane_labels is not None and len(source_plane_labels) > 1
        if multi_source:
            print(
                "[production] Skipping ordinary single-source production report for multi-source-plane observation; "
                "J0946-style reporting requires its explicit reference-plane convention.",
                flush=True,
            )
        else:
            production_result = build_production_report(
                root=root,
                candidate_rows=candidate_rows,
                source_geometry_rows=source_geometry_rows,
                y_target_flat=y_target_flat,
                sigma_flat=sigma_flat,
                mask_flat=mask_flat,
                full_y_flat=flat_y,
                source_only_flat=flat_ysrc,
                source_only_pre_psf_flat=flat_ysrc_pre_psf,
                source_flat=flat_src,
                convergence_flat=flat_conv,
                lens_light_flat=flat_light,
                source_pixel_scale=source_pixel_scale,
                convergence_pixel_scale=convergence_pixel_scale,
                lens_light_pixel_scale=lens_light_pixel_scale,
                measurement_center_yx=measurement_center_yx,
                measurement_shape_hw=measurement_shape_hw,
                production_config=production_config,
                observation_meta=observation_meta,
                lens_light_reference_geometry=lens_light_reference_geometry,
                lens_light_reference_measurement=lens_light_reference_measurement,
                lens_light_reference=lens_light_reference,
                measurement_pixel_scale=(
                    float(measurement_fov) / float(max(int(y_observation.shape[-1]) - 1, 1))
                ),
                arc_mask=production_arc_mask,
                component_ownership=component_ownership,
                intensity_endpoint_statistics=intensity_endpoint_statistics,
                intensity_amplitudes={"source": flat_amp_source, "lens_light": flat_amp_lens_light},
            )

    if copy_notebook:
        notebook = (
            Path(__file__).resolve().parents[1]
            / "notebooks"
            / "observation_filter_and_replot.ipynb"
        )
        if notebook.exists():
            shutil.copy2(notebook, root / "filter_and_replot.ipynb")

    best_indices_by_run: Dict[int, int] = {}
    for run_id in range(runs):
        idx = np.flatnonzero(accepted & (run_ids == run_id))
        if idx.size:
            best_indices_by_run[run_id] = int(
                idx[np.argmin(abs_chi2_minus_nu[idx])]
            )

    return {
        "evaluation_dir": evaluation_dir,
        "ranking_table": ranking_path,
        "accepted": accepted,
        "best_indices_by_run": best_indices_by_run,
        "production": production_result,
        "best_index_global": (
            None
            if not accepted_global.size
            else int(
                accepted_global[
                    np.argmin(abs_chi2_minus_nu[accepted_global])
                ]
            )
        ),
    }


def replot_observation_evaluation_from_cache(
    result_root: Path,
    *,
    excluded_sample_ids: Optional[Iterable[str]] = None,
    output_label: str = "manual_filter_01",
    top_k: int = 10,
) -> Dict[str, object]:
    """Regenerate observation evaluation after manual filtering."""
    result_root = Path(result_root)
    cache = torch.load(
        result_root / "evaluation" / "evaluation_data.pt", map_location="cpu"
    )
    output_dir = result_root / "manual_evaluation" / str(output_label)
    return save_observation_evaluation(
        root=result_root,
        per_run_figures=bool(cache.get("per_run_figures", True)),
        intensity_endpoint_statistics=cache.get("intensity_endpoint_statistics"),
        y_n=cache["y_n"],
        sigma=cache["sigma"],
        eval_mask=cache["eval_mask"],
        full_y_samples=cache["full_y_samples"],
        full_y_source_only_samples=cache.get("full_y_source_only_samples"),
        full_y_source_only_pre_psf_samples=cache.get("full_y_source_only_pre_psf_samples"),
        full_source_samples=cache["full_source_samples"],
        full_convergence_samples=cache["full_convergence_samples"],
        full_lens_light_samples=cache.get("full_lens_light_samples"),
        full_source_amplitudes=cache.get("full_source_amplitudes"),
        full_lens_light_amplitudes=cache.get("full_lens_light_amplitudes"),
        source_init_values=cache["source_init_values"],
        source_pixel_scale=cache["pixel_scales"]["source"],
        convergence_pixel_scale=cache["pixel_scales"]["convergence"],
        lens_light_pixel_scale=cache["pixel_scales"]["lens_light"],
        source_fov=cache["fovs"]["source"],
        source_grid_center=cache.get("source_grid_center", (0.0, 0.0)),
        convergence_fov=cache["fovs"]["convergence"],
        lens_light_fov=cache["fovs"]["lens_light"],
        measurement_fov=cache["fovs"]["measurement"],
        panel_mode=cache["panel_mode"],
        sampler_label=cache["sampler_label"],
        top_k=top_k,
        output_dir=output_dir,
        excluded_sample_ids=excluded_sample_ids,
        write_cache=False,
        copy_notebook=False,
        measurement_center_yx=cache.get("measurement_center_yx"),
        measurement_shape_hw=cache.get("measurement_shape_hw"),
        canonical_state=cache.get("canonical_state"),
        observation_arc_mask_correction=cache.get("observation_arc_mask_correction"),
    )
