"""Mock GT-vs-reconstruction lens-mass scalar diagnostics.

These diagnostics mirror the angular/dimensionless mass summaries used by
observation production without importing observation-mode ER grouping, manual
review, cosmological conversions, or physical source-size interpretation.
"""

from __future__ import annotations

from utils.mock_figure_cohort import mass_structure_plot_cohort

from utils.publication_style import paper_legend

import csv
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from utils.lens_mass_scalars import (
    axial_mean_deg,
    folded_pa_difference_deg,
    model_xy_to_grid_yx,
    signed_pa_difference_deg,
    summarize_lens_mass_map,
    mass_window_config, fit_mass_windows, mass_window_rows, save_mass_window_rows,
)
from utils.epl_reference import build_mock_mass_references, validate_mass_references
from utils.lensing_quantities import einstein_radius_hard
from utils.post_eval_figure_io import save_analytic_figure
from utils.mock_reporting_plotting import (report_style, draw_recovery_density,
    binned_percentiles, DENSITY_CMAP,
    PAPER_WIDTH_IN, plot_error_histogram, error_legend_handles, legend_kwargs,
    panel_label, separate_joined_ticks, finish_paper_figure, style_axis, style_density, density_line,
    MEDIAN_COLOR, PERCENTILE_COLOR, PERCENTILE_LABEL, ZERO_COLOR, count_colorbar,
    SUPPLEMENTARY_WIDTH_IN, _recovery_series, plot_conditional_error, RADIUS_DISPLAY,
    view_counts, MINIMUM_BIN_SYSTEMS, MASS_DISPLAY, share_system_count_axes,
    apply_display_axis, set_numeric_x_axis, draw_gt_bin_support, gt_bin_support)


_GLOBAL_KEYS = (
    "effective_epl_q",
    "effective_epl_gamma_prime",
    "effective_epl_pa_image_deg",
    "effective_epl_mismatch",
    "effective_epl_robust_cost_per_fit_pixel",
    "effective_epl_free_q",
    "effective_epl_free_gamma_prime",
    "effective_epl_free_pa_image_deg",
    "effective_epl_free_mismatch",
    "effective_epl_free_robust_cost_per_fit_pixel",
    "effective_epl_fixed_free_mismatch_improvement",
    "effective_epl_fixed_free_mismatch_improvement_fraction",
    "effective_epl_fixed_free_robust_cost_improvement",
    "effective_epl_fixed_free_delta_q",
    "effective_epl_fixed_free_delta_pa_deg",
    "effective_epl_fixed_free_delta_gamma_prime",
    "effective_mass_center_x_arcsec",
    "effective_mass_center_y_arcsec",
    "mass_light_offset_arcsec",
)


def _to_numpy(value):
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _map2d(value) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 3:
        return np.clip(arr, 0.0, None).sum(axis=0)
    if arr.ndim == 2:
        return np.clip(arr, 0.0, None)
    raise ValueError(f"expected [C,H,W] or [H,W], got {arr.shape}")


def _tensor_bhw(value) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if tensor.ndim == 4:
        tensor = tensor.clamp_min(0).sum(dim=1)
    elif tensor.ndim != 3:
        raise ValueError(f"expected [B,C,H,W] or [B,H,W], got {tuple(tensor.shape)}")
    return tensor.contiguous()


def _einstein_radius_chunked(value, pixel_scale: float, *, chunk_size: int = 128) -> np.ndarray:
    maps = _tensor_bhw(value)
    out = []
    for start in range(0, int(maps.shape[0]), int(chunk_size)):
        out.append(
            einstein_radius_hard(
                maps[start : start + int(chunk_size)],
                float(pixel_scale),
            ).detach().cpu()
        )
    return torch.cat(out, dim=0).numpy().astype(np.float64)


def _production_mass_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    production = dict(config.get("production", {}) or {})
    epl = dict(production.get("epl", {}) or {})
    radial = dict(production.get("radial_mass_structure", {}) or {})
    regions = dict(radial.get("summary_regions", {}) or {})
    return {
        "epl_fit_radius_re": tuple(float(v) for v in epl.get("fit_radius_re", [0.5, 1.5])),
        "epl_max_center_offset_re": float(epl.get("max_center_offset_re", 0.5)),
        "radial_range_re": tuple(float(v) for v in radial.get("radius_range_re", [0.2, 2.2])),
        "radial_annulus_width_re": float(radial.get("annulus_width_re", 0.2)),
        "radial_slope_window_re": float(radial.get("slope_window_re", 0.4)),
        "radial_min_shape_pixels": int(radial.get("min_shape_pixels", 24)),
        "radial_min_slope_bins": int(radial.get("min_slope_bins", 4)),
        "radial_summary_regions": {
            "inner": tuple(float(v) for v in regions.get("inner", [0.2, 0.5])),
            "einstein": tuple(float(v) for v in regions.get("einstein", [0.8, 1.2])),
            "outer": tuple(float(v) for v in regions.get("outer", [1.5, 2.0])),
        },
    }


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(str(key))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _safe_percentile(values, q):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.percentile(arr, q)) if arr.size else float("nan")


def _error_stats(values) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0,
            "median": np.nan,
            "p16": np.nan,
            "p84": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
        }
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "p16": float(np.percentile(arr, 16)),
        "p84": float(np.percentile(arr, 84)),
        "mae": float(np.mean(np.abs(arr))),
        "rmse": float(np.sqrt(np.mean(arr**2))),
    }


def _finite_pair(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def effective_epl_shape_tensor(q: float, pa_image_deg: float) -> np.ndarray:
    """Return a trace-normalized 2x2 ellipse-shape tensor.

    The tensor intentionally collapses to ``0.5 * I`` for ``q=1`` regardless
    of position angle, so the corresponding GT-vs-reconstruction mismatch is
    well behaved in the round-lens limit where PA itself is not identifiable.
    ``pa_image_deg`` follows the existing image-plane axial PA convention.
    """
    q = float(q)
    pa_image_deg = float(pa_image_deg)
    if not np.isfinite(q) or not np.isfinite(pa_image_deg) or q <= 0.0:
        return np.full((2, 2), np.nan, dtype=float)
    phi = np.deg2rad(pa_image_deg)
    c, s = float(np.cos(phi)), float(np.sin(phi))
    rotation = np.asarray([[c, -s], [s, c]], dtype=float)
    shape = rotation @ np.diag([1.0, q * q]) @ rotation.T
    trace = float(np.trace(shape))
    if not np.isfinite(trace) or trace <= 0.0:
        return np.full((2, 2), np.nan, dtype=float)
    return shape / trace


def effective_epl_shape_tensor_mismatch(
    q_rec: float,
    pa_rec_deg: float,
    q_gt: float,
    pa_gt_deg: float,
) -> float:
    """Frobenius mismatch between trace-normalized effective-EPL shapes."""
    rec = effective_epl_shape_tensor(q_rec, pa_rec_deg)
    gt = effective_epl_shape_tensor(q_gt, pa_gt_deg)
    if not np.isfinite(rec).all() or not np.isfinite(gt).all():
        return float("nan")
    return float(np.linalg.norm(rec - gt, ord="fro"))


def _mass_recovery_columns(*, gt_q, rec_q, gt_gamma, rec_gamma,
                           gt_pa, rec_pa, gt_q_for_pa, pa_error, pa_max_gt_axis_ratio=.85):
    """One paired eligibility owner for calibration histograms and bias curves."""
    gt_pa = np.asarray(gt_pa, dtype=float).ravel()
    pa_error = np.asarray(pa_error, dtype=float).ravel()
    pa_mask = (np.isfinite(gt_q_for_pa) & (np.asarray(gt_q_for_pa) < pa_max_gt_axis_ratio)
               & np.isfinite(rec_pa))
    specs = (
        (gt_q, rec_q, None, "Axis ratio", r"Ground truth $q$", r"Reconstructed $q$", r"$\Delta q$", MASS_DISPLAY["q"]),
        (gt_pa, gt_pa+pa_error, pa_mask, "Position angle", r"Ground truth $\phi$ [deg]", r"Reconstructed $\phi$ [deg]", r"$\Delta\phi$ [deg]", MASS_DISPLAY["pa"]),
        (gt_gamma, rec_gamma, None, "Effective density slope", r"Ground truth $\gamma'$", r"Reconstructed $\gamma'$", r"$\Delta\gamma'$", MASS_DISPLAY["gamma"]),
    )
    columns = []
    for gt, rec, mask, title, xlabel, ylabel, error_label, display in specs:
        # Preserve the supplied axial residual exactly: subtracting a locally
        # unwrapped PA would introduce avoidable cancellation at the boundary.
        errors = None
        if title == "Position angle":
            valid = np.isfinite(gt) & np.isfinite(rec) & pa_mask
            errors = pa_error[valid]
        gt, rec = _recovery_series(gt, rec, mask)
        columns.append(dict(gt=gt, rec=rec, errors=rec-gt if errors is None else errors,
                            title=title, xlabel=xlabel, ylabel=ylabel, error_label=error_label,
                            bounds=display["bounds"], y_bounds=display.get("y_bounds", display["bounds"]),
                            gt_bounds=display["bounds"],
                            ticks=np.asarray(display["ticks"]), edges=display["edges"],
                            error_bounds=display["error_bounds"], error_ticks=display["error_ticks"]))
    return columns


def _mass_display_audit(**parameters):
    return {column['title']: dict(
        bounds=list(column['bounds']), y_bounds=list(column['y_bounds']),
        ticks=column['ticks'].tolist(),
        bin_edges=column['edges'].tolist(), error_bounds=list(column['error_bounds']),
        error_ticks=list(column['error_ticks']),
        gt=view_counts(column['gt'], column['bounds']),
        reconstruction=view_counts(column['rec'], column['y_bounds']),
        error=view_counts(column['errors'], column['error_bounds']),
        systems_per_bin=np.histogram(column['gt'], column['edges'])[0].tolist(),
        bin_support=gt_bin_support(column['gt'], column['edges']))
        for column in _mass_recovery_columns(**parameters)}


@report_style
def _plot_mass_scalar_recovery(out_path, *, window_label=None, show_error_row=True, **parameters):
    columns = _mass_recovery_columns(**parameters)
    fig = plt.figure(figsize=(SUPPLEMENTARY_WIDTH_IN, 3.41 if show_error_row else 2.85))
    science_axes, densities, handles, count_axes, joined_ticks = [], [], [], [], []
    # Three columns need more tick-label clearance than the two-column overview.
    width = .198
    lower_bottom, lower_height = .62, .65
    upper_bottom = lower_bottom+lower_height if show_error_row else .52
    upper_height = width*fig.get_figwidth()
    for i, column in enumerate(columns):
        left = .095+.30*i
        upper = fig.add_axes((left, upper_bottom/fig.get_figheight(), width, upper_height/fig.get_figheight()))
        lower = (fig.add_axes((left, lower_bottom/fig.get_figheight(), width, lower_height/fig.get_figheight()), sharex=upper)
                 if show_error_row else None)
        density = draw_recovery_density(
            fig=fig, ax=upper, cax=None, gt=column['gt'], rec=column['rec'],
            xlabel='' if show_error_row else column['xlabel'], ylabel=column['ylabel'],
            title='Density slope' if column['title'] == 'Effective density slope' else column['title'],
            bounds=column['bounds'], y_bounds=column['y_bounds'],
            ticks=column['ticks'], bin_edges=column['edges'], show_legend=False)
        upper.yaxis.labelpad = 2
        if density is not None:
            densities.append(density)
            if not handles:
                handles = upper.get_legend_handles_labels()[0][:3]
        if column['title'] == 'Position angle':
            from matplotlib.ticker import MultipleLocator
            upper.set_xticks(column['ticks'])
            upper.yaxis.set_major_locator(MultipleLocator(30))
            upper.xaxis.set_minor_locator(MultipleLocator(15))
            upper.yaxis.set_minor_locator(MultipleLocator(15))
        panel_label(upper, chr(97+i), x=0., ha='left', offset_points=(0., 10.))
        science_axes.append(upper)
        if lower is not None:
            upper.tick_params(labelbottom=False, bottom=False)
            upper.spines['bottom'].set_visible(False)
            plot_conditional_error(lower, column['gt'], column['errors'],
                xlabel=column['xlabel'], ylabel=column['error_label'].replace('Axial ', ''), title='',
                bin_edges=column['edges'], xlim=column['bounds'], ticks=column['ticks'],
                ylim=column['error_bounds'], show_counts=True)
            count = fig.axes[-1]
            count_axes.append(count)
            # Seven evenly placed marks; label only the 2nd, centre and 6th.
            # The unlabeled extremes clear the joined upper/lower boundary.
            if column['title'] == 'Axis ratio':
                error_ticks = np.linspace(-.3, .3, 7)
                error_labels = ('', '-0.20', '', '0', '', '0.20', '')
            elif column['title'] == 'Position angle':
                error_ticks = np.arange(-45., 46., 15.)
                error_labels = ('', '-30', '', '0', '', '30', '')
            else:
                error_ticks = np.linspace(-.45, .45, 7)
                error_labels = ('', '-0.30', '', '0', '', '0.30', '')
            lower.set_yticks(error_ticks, labels=error_labels)
            if column['title'] == 'Effective density slope':
                lower.set_ylim(-.45, .45)
            lower.tick_params(top=False)
            lower.yaxis.label.set_fontsize(8)
            lower.yaxis.labelpad = 1
            # Match overview letter clearance in points, independent of panel size.
            panel_label(lower, chr(100+i), x=4.6/(72*upper_height),
                        y=1-4.7/(72*lower_height), ha='left', va='top')
            science_axes.append(lower)
            # With the compact error row, lift the upper endpoint label
            # while retaining the lower-row tick locations and labels.
            joined_ticks.extend(((upper,0,'bottom',.5), (count,1,'top',-2)))
    if count_axes:
        share_system_count_axes(count_axes)
        count_axes[-1].yaxis.label.set_fontsize(science_axes[-1].yaxis.label.get_fontsize())
        # All three lower panels retain the same right-hand count scale.
        # Show the tick marks on the first two panels without repeating the
        # numeric count labels, which belong to the rightmost panel only.
        for count_axis in count_axes[:-1]:
            count_axis.tick_params(axis="y", right=True, labelright=False)
    if densities:
        maximum = max(float(density.get_array().max()) for density in densities)
        for density in densities:
            density.set_clim(0, max(1., maximum))
        cax = fig.add_axes((.93, upper_bottom/fig.get_figheight(), .015, upper_height/fig.get_figheight()))
        bar = count_colorbar(fig, densities[0], cax=cax)
        bar.ax.set_title("Count", fontsize=9, pad=8)
        bar.ax.tick_params(labelsize=8.5)
        if show_error_row:
            joined_ticks.append((cax,0,'bottom',2))
    if joined_ticks:
        separate_joined_ticks(fig, *joined_ticks)
    top_legend = None
    if handles:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panel_top = max(ax.title.get_window_extent(renderer).y1 for ax in science_axes if ax.title.get_text())/fig.dpi
        top_legend = paper_legend(fig, handles, ['One-to-one', 'Median', PERCENTILE_LABEL],
                                loc='lower center', bbox_to_anchor=(.49, (panel_top+5/72)/fig.get_figheight()), ncol=3,
                                fontsize=8, **legend_kwargs())
    legend = (paper_legend(fig, handles=error_legend_handles(shaded=True, axes=science_axes), loc='lower center',
                         bbox_to_anchor=(.49,.02), single_row=True, fontsize=8, **legend_kwargs())
              if show_error_row else None)
    finish_paper_figure(fig, title='Mock: effective mass-parameter recovery'+(' — '+window_label if window_label else ''), axes=science_axes,
                        legend=legend, heading_artists=() if top_legend is None else (top_legend,))
    png, _ = save_analytic_figure(fig, out_path, bottom_legend=legend, trim_top=True); plt.close(fig); return png


@report_style
def _plot_mass_conditional_errors(out_path, *, window_label=None, **parameters):
    columns = _mass_recovery_columns(**parameters)
    fig, axes = plt.subplots(1, 3, figsize=(SUPPLEMENTARY_WIDTH_IN, 2.7))
    fig.subplots_adjust(left=.085, right=.935, top=.77, bottom=.29, wspace=.40)
    for i, (ax, column) in enumerate(zip(axes, columns)):
        xlim = column["gt_bounds"]
        plot_conditional_error(ax, column['gt'], column['errors'], xlabel=column['xlabel'],
                               ylabel=column['error_label'], title='Density slope' if column['title'] == 'Effective density slope' else column['title'], xlim=xlim,
                               bin_edges=column['edges'], ticks=column['ticks'],
                               ylim=column['error_bounds'], show_counts=True)
        ax.set_yticks(column['error_ticks'])
        if column['title'] == 'Position angle':
            from matplotlib.ticker import MultipleLocator
            ax.xaxis.set_minor_locator(MultipleLocator(15))
            ax.yaxis.set_major_locator(MultipleLocator(15))
        panel_label(ax, chr(97+i))
    share_system_count_axes(fig.axes[3:])
    fig.axes[-1].yaxis.labelpad = 1
    legend = paper_legend(fig, handles=error_legend_handles(shaded=True, axes=axes), loc='lower center', bbox_to_anchor=(.5,.02),
                        ncol=2, fontsize=8, **legend_kwargs())
    finish_paper_figure(fig, title='Mock: conditional effective mass-parameter bias'+(' — '+window_label if window_label else ''), axes=axes, legend=legend)
    png, _ = save_analytic_figure(fig, out_path, trim_top=True); plt.close(fig); return png


@report_style
def _plot_mass_error_distributions(out_path, q_error, gamma_error, pa_error, *, window_label=None):
    """One artifact pairs central detail with the complete finite-error tails."""
    from matplotlib.ticker import MultipleLocator
    fig, axes = plt.subplots(2, 3, figsize=(PAPER_WIDTH_IN, 5.8))
    fig.subplots_adjust(left=.075, right=.985, top=.83, bottom=.15, wspace=.25, hspace=.68)
    specs = ((q_error, r"$\Delta q$", "Axis-ratio error", MASS_DISPLAY["q"]),
             (gamma_error, r"$\Delta\gamma'$", "Density-slope error", MASS_DISPLAY["gamma"]),
             (pa_error, r"$\Delta\phi$ [deg]", "Position-angle error", MASS_DISPLAY["pa"]))
    for row in range(2):
        for col, (values, xlabel, title, display) in enumerate(specs):
            ax = axes[row, col]
            plot_error_histogram(ax, values, xlabel=xlabel, title=title if row == 0 else "",
                extent=display["error_bounds"] if row == 0 else None, allow_overflow=(row == 0))
            if col == 2:
                ax.xaxis.set_major_locator(MultipleLocator(15 if row == 0 else 30))
            if row == 0:
                set_numeric_x_axis(ax, bounds=display['error_bounds'], ticks=display['error_ticks'])
            panel_label(ax, chr(97+3*row+col))
        axes[row, 0].set_ylabel("Number of systems")
    focused_heading = fig.text(.075, .885, "Focused error view", fontsize=9)
    fig.text(.075, .465, "Full error range", fontsize=9)
    legend = paper_legend(fig, handles=error_legend_handles(), loc="lower center", bbox_to_anchor=(.52,.035),
                        ncol=2, fontsize=7, **legend_kwargs())
    finish_paper_figure(fig, title="Mock: effective mass-parameter errors"+(" — "+window_label if window_label else ""), axes=axes.ravel(),
                        legend=legend, heading_artists=(focused_heading,))
    png, _ = save_analytic_figure(fig, out_path, trim_top=True); plt.close(fig); return png


def render_saved_mass_calibration(*, out_dir, metrics, pa_max_gt_axis_ratio=.85,
                                  artifact_recorder=None, display_audit_path=None):
    """Re-render persisted scalar diagnostics without refitting mass maps.

    Measurements retain recovery_gt_eligible; figures use selected-run full recovery. The
    persisted PA eligibility is retained in addition to the unchanged q cut.
    No radial profiles can be reconstructed from scalar summaries alone.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ("effective_epl_q_gt", "effective_epl_q_best", "effective_epl_q_error_best",
             "effective_epl_gamma_prime_gt", "effective_epl_gamma_prime_best",
             "effective_epl_gamma_prime_error_best", "effective_epl_pa_image_deg_gt",
             "effective_epl_pa_image_deg_best", "effective_epl_pa_error_deg_best",
             "effective_epl_pa_eligible_best", "mass_center_error_arcsec_best")
    n = len(metrics["sample_ids"])
    arrays = {}
    for name in names:
        key = "lens_scalar_" + name
        if key not in metrics:
            raise ValueError(f"Saved mass calibration requires {key}")
        arrays[name] = np.asarray(metrics[key]).ravel()
        if arrays[name].shape != (n,):
            raise ValueError(f"Saved mass scalar {key} does not match sample IDs")
    eligible = np.asarray(metrics["recovery_gt_eligible"], dtype=bool)
    keep, plot_cohort = mass_structure_plot_cohort(metrics["sample_ids"], metrics["selected_run_idx"],
        eligible, metrics["selected_run_success"])
    pa_eligible = np.asarray(arrays["effective_epl_pa_eligible_best"], dtype=bool)
    parameters = dict(
        gt_q=arrays["effective_epl_q_gt"][keep], rec_q=arrays["effective_epl_q_best"][keep],
        gt_gamma=arrays["effective_epl_gamma_prime_gt"][keep],
        rec_gamma=arrays["effective_epl_gamma_prime_best"][keep],
        gt_pa=np.where(pa_eligible[keep], arrays["effective_epl_pa_image_deg_gt"][keep], np.nan),
        rec_pa=arrays["effective_epl_pa_image_deg_best"][keep],
        gt_q_for_pa=arrays["effective_epl_q_gt"][keep],
        pa_error=arrays["effective_epl_pa_error_deg_best"][keep],
        pa_max_gt_axis_ratio=pa_max_gt_axis_ratio)
    errors = (arrays["effective_epl_q_error_best"][keep],
              arrays["effective_epl_gamma_prime_error_best"][keep],
              arrays["effective_epl_pa_error_deg_best"][keep & pa_eligible])
    paths = {
        "calibration": _plot_mass_scalar_recovery(out_dir/"effective_epl_calibration.png", **parameters),
        "calibration_density_only": _plot_mass_scalar_recovery(out_dir/"effective_epl_calibration_density_only.png", show_error_row=False, **parameters),
        "conditional_bias": _plot_mass_conditional_errors(out_dir/"effective_epl_bias_vs_gt.png", **parameters),
        "errors": _plot_mass_error_distributions(out_dir/"effective_epl_error_distributions.png", *errors),
        "centre": _plot_mass_centre_recovery(out_dir/"mass_centre_recovery.png",
                    np.asarray(metrics["er_gt"])[eligible], arrays["mass_center_error_arcsec_best"][eligible]),
    }
    if artifact_recorder is not None:
        for path in paths.values():
            artifact_recorder(path)
    if display_audit_path is not None:
        audit_path = Path(display_audit_path)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_path.write_text(json.dumps(dict(_mass_display_audit(**parameters), plot_cohort=plot_cohort), indent=2)+"\n")
        if artifact_recorder is not None:
            artifact_recorder(str(audit_path))
    return paths


@report_style
def _plot_mass_centre_recovery(out_path, er_gt, offsets_arcsec, *, window_label=None):
    x=np.asarray(er_gt,dtype=float);y=np.asarray(offsets_arcsec,dtype=float)
    good=np.isfinite(x)&np.isfinite(y);x,y=x[good],y[good]
    fig,axes=plt.subplots(1,2,figsize=(SUPPLEMENTARY_WIDTH_IN,3.6))
    fig.subplots_adjust(left=.085, right=.985, top=.79, bottom=.25, wspace=.42)
    style_density(axes[0])
    axes[0].set_box_aspect(1)
    if x.size:
        artist=axes[0].hexbin(x,y,gridsize=35,mincnt=1,vmin=0,cmap=DENSITY_CMAP,rasterized=True)
        count_colorbar(fig,artist,axes[0])
        centers,med,lo,hi=binned_percentiles(x,y,edges=RADIUS_DISPLAY["er"]["edges"])
        axes[0].plot(centers,med,color=MEDIAN_COLOR,linestyle="--",lw=1.15,label="Median")
        density_line(axes[0],centers,lo,label=PERCENTILE_LABEL,linestyle=":")
        density_line(axes[0],centers,hi,linestyle=":")
        draw_gt_bin_support(axes[0], x, RADIUS_DISPLAY["er"]["edges"])
        axes[0].legend(fontsize=8, **legend_kwargs())
    else:
        axes[0].text(.5,.5,"unavailable",color="white",ha="center",transform=axes[0].transAxes)
    apply_display_axis(axes[0], RADIUS_DISPLAY["er"])
    axes[0].set_xlabel(r"Ground truth $\theta_{\rm E}$ [arcsec]")
    axes[0].set_ylabel(r"$\Delta r_{\rm centre}$ [arcsec]")
    axes[0].set_title("Mass-centre offset")
    upper = max(.05, float(np.max(y))*1.05) if y.size else .05
    plot_error_histogram(axes[1],y,xlabel=r"$\Delta r_{\rm centre}$ [arcsec]",
                         title="Centre-offset distribution",extent=(0.,upper))
    axes[1].set_ylabel("Number of systems")
    for i, ax in enumerate(axes):
        panel_label(ax, chr(97+i))
    legend=paper_legend(fig, handles=error_legend_handles(),loc="lower center",bbox_to_anchor=(.5,.025),
                      ncol=2,fontsize=8,**legend_kwargs())
    finish_paper_figure(fig,title="Mock: effective mass-centre recovery"+(" — "+window_label if window_label else ""),axes=axes,legend=legend)
    png,_=save_analytic_figure(fig,out_path);plt.close(fig);return png


@report_style
def _plot_radial_mass_structure(out_path: Path, radius_re, dq, dpa, dgamma):
    from matplotlib.ticker import MaxNLocator
    radius = np.asarray(radius_re, dtype=float)
    finite_radius = radius[np.isfinite(radius)]
    fig, axes = plt.subplots(1, 3, figsize=(SUPPLEMENTARY_WIDTH_IN, 3.6))
    fig.subplots_adjust(left=.115, right=.985, top=.79, bottom=.25, wspace=.43)
    for i, (ax, values, ylabel, title) in enumerate((
        (axes[0], dq, r"$q_{rec}(\theta)-q_{GT}(\theta)$", "Radial axis-ratio error"),
        (axes[1], dpa, r"axial $\Delta$PA$(\theta)$ [deg]", "Radial PA error"),
        (axes[2], dgamma, r"$\gamma'_{rec}(\theta)-\gamma'_{GT}(\theta)$", "Radial slope error"),
    )):
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == radius.size and np.isfinite(arr).any():
            supported = np.isfinite(radius) & (np.isfinite(arr).sum(axis=0) >= MINIMUM_BIN_SYSTEMS)
            p16, med, p84 = np.full((3, radius.size), np.nan)
            if supported.any():
                p16[supported], med[supported], p84[supported] = np.nanpercentile(arr[:, supported], [16, 50, 84], axis=0)
            ax.plot(radius, med, color=MEDIAN_COLOR, linestyle="--", lw=1.15)
            ax.fill_between(radius, p16, p84, color=MEDIAN_COLOR, alpha=.13)
            if not supported.any():
                ax.text(.5,.5,"Insufficient systems per radius",ha="center",transform=ax.transAxes,fontsize=7)
        else:
            ax.text(.5,.5,"No eligible measurements",ha="center",transform=ax.transAxes,fontsize=7)
        ax.axhline(0.0, color=ZERO_COLOR, linestyle="-", linewidth=1.0)
        ax.set_xlabel(r"$\theta/\theta_{\rm E,GT}$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if finite_radius.size > 1 and finite_radius.min() < finite_radius.max():
            set_numeric_x_axis(ax, bounds=(finite_radius.min(), finite_radius.max()))
        style_axis(ax)
        panel_label(ax, chr(97+i))
    legend=paper_legend(fig, handles=error_legend_handles(shaded=True),loc="lower center",bbox_to_anchor=(.5,.025),
                      ncol=2,fontsize=8,**legend_kwargs())
    finish_paper_figure(fig,title="Recovery of radial lens-mass structure",axes=axes,legend=legend)
    png_path, _ = save_analytic_figure(fig, out_path)
    plt.close(fig)
    return png_path


@report_style
def evaluate_mock_lens_scalars(
    *,
    out_dir: Path,
    config: Mapping[str, Any],
    sample_ids: Sequence[int],
    best_run_idx: Sequence[int],
    keep_mask: Sequence[bool],
    selected_run_success: Sequence[bool],
    gt_convergence,
    full_convergence_samples,
    convergence_pixel_scale: float,
    gt_lens_light=None,
    full_lens_light_samples_eval=None,
    lens_light_pixel_scale: Optional[float] = None,
    mass_references=None,
    er_chunk_size: int = 128,
    save_detailed_tables: bool = True,
    evaluation_scope: str = "all_runs",
    compute_radial_structure: bool = True,
    er_gt_arcsec=None,
    er_selected_arcsec=None,
    artifact_recorder=None,
    mass_fit_cache_dir=None,
    pa_max_gt_axis_ratio: float = 0.85,
) -> Dict[str, Any]:
    """Evaluate GT-vs-reconstruction angular/dimensionless mass summaries."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_kappa = _to_numpy(gt_convergence)
    rec_kappa = _to_numpy(full_convergence_samples)
    if gt_kappa is None or rec_kappa is None:
        return {"enabled": False, "reason": "convergence_unavailable"}
    if rec_kappa.ndim != 5 or gt_kappa.ndim != 4:
        raise ValueError(
            f"expected reconstructed [R,B,C,H,W] and GT [B,C,H,W], got {rec_kappa.shape} and {gt_kappa.shape}"
        )
    R, B = int(rec_kappa.shape[0]), int(rec_kappa.shape[1])
    if int(gt_kappa.shape[0]) != B:
        raise ValueError("GT/reconstruction sample count mismatch in scalar evaluation")
    if gt_kappa.shape[-2:] != rec_kappa.shape[-2:]:
        raise ValueError("GT/reconstruction convergence grids must match for paired mass apertures")
    sample_ids = np.asarray(sample_ids, dtype=np.int64)
    best = np.asarray(best_run_idx, dtype=np.int64)
    keep = np.asarray(keep_mask, dtype=bool)
    if sample_ids.size != B or best.size != B or keep.size != B:
        raise ValueError("sample_ids/best_run_idx/keep_mask must match mock batch size")
    plot_keep, plot_cohort = mass_structure_plot_cohort(sample_ids, best, keep, selected_run_success)
    if np.any(best < 0) or np.any(best >= R):
        raise ValueError("best_run_idx contains an out-of-range run index")

    scope = str(evaluation_scope).strip().lower()
    if scope not in {"all_runs", "selected"}:
        raise ValueError("evaluation_scope must be 'all_runs' or 'selected'")

    gt_light = _to_numpy(gt_lens_light)
    rec_light = _to_numpy(full_lens_light_samples_eval)
    if lens_light_pixel_scale is None:
        lens_light_pixel_scale = float(convergence_pixel_scale)
    mass_cfg = _production_mass_config(config)
    if mass_references is None:
        if dict(dict(config.get("task", {}) or {}).get("lens_light_reference", {}) or {}).get("enabled", False):
            raise ValueError("Persisted mass references are required for a fitted full-reference campaign; regenerate them from reviewed GT anchors and saved foreground geometry")
        mass_references = build_mock_mass_references(
            gt_lens_light=gt_light, reconstructed_lens_light=rec_light,
            num_runs=R, num_images=B, light_pixel_scale=float(lens_light_pixel_scale),
            measurement_shape_hw=gt_kappa.shape[-2:], measurement_pixel_scale=float(convergence_pixel_scale))
    validate_mass_references(mass_references, num_runs=R, num_images=B)
    gt_reference_xy = _to_numpy(mass_references["gt_xy_arcsec"])
    rec_reference_xy = _to_numpy(mass_references["reconstruction_xy_arcsec"])


    if er_gt_arcsec is None:
        er_gt = _einstein_radius_chunked(
            gt_kappa, float(convergence_pixel_scale), chunk_size=int(er_chunk_size)
        )
    else:
        er_gt = np.asarray(er_gt_arcsec, dtype=float).ravel()
        if er_gt.size != B:
            raise ValueError(f"er_gt_arcsec has size {er_gt.size}, expected {B}")

    er_rec = np.full((R, B), np.nan, dtype=float)
    if scope == "all_runs":
        er_rec[...] = _einstein_radius_chunked(
            rec_kappa.reshape(R * B, *rec_kappa.shape[2:]),
            float(convergence_pixel_scale),
            chunk_size=int(er_chunk_size),
        ).reshape(R, B)
    else:
        if er_selected_arcsec is None:
            selected_maps = rec_kappa[best, np.arange(B)]
            selected_er = _einstein_radius_chunked(
                selected_maps,
                float(convergence_pixel_scale),
                chunk_size=int(er_chunk_size),
            )
        else:
            selected_er = np.asarray(er_selected_arcsec, dtype=float).ravel()
            if selected_er.size != B:
                raise ValueError(f"er_selected_arcsec has size {selected_er.size}, expected {B}")
        er_rec[best, np.arange(B)] = selected_er

    gt_values = {key: np.full(B, np.nan, dtype=float) for key in _GLOBAL_KEYS}
    rec_values = {key: np.full((R, B), np.nan, dtype=float) for key in _GLOBAL_KEYS}
    gt_fixed_success = np.zeros(B, dtype=bool)
    gt_free_success = np.zeros(B, dtype=bool)
    rec_fixed_success = np.zeros((R, B), dtype=bool)
    rec_free_success = np.zeros((R, B), dtype=bool)
    comparison = mass_window_config(dict(dict(config.get("production", {}) or {}).get("epl", {}) or {}))
    fit_comparison = dict(comparison, windows=comparison["windows"] if comparison["enabled"] else comparison["windows"][:1])
    window_rows = []
    gt_parameter_diagnostics = [{} for _ in range(B)]
    rec_parameter_diagnostics = [[{} for _ in range(B)] for _ in range(R)]
    selected_free_fits = [None] * B
    gt_free_fits = [None] * B
    from utils.mass_fit_cache import MassFitCache
    fit_cache = MassFitCache(out_dir/'fit_cache' if mass_fit_cache_dir is None else mass_fit_cache_dir)

    for b in range(B):
        gt_center_xy = tuple(gt_reference_xy[b])
        gt_center_yx = model_xy_to_grid_yx(gt_center_xy, shape_hw=gt_kappa.shape[-2:],
                                         pixel_scale=float(convergence_pixel_scale))
        window_gt = fit_mass_windows(gt_kappa[b], pixel_scale=float(convergence_pixel_scale),
            reference_er_arcsec=float(er_gt[b]), reference_center_yx=gt_center_yx,
            comparison=fit_comparison, max_center_offset_re=mass_cfg["epl_max_center_offset_re"],fit_cache=fit_cache)
        if comparison["enabled"]:
            window_rows.extend(mass_window_rows(window_gt, system_id=sample_ids[b], run_id=-1, role="gt",
                keep=bool(keep[b]), aperture_convention="per_map_host_reference",
                reference_center_source=mass_references["gt_source"][b]))
        gt_summary = summarize_lens_mass_map(
            gt_kappa[b],
            pixel_scale=float(convergence_pixel_scale),
            einstein_radius_arcsec=float(er_gt[b]),
            epl_center_yx=gt_center_yx,
            lens_center_xy_arcsec=gt_center_xy,
            reference_fits=(window_gt["reference"]["fixed"], window_gt["reference"]["free"]),
            radial_enabled=False,
            **mass_cfg,
        )
        if gt_summary is not None:
            gt_free_fits[b] = gt_summary.free_fit
            gt_parameter_diagnostics[b] = gt_summary.fixed_fit.parameter_diagnostics
            gt_fixed_success[b] = bool(gt_summary.fixed_fit.success)
            gt_free_success[b] = bool(gt_summary.free_fit.success)
            for key in _GLOBAL_KEYS:
                gt_values[key][b] = float(gt_summary.values.get(key, np.nan))

        run_indices = range(R) if scope == "all_runs" else (int(best[b]),)
        for r in run_indices:
            rec_center_xy = tuple(rec_reference_xy[r, b])
            rec_center_yx = model_xy_to_grid_yx(rec_center_xy, shape_hw=rec_kappa.shape[-2:],
                                              pixel_scale=float(convergence_pixel_scale))
            window_rec = fit_mass_windows(rec_kappa[r, b], pixel_scale=float(convergence_pixel_scale),
                reference_er_arcsec=float(er_rec[r, b]), reference_center_yx=rec_center_yx,
                comparison=fit_comparison, max_center_offset_re=mass_cfg["epl_max_center_offset_re"],fit_cache=fit_cache)
            if comparison["enabled"]:
                window_rows.extend(mass_window_rows(window_rec, system_id=sample_ids[b], run_id=r, role="reconstruction",
                    selected=(r == int(best[b])), keep=bool(keep[b]), aperture_convention="per_map_host_reference",
                    reference_center_source=mass_references["reconstruction_source"][r][b]))
            rec_summary = summarize_lens_mass_map(
                rec_kappa[r, b],
                pixel_scale=float(convergence_pixel_scale),
                einstein_radius_arcsec=float(er_rec[r, b]),
                epl_center_yx=rec_center_yx,
                lens_center_xy_arcsec=rec_center_xy,
                reference_fits=(window_rec["reference"]["fixed"], window_rec["reference"]["free"]),
                radial_enabled=False,
                **mass_cfg,
            )
            if rec_summary is not None:
                rec_parameter_diagnostics[r][b] = rec_summary.fixed_fit.parameter_diagnostics
                rec_fixed_success[r, b] = bool(rec_summary.fixed_fit.success)
                rec_free_success[r, b] = bool(rec_summary.free_fit.success)
                if r == int(best[b]):
                    selected_free_fits[b] = rec_summary.free_fit
                for key in _GLOBAL_KEYS:
                    rec_values[key][r, b] = float(rec_summary.values.get(key, np.nan))

    gt_mass_x = gt_values["effective_mass_center_x_arcsec"]
    gt_mass_y = gt_values["effective_mass_center_y_arcsec"]
    rec_mass_x = rec_values["effective_mass_center_x_arcsec"]
    rec_mass_y = rec_values["effective_mass_center_y_arcsec"]
    center_error_arcsec = np.hypot(rec_mass_x - gt_mass_x[None, :], rec_mass_y - gt_mass_y[None, :])
    center_error_re = center_error_arcsec / np.where(er_gt[None, :] > 0, er_gt[None, :], np.nan)

    pa_max_gt_axis_ratio = float(pa_max_gt_axis_ratio)
    if not np.isfinite(pa_max_gt_axis_ratio) or not 0 < pa_max_gt_axis_ratio < 1:
        raise ValueError("pa_max_gt_axis_ratio must be between zero and one")
    pa_gt_eligible = gt_fixed_success & np.isfinite(gt_values["effective_epl_q"]) & (gt_values["effective_epl_q"] < pa_max_gt_axis_ratio)
    pa_eligible_runs = pa_gt_eligible[None,:] & rec_fixed_success

    q_err = rec_values["effective_epl_q"] - gt_values["effective_epl_q"][None, :]
    gamma_err = rec_values["effective_epl_gamma_prime"] - gt_values["effective_epl_gamma_prime"][None, :]
    pa_err = np.full((R, B), np.nan, dtype=float)
    shape_tensor_err = np.full((R, B), np.nan, dtype=float)
    for r in range(R):
        for b in range(B):
            pa_err[r, b] = signed_pa_difference_deg(
                rec_values["effective_epl_pa_image_deg"][r, b],
                gt_values["effective_epl_pa_image_deg"][b],
            )
            shape_tensor_err[r, b] = effective_epl_shape_tensor_mismatch(
                rec_values["effective_epl_q"][r, b],
                rec_values["effective_epl_pa_image_deg"][r, b],
                gt_values["effective_epl_q"][b],
                gt_values["effective_epl_pa_image_deg"][b],
            )

    run_rows = []
    for b in range(B):
        run_indices = range(R) if scope == "all_runs" else (int(best[b]),)
        for r in run_indices:
            row = {
                "sample_id": int(sample_ids[b]),
                "run_id": int(r),
                "kept": bool(keep[b]),
                "is_best_run": bool(r == int(best[b])),
                "gt_effective_epl_success": bool(gt_fixed_success[b]),
                "rec_effective_epl_success": bool(rec_fixed_success[r, b]),
                "gt_free_center_epl_success": bool(gt_free_success[b]),
                "rec_free_center_epl_success": bool(rec_free_success[r, b]),
                "einstein_radius_gt_arcsec": float(er_gt[b]),
                "einstein_radius_rec_arcsec": float(er_rec[r, b]),
                "einstein_radius_fractional_error": (
                    float((er_rec[r, b] - er_gt[b]) / er_gt[b]) if np.isfinite(er_gt[b]) and er_gt[b] != 0 else np.nan
                ),
                "mass_center_error_over_gt_er": float(center_error_re[r, b]),
                "mass_center_error_arcsec": float(center_error_arcsec[r,b]),
                "pa_eligible": bool(pa_eligible_runs[r,b]),
                "effective_epl_q_error": float(q_err[r, b]),
                "effective_epl_gamma_prime_error": float(gamma_err[r, b]),
                "effective_epl_pa_error_deg": float(pa_err[r, b]),
                "effective_epl_shape_tensor_error": float(shape_tensor_err[r, b]),
            }
            for key in _GLOBAL_KEYS:
                row[f"gt_{key}"] = float(gt_values[key][b])
                row[f"rec_{key}"] = float(rec_values[key][r, b])
            run_rows.append(row)
    run_table = out_dir / "lens_scalars_per_run.tsv" if bool(save_detailed_tables) else None
    if run_table is not None:
        _write_tsv(run_table, run_rows)
        if artifact_recorder is not None:
            artifact_recorder(str(run_table))

    system_rows = []
    for b in range(B):
        r = int(best[b])
        row = {
            "sample_id": int(sample_ids[b]),
            "kept": bool(keep[b]),
            "best_run": r,
            "einstein_radius_gt_arcsec": float(er_gt[b]),
            "einstein_radius_best_arcsec": float(er_rec[r, b]),
            "mass_center_error_over_gt_er_best": float(center_error_re[r, b]),
            "mass_center_error_arcsec_best": float(center_error_arcsec[r,b]),
            "pa_eligible_best": bool(pa_eligible_runs[r,b]),
        }
        for key in ("effective_epl_q", "effective_epl_gamma_prime"):
            values = rec_values[key][:, b]
            row[f"gt_{key}"] = float(gt_values[key][b])
            row[f"best_{key}"] = float(values[r])
            if scope == "all_runs":
                row[f"run_median_{key}"] = float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan
                row[f"run_p16_{key}"] = _safe_percentile(values, 16)
                row[f"run_p84_{key}"] = _safe_percentile(values, 84)
        pa_values = rec_values["effective_epl_pa_image_deg"][:, b]
        row["gt_effective_epl_pa_image_deg"] = float(gt_values["effective_epl_pa_image_deg"][b])
        row["best_effective_epl_pa_image_deg"] = float(pa_values[r])
        if scope == "all_runs":
            pa_mean = axial_mean_deg(pa_values)
            row["run_axial_mean_effective_epl_pa_image_deg"] = float(pa_mean)
            row["run_max_folded_deviation_effective_epl_pa_deg"] = (
                float(max(folded_pa_difference_deg(v, pa_mean) for v in pa_values if np.isfinite(v)))
                if np.isfinite(pa_mean) and np.isfinite(pa_values).any() else np.nan
            )
        row["best_effective_epl_q_error"] = float(q_err[r, b])
        row["best_effective_epl_gamma_prime_error"] = float(gamma_err[r, b])
        row["best_effective_epl_pa_error_deg"] = float(pa_err[r, b])
        row["best_effective_epl_shape_tensor_error"] = float(shape_tensor_err[r, b])
        system_rows.append(row)
    system_table = out_dir / "lens_scalars_per_system.tsv" if bool(save_detailed_tables) else None
    if system_table is not None:
        _write_tsv(system_table, system_rows)
        if artifact_recorder is not None:
            artifact_recorder(str(system_table))

    kept_best = best[np.arange(B)]
    idx = np.arange(B)
    q_best = rec_values["effective_epl_q"][kept_best, idx]
    gamma_best = rec_values["effective_epl_gamma_prime"][kept_best, idx]
    pa_best = rec_values["effective_epl_pa_image_deg"][kept_best, idx]
    q_best_err = q_err[kept_best, idx]
    gamma_best_err = gamma_err[kept_best, idx]
    pa_best_err = pa_err[kept_best, idx]
    shape_tensor_best_err = shape_tensor_err[kept_best, idx]
    center_best = center_error_re[kept_best, idx]
    center_best_arcsec = center_error_arcsec[kept_best,idx]
    pa_eligible_best = pa_eligible_runs[kept_best,idx]

    summary_rows = []
    for name, best_error, all_error in (
        ("effective_epl_q", q_best_err[keep], q_err[:, keep].reshape(-1)),
        ("effective_epl_shape_tensor", shape_tensor_best_err[keep], shape_tensor_err[:, keep].reshape(-1)),
        ("effective_epl_gamma_prime", gamma_best_err[keep], gamma_err[:, keep].reshape(-1)),
        ("effective_epl_pa_deg", pa_best_err[keep & pa_eligible_best], pa_err[:,keep][pa_eligible_runs[:,keep]]),
        ("mass_center_error_arcsec", center_best_arcsec[keep], center_error_arcsec[:,keep].reshape(-1)),
        ("mass_center_error_over_gt_er", center_best[keep], center_error_re[:, keep].reshape(-1)),
    ):
        bstats = _error_stats(best_error)
        row = {
            "scalar": name,
            "best_n": bstats["n"],
            "best_median_error": bstats["median"],
            "best_p16_error": bstats["p16"],
            "best_p84_error": bstats["p84"],
            "best_mae": bstats["mae"],
            "best_rmse": bstats["rmse"],
        }
        if scope == "all_runs":
            astats = _error_stats(all_error)
            row.update({
                "all_runs_n": astats["n"],
                "all_runs_median_error": astats["median"],
                "all_runs_p16_error": astats["p16"],
                "all_runs_p84_error": astats["p84"],
                "all_runs_mae": astats["mae"],
                "all_runs_rmse": astats["rmse"],
            })
        summary_rows.append(row)
    summary_table = out_dir / "lens_scalar_summary.tsv" if bool(save_detailed_tables) else None
    if summary_table is not None:
        _write_tsv(summary_table, summary_rows)
        if artifact_recorder is not None:
            artifact_recorder(str(summary_table))

    mass_parameters = dict(
        gt_q=gt_values["effective_epl_q"][plot_keep],
        rec_q=q_best[plot_keep],
        gt_gamma=gt_values["effective_epl_gamma_prime"][plot_keep],
        rec_gamma=gamma_best[plot_keep],
        gt_pa=np.where(pa_eligible_best[plot_keep], gt_values["effective_epl_pa_image_deg"][plot_keep], np.nan),
        rec_pa=pa_best[plot_keep],
        gt_q_for_pa=gt_values["effective_epl_q"][plot_keep],
        pa_error=pa_best_err[plot_keep],
        pa_max_gt_axis_ratio=pa_max_gt_axis_ratio,
    )
    mass_plot = _plot_mass_scalar_recovery(out_dir / "effective_epl_calibration.png", **mass_parameters)
    mass_density = _plot_mass_scalar_recovery(out_dir / "effective_epl_calibration_density_only.png", show_error_row=False, **mass_parameters)
    mass_bias = _plot_mass_conditional_errors(out_dir / "effective_epl_bias_vs_gt.png", **mass_parameters)
    if artifact_recorder is not None:
        artifact_recorder(str(mass_plot))
        artifact_recorder(str(mass_density))
        artifact_recorder(str(mass_bias))

    error_histograms = _plot_mass_error_distributions(out_dir / "effective_epl_error_distributions.png",
        q_best_err[plot_keep], gamma_best_err[plot_keep], pa_best_err[plot_keep & pa_eligible_best])
    centre_plot = _plot_mass_centre_recovery(out_dir / "mass_centre_recovery.png", er_gt[keep], center_best_arcsec[keep])
    if artifact_recorder is not None:
        artifact_recorder(error_histograms); artifact_recorder(centre_plot)

    radial_gt_plot = None
    radial_comparison_plot = None
    radial_gt_cache = None
    radial_gt_cache_hit = False
    radial_plot = None
    radial_cache = None
    radial_cache_hit = False
    if compute_radial_structure:
        from utils.mock_radial_mass import profile_settings, load_or_measure_profiles, render_mock_radial_figures
        radial_cache = out_dir / 'radial_mass_profiles.npz'
        radial_arrays, radial_cache_hit = load_or_measure_profiles(radial_cache,
            maps=rec_kappa[best,np.arange(B)],fits=selected_free_fits,
            einstein_radii=er_rec[best,np.arange(B)],sample_ids=sample_ids,
            selected_runs=best,keep=keep,pixel_scale=float(convergence_pixel_scale),
            settings=profile_settings(config))
        radial_gt_cache = out_dir/'radial_mass_profiles_ground_truth.npz'
        gt_radial_arrays,radial_gt_cache_hit = load_or_measure_profiles(radial_gt_cache,
            maps=gt_kappa,fits=gt_free_fits,einstein_radii=er_gt,sample_ids=sample_ids,
            selected_runs=np.full(B,-1,dtype=int),keep=keep,
            pixel_scale=float(convergence_pixel_scale),settings=profile_settings(config))
        radial_figures = render_mock_radial_figures(out_dir, radial_arrays, gt_radial_arrays, plot_keep_mask=plot_keep)
        radial_plot = radial_figures['reconstruction']
        radial_gt_plot = radial_figures['ground_truth']
        radial_comparison_plot = radial_figures['comparison']
        if artifact_recorder is not None:
            for artifact in (radial_cache,radial_gt_cache,radial_plot,radial_gt_plot,radial_comparison_plot):
                if artifact is not None:
                    artifact_recorder(str(artifact))

    metric_payload = {
        "effective_epl_q_error_best": q_best_err.tolist(),
        "effective_epl_shape_tensor_error_best": shape_tensor_best_err.tolist(),
        "effective_epl_gamma_prime_error_best": gamma_best_err.tolist(),
        "effective_epl_pa_error_deg_best": pa_best_err.tolist(),
        "mass_center_error_over_gt_er_best": center_best.tolist(),
        "mass_center_error_arcsec_best": center_best_arcsec.tolist(),
        "effective_epl_pa_eligible_best": pa_eligible_best.tolist(),
        "effective_epl_q_gt": gt_values["effective_epl_q"].tolist(),
        "effective_epl_q_best": q_best.tolist(),
        "effective_epl_gamma_prime_gt": gt_values["effective_epl_gamma_prime"].tolist(),
        "effective_epl_gamma_prime_best": gamma_best.tolist(),
        "effective_epl_pa_image_deg_gt": gt_values["effective_epl_pa_image_deg"].tolist(),
        "effective_epl_pa_image_deg_best": pa_best.tolist(),
        "effective_epl_mismatch_gt": gt_values["effective_epl_mismatch"].tolist(),
        "effective_epl_mismatch_best": rec_values["effective_epl_mismatch"][kept_best, idx].tolist(),
        "effective_epl_robust_cost_gt": gt_values["effective_epl_robust_cost_per_fit_pixel"].tolist(),
        "effective_epl_robust_cost_best": rec_values["effective_epl_robust_cost_per_fit_pixel"][kept_best, idx].tolist(),
        "effective_epl_free_robust_cost_gt": gt_values["effective_epl_free_robust_cost_per_fit_pixel"].tolist(),
        "effective_epl_free_robust_cost_best": rec_values["effective_epl_free_robust_cost_per_fit_pixel"][kept_best, idx].tolist(),
        "effective_epl_fixed_free_mismatch_improvement_gt": gt_values["effective_epl_fixed_free_mismatch_improvement"].tolist(),
        "effective_epl_fixed_free_mismatch_improvement_best": rec_values["effective_epl_fixed_free_mismatch_improvement"][kept_best, idx].tolist(),
    }
    if scope == "all_runs":
        metric_payload.update({
            "effective_epl_q_error_all": q_err.tolist(),
            "effective_epl_shape_tensor_error_all": shape_tensor_err.tolist(),
            "effective_epl_gamma_prime_error_all": gamma_err.tolist(),
            "effective_epl_pa_error_deg_all": pa_err.tolist(),
            "mass_center_error_over_gt_er_all": center_error_re.tolist(),
            "mass_center_error_arcsec_all": center_error_arcsec.tolist(),
            "effective_epl_pa_eligible_all": pa_eligible_runs.tolist(),
        })

    window_outputs = {}
    if comparison["enabled"]:
        from utils.mass_window_reporting import render_mock_mass_windows
        window_outputs.update(save_mass_window_rows(out_dir/"windows", window_rows, comparison))
        window_outputs["figures"] = render_mock_mass_windows(window_rows, out_dir/"windows",
            plot_sample_ids=sample_ids[plot_keep],
            pa_max_gt_axis_ratio=pa_max_gt_axis_ratio, artifact_recorder=artifact_recorder)
        if artifact_recorder is not None:
            artifact_recorder(window_outputs)
    return {
        "enabled": True,
        "mass_scalar_version": comparison["mass_scalar_version"],
        "reference_policy": "per_map_host_reference",
        "mass_fit_cache": fit_cache.summary(),
        "reference_sources": {key: mass_references[key] for key in ("gt_source", "reconstruction_source")},
        "window_comparison": window_outputs,
        "primary_parameter_diagnostics_gt": gt_parameter_diagnostics,
        "primary_parameter_diagnostics_rec": rec_parameter_diagnostics,
        "evaluation_scope": scope,
        "compute_radial_structure": bool(compute_radial_structure),
        "per_run_table": None if run_table is None else str(run_table),
        "per_system_table": None if system_table is None else str(system_table),
        "summary_table": None if summary_table is None else str(summary_table),
        "effective_epl_calibration": str(mass_plot),
        "effective_epl_calibration_density_only": str(mass_density),
        "effective_epl_bias_vs_gt": str(mass_bias),
        "figure_display": dict(_mass_display_audit(**mass_parameters), plot_cohort=plot_cohort),
        "error_distributions": str(error_histograms),
        "mass_centre_recovery": str(centre_plot),
        "pa_selection": {"gt_axis_ratio_max_exclusive": pa_max_gt_axis_ratio,
            "eligible_selected_systems": int((keep & pa_eligible_best).sum()),
            "excluded_selected_systems": int((keep & ~pa_eligible_best).sum()),
            "reason": "PA is ill-conditioned for nearly circular shapes; selection uses GT q and valid EPL fits only",
            "reference": "https://wise2.ipac.caltech.edu/staff/jarrett/2mass/ellip/ellip.html"},
        "radial_mass_structure_ground_truth": None if radial_gt_plot is None else str(radial_gt_plot),
        "radial_mass_structure_comparison": None if radial_comparison_plot is None else str(radial_comparison_plot),
        "radial_mass_profiles_ground_truth": None if radial_gt_cache is None else str(radial_gt_cache),
        "radial_mass_profiles_ground_truth_cache_hit": radial_gt_cache_hit,
        "radial_comparison_support": "same finite systems per quantity/radius; each map normalized by its own native ER and PA at ER",
        "radial_mass_structure": None if radial_plot is None else str(radial_plot),
        "radial_mass_profiles": None if radial_cache is None else str(radial_cache),
        "radial_mass_profiles_cache_hit": radial_cache_hit,
        "kept_systems": int(np.count_nonzero(keep)),
        "total_systems": B,
        "num_runs": R,
        "gt_effective_epl_success_fraction": float(np.mean(gt_fixed_success)) if B else np.nan,
        "best_run_effective_epl_success_fraction": (
            float(np.mean(rec_fixed_success[best, np.arange(B)])) if B else np.nan
        ),
        "metrics": metric_payload,
    }
