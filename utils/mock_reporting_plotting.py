"""Common analytical reporting style and scalar-recovery panels for mocks.

These helpers change presentation only; percentile ranges are population spread,
not uncertainty on a median or posterior calibration. Image/QC styles are separate.
"""
from utils.publication_style import legend_kwargs, paper_legend, PUBLICATION_RC, style_axis, panel_label, panel_heading_bounds
from functools import wraps
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, LogLocator, FuncFormatter, NullFormatter
import numpy as np

COLUMN_WIDTH_IN = 3.2
RECOVERY_HEIGHT_IN = 5.4
COLORBAR_WIDTH_RATIO = .055
DENSITY_CMAP = "plasma"
PAPER_WIDTH_IN = 7.2
SUPPLEMENTARY_WIDTH_IN = 7.0
SUPPLEMENTARY_COLUMN_WIDTH_IN = 3.5
RECOVERY_CURVE_COLORS = ("#1565D8", "#F57C00", "#159D62")
CATEGORY_COLORS = (*RECOVERY_CURVE_COLORS, "#9461C9", "#D95A70", "#60788A")
COUNT_FILL_COLOR = "#E0E4E8"
SYSTEM_COUNT_LABEL = "Number of systems"
HISTOGRAM_FILL_COLOR = "#DEE5EB"
HISTOGRAM_EDGE_COLOR = "#60788A"
ZERO_COLOR, MEDIAN_COLOR = "#111111", "#D55E00"
PERCENTILE_COLOR, THRESHOLD_COLOR = "#858585", "#1565D8"
PERCENTILE_LABEL = "16th–84th percentiles"
MINIMUM_BIN_SYSTEMS = 30
LOW_SUPPORT_FRACTION = .01
LOW_SUPPORT_LABEL = "Low bin occupancy"
LOW_SUPPORT_STYLE = dict(facecolor="none", edgecolor="#9CA3AB", hatch="//", linewidth=0)
TREND_MARKER_SIZE = 1.8
# Display windows only. No scientific eligibility, scalar or recovery cut changes.
RADIUS_DISPLAY = {
    "er": dict(bounds=(.4, 2.1), ticks=(.5, 1., 1.5, 2.),
               edges=np.linspace(.5, 2., 31), error_bounds=(-20., 20.)),
    "hlr": dict(bounds=(0., .55), ticks=tuple(np.linspace(0., .5, 6)),
                edges=np.r_[np.linspace(0., .4, 21), .45, .5, .55], error_bounds=(-50., 50.)),
    "contrast": dict(bounds=(-2., .1), ticks=(-2., -1.5, -1., -.5, 0.),
                     edges=np.linspace(-2., .1, 11)),
}
# Focused GT coordinates, not optimizer bounds or scientific sample cuts.
# Start with physically readable widths; widen sparse HLR/slope tails rather
# than reducing the common support requirement or conditioning edges on errors.
MASS_DISPLAY = {
    "q": dict(bounds=(.4, 1.), ticks=(.4, .6, .8, 1.),
              edges=np.linspace(.4, 1., 13), error_bounds=(-.3, .3),
              error_ticks=tuple(np.linspace(-.3, .3, 5))),
    "gamma": dict(bounds=(1.6, 2.4), y_bounds=(1.6, 2.4), ticks=(1.6, 1.8, 2., 2.2, 2.4),
                  edges=np.linspace(1.6, 2.4, 17), error_bounds=(-.5, .5),
                  error_ticks=tuple(np.linspace(-.5, .5, 5))),
    "pa": dict(bounds=(0., 180.), ticks=(0., 60., 120., 180.),
               edges=np.linspace(0., 180., 13), error_bounds=(-45., 45.),
               error_ticks=tuple(np.arange(-45., 46., 15.))),
}
FRAGMENTATION_ERROR_BOUNDS = (-.5, .5)


def set_numeric_x_axis(ax, *, bounds=None, ticks=None):
    """Keep explicit view limits authoritative over tick placement.

    Regular major ticks may lie inside a deliberately padded frame. Never move
    a scientific window merely to put a label at its edge, or let set_xticks
    expand that window. Categorical/logarithmic locator choices remain local.
    """
    if bounds is not None:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("numeric axis bounds must be finite and increasing")
    if ticks is not None:
        ticks = np.asarray(ticks, dtype=float)
        if ticks.ndim != 1 or not np.isfinite(ticks).all() or np.any(np.diff(ticks) <= 0):
            raise ValueError("numeric axis ticks must be finite and strictly increasing")
        if bounds is not None:
            ticks = ticks[(ticks >= bounds[0]) & (ticks <= bounds[1])]
        ax.set_xticks(ticks)
    if bounds is not None:
        ax.set_xlim(bounds)


def apply_display_axis(ax, spec, *, both=False):
    set_numeric_x_axis(ax, bounds=spec["bounds"], ticks=spec.get("ticks"))
    if both:
        if spec.get("ticks") is not None:
            ticks = np.asarray(spec["ticks"], dtype=float)
            ax.set_yticks(ticks[(ticks >= spec["bounds"][0]) & (ticks <= spec["bounds"][1])])
        ax.set_ylim(spec["bounds"])


def data_coordinate_display(*values, n_bins=20):
    """One reusable grid for an unbounded saved coordinate, independent of errors."""
    arrays = [np.asarray(value, dtype=float).ravel() for value in values]
    finite = np.concatenate(arrays) if arrays else np.array([])
    finite = finite[np.isfinite(finite)]
    bounds = _square_recovery_bounds(finite, np.array([]))
    ticks = MaxNLocator(4).tick_values(*bounds)
    ticks = ticks[(ticks >= bounds[0]) & (ticks <= bounds[1])]
    return dict(bounds=bounds, edges=np.linspace(*bounds, n_bins+1), ticks=ticks)


def view_counts(values, bounds):
    """Finite display coverage for saved diagnostics, never a selection cut."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    low, high = int(np.count_nonzero(values < bounds[0])), int(np.count_nonzero(values > bounds[1]))
    return dict(finite=int(values.size), below=low, above=high, in_view=int(values.size)-low-high)
# Preserve each existing mock colour choice; shared defaults govern typography.
REPORT_RC = {key: value for key, value in PUBLICATION_RC.items() if key != 'axes.prop_cycle'}

def report_style(func):
    @wraps(func)
    def wrapped(*args, **kwargs):
        with plt.rc_context(REPORT_RC):
            return func(*args, **kwargs)
    return wrapped



def draw_system_counts(ax, counts, edges):
    """Shared quiet background and right-axis formatting for trend panels."""
    ax.stairs(counts, edges, fill=True, facecolor=COUNT_FILL_COLOR, edgecolor="none", linewidth=0,
              label=SYSTEM_COUNT_LABEL)
    # The secondary right scale owns this border; suppress the primary ticks there.
    for primary in ax.figure.axes:
        if (primary is not ax and primary.get_shared_x_axes().joined(primary, ax)
                and primary.get_position().bounds == ax.get_position().bounds):
            primary.tick_params(right=False, labelright=False)
    ax.tick_params(left=False, labelleft=False, right=True, labelright=True, top=False)
    ax.set_ylabel("Systems", fontsize=7, labelpad=2)
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.tick_params(direction="out", labelsize=7, pad=2)
    ax.set_ylim(0, max(1, np.max(counts, initial=0))*1.5)
    ax.set_zorder(0)


def share_system_count_axes(axes):
    """Give adjacent count backgrounds one scale and one right-hand label."""
    upper = max(ax.get_ylim()[1] for ax in axes)
    for i, ax in enumerate(axes):
        last = i == len(axes)-1
        ax.set_ylim(0, upper)
        ax.set_ylabel("Systems" if last else "", fontsize=7)
        ax.tick_params(right=last, labelright=last)




def support_legend_handles(axes):
    if any(getattr(ax, "_gt_bin_support", {}).get("regions") for ax in axes):
        return [Patch(**LOW_SUPPORT_STYLE, label=LOW_SUPPORT_LABEL)]
    return []


def background_legend_handles(axes):
    """Keys for actual GT-bin backgrounds, in count then occupancy order."""
    axes = tuple(axes)
    count_present = any(
        SYSTEM_COUNT_LABEL in sibling.get_legend_handles_labels()[1]
        for ax in axes
        for sibling in ax.get_shared_x_axes().get_siblings(ax)
    )
    handles = ([Patch(facecolor=COUNT_FILL_COLOR, edgecolor="none", label=SYSTEM_COUNT_LABEL)]
               if count_present else [])
    return handles + support_legend_handles(axes)


def gt_bin_support(x, edges):
    """Display support from distinct finite systems, independent of outcomes.

    Keep all nonempty-bin estimates. Group sparse bins into contiguous regions;
    empty display padding alone is not a sparse tail. This also handles interior
    sparse regions without claiming one continuous well-populated interval.
    """
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("bin edges must be finite and strictly increasing")
    counts = np.histogram(x, edges)[0]
    minimum = max(MINIMUM_BIN_SYSTEMS, int(np.ceil(LOW_SUPPORT_FRACTION*x.size)))
    sparse = counts < minimum
    changes = np.diff(np.r_[False, sparse, False].astype(int))
    regions = []
    boundaries = []
    for start, stop in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        if not counts[start:stop].sum():
            continue
        regions.append([float(edges[start]), float(edges[stop])])
        if start:
            boundaries.append(float(edges[start]))
        if stop < counts.size:
            boundaries.append(float(edges[stop]))
    return dict(systems=int(x.size), minimum_count=minimum,
                counts=counts.tolist(), edges=edges.tolist(),
                regions=regions, boundaries=boundaries)


def draw_gt_bin_support(ax, x, edges):
    """Hatch sparse GT regions without obscuring empirical curves/data."""
    support = gt_bin_support(x, edges)
    ax._gt_bin_support = support
    limits = ax.get_xlim()
    for i, (low, high) in enumerate(support["regions"]):
        if low == support["edges"][0]:
            low = min(low, limits[0])
        if high == support["edges"][-1]:
            high = max(high, limits[1])
        # Scope the thin strokes to occupancy artists, not other report hatches.
        with plt.rc_context({"hatch.linewidth": .45}):
            ax.axvspan(low, high, **LOW_SUPPORT_STYLE,
                       zorder=1.5, label=LOW_SUPPORT_LABEL if i == 0 else "_nolegend_")
    for boundary in support["boundaries"]:
        ax.axvline(boundary, color="#596473", linestyle=(0, (3, 3)), lw=.8, zorder=7)
    ax.set_xlim(limits)
    return support


def error_legend_handles(*, threshold=False, shaded=False, axes=()):
    # The caption defines the black solid zero-reference line.
    spread = (Patch(facecolor=MEDIAN_COLOR, alpha=.13, label=PERCENTILE_LABEL) if shaded else
              Line2D([], [], color=PERCENTILE_COLOR, lw=1.2, linestyle=":", label=PERCENTILE_LABEL))
    handles = [Line2D([], [], color=MEDIAN_COLOR, lw=1.2, linestyle="--", label="Median"), spread]
    if threshold:
        handles.append(Line2D([], [], color=THRESHOLD_COLOR, lw=1.2,
                              linestyle="-.", label="Recovery boundary"))
    return handles + background_legend_handles(axes)


def separate_joined_ticks(fig, *endpoints):
    """Keep adjacent endpoint tick text apart without changing numeric limits."""
    from matplotlib.transforms import ScaledTranslation
    fig.canvas.draw()
    for axis, endpoint, align, offset in endpoints:
        bound = axis.get_ylim()[endpoint]
        for value, label in zip(axis.get_yticks(), axis.get_yticklabels()):
            if np.isclose(value, bound):
                label.set_verticalalignment(align)
                label.set_transform(label.get_transform()+ScaledTranslation(0,offset/72,fig.dpi_scale_trans))


def finish_paper_figure(fig, *, title=None, axes, legend=None, heading_artists=(), title_fontsize=11, show_title=False):
    """Use rendered text bounds to space titles and legends in physical points.

    Layout remains owned by each figure. An explicit figure transform keeps the
    legend in place when a compact single-panel export is cropped tightly.
    """
    for ax in axes:
        if ax.get_legend() is not None:
            ax.get_legend().set_zorder(20)
    # Publication captions provide overall figure descriptions.  Keep only
    # scientific panel headings unless a per-system diagnostic opts in.
    if show_title and title:
        heading = fig.suptitle(title, fontsize=title_fontsize, y=.98)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        panel_top = max(panel_heading_bounds(ax, renderer).y1 for ax in axes)
        if heading_artists:
            panel_top = max(panel_top, *(artist.get_window_extent(renderer).y1 for artist in heading_artists))
        bottom = heading.get_window_extent(renderer).y0
        x, y = heading.get_position()
        heading.set_position((x, y + (panel_top + 9/72*fig.dpi - bottom) / fig.bbox.height))
    elif fig._suptitle is not None:
        fig._suptitle.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    if legend is not None:
        label_bottom = min((ax.xaxis.label.get_window_extent(renderer)
                            if ax.xaxis.label.get_text() else (ax.xaxis.get_tightbbox(renderer) or ax.bbox)).y0
                           for ax in axes)
        anchor = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        shift = label_bottom - 4/72*fig.dpi - legend.get_window_extent(renderer).y1
        legend.set_bbox_to_anchor((anchor.x0, anchor.y0 + shift / fig.bbox.height),
                                 transform=fig.transFigure)
    fig.canvas.draw()


def style_density(ax, *, grid=True):
    """Zero counts use the density scale's blue, including unpainted cells."""
    ax.set_facecolor(plt.get_cmap(DENSITY_CMAP)(0))
    ax.set_axisbelow(False)
    ax.grid(grid, color="white", alpha=.18, lw=.45, linestyle=":")


def density_line(ax, x, y, *, label=None, linestyle="--"):
    return ax.plot(x, y, color="white", lw=1, linestyle=linestyle, label=label,
                   zorder=4, path_effects=[pe.Stroke(linewidth=1.9, foreground="#352657"), pe.Normal()])


def count_colorbar(fig, artist, ax=None, *, cax=None):
    options = dict(cax=cax) if cax is not None else dict(ax=ax, pad=.02, fraction=.045)
    bar = fig.colorbar(artist, **options)
    bar.ax.set_title("Count", fontsize=8, pad=5)
    bar.ax.tick_params(labelsize=8, pad=2)
    bar.locator = MaxNLocator(nbins=4, integer=True)
    bar.update_ticks()
    return bar


def style_log_ticks(ax):
    """Sparse labelled log ticks; minor labels must not crowd narrow panels."""
    for axis in (ax.xaxis, ax.yaxis):
        low, high = axis.get_view_interval()
        if 0 < low < high < 10*low:
            # A narrow log range may contain no decade ticks at all.
            axis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        else:
            axis.set_major_locator(LogLocator(base=10, subs=(1,), numticks=4))
        axis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
        axis.set_minor_formatter(NullFormatter())


def error_histogram_extent(*series, thresholds=()):
    """A full-range symmetric display; finite failures are never tail-trimmed."""
    limit = max([.05, *(abs(float(v)) for v in thresholds)])
    for values in series:
        arr = np.asarray(values, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size:
            limit = max(limit, float(np.max(np.abs(arr))))
    limit *= 1.05
    return -limit, limit


def plot_error_histogram(ax, values, *, xlabel, title="", thresholds=(), extent=None,
                         allow_overflow=False):
    """Continuous step outline and empirical quantiles of all finite errors."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    extent = error_histogram_extent(arr, thresholds=thresholds) if extent is None else extent
    if len(extent) != 2 or not np.isfinite(extent).all() or extent[0] >= extent[1]:
        raise ValueError("error histogram extent must be two increasing finite bounds")
    if arr.size and (arr.min() < extent[0] or arr.max() > extent[1]) and not allow_overflow:
        raise ValueError("error histogram extent must include every finite value")
    if arr.size:
        counts, edges = np.histogram(arr, bins=np.linspace(*extent, 44))
        ax.stairs(counts, edges, fill=True, facecolor=HISTOGRAM_FILL_COLOR,
                  edgecolor=HISTOGRAM_EDGE_COLOR, linewidth=1.1, zorder=2)
        low, median, high = np.percentile(arr, [16, 50, 84])
        for value in (low, high):
            ax.axvline(value, color=PERCENTILE_COLOR, lw=1.1, linestyle=":", zorder=4)
        ax.axvline(median, color=MEDIAN_COLOR, lw=1.15, linestyle="--", zorder=6)
    else:
        ax.text(.5, .5, "unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.axvline(0, color=ZERO_COLOR, lw=1.1, zorder=5)
    for value in thresholds:
        ax.axvline(value, color=THRESHOLD_COLOR, lw=1.1, linestyle="-.", zorder=4)
    ax.set(xlabel=xlabel, title=title, xlim=extent, ylim=(0, None))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    style_axis(ax)
    return arr


def draw_recovery_density(*, fig, ax, cax, gt, rec, mask=None, xlabel, ylabel,
                          title, gridsize=43, n_bins=17, clamp_zero_lower=False,
                          bounds=None, y_bounds=None, show_legend=True, bin_edges=None, ticks=None):
    """GT/reconstruction density using the shared percentile owner."""
    gt, rec = _recovery_series(gt, rec, mask)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if bounds is not None:
        apply_display_axis(ax, dict(bounds=bounds, ticks=ticks), both=(y_bounds is None))
        if y_bounds is not None:
            ax.set_ylim(y_bounds)
        ax.set_aspect("equal" if y_bounds is None else "auto")
    if not gt.size:
        ax.text(.5, .5, "unavailable", ha="center", va="center", transform=ax.transAxes)
        if cax is not None:
            cax.set_axis_off()
        return None
    if bounds is None:
        bounds = _square_recovery_bounds(gt, rec, clamp_zero_lower=clamp_zero_lower)
    y_bounds = bounds if y_bounds is None else y_bounds
    ax.set_facecolor(plt.get_cmap(DENSITY_CMAP)(0))
    in_view = ((gt >= bounds[0]) & (gt <= bounds[1]) &
               (rec >= y_bounds[0]) & (rec <= y_bounds[1]))
    density = ax.hexbin(gt[in_view], rec[in_view], gridsize=gridsize, mincnt=0, vmin=0,
                        extent=(*bounds, *y_bounds), cmap=DENSITY_CMAP,
                        linewidths=0, rasterized=True)
    white = dict(color="white", zorder=4,
                 path_effects=[pe.Stroke(linewidth=1.9, foreground="#352657", alpha=.8), pe.Normal()])
    overlap = (max(bounds[0], y_bounds[0]), min(bounds[1], y_bounds[1]))
    ax.plot(overlap, overlap, linestyle="--", lw=1, label="One-to-one", **white)
    centers, med, low, high = binned_percentiles(gt, rec, n_bins=n_bins, edges=bin_edges)
    ax.plot(centers, med, color=MEDIAN_COLOR, linestyle="--", lw=1.15, label="Median",
            zorder=5)
    ax.plot(centers, low, linestyle=":", lw=.95, label=PERCENTILE_LABEL, **white)
    ax.plot(centers, high, linestyle=":", lw=.95, **white)
    ax.set_aspect("equal" if bounds == y_bounds else "auto")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    apply_display_axis(ax, dict(bounds=bounds, ticks=ticks), both=(bounds == y_bounds))
    if bounds != y_bounds:
        ax.set_ylim(y_bounds)
    ax.set_axisbelow(False)
    ax.grid(color="white", alpha=.18, lw=.45, linestyle=":")
    edges = bin_edges if bin_edges is not None else np.linspace(gt.min(), gt.max(), n_bins+1)
    if edges[-1] > edges[0]:
        draw_gt_bin_support(ax, gt, edges)
    if show_legend:
        ax.legend(loc="upper left", fontsize=6.4, **legend_kwargs()).set_zorder(20)
    if cax is not None:
        colorbar = fig.colorbar(density, cax=cax)
        colorbar.ax.set_title("Count", fontsize=7, pad=5)
        colorbar.ax.tick_params(labelsize=6.8, pad=2)
        colorbar.locator = MaxNLocator(nbins=4, integer=True)
        colorbar.update_ticks()
    return density


def plot_conditional_error(ax, gt, errors, *, xlabel, ylabel, title, xlim=None,
                           bin_edges=None, ylim=None, ticks=None, show_counts=False,
                           thresholds=()):
    """Display conditional empirical spread; full errors remain in histograms."""
    gt, errors = _recovery_series(gt, errors)
    centers, median, low, high = binned_percentiles(gt, errors, n_bins=20, edges=bin_edges)
    ax.plot(centers, median, color=MEDIAN_COLOR, linestyle="--", lw=1.15)
    ax.fill_between(centers, low, high, color=MEDIAN_COLOR, alpha=.13)
    ax.axhline(0, color=ZERO_COLOR, lw=1.1)
    for threshold in thresholds:
        ax.axhline(threshold, color=THRESHOLD_COLOR, linestyle="-.", lw=.85)
    if not gt.size:
        ax.text(.5, .5, "unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    if ylim is not None:
        ax.set_ylim(ylim)
    style_axis(ax)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    set_numeric_x_axis(ax, bounds=xlim, ticks=ticks)
    edges = bin_edges if bin_edges is not None else (np.linspace(gt.min(), gt.max(), 21) if gt.size and gt.max() > gt.min() else None)
    if edges is not None:
        draw_gt_bin_support(ax, gt, edges)
    if show_counts:
        count_ax = ax.twinx()
        edges = bin_edges if bin_edges is not None else np.linspace(*ax.get_xlim(), 21)
        counts, edges = np.histogram(gt, bins=edges)
        draw_system_counts(count_ax, counts, edges)
        ax.set_zorder(1); ax.patch.set_visible(False)
    return centers, median, low, high


def draw_recovery_histogram_column(*, fig, ax_hex, cax, ax_error, gt, rec, mask,
                                   xlabel, ylabel, title, error_xlabel,
                                   thresholds=(), error_extent=None):
    """Paired density/error distribution with identical finite GT eligibility."""
    gt, rec = _recovery_series(gt, rec, mask)
    positive = gt > 0
    gt, rec = gt[positive], rec[positive]
    density = draw_recovery_density(fig=fig, ax=ax_hex, cax=cax, gt=gt, rec=rec,
                                    xlabel=xlabel, ylabel=ylabel, title=title)
    plot_error_histogram(ax_error, (rec-gt)/gt, xlabel=error_xlabel,
                         thresholds=thresholds, extent=error_extent)
    ax_error.set_ylabel("Number of systems")
    return density

def binned_percentiles(x, values, *, n_bins=20, minimum_count=1, edges=None):
    x = np.asarray(x, dtype=float).ravel(); values = np.asarray(values, dtype=float).ravel()
    if x.size != values.size:
        raise ValueError("binned percentile inputs must have matching size")
    good = np.isfinite(x) & np.isfinite(values); x, values = x[good], values[good]
    if not x.size:
        return (np.array([]),) * 4
    if edges is None and x.min() == x.max():
        q = np.percentile(values, [16,50,84]) if len(x) >= minimum_count else [np.nan]*3
        return np.array([x[0]]), np.array([q[1]]), np.array([q[0]]), np.array([q[2]])
    edges = np.linspace(x.min(), x.max(), n_bins+1) if edges is None else np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("bin edges must be finite and strictly increasing")
    n_bins = len(edges)-1
    centers = (edges[:-1]+edges[1:])/2
    q = np.full((3,n_bins), np.nan)
    for i in range(n_bins):
        use = (x>=edges[i]) & ((x<edges[i+1]) if i<n_bins-1 else (x<=edges[i+1]))
        if use.sum() >= minimum_count:
            q[:,i] = np.percentile(values[use], [16,50,84])
    return centers, q[1], q[0], q[2]

def _recovery_series(gt, rec, mask=None):
    gt = np.asarray(gt if gt is not None else [], dtype=float).ravel()
    rec = np.asarray(rec if rec is not None else [], dtype=float).ravel()
    if gt.size != rec.size:
        raise ValueError(f"GT/reconstruction size mismatch: {gt.size} vs {rec.size}")
    good = np.isfinite(gt) & np.isfinite(rec)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).ravel()
        if mask.size != gt.size:
            raise ValueError(f"recovery mask size {mask.size} != data size {gt.size}")
        good &= mask
    return gt[good], rec[good]


def _recovery_error_curve(gt, rec, *, n_bins: int = 20, mode: str = "fractional"):
    gt = np.asarray(gt, dtype=float).ravel()
    rec = np.asarray(rec, dtype=float).ravel()
    valid = np.isfinite(gt) & np.isfinite(rec)
    if mode == "fractional":
        valid &= gt != 0.0
        err = (rec[valid] - gt[valid]) / gt[valid]
    elif mode == "log10_ratio":
        valid &= (gt > 0.0) & (rec > 0.0)
        err = np.log10(rec[valid] / gt[valid])
    elif mode == "absolute":
        err = rec[valid] - gt[valid]
    elif mode == "axial":
        err = (rec[valid] - gt[valid] + 90.) % 180. - 90.
    else:
        raise ValueError(f"unsupported recovery error mode: {mode!r}")
    x = gt[valid]
    centers, med, lo, hi = binned_percentiles(x, err, n_bins=n_bins)
    return centers, med, lo, hi, err


def _square_recovery_bounds(gt: np.ndarray, rec: np.ndarray, *, clamp_zero_lower: bool = False):
    values = np.concatenate([np.asarray(gt, dtype=float).ravel(), np.asarray(rec, dtype=float).ravel()])
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    lo = float(np.nanmin(finite))
    hi = float(np.nanmax(finite))
    if clamp_zero_lower:
        lo = min(lo, 0.0)
        lo = 0.0
    span = (hi - lo) if hi > lo else max(abs(hi), 1.0)
    margin = 0.05 * span
    lo -= margin
    hi += margin
    if clamp_zero_lower:
        lo = 0.0
    if hi <= lo:
        hi = lo + max(1.0, abs(lo))
    return float(lo), float(hi)


def draw_recovery_column(
    *,
    fig,
    ax_hex,
    cax,
    ax_frac,
    gt,
    rec,
    mask=None,
    xlabel: str,
    ylabel: str,
    title: str,
    gridsize: int = 40,
    n_bins: int = 20,
    frac_ylim_clip=(0.05, 1.00),
    error_mode: str = "fractional",
    error_threshold: Optional[float] = None,
    secondary_error_threshold: Optional[float] = None,
    error_threshold_mode: str = "symmetric",
    clamp_zero_lower: Optional[bool] = None,
):
    """Render one GT/reconstruction recovery column with an aligned error panel."""
    from matplotlib.ticker import FormatStrFormatter

    gt, rec = _recovery_series(gt, rec, mask=mask)
    error_ylabel = "Fractional error" if error_mode == "fractional" else (
        r"$\log_{10}(\mathrm{rec}/\mathrm{GT})$" if error_mode == "log10_ratio" else "Error"
    )
    if gt.size == 0:
        ax_hex.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax_hex.transAxes)
        ax_frac.text(0.5, 0.5, "unavailable", ha="center", va="center", transform=ax_frac.transAxes)
        ax_hex.set_title(title)
        ax_hex.set_xlabel(xlabel)
        ax_hex.set_ylabel(ylabel)
        ax_frac.set_xlabel(xlabel)
        ax_frac.set_ylabel(error_ylabel)
        cax.set_axis_off()
        return None

    clamp_zero_lower = (error_mode == "absolute") if clamp_zero_lower is None else clamp_zero_lower
    shared_lo, shared_hi = _square_recovery_bounds(gt, rec, clamp_zero_lower=clamp_zero_lower)

    centers, med, q16, q84, err = _recovery_error_curve(gt, rec, n_bins=n_bins, mode=error_mode)
    ymax = float(np.nanmax(np.abs(err))) if err.size else 0.0
    if error_threshold is not None:
        ymax = max(ymax, 1.25 * float(error_threshold))
    ymax = float(np.clip(ymax, float(frac_ylim_clip[0]), float(frac_ylim_clip[1])))
    pad = max(0.02, 0.10 * ymax)
    ylo, yhi = -(ymax + pad), +(ymax + pad)

    hb = draw_recovery_density(fig=fig, ax=ax_hex, cax=cax, gt=gt, rec=rec,
                               xlabel="", ylabel=ylabel, title=title,
                               gridsize=gridsize, n_bins=n_bins,
                               clamp_zero_lower=clamp_zero_lower)
    ax_hex.tick_params(labelbottom=False)

    ax_frac.axhline(0.0, color=ZERO_COLOR, linestyle="-", lw=1.2)
    def threshold_label(prefix: str, threshold: float) -> str:
        if error_mode == "fractional":
            return f"{prefix} ±{100.0 * threshold:g}%"
        if error_mode == "log10_ratio":
            return f"{prefix} ±{threshold:g} dex"
        return f"{prefix} ±{threshold:g}"

    if error_threshold is not None:
        threshold = float(error_threshold)
        if str(error_threshold_mode) == "upper_failure":
            ax_frac.axhline(
                +threshold,
                linewidth=1.2,
                linestyle="-",
                alpha=0.75,
                label=f"failure ≥ +{threshold:g}",
            )
        elif str(error_threshold_mode) == "symmetric":
            ax_frac.axhline(+threshold, linewidth=1.2, linestyle="-", alpha=0.65, label=threshold_label("success", threshold))
            ax_frac.axhline(-threshold, linewidth=1.2, linestyle="-", alpha=0.65)
        else:
            raise ValueError(f"unsupported error_threshold_mode: {error_threshold_mode!r}")
    if secondary_error_threshold is not None:
        threshold = float(secondary_error_threshold)
        ax_frac.axhline(+threshold, linewidth=1.0, linestyle=":", alpha=0.65, label=threshold_label("high precision", threshold))
        ax_frac.axhline(-threshold, linewidth=1.0, linestyle=":", alpha=0.65)
    if centers.size:
        ax_frac.plot(centers, med, color=MEDIAN_COLOR, linestyle="--", lw=1.3, label="Median")
        ax_frac.fill_between(centers, q16, q84, color=PERCENTILE_COLOR, alpha=0.3, label=PERCENTILE_LABEL)
    ax_frac.set_xlabel(xlabel)
    ax_frac.set_ylabel(error_ylabel)
    ax_frac.set_xlim(shared_lo, shared_hi)
    ax_frac.set_ylim(ylo, yhi)
    clipped = int(np.count_nonzero((err < ylo) | (err > yhi)))
    if clipped:
        ax_frac.text(.98, .98, f"{clipped} outside display", transform=ax_frac.transAxes,
                     ha="right", va="top", fontsize=7)
    ax_frac.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    style_axis(ax_frac)
    ax_frac.legend(loc="best", fontsize=7, **legend_kwargs())
    return hb
