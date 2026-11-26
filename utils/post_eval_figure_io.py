"""Shared figure-output policy for aggregate post-evaluation products.

Analytic post-eval figures are written as a 600-dpi PNG plus a vector PDF in
local ``png/`` and ``pdf/`` format subdirectories.  Image-heavy QC/ranked grids
can opt into the same directory split; their browsing PNG is written at up to
300 dpi with a large-grid edge cap, while the PDF retains native science tiles
and vector labels/axes.
"""

from __future__ import annotations

from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar

_COVERAGE_LABEL = ContextVar("post_eval_coverage_label", default=None)


@contextmanager
def evaluation_figure_context(label):
    """Explicit aggregate-only coverage caption, restored after this generation."""
    token = _COVERAGE_LABEL.set(label)
    try:
        yield
    finally:
        _COVERAGE_LABEL.reset(token)


@contextmanager
def _coverage_caption(fig):
    label = _COVERAGE_LABEL.get()
    artist = None
    if label is not None:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # A title-free paper figure may still have panel headings or a top key.
        # Anchor provisional coverage to their rendered extent, not to the old
        # top edge of the full canvas (which would waste the space we now trim).
        top = fig.get_tightbbox(renderer).y1 * fig.dpi
        y = (top + 7/72*fig.dpi)/fig.bbox.height
        # Keep coverage visible without forcing a double-column figure wider
        # than the paper or inserting a fixed figure-relative vertical gap.
        caption = label.replace("; all ", "\nall ")
        artist = fig.text(.5, y, caption, ha="center", va="bottom", fontsize=8)
    try:
        yield label is not None
    finally:
        if artist is not None:
            artist.remove()

ANALYTIC_PNG_DPI = 600
QC_PNG_DPI = 300
QC_PNG_MAX_EDGE_PIXELS = 7000


def figure_output_paths(path, *, separate_format_dirs: bool = True) -> tuple[Path, Path]:
    """Resolve the PNG/PDF paths for one logical figure name.

    ``path`` is the logical PNG location used by the scientific owner.  When
    ``separate_format_dirs`` is enabled, the two rendered formats live under
    sibling ``png/`` and ``pdf/`` directories immediately below that logical
    parent.  This keeps the scientific hierarchy intact while separating file
    formats.  The option remains explicit for shared renderers that are also
    used by inference-time diagnostics outside aggregate post-evaluation.
    """
    logical = Path(path)
    png_name = logical.with_suffix(".png").name
    pdf_name = logical.with_suffix(".pdf").name
    if separate_format_dirs:
        return logical.parent / "png" / png_name, logical.parent / "pdf" / pdf_name
    return logical.with_suffix(".png"), logical.with_suffix(".pdf")


def _bottom_legend_export_bbox(fig, legend):
    """Trim/extend only the bottom canvas, preserving the intended paper width.

    Legend extents do not include the outside half of the frame stroke. Include
    that stroke, then leave three physical points below the lowest visible ink.
    Other artists and provisional coverage captions remain inside the export.
    """
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer)
    frame = legend.get_frame()
    frame_bounds = frame.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
    frame_half_stroke = frame.get_linewidth()/144 if frame.get_visible() else 0.0
    bottom = min(tight.y0, frame_bounds.y0-frame_half_stroke)-3/72
    width, height = fig.get_size_inches()
    return Bbox.from_extents(0, bottom, width, max(height, tight.y1+3/72))


def save_analytic_figure(fig, path, *, bbox_inches=None, bottom_legend=None, trim_top=False) -> tuple[str, str]:
    """Export paired formats, optionally fitting the canvas to a bottom legend.

    The explicit legend option changes only export bounds, not axes, typography
    or numerical contents. trim_top removes only unused top canvas, retaining
    paper width and the chosen bottom bound. Other export policies are retained.
    """
    if bottom_legend is not None and bbox_inches is not None:
        raise ValueError("Choose bottom_legend or explicit bbox_inches, not both")
    if trim_top and bbox_inches is not None:
        raise ValueError('Top-only trimming cannot be combined with bbox_inches')
    png_path, pdf_path = figure_output_paths(path, separate_format_dirs=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with _coverage_caption(fig) as captioned:
        bbox = (_bottom_legend_export_bbox(fig, bottom_legend) if bottom_legend is not None
                else "tight" if captioned else bbox_inches)
        if trim_top:
            from matplotlib.transforms import Bbox
            fig.canvas.draw()
            base = bbox if bottom_legend is not None else Bbox.from_bounds(0, 0, *fig.get_size_inches())
            # A small physical safety margin also accommodates PDF font metrics,
            # which may differ slightly from the raster renderer's text bounds.
            top = fig.get_tightbbox(fig.canvas.get_renderer()).y1 + 6/72
            bbox = Bbox.from_extents(base.x0, base.y0, base.x1, top)
        fig.savefig(png_path, dpi=ANALYTIC_PNG_DPI, bbox_inches=bbox)
        fig.savefig(pdf_path, bbox_inches=bbox)
    return str(png_path), str(pdf_path)


def save_qc_figure(
    fig,
    path,
    *,
    bbox_inches="tight",
    separate_format_dirs: bool = False,
) -> tuple[str, str]:
    """Save an image-heavy QC grid without creating pathological PNGs.

    The PDF is the high-quality artifact.  The PNG is a browsing copy whose
    nominal resolution is 300 dpi, capped so very tall 10-row galleries do not
    allocate hundreds of millions of pixels.  This cap never changes the science
    image arrays embedded in the vector/PDF copy.

    ``separate_format_dirs`` is deliberately opt-in because the ranked-grid
    renderer is shared with inference-time diagnostics.  Aggregate post-eval
    callers enable it; runtime/inference callers retain their existing paths.
    """
    png_path, pdf_path = figure_output_paths(
        path, separate_format_dirs=bool(separate_format_dirs)
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    width_in, height_in = (float(v) for v in fig.get_size_inches())
    max_edge_in = max(width_in, height_in, 1.0)
    png_dpi = min(QC_PNG_DPI, max(72, int(QC_PNG_MAX_EDGE_PIXELS / max_edge_in)))
    with _coverage_caption(fig) as captioned:
        fig.savefig(png_path, dpi=png_dpi, bbox_inches="tight" if captioned else bbox_inches)
        fig.savefig(pdf_path, bbox_inches="tight" if captioned else bbox_inches)
    return str(png_path), str(pdf_path)
