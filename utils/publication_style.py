"""Shared publication language, typography and legend presentation.

Use 'Ground truth' in prose labels; GT/rec are mathematical subscripts only.
Percentile bands describe ensemble/population spread, not confidence intervals.
"""
from cycler import cycler
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform, Bbox

# Prefer Times New Roman on manuscript systems; explicit free serif fallbacks for HPC.
# The actual resolved font must be checked in exported PDFs (not inferred here).
PUBLICATION_RC = {'font.family': 'serif',
                  'font.serif': ['Times New Roman', 'Tinos', 'Nimbus Roman', 'Liberation Serif'],
                  'mathtext.fontset': 'stix', 'font.size': 9,
                  'axes.prop_cycle': cycler(color=['#1565D8','#F57C00','#159D62']),
                  'axes.labelsize': 10, 'axes.titlesize': 10,
                  'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8,
                  'xtick.top': True, 'ytick.right': True,
                  'xtick.labeltop': False, 'ytick.labelright': False,
                  'axes.linewidth': .75, 'axes.titlepad': 8, 'axes.labelpad': 4,
                  'lines.linewidth': 1.3, 'xtick.major.size': 3, 'ytick.major.size': 3,
                  'pdf.fonttype': 42, 'ps.fonttype': 42,
                  'legend.frameon': True, 'legend.fancybox': False,
                  'legend.edgecolor': '#C9CED4', 'legend.facecolor': 'white', 'legend.framealpha': .96}


def style_axis(ax, *, both=False):
    ax.set_axisbelow(True)
    ax.grid(axis='both' if both else 'y', color='#D6DBE0', lw=.55,
            linestyle=(0, (1.4, 2.6)))
    ax.tick_params(direction='out', top=True, right=True)


class _PanelLetter(Text):
    """Anchor a panel letter before Axes draws its ordinary title Text.

    Keeping the title as ax.title preserves existing title readers and export
    bounds. Layout is measured on every draw, including changed export DPI.
    """
    def _layout_heading(self, renderer):
        ax = self.axes
        # The renderer owns anchors; the shared artist only resolves coordinates.
        self.set_transform(IdentityTransform())
        corner = ax.transAxes.transform(self.anchor_axes)
        self.set_position((corner[0] + renderer.points_to_pixels(self.offset_points[0]),
                           corner[1] + renderer.points_to_pixels(self.offset_points[1])))

    def draw(self, renderer):
        self._layout_heading(renderer)
        super().draw(renderer)


def panel_label(ax, letter, *, x=None, y=None, ha=None, va=None, fontsize=9,
                offset_points=None):
    """Style a letter; figure owners may supply axes anchors and point offsets.

    Defaults preserve the spacious outside-corner layout. Explicit x/y and
    alignment are respected; inside anchors remain ordinary axes text. Titles
    are never changed here.
    """
    inside = y is not None and y <= 1
    anchor = (0. if x is None else x, 1. if y is None else y)
    horizontal = ha or ('left' if inside or x is not None else 'right')
    vertical = va or ('bottom' if inside else 'baseline')
    kind = Text if inside else _PanelLetter
    text = kind(*anchor, f'({letter})', transform=ax.transAxes, ha=horizontal,
                va=vertical, fontsize=fontsize, clip_on=False,
                zorder=3 if inside else 2.9)
    if not inside:
        text.anchor_axes = anchor
        text.offset_points = offset_points if offset_points is not None else (
            -8. if x is None else 0., 10. if y is None else 0.)
    elif offset_points is not None:
        raise ValueError('Point offsets are for outside panel letters only')
    ax.add_artist(text)
    return text


def panel_heading_bounds(ax, renderer):
    """Full heading extent for figure-title and top-legend placement."""
    boxes = [ax.title.get_window_extent(renderer)] if ax.title.get_text() else [ax.bbox]
    boxes.extend(text.get_window_extent(renderer) for text in ax.texts
                 if isinstance(text, _PanelLetter))
    return Bbox.union(boxes)



class SingleLineHandler(HandlerLine2D):
    """Keep the plotted dash pattern but strip density-contrast outlines in keys."""
    def create_artists(self, *args, **kwargs):
        artists = super().create_artists(*args, **kwargs)
        for artist in artists:
            artist.set_path_effects([])
            if artist.get_color() in ('white', '#ffffff', '#FFFFFF'):
                artist.set_color('#596473')
        return artists


def legend_kwargs():
    return dict(frameon=True, fancybox=False, framealpha=.96, facecolor='white',
                edgecolor='#C9CED4', borderpad=.42, handlelength=2.4,
                handletextpad=.65, labelspacing=.35, columnspacing=1.5,
                handler_map={Line2D: SingleLineHandler(numpoints=1)})


def paper_legend(fig, *args, single_row=False, **kwargs):
    """Figure key: up to three entries on one row, otherwise two row-major rows.

    A caller may opt into a single row for a sufficiently wide figure.
    Convert logical reading order to Matplotlib's column-major input order.
    In particular, three recovery passes precede the two grey support/count keys.
    """
    handles = kwargs.pop('handles', args[0] if args else None)
    labels = kwargs.pop('labels', args[1] if len(args) > 1 else None)
    if handles is None:
        unique = {}
        for ax in fig.axes:
            hh, ll = ax.get_legend_handles_labels()
            for h, l in zip(hh, ll):
                unique.setdefault(l, h)
        labels, handles = list(unique), list(unique.values())
    handles = list(handles)
    labels = list(labels) if labels is not None else [h.get_label() for h in handles]
    count = len(handles)
    columns = count if single_row or count <= 3 else (count+1)//2
    if not single_row and count > 3:
        order = [i for col in range(columns) for i in (col, col+columns) if i < count]
        handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    kwargs.pop('ncol', None)
    kwargs.pop('ncols', None)
    options = legend_kwargs()
    options.update(kwargs)
    options.update(frameon=True, fancybox=False, edgecolor='#C9CED4', facecolor='white')
    # Narrow supplementary columns need compact handles, not a wider exported canvas.
    if fig.get_figwidth() < 4:
        options.update(handlelength=1.5, columnspacing=.8, handletextpad=.4, borderpad=.3)
    key = fig.legend(handles, labels, ncol=max(1, columns), **options)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = key.get_window_extent(renderer).width
    limit = .96*fig.bbox.width
    if width > limit:
        size = min(text.get_fontsize() for text in key.get_texts())
        options['fontsize'] = max(min(7., size), size*limit/width*.97)
        key.remove()
        key = fig.legend(handles, labels, ncol=max(1, columns), **options)
    return key


def publication_context(function):
    """Apply shared legend defaults locally, without changing global rcParams."""
    from functools import wraps
    import matplotlib.pyplot as plt
    @wraps(function)
    def wrapped(*args, **kwargs):
        with plt.rc_context({key: value for key, value in PUBLICATION_RC.items()
                             if key != 'axes.prop_cycle'}):
            return function(*args, **kwargs)
    return wrapped
