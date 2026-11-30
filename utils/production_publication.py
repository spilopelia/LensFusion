"""Compact publication views of already-computed production measurements.

No fitting, selection or classification occurs in this renderer. Mean-map
contours come from production's direct aggregate-map analysis payload.
"""
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle
from utils.plot_orientation import imshow_tensor
from utils.plot_style import semantic_panel_style
from utils.publication_style import PUBLICATION_RC, paper_legend, style_axis, panel_label
from utils.radial_morphology import reporting_shape, radial_summary, radial_support_minimum, PUBLICATION_SHAPE_RADII_RE
from utils.mock_reporting_plotting import finish_paper_figure, MEDIAN_COLOR
from utils.slacs_display_names import slacs_display_name
from utils.radial_mass_reporting import draw_radial_summary
from matplotlib.ticker import MaxNLocator, LogLocator, LogFormatterMathtext, NullLocator


def _panel_labels(fig, axes, columns):
    for i, ax in enumerate(axes):
        panel_label(ax, 'abcd'[i])


def _save(fig, path):
    path = Path(path)
    fig.savefig(path, dpi=600, bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)


def _image_axis(fig, slot, *, colorbar=True):
    """Centre a square image in its column; reserve a separate colorbar axis."""
    x, y, width, height = slot
    side = min(width * .83, height * fig.get_figheight() / fig.get_figwidth())
    image_height = side * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes((x + (width-side)/2, y + (height-image_height)/2, side, image_height))
    cax = fig.add_axes((x + (width+side)/2 + .012, y + (height-image_height)/2,
                        .012, image_height)) if colorbar else None
    return ax, cax


def _map_colorbar(fig, image, cax, title):
    bar = fig.colorbar(image, cax=cax)
    if title == 'Source brightness':
        bar.set_label(title,fontsize=8,labelpad=4)
    else:
        cax.set_title(title, fontsize=8, pad=6)
    if isinstance(image.norm, matplotlib.colors.LogNorm):
        bar.locator = LogLocator(base=10, numticks=4)
        bar.formatter = LogFormatterMathtext(base=10, labelOnlyBase=True)
        bar.update_ticks()
    cax.yaxis.set_minor_locator(NullLocator())
    cax.tick_params(labelsize=8, right=True, left=False, top=False)
    return bar


def _offset_extent(shape, center_yx, pixel_scale=1.):
    cy, cx = center_yx
    height, width = shape
    return ((-.5-cx)*pixel_scale, (width-.5-cx)*pixel_scale,
            (-.5-cy)*pixel_scale, (height-.5-cy)*pixel_scale)


def _space_panel_rows(fig, upper, lower, *, gap_points=12):
    """Reserve a physical gap between rendered x labels and next-row headings."""
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    label_bottom=min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in upper)
    heading_top=max(max([ax.title.get_window_extent(renderer).y1]+
                        [text.get_window_extent(renderer).y1 for text in ax.texts]) for ax in lower)
    shift=(label_bottom-gap_points/72*fig.dpi-heading_top)/fig.bbox.height
    for ax in lower:
        pos=ax.get_position()
        ax.set_position((pos.x0,pos.y0+shift,pos.width,pos.height))


def _pack_panel_columns(fig, groups, *, gap_points=9):
    """Pack rendered axes/colorbar decorations, then centre the complete row."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    previous_right = None
    for group in groups:
        box = Bbox.union([ax.get_tightbbox(renderer) for ax in group])
        shift = 0. if previous_right is None else previous_right + gap_points / 72 * fig.dpi - box.x0
        for ax in group:
            pos = ax.get_position()
            ax.set_position((pos.x0 + shift / fig.bbox.width, pos.y0, pos.width, pos.height))
        previous_right = box.x1 + shift
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = Bbox.union([ax.get_tightbbox(renderer) for group in groups for ax in group])
    shift = (.5 * fig.bbox.width - (box.x0 + box.x1) / 2) / fig.bbox.width
    for group in groups:
        for ax in group:
            pos = ax.get_position()
            ax.set_position((pos.x0 + shift, pos.y0, pos.width, pos.height))


def _quantiles(values):
    values = np.asarray(values, dtype=float)
    out = np.full((3, values.shape[1]), np.nan)
    for j in range(values.shape[1]):
        finite = values[:, j][np.isfinite(values[:, j])]
        if finite.size:
            out[:, j] = np.percentile(finite, [16, 50, 84])
    return out


def _system_title(title, system_id):
    return title if system_id is None else f'{slacs_display_name(system_id)}: {title}'


def central_image_publication(path, result, pre_psf, *, center_yx, crop, pixel_scale, system_id=None):
    """Pre-PSF bright/faint mean maps and median elliptical convergence profiles."""
    with plt.rc_context(PUBLICATION_RC):
        if pixel_scale is not None and (not np.isfinite(pixel_scale) or pixel_scale<=0):
            raise ValueError('Central-image pixel scale must be positive and finite')
        fig = plt.figure(figsize=(7.2, 2.8))
        height=.21*7.2/2.8
        axes=[fig.add_axes((left,.22,.21,height)) for left in (.085,.395,.705)]
        column_axes = [[ax] for ax in axes]
        groups = [(result.bright_mask, result.bright_profile_mask, 'Bright central image', 'C0'),
                  (result.faint_mask, result.faint_profile_mask, 'Faint central image', 'C1')]
        maps = {}
        for j, (mask, _, _, _) in enumerate(groups):
            rows = np.flatnonzero(mask)
            if rows.size and pre_psf is not None and center_yx is not None:
                stack = np.asarray(pre_psf)[result.sample_indices[rows]]
                if stack.ndim == 4:
                    stack = np.nansum(stack, axis=1)
                if stack.ndim != 3:
                    raise ValueError('Pre-PSF source maps must be [N,C,H,W] or [N,H,W]')
                maps[j] = crop(np.nanmean(stack, axis=0), center_yx, half_width_pixels=max(18, int(np.ceil(np.nanmax(result.source_aperture_radius_pixels[result.classification_valid])))+8))
        if maps and pixel_scale is None:
            raise ValueError('Angular central-image axes require the native measurement pixel scale')
        style = semantic_panel_style(np.stack([v[0] for v in maps.values()]), 'source') if maps else None
        handles = []
        for j, (mask, profile_mask, label, color) in enumerate(groups):
            ax = axes[j]; count = int(np.count_nonzero(mask))
            ax.set_title('Central bright' if j==0 else 'Central faint', pad=20)
            ax.text(.5,1.02,f'Pixelwise mean (N={count})' if j in maps else f'N={count}',ha='center',va='bottom',
                    fontsize=7,transform=ax.transAxes)
            if j in maps:
                image, center = maps[j]
                artist = imshow_tensor(ax, image, physical_extent=_offset_extent(image.shape,center,pixel_scale), cmap=style.cmap, norm=style.norm)
                radii = result.source_aperture_radius_pixels[mask]
                radii = radii[np.isfinite(radii)]
                if radii.size:
                    ax.add_patch(Circle((0.,0.), float(np.median(radii))*pixel_scale, fill=False, color='white', ls='--', lw=.8))
            else:
                message = 'No reconstructions' if count == 0 else 'Unavailable'
                ax.text(.5,.5,message,ha='center',va='center',fontsize=7,transform=ax.transAxes)
                ax.set_facecolor('#F5F6F7')
            if maps:
                template, template_center = maps.get(j,next(iter(maps.values())))
                xmin,xmax,ymin,ymax = _offset_extent(template.shape,template_center,pixel_scale)
                ax.set(xlim=(xmin,xmax),ylim=(ymax,ymin),xlabel=r'$\Delta x$ [arcsec]')
                if j == 0:
                    ax.set_ylabel(r'$\Delta y$ [arcsec]')
                ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3))
                style_axis(ax,both=True); ax.grid(False)
            else:
                ax.set_xticks([]); ax.set_yticks([])
            matrix = np.asarray(result.profile_matrix)[profile_mask]
            if matrix.size and np.isfinite(matrix).any():
                bounds = _quantiles(np.where(matrix > 0, matrix, np.nan))
                draw_radial_summary(axes[2], result.radius_arcsec, bounds, color=color,
                       band=len(matrix) >= result.min_group_size_for_band)
                handles.append(Line2D([],[],color=color,ls='--',label='Bright' if j == 0 else 'Faint'))
        if handles and max(np.count_nonzero(g[1]) for g in groups) >= result.min_group_size_for_band:
            handles.append(Patch(facecolor='.5',edgecolor='.5',alpha=.13,label='16th–84th percentiles'))
        if not np.isfinite(result.profile_matrix).any():
            axes[2].text(.5,.5,'Unavailable',ha='center',transform=axes[2].transAxes)
        axes[2].set(xlabel=r'$\theta$ [arcsec]',ylabel=r'$\kappa(\theta)$',title='Convergence profile',yscale='log',xlim=(0.,.3))
        axes[2].set_title('Convergence profile', pad=20)
        style_axis(axes[2], both=True)
        axes[2].set_xticks([0., .1, .2, .3])
        _panel_labels(fig, list(axes), 3)
        if maps:
            # Both categories share one calibrated scale, including an empty slot.
            pos = axes[1].get_position()
            cax = fig.add_axes((pos.x1 + .012,pos.y0,.010,pos.height))
            _map_colorbar(fig,artist,cax,'Source brightness')
            column_axes[1].append(cax)
        _pack_panel_columns(fig, column_axes)
        legend = paper_legend(fig,handles=handles,loc='lower center',
                              bbox_to_anchor=(.5,.02),fontsize=7) if handles else None
        finish_paper_figure(fig,title=_system_title('central emission and mass structure',system_id),axes=list(axes),legend=legend,show_title=True)
        _save(fig,path)


def mass_structure_publication(path, median_map, median_iso, shapes, slopes, *, pixel_scale, overlay, system_id=None):
    """Mean κ map with direct contours; ensemble contour shape and circular slope."""
    with plt.rc_context(PUBLICATION_RC):
        fig = plt.figure(figsize=(7.2,6.0))
        map_ax, cax = _image_axis(fig,(.10,.64,.36,.25))
        axes = np.array([[map_ax,fig.add_axes((.61,.64,.36,.25))],
                         [fig.add_axes((.10,.21,.36,.25)),fig.add_axes((.61,.21,.36,.25))]])
        style = semantic_panel_style(median_map,'convergence')
        center = ((median_map.shape[0]-1)/2,(median_map.shape[1]-1)/2) if median_iso is None else (median_iso.center_y_pix,median_iso.center_x_pix)
        image = imshow_tensor(map_ax,median_map,physical_extent=_offset_extent(median_map.shape,center,pixel_scale),cmap=style.cmap,norm=style.norm)
        _map_colorbar(fig,image,cax,r'$\kappa$')
        if median_iso is not None:
            from dataclasses import replace
            valid = np.asarray(median_iso.contour_profile_valid) & np.asarray(median_iso.free_fit_success)
            median_iso = replace(median_iso, free_q=np.where(valid,median_iso.free_q,np.nan))
        overlay(axes[0,0],median_map,median_iso,pixel_scale=pixel_scale,publication=True)
        axes[0,0].set(title='Convergence',xlabel=r'$\Delta x$ [arcsec]',ylabel=r'$\Delta y$ [arcsec]')
        axes[0,0].xaxis.set_major_locator(MaxNLocator(4)); axes[0,0].yaxis.set_major_locator(MaxNLocator(4))
        style_axis(axes[0,0],both=True); axes[0,0].grid(False)
        fields=[(axes[0,1],'Axis ratio',r'$q(\theta)$'),(axes[1,0],'Position angle',r'$\phi(\theta)$ [deg]'),(axes[1,1],'Local density slope',r"$\gamma'_{\rm loc}(\theta)$")]
        shapes = list(shapes)
        slopes = list(slopes)
        shape_reference = next((p for p in shapes if p is not None), None)
        slope_reference = next((p for p in slopes if p is not None), None)
        slope_axis_max = None
        for k,(ax,title,ylabel) in enumerate(fields):
            radius = np.array([]); bounds = None
            if k < 2 and shape_reference is not None:
                radius = np.asarray(PUBLICATION_SHAPE_RADII_RE)
                values = np.stack([reporting_shape(p,radius)[k] if p is not None else np.full(len(radius),np.nan) for p in shapes])
                bounds, counts = radial_summary(values, radius, axial=k == 1)
            elif k == 2 and slope_reference is not None:
                radius = np.asarray(slope_reference.radius_re)
                values = np.stack([p.gamma_prime if p is not None else np.full(len(radius),np.nan) for p in slopes])
                bounds, counts = radial_summary(values, radius)
                plotted = np.all(np.isfinite(bounds), axis=0)
                if np.any(plotted):
                    slope_axis_max = float(radius[np.flatnonzero(plotted)[-1]])
            if bounds is not None:
                draw_radial_summary(ax,radius,bounds,axial=k==1,counts=counts,
                                    minimum_support=radial_support_minimum(len(values)))
            else:
                ax.text(.5,.5,'Profile unavailable',ha='center',transform=ax.transAxes)
            ax.axvline(1,color='.5',ls='--',lw=.7)
            ax.set(title=title,xlabel=r'$\theta/\theta_{\rm E}$',ylabel=ylabel,xlim=(.3,2.2))
            style_axis(ax, both=True)
            ax.set_xticks([.3,.6,1.,1.4,1.8])
            if k==0:
                ax.set_ylim(0,1.02)
                ax.set_yticks([0.,.2,.4,.6,.8,1.])
            if k==1:
                ax.set_ylim(-60,240)
                ax.set_yticks(np.arange(-60,241,60))
        if slope_axis_max is not None and slope_axis_max > .3:
            for ax, _, _ in fields:
                ax.set_xlim(.3, slope_axis_max)
        _panel_labels(fig, list(axes.flat), 2)
        _space_panel_rows(fig,list(axes[0]),list(axes[1]))
        handles=[Line2D([],[],color=MEDIAN_COLOR,ls='--',lw=1.6,label='Ensemble median'),
                 Patch(facecolor=MEDIAN_COLOR,edgecolor=MEDIAN_COLOR,lw=.65,alpha=.13,label='16th–84th percentiles')]
        if axes[0,0].lines:
            handles.append(Line2D([],[],color='C0',lw=.5,label='Isodensity contour'))
        if axes[0,0].patches:
            handles.append(Line2D([],[],color='black',ls='--',lw=.55,label='Fitted ellipse'))
        legend=paper_legend(fig,handles=handles,loc='lower center',bbox_to_anchor=(.5,.02))
        finish_paper_figure(fig,title=_system_title('radial mass structure',system_id),axes=list(axes.flat),legend=legend,show_title=True)
        _save(fig,path)
