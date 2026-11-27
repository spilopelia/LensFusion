"""Shared radial q, PA-twist and slope canvas for notebook and mock post-eval."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from utils.publication_style import paper_legend, panel_label
from utils.mock_reporting_plotting import REPORT_RC, MEDIAN_COLOR, ZERO_COLOR, style_axis
from utils.radial_morphology import radial_summary, radial_pa_twist_summary, radial_support_minimum

RADIAL_REPORT_VERSION = 'q_pa_twist_slope_summary_v10_uniform_individual_curves'


def _radial_draw(ax, radius, bounds, *, color, band=False, alpha=1, lw=1.8, axial=False, linestyle="-", interval_edges=False, supported=None, population_style=False):
    # Split real gaps/axial branch cuts; low contributor count is not a gap.
    supported = np.ones(len(radius),dtype=bool) if supported is None else np.asarray(supported,dtype=bool)
    if supported.shape != np.asarray(radius).shape:
        raise ValueError('Radial support mask must match the reporting grid')
    good = np.flatnonzero(np.isfinite(bounds[1]))
    discontinuity = np.diff(good) > 1
    if axial:
        discontinuity |= abs(np.diff(bounds[1, good])) > 90

    def draw(segment, sparse):
        if not segment.size:
            return
        if band:
            ax.fill_between(radius[segment], bounds[0, segment], bounds[2, segment], color=color, alpha=.07 if sparse else (.08 if population_style else .13), lw=0, zorder=2 if population_style else 1)
        if band and interval_edges:
            for edge in (0,2):
                ax.plot(radius[segment], bounds[edge, segment], color=color,
                        alpha=.55 if sparse else (.25 if population_style else .35), lw=.5 if population_style else .65, linestyle='--' if sparse else '-', zorder=3 if population_style else 2)
        ax.plot(radius[segment], bounds[1, segment], color=color, alpha=alpha*(.45 if sparse else 1),
                lw=lw, linestyle=linestyle, zorder=4 if population_style else 2, marker='o' if segment.size == 1 else None, markersize=2)

    for segment in np.split(good, np.flatnonzero(discontinuity) + 1):
        if not segment.size:
            continue
        sparse_positions = np.flatnonzero(~supported[segment])
        for positions in np.split(sparse_positions, np.flatnonzero(np.diff(sparse_positions)>1)+1):
            if positions.size:
                # Include adjacent supported endpoints to keep the measured curve
                # connected at style transitions, within this same valid segment.
                draw(segment[max(0,positions[0]-1):min(len(segment),positions[-1]+2)],True)
        dense = segment[supported[segment]]
        for part in np.split(dense,np.flatnonzero(np.diff(dense)>1)+1):
            draw(part,False)


def draw_radial_summary(ax, radius, bounds, *, axial=False, color=MEDIAN_COLOR, linestyle="--", band=True, counts=None, minimum_support=2, population_style=False):
    """Shared median/band style, with pale medians and dashed low-support edges."""
    supported = None if counts is None else np.asarray(counts) >= minimum_support
    _radial_draw(ax,radius,bounds,color=color,band=band,lw=2. if population_style else 1.6,
                 axial=axial,linestyle=linestyle,interval_edges=True,supported=supported,population_style=population_style)


def paired_radial_bounds(prepared, reference, field, *, min_finite=2):
    """Compare direct profiles with equal contributors in each radial bin."""
    identities=[sid for sid in prepared if sid in reference]
    if not identities:
        raise ValueError('Radial comparison requires common system identities')
    radius=np.asarray(prepared[identities[0]][field]['radius'])
    for items in (prepared,reference):
        if any(not np.array_equal(items[sid][field]['radius'],radius) for sid in identities):
            raise ValueError('Radial comparison grids disagree')
    reconstructed=np.stack([prepared[sid][field]['bounds'][1] for sid in identities])
    truth=np.stack([reference[sid][field]['bounds'][1] for sid in identities])
    joint=np.isfinite(reconstructed)&np.isfinite(truth)
    summarize=radial_pa_twist_summary if field=='pa_twist' else radial_summary
    rec_bounds,counts=summarize(np.where(joint,reconstructed,np.nan),radius,min_finite=min_finite)
    gt_bounds,_=summarize(np.where(joint,truth,np.nan),radius,min_finite=min_finite)
    return radius,rec_bounds,gt_bounds,counts


def render_radial_structure(prepared, *, system_id=None, width_mm=178, individual_label="System medians", min_finite=2, show_individual=True, reference=None, figure_title=None):
    """Full-width 1x3 paper layout; Shared 0.3–1.8 R_E display; contours retain finite support."""
    if reference is not None and system_id is not None:
        raise ValueError('Direct radial comparison is population-only')
    color = MEDIAN_COLOR
    rc = dict(REPORT_RC)
    rc.update({'svg.fonttype':'none'})
    width = width_mm / 25.4
    height = 3.2
    fields = [('q', r'$q(\theta)$', 'Axis ratio'),
              ('pa_twist', r'$\Delta{\rm PA}(\theta)$ [deg]', 'Position-angle twist'),
              ('slope', r"$\gamma'_{\rm loc}(\theta)$", 'Local density slope')]
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(width, height))
        fig.subplots_adjust(left=.07, right=.985, bottom=.27, top=.78, wspace=.53)
        for i, (ax, (field, label, title)) in enumerate(zip(axes, fields)):
            ax.axvspan(.5, 1.5, color='0.5', alpha=.07, lw=0, zorder=0)
            ax.axvline(1, color='0.55', lw=.75, ls='--', zorder=1)
            if reference is not None:
                radius,rec_bounds,gt_bounds,counts=paired_radial_bounds(prepared,reference,field,min_finite=min_finite)
                minimum=radial_support_minimum(len(set(prepared)&set(reference)),min_finite=min_finite)
                draw_radial_summary(ax,radius,gt_bounds,axial=field=='pa_twist',color=ZERO_COLOR,linestyle='-',counts=counts,minimum_support=minimum)
                draw_radial_summary(ax,radius,rec_bounds,axial=field=='pa_twist',counts=counts,minimum_support=minimum)
            elif system_id is None:
                items = [item[field] for item in prepared.values()]
                radius = items[0]['radius']
                medians = np.stack([item['bounds'][1] for item in items])
                summarize = radial_pa_twist_summary if field == 'pa_twist' else radial_summary
                bounds, counts = summarize(medians, radius, min_finite=min_finite)
                if show_individual:
                    for item in items:
                        _radial_draw(ax, radius, item['bounds'], color='0.55', alpha=.2,
                                     lw=.5, axial=field=='pa_twist')
                draw_radial_summary(ax,radius,bounds,axial=field=='pa_twist',counts=counts,
                                    minimum_support=radial_support_minimum(len(items),min_finite=min_finite),
                                    population_style=show_individual)
            else:
                item = prepared[system_id][field]
                radius = item['radius']
                draw_radial_summary(ax,radius,item['bounds'],axial=field=='pa_twist',counts=item['counts'],
                                    minimum_support=radial_support_minimum(item['sample_count'],min_finite=min_finite))
            # Never extrapolate the saved first point (currently 0.3 R_E).
            ax.set(xlabel=r'$\theta/\theta_{\rm E}$', ylabel=label,
                   xlim=(.3, 1.8))
            ax.set_xticks([.3,.6,1.,1.4,1.8])
            if field == 'pa_twist':
                ax.axhline(0., color='0.65', lw=.6, zorder=.8)
                ax.annotate(r'$\theta=\theta_{\rm E}$', xy=(1., .98), xycoords=ax.get_xaxis_transform(),
                            xytext=(3., 0.), textcoords='offset points',
                            ha='left', va='top', color='0.4', fontsize=6.5)
                ax.set_ylim(-90,90)
                ax.set_yticks([-90,-45,0,45,90])
            elif field == 'q':
                ax.set_ylim(0.,1.02)
                ax.set_yticks([0.,.2,.4,.6,.8,1.])
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
            style_axis(ax, both=True)
            ax.tick_params(top=True, right=True)
            ax.set_title(title, pad=9)
            panel_label(ax, "abc"[i])
        if reference is not None:
            handles=[Line2D([],[],color=ZERO_COLOR,lw=1.6,label='Ground-truth median'),
                     Line2D([],[],color=color,lw=1.6,ls='--',label='Reconstructed median'),
                     Patch(facecolor=ZERO_COLOR,edgecolor=ZERO_COLOR,lw=.65,alpha=.13,label='Ground-truth 16th–84th percentiles'),
                     Patch(facecolor=color,edgecolor=color,lw=.65,alpha=.13,label='Reconstructed 16th–84th percentiles')]
            title='Radial mass structure: ground truth and reconstruction'
        elif system_id is None:
            handles = [Line2D([],[],color=color,lw=2. if show_individual else 1.6,ls='--',label='Median across systems'),
                Patch(facecolor=color,edgecolor=color,linewidth=.5 if show_individual else .65,alpha=.08 if show_individual else .13,label='16th–84th percentiles')]
            if show_individual:
                handles.insert(0, Line2D([],[],color='0.55',alpha=.2,lw=.5,label=individual_label))
            title = 'Radial structure of the lens mass'
        else:
            handles = [Line2D([],[],color=color,lw=1.6,ls='--',label='Ensemble median'),
                Patch(facecolor=color,edgecolor=color,linewidth=.65,alpha=.13,label='16th–84th percentiles')]
            title = 'Radial structure of the lens mass: '+system_id.upper()
        paper_legend(fig, handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),
                   ncol=len(handles),frameon=True,handlelength=1.7,columnspacing=1.4)
        if figure_title is not None or system_id is not None:
            fig.suptitle(title if figure_title is None else figure_title,fontsize=11,y=.98)
    return fig
