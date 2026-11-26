"""Fast renderer contracts; no inference or Torch import required."""
from pathlib import Path
from types import SimpleNamespace
import math
import os
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib import patheffects
from utils.publication_style import paper_legend, legend_kwargs, panel_label, panel_heading_bounds
from utils import production_publication as publication
from utils.effective_epl import extract_central_isodensity_contour
from test_radial_morphology_reporting import owner_function


class PublicationFigures(unittest.TestCase):
    def test_figure_title_clearance_preserves_requested_font(self):
        from utils.mock_reporting_plotting import finish_paper_figure
        fig, ax=plt.subplots(figsize=(7.,3.))
        ax.set_title('Position angle',fontsize=10)
        panel_label(ax,'a')
        finish_paper_figure(fig,title='Composite comparison',axes=[ax],title_fontsize=14,show_title=True)
        renderer=fig.canvas.get_renderer()
        heading=fig._suptitle.get_window_extent(renderer)
        panels=panel_heading_bounds(ax,renderer)
        self.assertAlmostEqual((heading.y0-panels.y1)*72/fig.dpi,9.)
        self.assertEqual(fig._suptitle.get_fontsize(),14)
        self.assertEqual(ax.title.get_fontsize(),10)
        plt.close(fig)

    def test_panel_heading_groups_at_display_and_export_dpi(self):
        # Long radial subtitles must stay single-line and centred as authored.
        for dpi in (100, 600):
            with self.subTest(dpi=dpi):
                fig, axes = plt.subplots(1, 3, figsize=(7.2, 3), dpi=dpi)
                labels = []
                expected = []
                for i, (ax, title) in enumerate(zip(axes, (
                        'Axis ratio', 'Local density slope', 'Position-angle twist'))):
                    if i % 2:
                        ax.set_title(title, fontsize=10, pad=9)
                    label = panel_label(ax, 'abc'[i], fontsize=9)
                    if not i % 2:
                        ax.set_title(title, fontsize=10, pad=9)
                    labels.append(label)
                    expected.append((title, ax.title.get_position(), ax.title.get_ha(), ax.title.get_va()))
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                first = []
                for ax, label, original in zip(axes, labels, expected):
                    letter = label.get_window_extent(renderer)
                    title = ax.title.get_window_extent(renderer)
                    group = panel_heading_bounds(ax, renderer)
                    self.assertAlmostEqual((ax.bbox.x0-letter.x1)*72/dpi, 8, places=5)
                    self.assertFalse(letter.overlaps(title))
                    self.assertEqual((ax.get_title(), ax.title.get_position(), ax.title.get_ha(), ax.title.get_va()), original)
                    self.assertAlmostEqual((label.get_position()[1]-ax.bbox.y1)*72/dpi, 10, places=5)
                    self.assertEqual((label.get_fontsize(), ax.title.get_fontsize()), (9, 10))
                    first.append(group.bounds)
                fig.canvas.draw()
                np.testing.assert_allclose(first, [panel_heading_bounds(ax, renderer).bounds for ax in axes])
                plt.close(fig)

    def test_panel_heading_uses_corner_for_untitled_and_preserves_joined_row(self):
        fig, axes = plt.subplots(1, 2)
        outside = panel_label(axes[0], 'a')
        inside = panel_label(axes[1], 'b', x=.025, y=.95, va='top')
        custom = panel_label(axes[1], 'c', x=.12, y=1.12, ha='left', va='bottom', offset_points=(2., 3.))
        fig.canvas.draw()
        expected = axes[1].transAxes.transform((.12, 1.12)) + np.array([2., 3.])*fig.dpi/72
        np.testing.assert_allclose(custom.get_position(), expected)
        self.assertEqual((custom.get_ha(), custom.get_va()), ('left', 'bottom'))
        self.assertAlmostEqual((axes[0].bbox.x0-outside.get_position()[0])*72/fig.dpi, 8)
        self.assertAlmostEqual((outside.get_position()[1]-axes[0].bbox.y1)*72/fig.dpi, 10)
        self.assertEqual(inside.get_position(), (.025, .95))
        self.assertIs(inside.get_transform(), axes[1].transAxes)
        plt.close(fig)

    def test_single_stroke_and_reading_order(self):
        fig, ax = plt.subplots()
        line, = ax.plot([0,1],[0,1],color='white',ls='--',label='One-to-one',
                       path_effects=[patheffects.Stroke(linewidth=3),patheffects.Normal()])
        key=ax.legend(**legend_kwargs())
        self.assertEqual(key.legend_handles[0].get_path_effects(),[])
        self.assertNotEqual(key.legend_handles[0].get_color(),'white')
        self.assertEqual(len(line.get_path_effects()),2) # plotted contrast untouched
        for count in [2,3,4,5]:
            labels=['Pass all','Pass radii','Pass Einstein radius','Low bin support','System count'][:count]
            legend=paper_legend(fig,handles=[Line2D([],[],label=l) for l in labels])
            self.assertEqual(legend._ncols,count if count<=3 else (count+1)//2)
            if count==5:
                self.assertEqual([t.get_text() for t in legend.texts],[labels[i] for i in [0,3,1,4,2]])
            legend.remove()
        plt.close(fig)

    def test_narrow_key_fits_and_radial_support_is_shared(self):
        from utils.radial_morphology import radial_summary
        for width in (3.2,3.5):
            fig=plt.figure(figsize=(width,3))
            key=paper_legend(fig,handles=[Line2D([],[],label='Median'),
                Line2D([],[],label='16th–84th percentiles'),Line2D([],[],label='Low bin support')],fontsize=8)
            fig.canvas.draw()
            self.assertLessEqual(key.get_window_extent(fig.canvas.get_renderer()).width,.97*fig.bbox.width)
            self.assertEqual(key._ncols,3)
            plt.close(fig)
        radius=np.array([.8,1.,1.2])
        values=np.array([[179.,1.,2.],[179.,1.,2.],[np.nan]*3,[np.nan]*3])
        bounds,counts=radial_summary(values,radius,axial=True)
        self.assertTrue(np.isfinite(bounds).all())
        self.assertTrue((np.abs(np.diff(bounds[1]))<90).all())
        failed,_=radial_summary(np.vstack([values,[np.nan]*3]),radius,axial=True)
        self.assertTrue(np.isfinite(failed).all()) # unavailable rows cannot erase reliable per-bin data
        np.testing.assert_equal(failed,bounds)
        single,_=radial_summary(np.array([[.7,.7,.7],[np.nan]*3]),radius)
        self.assertTrue(np.isfinite(single[1]).all())
        self.assertTrue(np.isnan(single[[0,2]]).all())

    def test_low_support_style_is_identical_for_all_three_quantities(self):
        from utils.radial_mass_reporting import draw_radial_summary
        from utils.radial_morphology import radial_support_minimum
        radius=np.array([.4,.8,1.,1.4,1.8])
        counts=np.array([4,1,2,4,4])
        fig,axes=plt.subplots(1,3)
        for k,ax in enumerate(axes):
            values=np.array([.7,.72,.73,.74,.75]) if k==0 else np.array([20.,21.,22.,23.,24.]) if k==1 else np.array([2.,2.1,2.2,2.3,2.4])
            bounds=np.stack([values-.05,values,values+.05])
            bounds[[0,2],1]=np.nan # one contributor has a median, not a spread
            draw_radial_summary(ax,radius,bounds,axial=k==1,counts=counts,
                minimum_support=radial_support_minimum(6))
            faint=[line for line in ax.lines if line.get_alpha()==.45]
            self.assertEqual(len(faint),1)
            np.testing.assert_equal(faint[0].get_xdata(),radius[:4])
            fills={collection.get_alpha() for collection in ax.collections}
            self.assertEqual(fills,{.07,.13})
            sparse=[collection for collection in ax.collections if collection.get_alpha()==.07]
            self.assertTrue(any(len(path.vertices)>0 for collection in sparse for path in collection.get_paths()))
        plt.close(fig)

    def test_population_keeps_individual_curves_beneath_stronger_summary(self):
        from utils.radial_mass_reporting import render_radial_structure
        from utils.mock_reporting_plotting import MEDIAN_COLOR
        radius=np.array([.4,1.,1.8])
        prepared={str(i):{field:dict(radius=radius,bounds=np.stack([np.array([base,base+.01,base+.02])]*3),
                                   counts=np.ones(3,dtype=int),sample_count=1)
                         for field,base in [('q',.7+i*.01),('pa_twist',0.),('slope',2.+i*.01)]}
                  for i in range(3)}
        fig=render_radial_structure(prepared)
        for ax in fig.axes:
            traces=[line for line in ax.lines if line.get_color()=='0.55' and line.get_alpha()==.2]
            self.assertEqual(len(traces),3)
            self.assertTrue(all(line.get_linewidth()==.5 for line in traces))
            median=[line for line in ax.lines if line.get_color()==MEDIAN_COLOR and line.get_linestyle()=='--']
            self.assertEqual(len(median),1)
            self.assertEqual(median[0].get_linewidth(),2.)
            self.assertEqual(median[0].get_alpha(),1.)
            self.assertGreater(median[0].get_zorder(),traces[0].get_zorder())
            self.assertTrue(any(band.get_alpha()==.08 for band in ax.collections))
        self.assertEqual(len(fig.legends[0].texts),3)
        plt.close(fig)

    def test_radial_reference_and_uniform_individual_display_across_views(self):
        from utils.radial_mass_reporting import render_radial_structure
        radius=np.array([.3,.6,1.,1.4,1.8,2.])
        prepared={}
        for i in range(10):
            item={}
            for field,base,tail in [('q',.7,.95),('pa_twist',0.,35.),('slope',2.,2.8)]:
                curve=np.full(6,base)
                if i==9: curve[-2:]=tail
                item[field]=dict(radius=radius,bounds=np.tile(curve,(3,1)),counts=np.full(6,4),sample_count=4)
            prepared[str(i)]=item
        originals={sid:{field:record['bounds'].copy() for field,record in item.items()} for sid,item in prepared.items()}
        for view,kwargs in [('population',{}),('system',dict(system_id='9')),('comparison',dict(reference=prepared,show_individual=False)),('summary',dict(show_individual=False))]:
            fig=render_radial_structure(prepared,**kwargs)
            self.assertEqual(len(fig.axes),3)
            for i,ax in enumerate(fig.axes):
                self.assertEqual(sum(text.get_text()==r'$\theta=\theta_{\rm E}$' for text in ax.texts),int(i==1))
                self.assertFalse(any(line.get_color()=='0.4' for line in ax.lines))
                traces=[line for line in ax.lines if line.get_color()=='0.55' and line.get_alpha()==.2]
                self.assertEqual(len(traces),10 if view=='population' else 0)
                for line in traces:
                    self.assertEqual(line.get_linewidth(),.5)
                    np.testing.assert_equal(line.get_xdata(),radius)
                self.assertEqual(ax.get_xlim(),(.3,2.))
            zero=[line for line in fig.axes[1].lines if line.get_color()=='0.65']
            self.assertEqual(len(zero),1)
            np.testing.assert_equal(zero[0].get_ydata(),[0.,0.])
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            label=next(t for t in fig.axes[1].texts if t.get_text()==r'$\theta=\theta_{\rm E}$')
            self.assertFalse(label.get_window_extent(renderer).overlaps(fig.axes[1].title.get_window_extent(renderer)))
            preview=os.environ.get('RADIAL_REFERENCE_PREVIEW_DIR')
            if preview:
                Path(preview).mkdir(parents=True,exist_ok=True)
                fig.savefig(Path(preview)/(view+'.png'),dpi=160)
            plt.close(fig)
        for item in prepared['9'].values(): item['counts'][2]=1
        fig=render_radial_structure(prepared)
        for ax in fig.axes:
            self.assertFalse(any(line.get_color()=='0.4' for line in ax.lines))
            traces=[line for line in ax.lines if line.get_color()=='0.55' and line.get_alpha()==.2]
            self.assertEqual(len(traces),10)
        plt.close(fig)
        for sid,item in prepared.items():
            for field,record in item.items(): np.testing.assert_equal(record['bounds'],originals[sid][field])

    def test_border_ticks_preserve_secondary_count_scale(self):
        from utils.publication_style import PUBLICATION_RC, style_axis
        from utils.mock_reporting_plotting import draw_system_counts
        with plt.rc_context(PUBLICATION_RC):
            fig,ax=plt.subplots()
            style_axis(ax)
            self.assertTrue(ax.xaxis.get_major_ticks()[0].tick2line.get_visible())
            self.assertTrue(ax.yaxis.get_major_ticks()[0].tick2line.get_visible())
            count=ax.twinx()
            draw_system_counts(count,np.array([2,4]),np.array([0.,.5,1.]))
            fig.canvas.draw()
            self.assertFalse(ax.yaxis.get_major_ticks()[0].tick2line.get_visible())
            self.assertTrue(count.yaxis.get_major_ticks()[0].tick2line.get_visible())
            self.assertTrue(count.yaxis.get_major_ticks()[0].label2.get_visible())
            self.assertFalse(count.yaxis.get_major_ticks()[0].tick1line.get_visible())
            plt.close(fig)

    def test_central_mean_empty_group_and_layout(self):
        crop=owner_function('utils/production_report.py','_central_image_crop',dict(math=math))
        maps=np.stack([np.ones((48,48))*v for v in [1.,2.,100.]])[:,None]
        result=SimpleNamespace(bright_mask=np.ones(3,dtype=bool),faint_mask=np.zeros(3,dtype=bool),
            bright_profile_mask=np.ones(3,dtype=bool),faint_profile_mask=np.zeros(3,dtype=bool),
            sample_indices=np.arange(3),source_aperture_radius_pixels=np.ones(3)*3,
            classification_valid=np.ones(3,dtype=bool),
            profile_matrix=np.array([[1.,2.,3.],[2.,3.,4.],[100.,101.,102.]]),
            min_group_size_for_band=3,profile_resolution_floor_arcsec=.08,radius_arcsec=np.array([.04,.08,.12]))
        captured=[];real_save=publication._save
        def save(fig,path):
            captured.append(fig)
            real_save(fig,path)
            if os.environ.get('PUBLICATION_PREVIEW_DIR'):
                preview=Path(os.environ['PUBLICATION_PREVIEW_DIR']); preview.mkdir(parents=True,exist_ok=True)
                fig.savefig(preview/Path(path).name,dpi=150,bbox_inches='tight')
        with tempfile.TemporaryDirectory() as tmp, patch.object(publication,'_save',save):
            path=Path(tmp)/'central.png'
            publication.central_image_publication(path,result,maps,center_yx=(23.5,23.5),crop=crop,pixel_scale=.04,system_id="slacs0029")
            fig=captured[0]
            self.assertEqual(fig._suptitle.get_text(),"J0029-0055: central emission and mass structure")
            np.testing.assert_allclose(fig.axes[0].images[0].get_array(),103./3.)
            np.testing.assert_allclose(next(line for line in fig.axes[2].lines if line.get_linestyle()=='--').get_ydata(),[2.,3.,4.])
            self.assertFalse(path.with_suffix('.caption.txt').exists())
            self.assertIn('No reconstructions',[t.get_text() for t in fig.axes[1].texts])
            self.assertEqual(fig.axes[2].get_title(),'Convergence profile')
            np.testing.assert_allclose(fig.axes[2].get_xlim(),[0.,.3])
            np.testing.assert_allclose(fig.axes[2].get_xticks(),[0.,.1,.2,.3])
            self.assertIn('arcsec',fig.axes[0].get_xlabel())
            self.assertEqual(len(fig.legends),1)
            self.assertIsNone(fig.axes[2].get_legend())
            key=fig.legends[0]
            self.assertIsNotNone(key)
            self.assertFalse(any('resolution floor' in t.get_text() for t in key.texts))
            self.assertEqual(fig.axes[0].get_title(),'Central bright')
            self.assertEqual(fig.axes[1].get_title(),'Central faint')
            self.assertIn('Pixelwise mean (N=3)',[t.get_text() for t in fig.axes[0].texts])
            self.assertEqual(len(fig.axes),4)
            np.testing.assert_allclose(fig.axes[0].get_xlim(),fig.axes[1].get_xlim())
            np.testing.assert_allclose(fig.axes[0].get_ylim(),fig.axes[1].get_ylim())
            self.assertTrue(fig.axes[1].get_xticks().size)
            self.assertTrue(fig.axes[1].get_yticks().size)
            self.assertIn('arcsec',fig.axes[1].get_xlabel())
            self.assertIn('N=0',[t.get_text() for t in fig.axes[1].texts])
            self.assertEqual(key._ncols,2)
            self.assertIn('brightness',fig.axes[3].get_ylabel())
            self.assertGreater(fig.axes[3].get_position().height,fig.axes[3].get_position().width)
            boxes=[ax.get_position() for ax in fig.axes[:3]]
            centres=[box.x0+box.width/2 for box in boxes]
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            from matplotlib.transforms import Bbox
            groups=[[fig.axes[0]],[fig.axes[1],fig.axes[3]],[fig.axes[2]]]
            decorated=[Bbox.union([ax.get_tightbbox(renderer) for ax in group]) for group in groups]
            gaps=[(b.x0-a.x1)*72/fig.dpi for a,b in zip(decorated,decorated[1:])]
            # Font metrics vary between Times New Roman and the serif HPC
            # fallback.  Guard actual inter-column non-overlap, not a frozen
            # nine-point artist-bound snapshot.
            self.assertTrue(all(gap > 1.0 for gap in gaps), gaps)
            np.testing.assert_allclose([box.height for box in boxes],boxes[0].height)
            self.assertTrue(path.with_suffix('.pdf').is_file())
            from PIL import Image
            with Image.open(path) as png:
                self.assertAlmostEqual(png.info['dpi'][0],600,delta=.1)

    def test_production_paper_pairs_median_map_with_median_contours(self):
        import ast
        tree=ast.parse((Path(__file__).resolve().parents[1]/'utils/production_report.py').read_text())
        call=next(node for node in ast.walk(tree) if isinstance(node,ast.Call)
                  and isinstance(node.func,ast.Name) and node.func.id=='mass_structure_publication')
        mean_iso,median_iso=object(),object()
        context=dict(np=np,conv=np.array([np.ones((3,3))*v for v in [1.,2.,100.]]),
                     primary_indices=np.arange(3),_map2d=lambda image:image,
                     ensemble_payload={'mean':{'isodensity':mean_iso},'median':{'isodensity':median_iso}})
        image=eval(compile(ast.Expression(call.args[1]),'<production mean map>','eval'),context)
        contour=eval(compile(ast.Expression(call.args[2]),'<production mean contour>','eval'),context)
        np.testing.assert_allclose(image,2.)
        self.assertIs(contour,median_iso)

    def test_mass_uses_real_contours_and_saved_profiles(self):
        from utils.effective_epl import EffectiveEPLFit,evaluate_effective_epl_map,isodensity_structure_profile,radial_mass_structure_profile
        fit=EffectiveEPLFit(True,63.5,63.5,0.,0.,.75,22.,1.,2.,.5,0.,15.,45.,1)
        image=evaluate_effective_epl_map((128,128),fit=fit,pixel_scale=1.,einstein_radius_arcsec=30.)
        iso=isodensity_structure_profile(image,pixel_scale=1.,einstein_radius_arcsec=30.,center_yx=(63.5,63.5))
        slope=radial_mass_structure_profile(image,pixel_scale=1.,einstein_radius_arcsec=30.,center_yx=(63.5,63.5))
        overlay=owner_function('utils/production_report.py','_add_isodensity_overlay',dict(math=math,Ellipse=Ellipse,
            IsodensityStructureProfile=type(iso),extract_central_isodensity_contour=extract_central_isodensity_contour))
        captured=[];real_save=publication._save
        def save(fig,path):
            captured.append(fig);real_save(fig,path)
            if os.environ.get('PUBLICATION_PREVIEW_DIR'):
                preview=Path(os.environ['PUBLICATION_PREVIEW_DIR']); preview.mkdir(parents=True,exist_ok=True)
                fig.savefig(preview/Path(path).name,dpi=150,bbox_inches='tight')
        with tempfile.TemporaryDirectory() as tmp, patch.object(publication,'_save',save):
            path=Path(tmp)/'mass.png'
            publication.mass_structure_publication(path,image,iso,[iso,iso],[slope,slope],pixel_scale=1.,overlay=overlay,system_id="slacs0029")
            self.assertTrue(path.is_file())
            self.assertFalse(path.with_suffix('.caption.txt').exists())
            self.assertTrue(path.with_suffix('.pdf').is_file())
            fig=captured[0];map_ax=fig.axes[0];pa_ax=fig.axes[3]
            self.assertEqual(fig._suptitle.get_text(),'J0029-0055: radial mass structure')
            self.assertEqual(map_ax.get_title(),'Convergence')
            valid_slope = np.isfinite(slope.gamma_prime)
            last_slope = float(np.asarray(slope.radius_re)[np.flatnonzero(valid_slope)[-1]])
            for radial_ax in (fig.axes[2], fig.axes[3], fig.axes[4]):
                np.testing.assert_allclose(radial_ax.get_xlim(), (.3, last_slope))
            self.assertIn('arcsec',map_ax.get_xlabel())
            self.assertEqual(len(map_ax.collections),0) # no centre cross
            self.assertGreater(len(map_ax.patches),0)
            valid=iso.contour_profile_valid & iso.free_fit_success & (iso.radius_re>=.3) & (iso.radius_re<=2.)
            self.assertEqual(len(map_ax.patches),min(4,int(valid.sum())))
            self.assertTrue(all(p.get_linewidth()<=.55 for p in map_ax.patches))
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            upper_bottom=min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in (fig.axes[0],fig.axes[2]))
            lower_top=max(ax.title.get_window_extent(renderer).y1 for ax in (fig.axes[3],fig.axes[4]))
            self.assertGreater(upper_bottom-lower_top,8/72*fig.dpi)
            self.assertAlmostEqual(map_ax.get_position().x0+map_ax.get_position().width/2,
                                   pa_ax.get_position().x0+pa_ax.get_position().width/2,places=6)
            self.assertEqual(set(t.get_text() for t in fig.legends[0].texts),
                {'Ensemble median','16th–84th percentiles','Isodensity contour','Fitted ellipse'})
            # Plotted ellipse axes/centres are physical conversions of these exact fits.
            for ellipse in map_ax.patches:
                radius=(ellipse.width*ellipse.height)**.5/2
                j=np.nanargmin(abs(iso.radius_arcsec-radius))
                self.assertAlmostEqual(ellipse.height/ellipse.width,iso.free_q[j])
                self.assertAlmostEqual(ellipse.angle,iso.free_pa_image_deg[j])


if __name__=='__main__':unittest.main()
