"""Bounded real rendering/export checks; no Torch, inference or real-cohort claim."""
import ast
import json
import os
from pathlib import Path
import tempfile
import typing
import unittest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image
from utils import mock_reporting_plotting as plotting
from utils.post_eval_figure_io import (save_analytic_figure, _bottom_legend_export_bbox,
                                      evaluation_figure_context)

ROOT=Path(__file__).resolve().parents[1]


def load_plot_owners(writer):
    # Verbatim pure plotting functions, bypassing only unrelated heavy imports.
    namespace=dict(vars(plotting), **{})
    namespace.update(vars(typing))
    namespace.update(np=np,plt=plt,Path=Path,save_analytic_figure=writer)
    wanted={
        'utils/mock_evaluation_report.py': {
            '_recovery_column_specifications','_draw_recovery_distribution_column','_save_recovery_column','_save_metrics_npz',
            '_save_recovery_overview','plot_recovery_state_axis','_plot_recovery_state_overview',
            '_save_robustness_overview','plot_recovery_difficulty_axis','_integer_recovery_counts',
            '_save_recovery_reliability','_reliability_curves',
            '_wilson_interval','RELIABILITY_LABELS',
            'RECOVERY_FIGURE_HEIGHT_IN','RECOVERY_COLUMN_WIDTH_IN','RECOVERY_CRITERIA_SCALAR_GROUPS',
            'ER_RECOVERY_ABS_FRAC_THRESHOLD','SOURCE_R50_RECOVERY_ABS_FRAC_THRESHOLD'},
        'utils/mock_lens_scalar_evaluation.py': {'_mass_recovery_columns','_plot_mass_scalar_recovery','_plot_mass_conditional_errors'},
    }
    for relative,names in wanted.items():
        nodes=[]
        for node in ast.parse((ROOT/relative).read_text()).body:
            if isinstance(node,ast.FunctionDef) and node.name in names:
                nodes.append(node)
            elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets):
                nodes.append(node)
        code=compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])),str(ROOT/relative),'exec')
        exec(code,namespace)
    return namespace


class BottomLegendExport(unittest.TestCase):
    def test_top_only_crop_keeps_width_and_axes_geometry(self):
        fig,ax=plt.subplots(figsize=(4.,3.))
        ax.set_position((.15,.2,.75,.45))
        fig.suptitle('Mock: crop check',y=.8,fontsize=11)
        before=ax.get_position().bounds
        with tempfile.TemporaryDirectory() as directory:
            png,pdf=save_analytic_figure(fig,Path(directory)/'crop.png',trim_top=True)
            with Image.open(png) as image:
                self.assertEqual(image.width,2400)
                self.assertLess(image.height,1800)
            self.assertTrue(Path(pdf).is_file())
            np.testing.assert_allclose(ax.get_position().bounds,before)
        plt.close(fig)


    def test_title_free_top_crop_preserves_legend_and_provisional_label(self):
        """The previous canvas top must not anchor a title-free coverage tag."""
        import fitz
        fig, ax = plt.subplots(figsize=(4., 3.))
        ax.set_position((.16, .28, .72, .41))
        ax.plot([0, 1], [0, 1])
        ax.set_title('Source half-light radius')
        ax.set_xlabel('Ground truth')
        key = fig.legend([Line2D([], [], color='black')], ['Median'],
                         loc='lower center', bbox_to_anchor=(.5, .05))
        initial = tuple(ax.get_position().bounds)
        with tempfile.TemporaryDirectory() as directory:
            with evaluation_figure_context('PROVISIONAL TEST COHORT'):
                png, pdf = save_analytic_figure(fig, Path(directory)/'title_free.png',
                                                bottom_legend=key, trim_top=True)
            with Image.open(png) as rendered:
                self.assertEqual(rendered.width, 2400)
                self.assertLess(rendered.height, 1800)
            with fitz.open(pdf) as document:
                page = document[0]
                self.assertAlmostEqual(page.rect.width, 4*72, delta=.2)
                text = page.get_text()
                for required in ('PROVISIONAL TEST COHORT', 'Source half-light radius', 'Median'):
                    self.assertIn(required, text)
                # These visible groups must be fully inside the exported page.
                for item in page.get_text('blocks'):
                    if str(item[4]).strip():
                        self.assertGreaterEqual(item[1], -1)
                        self.assertLessEqual(item[3], page.rect.height + 1)
        np.testing.assert_allclose(ax.get_position().bounds, initial)
        plt.close(fig)

    def test_calibration_variants_keep_identical_density_data(self):
        seen={}
        def writer(fig,path,**kwargs):
            upper=[ax for ax in fig.axes if ax.get_title() in ('Axis ratio','Position angle','Density slope')]
            self.assertEqual(len(upper),3)
            seen[Path(path).stem]=[(ax.collections[0].get_array().copy(),ax.collections[0].get_clim(),ax.bbox.width,ax.bbox.height) for ax in upper]
            if 'density_only' not in Path(path).stem:
                for i,ax in enumerate(upper):
                    lower=fig.axes[3*i+1]
                    self.assertAlmostEqual(ax.bbox.y0,lower.bbox.y1)
                    self.assertEqual(ax.yaxis.label.get_fontsize(),10)
                    self.assertEqual(lower.yaxis.label.get_fontsize(),8)
                    expected = (
                        (np.linspace(-.3, .3, 7), ('', '-0.20', '', '0', '', '0.20', '')),
                        (np.arange(-45., 46., 15.), ('', '-30', '', '0', '', '30', '')),
                        (np.linspace(-.45, .45, 7), ('', '-0.30', '', '0', '', '0.30', '')),
                    )[i]
                    np.testing.assert_allclose(lower.get_yticks(), expected[0])
                    self.assertEqual(tuple(t.get_text() for t in lower.get_yticklabels()), expected[1])
            if 'density_only' in Path(path).stem:
                self.assertTrue(all(ax.get_xlabel() for ax in upper))
                self.assertEqual(len(fig.axes),4)
            from helpers.smoke_paper_layouts import audit
            original_dpi = fig.dpi
            for dpi in (100,600):
                fig.set_dpi(dpi)
                self.assertFalse(audit(fig,kwargs.get('bottom_legend')))
            fig.set_dpi(original_dpi)
            paths = save_analytic_figure(fig,path,**kwargs)
            self.assertTrue(all(Path(p).is_file() for p in paths))
            return paths
        owners=load_plot_owners(writer)
        x=np.linspace(.45,.78,40);pa=np.linspace(0,179,40)
        args=dict(gt_q=x,rec_q=x*.99,gt_gamma=x+1,rec_gamma=x+1.01,
            gt_pa=pa,rec_pa=pa+1,gt_q_for_pa=x,pa_error=np.ones(40))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root/'saved_metrics.npz', **args)
            with np.load(root/'saved_metrics.npz') as saved:
                args = {key:saved[key] for key in saved.files}
            owners['_plot_mass_scalar_recovery'](root/'full.png',**args)
            owners['_plot_mass_scalar_recovery'](root/'density_only.png',show_error_row=False,**args)
        for full,density in zip(seen['full'],seen['density_only']):
            np.testing.assert_array_equal(full[0],density[0])
            self.assertEqual(full[1],density[1])
            np.testing.assert_allclose(full[2:],density[2:])


    def test_compact_robustness_headings_belong_to_their_own_panel(self):
        rng=np.random.default_rng(8);n=100;seen=[]
        metrics=dict(source_r50_gt=rng.uniform(.04,.5,n),er_gt=rng.uniform(.5,2,n),
            peak_contrast_gt_log10_postpsf_source_over_lens=rng.uniform(-2,0,n),
            recovery_gt_eligible=np.ones(n,bool))
        for prefix in ('er','source_r50','source_fragmentation'):
            metrics[prefix+'_recovery_pass_runs']=rng.random((3,n))>.3
            metrics[prefix+'_evaluable_runs']=np.ones((3,n),bool)
        def writer(fig,path,**kwargs):
            self.assertEqual(fig._suptitle.get_text(),
                'Recovery in at least one run across the mock population')
            axes=[ax for ax in fig.axes if ax.get_title()]
            self.assertEqual(len(axes),3)
            for dpi in (100,600):
                fig.set_dpi(dpi);fig.canvas.draw();renderer=fig.canvas.get_renderer()
                for i,ax in enumerate(axes):
                    letter=next(t for t in ax.texts if t.get_text()==f'({chr(97+i)})')
                    bb=letter.get_window_extent(renderer);title=ax.title.get_window_extent(renderer)
                    self.assertAlmostEqual(bb.x0,ax.bbox.x0)
                    self.assertGreaterEqual((title.x0-bb.x1)*72/dpi,4.)
                    self.assertGreater(bb.y0,ax.bbox.y1+3*dpi/72)
                    self.assertNotIn('\n',ax.get_title())
                    self.assertEqual(ax.title.get_fontsize(),10)
                    if i:
                        previous=axes[i-1].title.get_window_extent(renderer)
                        self.assertGreaterEqual((bb.x0-previous.x1)*72/dpi,4.)
            seen.append(True)
            return str(path),str(Path(path).with_suffix('.pdf'))
        load_plot_owners(writer)['_save_robustness_overview'](metrics,Path('robustness.png'))
        self.assertEqual(seen,[True])

    def test_mass_panel_order_keeps_axial_data_and_angular_locators(self):
        parameters=dict(gt_q=[.6,.95,.7],rec_q=[.62,.96,.65],
            gt_gamma=[1.8,2.1,2.3],rec_gamma=[.8,2.2,3.4],
            gt_pa=[179.,1.,45.],rec_pa=[1.,179.,np.nan],
            gt_q_for_pa=[.6,.95,.7],pa_error=[2.,-2.,5.])
        seen=[]
        def writer(fig,path,**kwargs):
            fig.canvas.draw()
            calibration=Path(path).stem=='calibration'
            axes=[fig.axes[3*i] for i in range(3)] if calibration else fig.axes[:3]
            self.assertEqual([ax.get_title() for ax in axes],['Axis ratio','Position angle','Density slope'])
            pa=axes[1]
            np.testing.assert_allclose(np.diff(pa.yaxis.get_major_locator().tick_values(0,60)),30 if calibration else 15)
            if calibration:
                self.assertEqual(fig._suptitle.get_text(),'Mock: effective mass-parameter recovery')
                np.testing.assert_allclose(np.diff(fig.axes[4].yaxis.get_major_locator().tick_values(0,60)),30)
                # The fixed-width crop must retain residual labels with signed
                # two-decimal ticks at both preview and publication resolution.
                for dpi in (100,600):
                    fig.set_dpi(dpi)
                    bbox=_bottom_legend_export_bbox(fig,kwargs['bottom_legend'])
                    renderer=fig.canvas.get_renderer()
                    for i, upper in enumerate(axes):
                        lower = fig.axes[3*i+1]
                        self.assertAlmostEqual(upper.bbox.y0, lower.bbox.y1)
                        # Tick clearance must hold within a scale as well as
                        # between the two scales at their shared boundary.
                        for ax in (upper, lower):
                            visible = [label for value,label in zip(ax.get_yticks(),ax.get_yticklabels())
                                if ax.get_ylim()[0] <= value <= ax.get_ylim()[1]]
                            boxes = [label.get_window_extent(renderer) for label in visible]
                            for below,above in zip(boxes,boxes[1:]):
                                self.assertGreaterEqual((above.y0-below.y1)*72/dpi,2.)
                        letter = next(t for t in upper.texts if t.get_text()==f'({chr(97+i)})')
                        bounds = letter.get_window_extent(renderer)
                        self.assertAlmostEqual(bounds.x0,upper.bbox.x0)
                        self.assertGreaterEqual((upper.title.get_window_extent(renderer).x0-bounds.x1)*72/dpi,2.)
                        letter = next(t for t in lower.texts if t.get_text()==f'({chr(100+i)})')
                        bounds = letter.get_window_extent(renderer)
                        self.assertAlmostEqual((bounds.x0-lower.bbox.x0)*72/dpi,4.6)
                        self.assertAlmostEqual((lower.bbox.y1-bounds.y1)*72/dpi,4.7)
                    for ax in fig.axes:
                        for label in [ax.yaxis.label,*ax.get_yticklabels()]:
                            if not label.get_visible() or not label.get_text():continue
                            bounds=label.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
                            self.assertGreaterEqual(bounds.x0,bbox.x0)
                            self.assertLessEqual(bounds.x1,bbox.x1)
                    # Containment alone missed labels overlapping the preceding
                    # column. Reserve at least three physical points at both rows.
                    for row_indices in ((0,3,6),(1,4,7)):
                        for previous_index,current_index in zip(row_indices,row_indices[1:]):
                            previous,current=fig.axes[previous_index],fig.axes[current_index]
                            for label in [current.yaxis.label,*current.get_yticklabels()]:
                                if not label.get_visible() or not label.get_text():continue
                                gap=label.get_window_extent(renderer).x0-previous.bbox.x1
                                self.assertGreaterEqual(gap/fig.dpi*72,3.)
                self.assertEqual(fig.get_figwidth(),7.)
            self.assertLess(max(axes[2].get_xticks()),3.)
            seen.append(calibration)
            return str(path),str(Path(path).with_suffix('.pdf'))
        owners=load_plot_owners(writer)
        q,pa,slope=owners['_mass_recovery_columns'](**parameters)
        np.testing.assert_array_equal(q['gt'],parameters['gt_q'])
        np.testing.assert_array_equal(slope['rec'],parameters['rec_gamma'])
        np.testing.assert_array_equal(pa['gt'],[179.])
        np.testing.assert_array_equal(pa['rec'],[181.])
        np.testing.assert_array_equal(pa['errors'],[2.])
        owners['_plot_mass_scalar_recovery'](Path('calibration.png'),**parameters)
        owners['_plot_mass_conditional_errors'](Path('bias.png'),**parameters)
        self.assertEqual(seen,[True,False])

    def test_notebook_scalar_panels_keep_parameter_errorbars_and_pa_frames(self):
        notebook=json.loads((ROOT/'notebooks/observation_paper_reconstructions_radial_uniform.ipynb').read_text())
        ns=dict(vars(plotting),np=np,plt=plt,COMPARISON_ER_FIELD='einstein_radius_arcsec')
        wanted={'SCALAR_COMPARISON_FIELDS','SCALAR_REFERENCE_STYLES','render_scalar_comparison','scalar_comparison_title','comparison_number','saved_number'}
        for cell in notebook['cells']:
            if cell['cell_type']!='code':continue
            nodes=[]
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and (t.id in wanted or t.id.startswith('SCALAR_')) for t in node.targets):
                    if cell is notebook['cells'][3] or any(isinstance(t,ast.Name) and t.id in wanted for t in node.targets):nodes.append(node)
                elif isinstance(node,ast.FunctionDef) and node.name in wanted:nodes.append(node)
            exec(compile(ast.Module(body=nodes,type_ignores=[]),'<notebook scalar owners>','exec'),ns)
        row=dict(system_id='fixture',pa_plot_p16=176.,pa_plot_p50=181.,pa_plot_p84=186.)
        parameters=('einstein_radius','axis_ratio','position_angle','slope')
        values=((1.1,1.15),(.65,.68),(179.,181.),(2.1,1.8))
        for parameter,(x,y) in zip(parameters,values):
            row.update({f'{parameter}_included':True,f'{parameter}_warnings':'',
                f'lit_{parameter}_reference':'Etherington2022_Table2',f'lit_{parameter}':x,
                f'lit_{parameter}_err_minus':.02,f'lit_{parameter}_err_plus':.03,
                f'lf_{parameter}_p16':y-.04,f'lf_{parameter}_p50':y,f'lf_{parameter}_p84':y+.06})
        ns.update(main_references=('Etherington2022_Table2',),scalar_plot_rows=lambda **kw:[row])
        fig=ns['render_scalar_comparison']()
        fig.canvas.draw()
        self.assertEqual([ax.get_title() for ax in fig.axes],['Einstein radius','Axis ratio','Position angle','Density slope'])
        for ax,parameter,(x,y) in zip(fig.axes,parameters,values):
            data,_,bars=ax.containers[0].lines
            np.testing.assert_allclose(np.asarray(data.get_xdata(),float),[x])
            np.testing.assert_allclose(np.asarray(data.get_ydata(),float),[y])
            np.testing.assert_allclose(bars[0].get_segments()[0],[[x-.02,y],[x+.03,y]])
            lo,hi=(176.,186.) if parameter=='position_angle' else (y-.04,y+.06)
            np.testing.assert_allclose(bars[1].get_segments()[0],[[x,lo],[x,hi]])
            self.assertEqual(ax.get_xlim(),ax.get_ylim())
        self.assertIn(r'PA$_{\rm image}$',fig.axes[2].get_xlabel())
        self.assertIn(r'PA$_{\rm sky}$',fig.axes[2].get_ylabel())
        self.assertEqual(fig._suptitle.get_text(),'SLACS: LensFusion and Etherington et al. (2022)')
        self.assertEqual(list(ns['SCALAR_COMPARISON_FIELDS']),['einstein_radius','slope','axis_ratio','position_angle'])
        plt.close(fig)

    def test_actual_three_renderers_keep_frame_and_small_bottom_margin(self):
        seen=[]
        with tempfile.TemporaryDirectory() as temporary:
            if os.environ.get('LEGEND_PREVIEW_DIR'):
                temporary=os.environ['LEGEND_PREVIEW_DIR']
                Path(temporary).mkdir(parents=True,exist_ok=True)
            def writer(fig,path,**kwargs):
                self.assertIn('bottom_legend',kwargs)
                legend=kwargs['bottom_legend'];self.assertIsNotNone(legend)
                positions=[ax.get_position().bounds for ax in fig.axes]
                original_size=fig.get_size_inches().copy()
                bbox=_bottom_legend_export_bbox(fig,legend)
                frame=legend.get_frame()
                low=frame.get_window_extent(fig.canvas.get_renderer()).y0/fig.dpi-frame.get_linewidth()/144
                self.assertAlmostEqual((low-bbox.y0)*72,3.,places=6)
                paths=save_analytic_figure(fig,path,**kwargs)
                np.testing.assert_allclose(fig.get_size_inches(),original_size)
                np.testing.assert_allclose([ax.get_position().bounds for ax in fig.axes],positions)
                with Image.open(paths[0]) as image:
                    self.assertEqual(image.width,round(original_size[0]*600))
                    ink=np.any(np.asarray(image.convert('RGB'))<245,axis=2)
                    bottom_rows=image.height-1-np.flatnonzero(ink.any(axis=1))[-1]
                    self.assertGreater(bottom_rows/600*72,2)
                    self.assertLess(bottom_rows/600*72,4.2)
                # Optional: PDF parser checks actual physical output width.
                try:
                    import fitz
                except ImportError:
                    pass
                else:
                    with fitz.open(paths[1]) as pdf:
                        self.assertAlmostEqual(pdf[0].rect.width,original_size[0]*72,places=3)
                seen.append(Path(path).stem)
                return paths
            owners=load_plot_owners(writer)
            rng=np.random.default_rng(30);count=512
            er=rng.uniform(.5,2.,count);hlr=rng.uniform(.04,.52,count)
            bits=rng.integers(0,8,count)
            metrics=dict(er_gt=er,er_selected=er*(1+rng.normal(0,.03,count)),
                source_r50_gt=hlr,source_r50_raw_selected=hlr*(1+rng.normal(0,.12,count)),
                recovery_gt_eligible=np.ones(count,bool),recovery_criteria_code_selected=bits,
                er_selected_pass=(bits&4)>0,source_r50_selected_pass=(bits&2)>0,
                source_fragmentation_selected_pass=(bits&1)>0,selected_run_success=bits==7)
            owners['_save_recovery_overview'](metrics,Path(temporary)/'mock5000_recovery_overview.png')
            owners['_plot_recovery_state_overview'](metrics,Path(temporary)/'mock5000_recovery_state.png')
            q=rng.uniform(.45,.96,count);gamma=rng.uniform(1.5,2.1,count);pa=rng.uniform(0,180,count)
            pa_error=rng.normal(0,5,count)
            owners['_plot_mass_scalar_recovery'](Path(temporary)/'effective_epl_calibration.png',
                gt_q=q,rec_q=np.clip(q+rng.normal(0,.06,count),.2,1),
                gt_gamma=gamma,rec_gamma=gamma+rng.normal(0,.08,count),gt_pa=pa,
                rec_pa=(pa+pa_error)%180,gt_q_for_pa=q,pa_error=pa_error)
            self.assertEqual(len(seen),3)

    def test_report_registers_both_recovery_layouts_from_persisted_metrics(self):
        owners=load_plot_owners(save_analytic_figure)
        rng=np.random.default_rng(41);er=rng.uniform(.5,2.,64);source=rng.uniform(.04,.52,64)
        metrics=dict(er_gt=er,er_selected=er*1.02,source_r50_gt=source,source_r50_raw_selected=source*.98)
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            owners['_save_metrics_npz'](metrics,directory/'metrics.npz')
            with np.load(directory/'metrics.npz') as saved:
                owners['metrics']={key:saved[key] for key in saved.files}
            recorded=[]
            owners.update(report_dir=directory,report_prefix='fixture',prefix='fixture',large_population=True,
                          recovery_panels_dir=directory/'panels',recovery_panel_paths={},artifact_recorder=recorded.append)
            owners['recovery_panels_dir'].mkdir()
            function=next(n for n in ast.parse((ROOT/'utils/mock_evaluation_report.py').read_text()).body
                          if isinstance(n,ast.FunctionDef) and n.name=='save_mock_evaluation_report')
            record=next(n for n in function.body if isinstance(n,ast.FunctionDef) and n.name=='record')
            block=next(n for n in function.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name)
                       and n.test.id=='large_population' and any(isinstance(v,ast.Call) and isinstance(v.func,ast.Name)
                       and v.func.id=='_save_recovery_overview' for v in ast.walk(n)))
            # Execute the actual report-registration branch, serializers and
            # renderers, bypassing only unrelated report/measurement work.
            exec(compile(ast.Module(body=[record,block],type_ignores=[]),'<actual recovery report branch>','exec'),owners)
            density=owners['recovery_density_only_result'];full=owners['recovery_overview_result']
            self.assertIn(density,recorded);self.assertIn(full,recorded)
            for path in (density,full):
                self.assertTrue(Path(path).is_file())
                self.assertTrue((Path(path).parent.parent/'pdf'/Path(path).with_suffix('.pdf').name).is_file())
            with Image.open(full) as a,Image.open(density) as b:
                self.assertEqual(a.width,b.width);self.assertLess(b.height,a.height)

    def test_coverage_caption_and_explicit_crop_policy(self):
        from utils.publication_style import paper_legend
        with tempfile.TemporaryDirectory() as temporary:
            fig,ax=plt.subplots(figsize=(3.2,2.4));ax.plot([0,1],[0,1]);ax.set_xlabel('Ground truth')
            key=paper_legend(fig,handles=[Line2D([],[],label='Median')],loc='upper center',bbox_to_anchor=(.5,-.2))
            with self.assertRaises(ValueError):
                save_analytic_figure(fig,Path(temporary)/'ambiguous.png',bbox_inches='tight',bottom_legend=key)
            count=len(fig.texts)
            with evaluation_figure_context('PROVISIONAL — 4500/5000 systems; all 10 runs/system'):
                paths=save_analytic_figure(fig,Path(temporary)/'caption.png',bottom_legend=key)
            self.assertEqual(len(fig.texts),count)
            self.assertTrue(all(Path(p).is_file() for p in paths))
            plt.close(fig)


if __name__=='__main__':
    unittest.main()
