"""Focused publication selection and actual NumPy-grid rendering (no inference)."""
import ast
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils.plot_style import cmap_for_quantity
from utils.plot_orientation import imshow_tensor

ROOT = Path(__file__).resolve().parents[1]


def load_functions(relative, namespace, names=None, after=None):
    nodes = []
    for node in ast.parse((ROOT/relative).read_text()).body:
        if isinstance(node, ast.FunctionDef) and (names is None or node.name in names) and (after is None or node.lineno >= after):
            nodes.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PUBLICATION_QC_DEFAULTS' for t in node.targets):
            nodes.append(node)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])),relative,'exec'),namespace)


def owners():
    ns=dict(np=np,Path=Path,plt=plt,math=math,cmap_for_quantity=cmap_for_quantity,imshow_tensor=imshow_tensor)
    load_functions('utils/spatial.py',ns,{'choose_interior_half_tick'})
    load_functions('utils/utils.py',ns,{'plot_chi2_ranked_grid','_resolve_sigma_for_image','_sigma_normalize_image'})
    load_functions('utils/mock_post_eval_qc.py',ns,{'publication_qc_config', 'select_publication_qc', '_publication_error_label', 'generate_publication_mock_qc'})
    return ns


def fixture():
    codes=np.repeat(np.arange(8),5); n=len(codes)
    er=np.where(codes&4, .03, -.2).astype(float); hlr=np.where(codes&2,-.02,.3).astype(float)
    for code in range(8):
        a=np.flatnonzero(codes==code)
        if not code&4: er[a]=[-.100001,.11,-.2,.3,-.5]
        if not code&2: hlr[a]=[-.100001,.13,.2,-.4,.5]
    metrics=dict(sample_ids=np.arange(n)[::-1]+100,selected_run_idx=np.arange(n)%2,
        recovery_criteria_code_selected=codes,recovery_gt_eligible=np.ones(n,bool),
        er_fractional_error_selected=er, source_r50_raw_fractional_error_selected=hlr,
        source_fragmented_significant_flux_fraction_delta_selected=np.where(codes&1,.02,.15))
    return metrics,np.arange(n,dtype=float)+100,np.full(n,100.)


class PublicationQC(unittest.TestCase):
    def test_psnr_panels_use_clean_masked_references_and_skip_when_disabled(self):
        from utils.image_metrics import gt_peak_psnr
        ns=owners();gt=np.ones((1,1,4,4));runs=np.stack([gt*2])
        model=runs*5;source_only=runs*4
        model[...,0,0]=999;source_only[...,0,0]=999
        mask=np.ones_like(gt);mask[...,0,0]=0
        class HostArray:
            def __init__(self,a):self.a=a
            def detach(self):return self
            def cpu(self):return self
            def numpy(self):return self.a
        torch=types.ModuleType('torch');torch.is_tensor=lambda x:False;torch.as_tensor=np.asarray
        validity=types.ModuleType('utils.pixel_validity')
        validity.broadcast_valid_pixel_mask=lambda m,reference,**kw:HostArray(np.broadcast_to(m,reference.shape))
        with tempfile.TemporaryDirectory() as temp:
            for enabled in [True,False]:
                def writer(fig,path,**kwargs):
                    fig.canvas.draw()
                    axes=[ax for ax in fig.axes if ax.images]
                    tags=[text for ax in axes for text in ax.texts if 'PSNR' in text.get_text()]
                    self.assertEqual(len(tags),5 if enabled else 0)
                    residual=next(t for t in axes[-1].texts if r'\chi^2' in t.get_text())
                    for tag in tags:
                        self.assertIn('0.00 dB',tag.get_text())
                        self.assertEqual(tag.get_fontsize(),residual.get_fontsize())
                        box,reference=tag.get_bbox_patch(),residual.get_bbox_patch()
                        self.assertIs(type(box.get_boxstyle()),type(reference.get_boxstyle()))
                        self.assertEqual(box.get_boxstyle().pad,reference.get_boxstyle().pad)
                        np.testing.assert_array_equal(box.get_facecolor(),reference.get_facecolor())
                        np.testing.assert_array_equal(box.get_edgecolor(),reference.get_edgecolor())
                    return str(path),str(Path(path).with_suffix('.pdf'))
                with patch.dict(sys.modules,{'torch':torch,'utils.pixel_validity':validity}), \
                     patch('utils.image_metrics.gt_peak_psnr',wraps=gt_peak_psnr) as score, \
                     patch('utils.post_eval_figure_io.save_qc_figure',side_effect=writer):
                    ns['plot_chi2_ranked_grid'](root=Path(temp),source=gt,convergence=gt*3,gt_lens_light=gt*7,
                        y_gt=gt*5,y_n=gt*20,gt_y_source_only=gt*4,
                        full_src_samples=runs,full_conv_samples=runs*3,full_lens_light_samples=runs*7,
                        full_y_samples=model,full_y_source_only_samples=source_only,
                        sigma=.1,eval_mask=mask,best_run_per_sample=[0],chi2_per_sample=[1.],n_samples=1,
                        sample_indices=[0],sort_selected_by_rank=False,publication_title='PSNR fixture',
                        show_psnr=enabled,psnr_fontsize=5,fov_source_arcsec=3.,fov_conv_arcsec=7.68,
                        fov_light_arcsec=7.68,fov_meas_arcsec=7.68)
                    self.assertEqual(score.call_count,5 if enabled else 0)

    def test_psnr_toggle_is_typed_and_preserves_selection(self):
        ns=owners();metrics,raw,nu=fixture();calls=[]
        def renderer(**kwargs):
            calls.append(kwargs)
            for ext in ('png','pdf'):
                path=kwargs['root']/ext/Path(kwargs['out_name']).with_suffix('.'+ext).name
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'toggle fixture')
            return str(kwargs['root']/'png'/kwargs['out_name'])
        ns['plot_chi2_ranked_grid']=renderer
        with tempfile.TemporaryDirectory() as temp:
            tables=[]
            for enabled in [True,False]:
                root=Path(temp)/str(enabled)
                ns['generate_publication_mock_qc'](out_dir=root,metrics=metrics,selected_chi2_raw=raw,
                    selected_nvalid=nu,render_kwargs={},config={'show_psnr':enabled})
                self.assertTrue(all(c['show_psnr'] is enabled for c in calls[-5:]))
                tables.append({p.name:p.read_bytes() for p in root.glob('*.selection.tsv')})
                policy=json.loads(next(root.glob('*.caption.json')).read_text())['psnr_policy']
                self.assertEqual(policy['version'],'gt_peak_linear_v1');self.assertIs(policy['enabled'],enabled)
            self.assertEqual(tables[0],tables[1])
        for value in ['false',0,1,None]:
            with self.assertRaises(ValueError):ns['publication_qc_config']({'show_psnr':value})

    def test_all_codes_errors_ties_and_shortfalls(self):
        ns=owners();m,raw,nu=fixture(); before={k:v.copy() for k,v in m.items()}
        groups,values,_=ns['select_publication_qc'](m,raw,nu)
        for code in range(8):
            chosen=[r['index'] for r in groups[str(code)]['rows']]
            self.assertEqual(len(set(chosen)),3)
            self.assertTrue(all(m['recovery_criteria_code_selected'][i]==code for i in chosen))
            if not code&4:
                self.assertEqual(abs(values['er'][chosen[0]]),.100001)
            elif not code&2:
                self.assertEqual(abs(values['hlr'][chosen[0]]),.100001)
            else:
                self.assertEqual(groups[str(code)]['primary_quantity'],'image_fit' if code==7 else 'fragmentation')
        tied=[r['index'] for r in groups['6']['rows']]
        self.assertEqual(int(m['sample_ids'][tied[0]]),min(m['sample_ids'][m['recovery_criteria_code_selected']==6]))
        reverse={k:v[::-1] for k,v in m.items()}
        reversed_groups,_,_=ns['select_publication_qc'](reverse,raw[::-1],nu[::-1])
        for key in groups:
            self.assertEqual([int(m['sample_ids'][r['index']]) for r in groups[key]['rows']],
                [int(reverse['sample_ids'][r['index']]) for r in reversed_groups[key]['rows']])
        for k,v in m.items(): np.testing.assert_array_equal(v,before[k])
        label=ns['_publication_error_label'](values,groups['0']['rows'][0]['index'])
        self.assertTrue(label.startswith('ER '));self.assertIn('HLR ',label)
        self.assertEqual(label.count('Delta'),1);self.assertEqual(len(label.splitlines()),3)
        self.assertNotIn('frac{',label)
        self.assertIn('-10.0001',label)
        m['er_fractional_error_selected'][:5]=[np.nan,-.2,np.inf,np.nan,np.nan]
        g,_,_=ns['select_publication_qc'](m,raw,nu)
        self.assertEqual(g['0']['shortfall'],2);self.assertEqual(len(g['0']['excluded_ids']),4)
        m['recovery_gt_eligible'][:5]=False
        self.assertEqual(ns['select_publication_qc'](m,raw,nu)[0]['0']['shortfall'],3)

    def test_jitter_and_manual_identity_controls(self):
        ns=owners(); metrics,raw,nu=fixture()
        config=dict(rank_jitter=3,rank_jitter_seed=77,
                    ranked_system_ids=[125,None,None,None,None,None],category_system_ids={'6':[105,None,None]})
        a,_,_=ns['select_publication_qc'](metrics,raw,nu,config)
        b,_,_=ns['select_publication_qc'](metrics,raw,nu,config)
        self.assertEqual(a,b)
        self.assertEqual(int(metrics['sample_ids'][a['ranked']['rows'][0]['index']]),125)
        self.assertEqual(int(metrics['sample_ids'][a['6']['rows'][0]['index']]),105)
        self.assertEqual(a['ranked']['rows'][0]['selection_mode'],'manual')
        self.assertTrue(all(abs(r['rank_jitter_offset']) <= 3 for r in a['ranked']['rows']))
        for group in a.values():
            selected=[r['index'] for r in group['rows'] if r['index'] is not None]
            self.assertEqual(len(selected),len(set(selected)))
        for bad in [dict(category_system_ids={'7':[139,None,None]}),
                    dict(ranked_system_ids=[999,None,None,None,None,None]),
                    dict(ranked_system_ids=[125,125,None,None,None,None]),
                    dict(rank_jitter=-1),dict(rank_jitter=1.5)]:
            with self.assertRaises(ValueError): ns['select_publication_qc'](metrics,raw,nu,bad)

    def test_notebook_setup_and_saved_config_consumption(self):
        import yaml
        ns=owners();metrics,raw,nu=fixture()
        nb=json.loads((ROOT/'notebooks/mock_publication_qc_review (1).ipynb').read_text())
        cells=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for cell in cells: compile(cell,'qc_notebook','exec')
        original=Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp=Path(tmp); os.chdir(tmp)
                with self.assertRaises(RuntimeError):exec(cells[0],{})
                os.chdir(ROOT/'notebooks'); env={};exec(cells[0],env);exec(cells[1],env)
                report=tmp/'saved report';(report/'diagnostics').mkdir(parents=True)
                np.savez(report/'diagnostics/mock_metrics.npz',**metrics)
                (report/'provenance').mkdir()
                policy=dict(global_filter_mode='er',hlr_filter_mode='all',discard_gt_hlr_below_arcsec=.15)
                (report/'provenance/evaluation_snapshot.json').write_text(json.dumps(dict(coverage_policy='complete',evaluation_options=policy)))
                env.update(REPORT_ROOT=report,INFERENCE_ROOT=tmp/'inference',RANK_JITTER=4,SHOW_PSNR=False,
                           RANKED_SYSTEM_IDS=[125,None,None,None,None,None])
                ui=types.ModuleType('IPython.display');ui.display=lambda *args,**kwargs:None;ui.Image=object
                with patch.dict(sys.modules,{'IPython':types.ModuleType('IPython'),'IPython.display':ui}):
                    exec(cells[2],env)
                with patch('subprocess.run') as run:
                    exec(cells[3],env)
                command=run.call_args.args[0]
                self.assertIn('--publication-qc-only',command)
                self.assertEqual(command[command.index('--output-root')+1],str(report))
                config=yaml.safe_load((report/'report/qc/notebook_selection.yaml').read_text())
                self.assertIs(config['show_psnr'],False)
                groups,_,_=ns['select_publication_qc'](metrics,raw,nu,config)
                self.assertEqual(int(metrics['sample_ids'][groups['ranked']['rows'][0]['index']]),125)
        finally:os.chdir(original)

    def test_real_gallery_and_sidecars(self):
        ns=owners(); m,raw,nu=fixture(); n=len(raw)
        rng=np.random.default_rng(12); gt=rng.uniform(.01,1,(n,1,16,16)); runs=np.stack([gt*.9,gt*1.1]); kap=gt*3+.2
        kwargs=dict(source=gt,convergence=kap,gt_lens_light=gt,y_gt=gt,y_n=gt,
            gt_y_source_only=gt,full_src_samples=runs,full_conv_samples=np.stack([kap,kap*1.1]),
            full_lens_light_samples=runs,full_y_samples=runs,full_y_source_only_samples=runs,
            sigma=.1,eval_mask=None,sampler_label='LensFusion',panel_mode='joint',
            fov_source_arcsec=3,fov_conv_arcsec=7.68,fov_light_arcsec=7.68,fov_meas_arcsec=7.68)
        # Only optional Torch tensor detection is substituted; the actual image renderer,
        # normalization, image orientation, paired writer and artifact tracker run.
        torch=types.ModuleType('torch');torch.is_tensor=lambda x:False
        from utils.post_eval_artifacts import PostEvalArtifactTracker
        from utils.post_eval_figure_io import save_qc_figure
        rendered_pages=[]
        def compact_export(fig, path, **options):
            fig.canvas.draw()
            image_axes=[ax for ax in fig.axes if ax.images]
            ncolumns=11
            rows=[image_axes[start:start+ncolumns] for start in range(0,len(image_axes),ncolumns)]
            self.assertEqual(len(rows),6)
            for row in rows:
                # Source/convergence/light/model/source-only reconstructions each have a
                # top-centred tag; GT/observation/residual panels do not.
                for col,ax in enumerate(row):
                    tags=[t for t in ax.texts if 'PSNR' in t.get_text()]
                    self.assertEqual(len(tags),int(col in (1,3,5,7,9)))
                    for tag in tags:
                        self.assertEqual(tag.get_position(),(.5,.97));self.assertEqual(tag.get_ha(),'center')
                        if 'infty' in tag.get_text():self.assertIn(r'$\infty$',tag.get_text())
            for row in rows:
                positions=[ax.get_position() for ax in row]
                for ax,position in zip(row,positions):
                    self.assertAlmostEqual(position.width*fig.get_figwidth(),position.height*fig.get_figheight(),places=8)
                for left,right in zip(positions,positions[1:]):
                    self.assertAlmostEqual(left.x1,right.x0,places=8)
            for i in range(1,len(rows)):
                gap=(rows[i-1][0].get_position().y0-rows[i][0].get_position().y1)*fig.get_figheight()
                self.assertAlmostEqual(gap,.08 if 'category' in str(path) and i==3 else 0.,places=8)
            self.assertEqual([ax.get_title() for ax in rows[0]],
                             ['GT','LensFusion','GT','LensFusion','GT','LensFusion','Observation','LensFusion','GT','LensFusion','Residuals'])
            groups=[artist.get_text() for artist in fig.texts]
            for label in ['Source','Convergence','Lens light','Measurement','Deflected source','Residual']:
                self.assertIn(label,groups)
            rank_ax=fig.axes[0]
            if 'ranked' in str(path):
                self.assertEqual(rank_ax.get_title(),'Percentile')
                self.assertTrue(rank_ax.texts[0].get_text().isdigit())
            for ax in rows[-1]:
                for text in ax.texts:
                    if text.get_position()[1] < 0:
                        bounds=text.get_window_extent(fig.canvas.get_renderer())
                        self.assertGreaterEqual(bounds.x0,ax.bbox.x0-1e-7)
                        self.assertLessEqual(bounds.x1,ax.bbox.x1+1e-7)
            lowest_text=min(text.get_window_extent(fig.canvas.get_renderer()).y0/fig.dpi
                            for ax in rows[-1] for text in ax.texts)
            colorbar_top=max(ax.get_position().y1*fig.get_figheight() for ax in fig.axes[-3:])
            self.assertAlmostEqual((lowest_text-colorbar_top)*72,6.,places=6)
            rendered_pages.append(str(path))
            return save_qc_figure(fig,path,**options)
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules,torch=torch), \
                patch('utils.post_eval_figure_io.save_qc_figure',side_effect=compact_export):
            dest=Path(os.environ.get('QC_PREVIEW_DIR',temp));dest.mkdir(parents=True,exist_ok=True)
            tracker=PostEvalArtifactTracker.start(dest)
            paths=ns['generate_publication_mock_qc'](out_dir=dest/'report/qc',metrics=m,
                selected_chi2_raw=raw,selected_nvalid=nu,render_kwargs=kwargs,
                provenance={'snapshot_id':'synthetic'},artifact_recorder=tracker.record_file,
                config=dict(rank_jitter=2,ranked_system_ids=[125,None,None,None,None,None],category_system_ids={'0':[135,None,None]}))
            tracker.commit()
            self.assertEqual(len(paths),20)
            self.assertEqual(len(rendered_pages),5)
            for table in (dest/'report/qc').glob('*.tsv'):
                with table.open() as handle:
                    rows=list(csv.DictReader(handle,delimiter='\t'))
                self.assertEqual(len(rows),6)
                if 'ranked' in table.name:
                    self.assertEqual(int(rows[0]['sample_id']),125);self.assertEqual(rows[0]['selection_mode'],'manual')
                if 'category_00' in table.name:
                    self.assertEqual(int(rows[3]['sample_id']),135);self.assertEqual(rows[3]['selection_mode'],'manual')
                for r in rows:
                    i=np.flatnonzero(m['sample_ids']==int(r['sample_id']))[0]
                    self.assertEqual(int(r['selected_run']),int(m['selected_run_idx'][i]))
                    self.assertEqual(float(r['er']),float(m['er_fractional_error_selected'][i]))
            from utils.mock_qc_paper_export import export_publication_qc_for_manuscript, file_sha256
            manifest=export_publication_qc_for_manuscript(dest/'report/qc', dest/'paper')
            exported=json.loads(manifest.read_text())['figures']
            self.assertEqual([f['draft_figure'] for f in exported], ['3','D4','D5','D6','D7'])
            for item in exported:
                self.assertEqual(file_sha256(dest/'paper'/item['target_pdf']), file_sha256(item['source_pdf']))
            self.assertEqual([set(r['criteria_code'] for r in f['rows']) for f in exported[1:]],
                             [{6,7},{4,5},{2,3},{0,1}])
            import fitz
            for pdf in (dest/'report/qc/pdf').glob('*.pdf'):
                with fitz.open(pdf) as doc:
                    page=doc[0];self.assertAlmostEqual(page.rect.width/72,9.6457,places=3)
                    text=page.get_text();self.assertIn('LensFusion',text);self.assertNotIn('selected run',text)
                    for block in page.get_text('blocks'):
                        self.assertGreaterEqual(block[0],0);self.assertLessEqual(block[2],page.rect.width)
                        self.assertGreaterEqual(block[1],0);self.assertLessEqual(block[3],page.rect.height)

if __name__=='__main__': unittest.main()
