"""Bounded presentation QA: actual renderers; tiny synthetic arrays, no inference.

Run from the repository root. --output retains PDF/PNG previews and audit JSON.
"""
from pathlib import Path
import ast,json,math,sys,typing,types,tempfile,argparse,__future__
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_post_eval_legend_padding import load_plot_owners
from utils.post_eval_figure_io import save_analytic_figure,_bottom_legend_export_bbox
from utils.publication_style import publication_context
from utils.plot_style import semantic_panel_style
from utils.plot_orientation import imshow_tensor
from utils.spatial import choose_interior_half_tick
def texts(fig):
    result=[];seen=set()
    def add(t,ax=None,kind='text'):
        if id(t) in seen or not t.get_visible() or not t.get_text():return
        seen.add(id(t));result.append((t,ax,kind))
    for t in fig.texts:add(t)
    for ax in fig.axes:
        for t in [ax.title,ax.xaxis.label,ax.yaxis.label]:add(t,ax)
        for axis in (ax.xaxis,ax.yaxis):
            if not axis.get_visible():continue
            lo,hi=sorted(axis.get_view_interval())
            for value,t in zip(axis.get_majorticklocs(),axis.get_ticklabels()):
                if lo-1e-8<=value<=hi+1e-8:add(t,ax,'tick')
            add(axis.get_offset_text(),ax)
        for t in ax.texts:add(t,ax)
        if ax.get_legend():
            for t in ax.get_legend().get_texts():add(t,ax,'legend')
    for key in fig.legends:
        for t in key.get_texts():add(t,None,'legend')
    return result

def audit(fig,legend=None):
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    b=(_bottom_legend_export_bbox(fig,legend).transformed(fig.dpi_scale_trans) if legend else fig.bbox)
    ts=texts(fig);issues=[]
    boxes=[t.get_window_extent(renderer) for t,_,_ in ts]
    axis_bounds={id(ax):ax.bbox.bounds for ax in fig.axes}
    for (t,ax,kind),bb in zip(ts,boxes):
        if bb.x0<b.x0-.2 or bb.x1>b.x1+.2 or bb.y0<b.y0-.2 or bb.y1>b.y1+.2:issues.append(('clip',t.get_text()))
    for i,((t,a,k),x) in enumerate(zip(ts,boxes)):
        for (u,c,j),y in zip(ts[i+1:],boxes[i+1:]):
            if x.overlaps(y):issues.append(('text',t.get_text(),u.get_text()))
        if k=='legend':continue
        for other in fig.axes:
            # Twin axes may differ by round-off after aspect/layout updates.
            if other is a or a is not None and np.allclose(
                    axis_bounds[id(a)],axis_bounds[id(other)],rtol=0,atol=1e-8):continue
            if x.overlaps(other.bbox):issues.append(('panel',t.get_text(),fig.axes.index(other)))
    return issues


def run(output, notebook):
    output.mkdir(parents=True,exist_ok=True)
    report=[];rng=np.random.default_rng(30);n=512
    er=rng.uniform(.5,2,n);hlr=rng.uniform(.04,.52,n);bits=rng.integers(0,8,n)
    metrics=dict(er_gt=er,er_selected=er*(1+rng.normal(0,.03,n)),source_r50_gt=hlr,
        source_r50_raw_selected=hlr*(1+rng.normal(0,.12,n)),recovery_gt_eligible=np.ones(n,bool),
        recovery_criteria_code_selected=bits,er_selected_pass=(bits&4)>0,source_r50_selected_pass=(bits&2)>0,
        source_fragmentation_selected_pass=(bits&1)>0,selected_run_success=bits==7)
    q=rng.uniform(.45,.96,n);g=rng.uniform(1.5,2.1,n);pa=rng.uniform(0,180,n);err=rng.normal(0,5,n)
    parameters=dict(gt_q=q,rec_q=np.clip(q+rng.normal(0,.06,n),.2,1),gt_gamma=g,
        rec_gamma=g+rng.normal(0,.08,n),gt_pa=pa,rec_pa=(pa+err)%180,gt_q_for_pa=q,pa_error=err)
    # Persist/read the numerical fixture before passing it to the actual renderers.
    np.savez(output/'saved_metrics.npz',**metrics)
    with np.load(output/'saved_metrics.npz') as f:metrics={k:f[k] for k in f.files}
    density_arrays={}
    def writer(fig,path,**kwargs):
        name=Path(path).stem
        original_dpi=fig.dpi
        for dpi in (100,600):
            fig.set_dpi(dpi)
            issues=audit(fig,kwargs.get('bottom_legend'))
            assert not issues,(name,dpi,issues)
        fig.set_dpi(original_dpi)
        if name.startswith('recovery_overview'):
            main=[ax for ax in fig.axes if ax.get_title() in ('Source half-light radius','Einstein radius')]
            density_arrays[name]=[ax.collections[0].get_array().copy() for ax in main]
            if not name.endswith('density_only'):
                for upper in main:
                    lower=next(ax for ax in fig.axes if ax is not upper and np.isclose(ax.bbox.y1,upper.bbox.y0) and np.isclose(ax.get_position().x0,upper.get_position().x0))
                    assert abs(upper.bbox.y0-lower.bbox.y1)<1e-8
            else:
                assert not any(ax.get_ylabel()=='Fractional error [%]' for ax in fig.axes)
                assert all(ax.get_xlabel() for ax in main)
        paths=save_analytic_figure(fig,path,**kwargs)
        report.append(dict(name=name,text_groups=len(texts(fig)),issues=[]))
        return paths
    owners=load_plot_owners(writer)
    owners['_plot_mass_scalar_recovery'](output/'effective_epl_calibration.png',**parameters)
    owners['_plot_mass_scalar_recovery'](output/'effective_epl_calibration_density_only.png',show_error_row=False,**parameters)
    owners['_save_recovery_overview'](metrics,output/'recovery_overview.png')
    owners['_save_recovery_overview'](metrics,output/'recovery_overview_density_only.png',show_error_row=False)
    for a,b in zip(density_arrays['recovery_overview'],density_arrays['recovery_overview_density_only']):
        np.testing.assert_array_equal(a,b)

    # Actual notebook gallery and pagination functions; no map preparation/science.
    nb=json.loads(notebook.read_text());ns=dict(math=math,np=np,plt=plt,LogNorm=LogNorm,
        imshow_tensor=imshow_tensor,choose_interior_half_tick=choose_interior_half_tick)
    for c in nb['cells']:
        if c['cell_type']!='code':continue
        for node in ast.parse(''.join(c['source'])).body:
            if isinstance(node,ast.Assign):
                for t in node.targets:
                    if isinstance(t,ast.Name):
                        try:ns[t.id]=ast.literal_eval(node.value)
                        except (ValueError,TypeError):pass
            elif isinstance(node,ast.FunctionDef) and node.name in ('render_gallery','add_topology_to_axes','make_plans'):
                exec(compile(ast.Module(body=[node],type_ignores=[]),str(notebook),'exec'),ns)
    assert ns['APPENDIX_REP_ROWS']==ns['APPENDIX_MEDIAN_ROWS']==10
    assert ns['MAIN_REP_ROWS']==3 and ns['COLUMN_TITLE_FONTSIZE']==14 and ns['COLORBAR_FONTSIZE']==8.5
    ns['SHOW_LENSING_TOPOLOGY']=False
    x,y=np.meshgrid(np.linspace(-1,1,24),np.linspace(-1,1,24));image=np.exp(-8*(x*x+y*y))+.001
    maps=[image*factor for factor in (.00826,66.8,9.72,.0597,5.07,1.,5.07)]
    rep_styles=[semantic_panel_style(m,quantity) for m,quantity in zip(maps,('source','convergence','lens_light','source','measurement','residual','measurement'))]
    def system(i):
        return dict(provenance={'system_id':f'slacs{i:04d}'},paper_representative=maps,
            paper_median=maps[:3],paper_rep_styles=rep_styles,paper_med_styles=rep_styles[:3],
            paper_geometry=dict(source_fov=2.6 + .25*i, kappa_fov=7.2 + .15*i,
                lens_light_fov=8.0 + .1*i, image_fov=6.6 + .2*i,
                source_center_xy_arcsec=(.03*i, -.02*i)))
    cohort=[system(i) for i in range(37)]
    assert len(ns['make_plans'](cohort,family='appendix/representative',kind='representative',rows=10,systems_per_row=1,prefix='rep'))==4
    assert len(ns['make_plans'](cohort,family='appendix/median',kind='median',rows=10,systems_per_row=2,prefix='med'))==2
    for name,kind,count,per_row in [('main_representative','representative',3,1),('appendix_representative','representative',10,1),
            ('appendix_representative_last','representative',7,1),('appendix_median','median',20,2),('appendix_median_last','median',17,2),
            ('individual_median','median',1,1)]:
        fig=ns['render_gallery'](cohort[:count],kind=kind,systems_per_row=per_row)
        issues=audit(fig)
        assert not issues,(name,issues[:12])
        # Only the bottom row receives physical arcsecond marks. The residual
        # is excluded, as in mock QC, and upper-row tiles never gain labels.
        bottom_arcsec = [t for ax in fig.axes for t in ax.texts if t.get_text().endswith('″')]
        expected_tiles = (6 if kind == 'representative' else
                          min(per_row, count - ((count - 1) // per_row) * per_row) * 3)
        assert len(bottom_arcsec) == 3 * expected_tiles, (name, len(bottom_arcsec), expected_tiles)
        for ax in fig.axes:
            if not ax.images:
                continue
            extent = ax.images[0].get_extent()
            assert np.isfinite(extent).all(), (name, extent)
        fig.savefig(output/(name+'.pdf'))
        report.append(dict(name=name,text_groups=len(texts(fig)),issues=[]));plt.close(fig)

    # Five-row production QC. Only tensor transport is substituted by NumPy;
    # normalization, residual calculation, drawing and persistence are real.
    qc=dict(vars(typing),np=np,plt=plt,Path=Path,publication_context=publication_context,
            semantic_panel_style=semantic_panel_style,imshow_tensor=imshow_tensor,
            torch=types.SimpleNamespace(is_tensor=lambda value:False))
    names={'_to_numpy','_map2d','_display2d','_imshow_quantity','_gallery_row_label','_physical_sample_index',
           '_sample_aligned_payload_item','_weighted_residual_for_collection','_plot_mode_collection_page'}
    tree=ast.parse((ROOT/'utils/production_report.py').read_text())
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'actual production QC renderer','exec',flags=__future__.annotations.compiler_flag),qc)
    rows=[dict(sample_id=f'run0000_sample{i:04d}',einstein_radius_arcsec=1.,source_hlr_arcsec=.2,
               effective_epl_gamma_prime=2.,weighted_residual_statistic=1.) for i in range(5)]
    arr=np.stack([image]*5)
    # Use near-decade maxima too: those labels previously could collide.
    qc['_plot_mode_collection_page'](output/'slacs_production_qc.pdf',list(range(5)),rows,
        arr*1.02,arr*10.2,arr*1.02,arr*.2,arr*1.02,arr,np.ones_like(arr)*.01,np.ones_like(arr),
        title='SLACS: QC collection (five samples)')
    # Inspect the actual persisted vector PDF, including near-endpoint bar labels.
    import fitz
    with fitz.open(output/'slacs_production_qc.pdf') as doc:
        spans=[s for b in doc[0].get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
        assert len(spans)>50
        for s in spans:
            b=fitz.Rect(s['bbox']);assert b.x0>=-.2 and b.y0>=-.2 and b.x1<=doc[0].rect.x1+.2 and b.y1<=doc[0].rect.y1+.2,s['text']
        # Keep each rotated multiline row label as one semantic group. PDF
        # font bounding boxes overlap between its ordinary text lines.
        anchors=[(s['bbox'][1]+s['bbox'][3])/2 for s in spans if s['text'].startswith('run0000_')]
        groups={}; ordinary=[]
        for block in doc[0].get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    box=fitz.Rect(span['bbox'])
                    if abs(line['dir'][0])<.1:
                        index=min(range(len(anchors)),key=lambda i:abs((box.y0+box.y1)/2-anchors[i]))
                        if index in groups:groups[index]|=box
                        else:groups[index]=box
                    else:ordinary.append((box,span['text']))
        # Also check actual persisted text against scientific image rectangles,
        # excluding the narrow colourbar gradients.
        image_rectangles=[]
        for image_info in doc[0].get_images():
            for rectangle in doc[0].get_image_rects(image_info[0]):
                if rectangle.width>100 and rectangle.height>100:
                    image_rectangles.append(rectangle)
        for span in spans:
            for rectangle in image_rectangles:
                assert not fitz.Rect(span['bbox']).intersects(rectangle),span['text']
        ordinary += [(box,f'row label {i}') for i,box in groups.items()]
        for i,(box,text) in enumerate(ordinary):
            for other,label in ordinary[i+1:]:
                assert not box.intersects(other),(text,label)
    report.append(dict(name='slacs_production_qc',text_groups=len(spans),issues=[]))
    # Confirm the backend default was left at five.
    config=(ROOT/'configs/default.yaml').read_text()
    assert 'mode_collection_size: 5' in config
    (output/'layout_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'PASS: {len(report)} complete text audits; joined rows and identical density arrays; ten-row pagination; five-row production QC PDF. Synthetic inputs, no real-cohort claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    parser.add_argument('--notebook',type=Path,default=ROOT/'notebooks/observation_paper_reconstructions_radial_uniform.ipynb')
    args=parser.parse_args()
    if args.output:run(args.output,args.notebook)
    else:
        with tempfile.TemporaryDirectory() as tmp:run(Path(tmp),args.notebook)
