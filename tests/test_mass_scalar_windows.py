"""Numerical domain and real persisted-fit producer/consumer contracts."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from utils.effective_epl import fit_effective_epl, EPL_T_MAX, MASS_Q_MIN, MASS_SCALAR_VERSION
from utils.lens_mass_scalars import (
    mass_window_config, fit_mass_windows, mass_window_rows, save_mass_window_rows, load_mass_window_rows)


def image(t=.8, q=.7, size=48, ps=.06, re=.7):
    y, x = np.mgrid[:size, :size]
    center = ((size-1)/2, (size-1)/2)
    x=(x-center[1])*ps; y=(y-center[0])*ps
    angle=.37
    xp=np.cos(angle)*x+np.sin(angle)*y
    yp=-np.sin(angle)*x+np.cos(angle)*y
    r=np.sqrt(q*xp*xp+yp*yp/q)
    return .5*np.maximum(r/re, .001)**(-t), center


@pytest.mark.parametrize('t,q', [(.1,.12),(.002,.6),(1.998,.6),(.8,.7)])
def test_domain_recovers_profiles_excluded_by_previous_bounds(t,q):
    data, center=image(t,q)
    fit=fit_effective_epl(data,pixel_scale=.06,einstein_radius_arcsec=.7,center_yx=center)
    assert fit.success
    assert fit.t == pytest.approx(t,abs=2e-5)
    assert fit.q == pytest.approx(q,abs=2e-3)
    assert fit.parameter_diagnostics['t']['lower'] > 0
    assert fit.parameter_diagnostics['t']['upper'] < 2


def test_boundary_activity_and_explicit_aperture():
    data, center=image(t=2.2)
    fit=fit_effective_epl(data,pixel_scale=.06,einstein_radius_arcsec=.7,center_yx=center,
                          fit_radius_arcsec=(.4,1.1))
    assert fit.success and fit.t == pytest.approx(EPL_T_MAX,abs=1e-6)
    assert fit.parameter_diagnostics['t']['active'] == 1
    assert fit.fit_r_min_arcsec == pytest.approx(.4)
    assert fit.fit_r_max_arcsec == pytest.approx(1.1)


def test_windows_preserve_aperture_status_and_serialized_results(tmp_path):
    data, center=image()
    cfg=mass_window_config({})
    results=fit_mass_windows(data,pixel_scale=.06,reference_er_arcsec=.7,reference_center_yx=center,comparison=cfg)
    assert results['adaptive']['r_min_arcsec'] == pytest.approx(.56)
    assert all(r['fixed'].q == pytest.approx(.7,abs=.001) for r in results.values())
    rows=mass_window_rows(results,system_id='sample0',run_id=0,role='reconstruction')
    paths=save_mass_window_rows(tmp_path,rows,cfg)
    restored=load_mass_window_rows(paths['table'])
    np.testing.assert_allclose([r['q'] for r in restored],[r['q'] for r in rows])
    assert restored[0]['parameter_diagnostics']==rows[0]['parameter_diagnostics']
    empty=fit_mass_windows(data,pixel_scale=.06,reference_er_arcsec=.1,reference_center_yx=center,comparison=cfg)
    assert empty['adaptive']['status']=='empty_window'
    assert not empty['adaptive']['fixed'].success
    assert mass_window_rows(empty,system_id='small',run_id=0,role='gt')[-1]['status']=='empty_window'
    for option in ('softening_pixels','softening_arcsec','softening_provenance'):
        with pytest.raises(ValueError,match='Unknown mass-window options'):
            mass_window_config(dict(window_comparison={option: 1}))


def test_owned_retirement_preserves_manual_files(tmp_path):
    from utils.mass_window_reporting import record_owned_window_outputs
    generated=tmp_path/'softening_2'/'plot.png'; generated.parent.mkdir();generated.write_bytes(b'plot')
    manual=generated.parent/'notes.txt';manual.write_text('manual')
    record_owned_window_outputs(tmp_path,[generated])
    record_owned_window_outputs(tmp_path,[])
    assert not generated.exists() and manual.read_text()=='manual'
    assert list((tmp_path/'retired').rglob('plot.png'))


def test_invalid_production_windows_fail_before_output_writes(tmp_path):
    from utils.production_report import build_production_report
    with pytest.raises(ValueError, match='Unknown mass-window options'):
        build_production_report(root=tmp_path, candidate_rows=[], source_geometry_rows=[],
            y_target_flat=None, sigma_flat=None, mask_flat=None, full_y_flat=None,
            source_only_flat=None, source_flat=None, convergence_flat=None, lens_light_flat=None,
            source_pixel_scale=.05, convergence_pixel_scale=.05, lens_light_pixel_scale=.05,
            measurement_center_yx=None, measurement_shape_hw=None, observation_meta=None,
            production_config=dict(epl=dict(window_comparison=dict(softening_arcsec=.2))))
    assert not (tmp_path/'production').exists()


def test_failed_rebuild_preserves_existing_window_review_control(tmp_path, monkeypatch):
    import utils.production_report as owner
    path = tmp_path/'production/mass_window_config.yaml'
    path.parent.mkdir()
    path.write_text('enabled: false\n')
    before = path.read_bytes()
    monkeypatch.setattr(owner, '_load_production_rebuild_cache_context',
                        lambda root: ({}, {'enabled': True}, {}))
    def insufficient(*args):
        raise RuntimeError('insufficient evaluation cache')
    monkeypatch.setattr(owner, '_require_production_evaluation_cache', insufficient)
    with pytest.raises(RuntimeError, match='insufficient evaluation cache'):
        owner.rebuild_production_report_from_cache(tmp_path, mass_window_comparison={'enabled': True})
    assert path.read_bytes() == before


def test_failed_production_does_not_leave_skip_existing_success_signal(tmp_path, monkeypatch):
    import utils.production_report as owner
    production = tmp_path/'production'
    production.mkdir()
    capabilities = production/'capabilities.json'
    capabilities.write_text(json.dumps({'production_analysis_version': owner.PRODUCTION_ANALYSIS_VERSION}))
    def failed_template(*args):
        assert not capabilities.exists()
        raise RuntimeError('template unavailable')
    monkeypatch.setattr(owner, '_copy_review_notebook', failed_template)
    with pytest.raises(RuntimeError, match='template unavailable'):
        owner.build_production_report(root=tmp_path, candidate_rows=[], source_geometry_rows=[],
            y_target_flat=None, sigma_flat=None, mask_flat=None, full_y_flat=None,
            source_only_flat=None, source_flat=None, convergence_flat=None, lens_light_flat=None,
            source_pixel_scale=.05, convergence_pixel_scale=.05, lens_light_pixel_scale=.05,
            measurement_center_yx=None, measurement_shape_hw=None, observation_meta=None,
            production_config={})
    assert not capabilities.exists()


@pytest.mark.parametrize("measurement_scale", [.05, .025])
def test_actual_cached_production_window_rebuild(tmp_path,monkeypatch,measurement_scale):
    """Physical evaluation cache -> real production builder -> table and plots.

    Does not claim inference bootstrap or scientific reconstruction validation.
    """
    from matplotlib.figure import Figure
    original=Figure.savefig
    def small(self,*args,**kwargs):
        kwargs['dpi']=30
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Figure,'savefig',small)
    from utils.production_report import rebuild_production_report_from_cache
    data,center=image(size=64,ps=.05,re=.6)
    yy,xx=np.mgrid[:64,:64]
    light=np.exp(-((xx-center[1])**2+(yy-center[0])**2)/16)
    kappa=torch.tensor(data,dtype=torch.float32)[None,None,None].repeat(2,1,1,1,1)
    kappa[1] *= 1.1  # Individual R_E must survive grouping, rather than becoming a median.
    src=torch.tensor(light,dtype=torch.float32)[None,None,None].repeat(2,1,1,1,1)
    rows=[dict(run_id=i,sample_id=f'run{i:04d}_sample0000',accepted=True,rejection_reason='',
               chi2=10.,nu=100,chi2_minus_nu=-90.,abs_chi2_minus_nu=90.,chi2_per_valid_pixel=.1,
               einstein_radius=.6+.1*i,source_hlr=.2,lens_light_hlr=.2,
               source_amplitude=1.,lens_light_amplitude=1.,source_init_amplitude=1.) for i in range(2)]
    config=dict(enabled=True,central_image=dict(enabled=False),subhalo_screen=dict(enabled=False),
                isodensity_structure=dict(enabled=True),radial_mass_structure=dict(enabled=True),
                epl=dict(fit_radius_re=[.5,1.5]),system_info=dict(system_id='windowtest'),mode_review={},qc={})
    cache=dict(y_n=src[0],full_y_samples=src,full_y_source_only_samples=src,
               full_source_samples=src,full_convergence_samples=kappa,full_lens_light_samples=src,
               sigma=torch.ones_like(src[0]),eval_mask=torch.ones_like(src[0],dtype=torch.bool),
               pixel_scales=dict(source=.05,convergence=.05,lens_light=.05),
               fovs=dict(source=3.15,convergence=3.15,lens_light=3.15,measurement=63*measurement_scale),
               source_grid_center=[0.,0.],measurement_center_yx=(center[0]+1,center[1]),measurement_shape_hw=(64,64),
               lens_light_reference_geometry=dict(center_yx=torch.tensor([[center[0]+2,center[1]+4]])),
               production_config=config,production_candidate_rows=rows,
               production_source_geometry_rows=[dict(sample_id=r['sample_id'],
                   source_flux_centroid_x_arcsec=0.,source_flux_centroid_y_arcsec=0.) for r in rows])
    (tmp_path/'evaluation').mkdir()
    path=tmp_path/'evaluation/evaluation_data.pt';torch.save(cache,path)
    before=path.read_bytes()
    result=rebuild_production_report_from_cache(tmp_path,mass_window_comparison=dict(
        enabled=True))
    assert path.read_bytes()==before
    raw=load_mass_window_rows(result['mass_window_comparison']['table'])
    assert {r['window'] for r in raw}=={'reference','adaptive'}
    for window in {r['window'] for r in raw}:
        assert (tmp_path/'production/mass_windows'/window/'mass_profile.png').is_file()
        assert (tmp_path/'production/mass_windows'/window/'parameter_distributions.png').is_file()
        assert (tmp_path/'production/mass_windows'/window/'mass_shape_structure.png').is_file()
    assert len(result['sample_rows'])==2
    for row in result['sample_rows']:
        assert row['lens_light_center_x_arcsec'] == pytest.approx(4*measurement_scale)
        assert row['lens_light_center_y_arcsec'] == pytest.approx(2*measurement_scale)
        for kind in ('fixed', 'free'):
            fit = next(r for r in raw if r['window']=='reference' and r['role']=='reconstruction'
                       and r['run_id']==row['run_id'] and r['fit_kind']==kind)
            prefix = 'effective_epl_' if kind=='fixed' else 'effective_epl_free_'
            assert fit['q'] == row[prefix+'q']
            assert fit['gamma_prime'] == row[prefix+'gamma_prime']
            assert fit['reference_er_arcsec'] == row['einstein_radius_arcsec']
            assert fit['reference_center_x_pix'] == row['effective_epl_reference_center_x_pix']
    assert json.loads((tmp_path/'production/capabilities.json').read_text())['mass_scalar_version']==MASS_SCALAR_VERSION


@pytest.mark.parametrize("margin",[1e-2,1e-3,1e-4])
def test_numerical_margin_sensitivity_and_normalized_branch(monkeypatch,margin):
    import utils.effective_epl as owner
    monkeypatch.setattr(owner,'EPL_T_MIN',margin)
    monkeypatch.setattr(owner,'EPL_T_MAX',2-margin)
    monkeypatch.setattr(owner,'MASS_Q_MIN',margin)
    data, center=image(t=.02,q=.025,size=64)
    for normalized in (False,True):
        target=data*(2-.02) if normalized else data
        result=owner.fit_effective_epl(target,pixel_scale=.06,einstein_radius_arcsec=.7,
                                      center_yx=center,einstein_radius_matched=normalized)
        assert result.success
        assert result.t==pytest.approx(.02,abs=1e-4)
        assert result.q==pytest.approx(.025,abs=2e-4)
    from dataclasses import replace
    huge=replace(result,t=.001,normalization_at_re=1e3)
    assert np.isnan(owner.effective_epl_einstein_radius_arcsec(huge,reference_einstein_radius_arcsec=.7))


def test_foreground_shape_between_old_floors_is_preserved():
    from forward_operator.amplitude_config import LensLightMGEConfig
    from forward_operator.lens_light_reference import _effective_annular_geometry
    from forward_operator.lens_light_regularizer_mge import _moment_geometry_fallback
    yy,xx=np.mgrid[:65,:65]
    light=np.exp(-.5*((xx-32)**2+(yy-32)**2/.3**2)/6**2)
    wide=np.exp(-.5*((xx-32)**2+(yy-32)**2/.3**2)/16**2)
    q,pa=_effective_annular_geometry(wide,(32,32),12,axis_ratio_min=.2)
    assert .25 < q < .35
    config=LensLightMGEConfig(fit_radius_pixels=18,num_gaussians=4,sigma_min_pixels=1,
        sigma_max_pixels=None,center_half_width_pixels=.5,axis_ratio_min=.2,failure_policy='robust',
        extended_retry_maxiter=10,fallback_mode='measurement_peak')
    with pytest.warns(RuntimeWarning,match='fallback'):
        result=_moment_geometry_fallback(image=light,noise_sigma=np.ones_like(light),center_yx=(32,32),
            valid_mask=np.ones_like(light,dtype=bool),config=config,fit_mask_override=None,
            normal_error=RuntimeError('test'),retry_error=None,anchor_name='inner')
    assert .25 < result['axis_ratio'] < .35

    # The older standalone review must also permit shapes below its former
    # independent 0.25 floor, using the same light-shape domain.
    import runpy
    review = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                'notebooks/review_pyautolens_lens_light_fit.py'))
    thin = np.exp(-.5*((xx-32)**2+(yy-32)**2/.23**2)/16**2)
    rows = review['effective_annular_geometry'](thin, (32,32), radii=(12.,))
    assert .21 < rows[0]['axis_ratio'] < .25


def test_amplitude_mge_can_fit_shape_below_previous_floor():
    from forward_operator.lens_light_mge import fit_elliptical_lens_light_mge
    from forward_operator.amplitude_config import LensLightMGEConfig
    y,x=np.mgrid[:33,:33]
    data=np.exp(-.5*((x-16)**2+(y-16)**2/.3**2)/3**2)
    config=LensLightMGEConfig(fit_radius_pixels=9,num_gaussians=3,sigma_min_pixels=1,
        sigma_max_pixels=None,center_half_width_pixels=0,axis_ratio_min=.2)
    result=fit_elliptical_lens_light_mge(data,np.ones_like(data)*.03,np.ones((1,1)),(16,16),
        mge_config=config,optimizer_maxiter=20)
    assert .2 < result['axis_ratio'] < .38


def test_mock_window_figures_consume_persisted_fits(tmp_path,monkeypatch):
    from matplotlib.figure import Figure
    original=Figure.savefig
    def small(self,*args,**kwargs):
        kwargs['dpi']=35
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Figure,'savefig',small)
    from utils.mock_lens_scalar_evaluation import evaluate_mock_lens_scalars
    from utils.mass_window_reporting import render_mock_mass_windows
    data,center=image(size=64,ps=.05,re=.7)
    yy,xx=np.mgrid[:64,:64]
    light=np.exp(-((xx-center[1])**2+(yy-center[0])**2)/20)
    gt=torch.tensor(data,dtype=torch.float32)[None,None]
    gl=torch.tensor(light,dtype=torch.float32)[None,None]
    from utils.epl_reference import build_mock_mass_references
    # The total-light centroid is displaced by a bright companion; the fitted
    # host and reviewed anchor still identify the actual mass centres.
    gl[0, 0, 5, 5] += 100.
    reconstructed = torch.roll(gt, 3, dims=-1)[None]
    refs = build_mock_mass_references(gt_lens_light=gl, reconstructed_lens_light=gl[None],
        num_runs=1, num_images=1, light_pixel_scale=.05,
        measurement_shape_hw=(64,64), measurement_pixel_scale=.05,
        gt_host_center_yx=torch.tensor([center]),
        fitted_geometry=dict(center_yx=torch.tensor([[center[0],center[1]+3]])), require_fitted_geometry=True)
    result=evaluate_mock_lens_scalars(out_dir=tmp_path,config=dict(production=dict(epl=dict(
        window_comparison=dict(enabled=True)))),
        sample_ids=[8],best_run_idx=[0],selected_run_success=[True], keep_mask=[True],gt_convergence=gt,
        full_convergence_samples=reconstructed,convergence_pixel_scale=.05,
        gt_lens_light=gl,full_lens_light_samples_eval=gl[None],lens_light_pixel_scale=.05,
        evaluation_scope='selected',compute_radial_structure=False,save_detailed_tables=False,
        mass_references=refs, er_gt_arcsec=[.7], er_selected_arcsec=[.9])
    rows=load_mass_window_rows(result['window_comparison']['table'])
    assert {r['window'] for r in rows} == set(result['window_comparison']['figures'])
    for role, er, cx in [('gt',.7,center[1]), ('reconstruction',.9,center[1]+3)]:
        row = next(r for r in rows if r['window']=='reference' and r['fit_kind']=='fixed' and r['role']==role)
        assert row['reference_er_arcsec'] == er
        assert row['reference_center_x_pix'] == cx
        suffix = 'gt' if role=='gt' else 'best'
        assert row['q'] == result['metrics']['effective_epl_q_'+suffix][0]
        assert row['gamma_prime'] == result['metrics']['effective_epl_gamma_prime_'+suffix][0]
        assert row['reference_center_source'] == (refs['gt_source'][0] if role=='gt' else refs['reconstruction_source'][0][0])

    for window,paths in result['window_comparison']['figures'].items():
        assert all(Path(path).is_file() for path in paths.values())
        audit=json.loads(Path(paths['display']).read_text())
        assert audit['Axis ratio']['gt']['finite']==1
        fixed=[r for r in rows if r['window']==window and r['fit_kind']=='fixed']
        np.testing.assert_allclose([r['q'] for r in fixed],.7,atol=.002)
    # Saved payload -> same renderer, with the fitter forbidden during replot.
    import utils.lens_mass_scalars as owner
    def forbidden(*args,**kwargs):
        raise AssertionError('replot must not fit maps')
    monkeypatch.setattr(owner,'fit_effective_epl',forbidden)
    rendered=render_mock_mass_windows(rows,tmp_path/'replot',plot_sample_ids={r['system_id'] for r in rows})
    assert set(rendered)==set(result['window_comparison']['figures'])


def test_edge_cap_is_anchored_to_aperture_not_the_fitted_center():
    data, center = image(size=64, ps=.05, re=1.)
    reference = (center[0], center[1] + 8)
    fit = fit_effective_epl(data, pixel_scale=.05, einstein_radius_arcsec=1.,
        center_yx=reference, center_free=True, fit_radius_arcsec=(.3, 1.5))
    assert fit.success
    assert fit.fit_r_max_arcsec == pytest.approx((64-.5-reference[1])*.05)
    assert fit.fit_requested_r_max_arcsec == 1.5
    assert fit.fit_center_x_pix == reference[1]
    assert fit.center_x_pix == pytest.approx(center[1], abs=.001)


def test_minimum_support_uses_parameter_count_and_preserves_actual_count():
    data, center = image()
    yy, xx = np.indices(data.shape)
    radius = np.hypot(yy-center[0], xx-center[1])*.06
    candidates = np.flatnonzero((radius >= .35) & (radius <= 1.05))
    selected = np.random.default_rng(4).choice(candidates, 32, replace=False)
    sparse = np.full_like(data, np.nan)
    sparse.flat[selected] = data.flat[selected]
    for free in (False, True):
        fit = fit_effective_epl(sparse, pixel_scale=.06, einstein_radius_arcsec=.7,
                               center_yx=center, center_free=free)
        assert fit.success and fit.fit_pixel_count == 32
        assert fit.t == pytest.approx(.8, abs=.001)
    sparse.flat[selected[4:]] = np.nan
    fit = fit_effective_epl(sparse, pixel_scale=.06, einstein_radius_arcsec=.7, center_yx=center)
    assert not fit.success and fit.fit_pixel_count == 4
    assert 'parameters:4' in fit.message


def test_exact_radial_degeneracy_is_distinct_from_circular_model_pa():
    ring = np.full((21, 21), np.nan)
    for dy, dx in ((3,4),(3,-4),(-3,4),(-3,-4),(4,3),(4,-3),(-4,3),(-4,-3)):
        ring[10+dy, 10+dx] = 1.
    fit = fit_effective_epl(ring, pixel_scale=.06, einstein_radius_arcsec=.4, center_yx=(10,10))
    assert not fit.success and fit.message == 'degenerate_radial_support'
    assert fit.fit_pixel_count == 8
    data, center = image(q=1.)
    fit = fit_effective_epl(data, pixel_scale=.06, einstein_radius_arcsec=.7, center_yx=center)
    assert fit.success and fit.q == pytest.approx(1., abs=.001)


@pytest.mark.parametrize('definition', [
    dict(id='adaptive', radius_re=[1.5,.5], inner_rule='relative'),
    dict(id='adaptive', radius_re=[.5,1.5], inner_rule='adaptive'),
    dict(id='adaptive', radius_re=[.5,1.5], inner_rule='relative', softening_multiple=2),
])
def test_invalid_and_retired_window_definitions_fail(definition):
    reference = dict(id='reference', radius_re=[.5,1.5], inner_rule='relative')
    with pytest.raises(ValueError):
        mass_window_config(dict(window_comparison=dict(windows=[reference,definition])))


def test_yaml_and_notebook_override_resolve_the_same_current_definitions():
    from omegaconf import OmegaConf
    repo = Path(__file__).resolve().parents[1]
    config = OmegaConf.to_container(OmegaConf.load(repo/'configs/default.yaml').production.epl)
    override = OmegaConf.to_container(OmegaConf.load(repo/'configs/post_eval/mass_windows.yaml'))
    assert mass_window_config(config) == mass_window_config(dict(window_comparison=override))


def test_capped_empty_windows_remain_rows_without_empty_figures(tmp_path):
    from utils.mass_window_reporting import render_mock_mass_windows
    data, _ = image()
    cfg = mass_window_config({})
    result = fit_mass_windows(data, pixel_scale=.06, reference_er_arcsec=.7,
                             reference_center_yx=(10,0), comparison=cfg)
    assert all(v['status'] == 'empty_window' for v in result.values())
    rows = mass_window_rows(result, system_id='edge', run_id=-1, role='gt')
    rows += mass_window_rows(result, system_id='edge', run_id=0, role='reconstruction')
    saved = save_mass_window_rows(tmp_path, rows, cfg)
    loaded = load_mass_window_rows(saved['table'])
    assert all(not r['success'] and r['status'] == 'empty_window' for r in loaded)
    assert render_mock_mass_windows(loaded, tmp_path/'plots',plot_sample_ids={r['system_id'] for r in loaded}) == {}


def test_failed_ensemble_never_switches_aperture_or_center():
    from utils.production_mass_windows import prepare_ensemble_mass_payload
    data, center = image(size=128)
    reference = (center[0], center[1] + 3)
    fit = fit_effective_epl(data, pixel_scale=.06, einstein_radius_arcsec=.7,
        center_yx=reference, fit_radius_arcsec=(.8,.80001))
    assert not fit.success
    result = prepare_ensemble_mass_payload(np.stack([data,data]), [0,1], [fit,fit],
        [.7,.7], .06, dict(epl=dict(fit_radius_re=[.5,1.5]), isodensity_structure=dict(enabled=False)))
    for value in result.values():
        fixed = value['fixed']
        assert not fixed.success
        assert fixed.fit_r_min_arcsec == .8
        assert fixed.fit_requested_r_max_arcsec == .80001
        assert fixed.fit_center_x_pix == reference[1]


def test_unexpected_mock_scalar_exception_is_not_hidden(tmp_path, monkeypatch):
    import utils.mock_lens_scalar_evaluation as owner
    def broken(*args, **kwargs):
        raise RuntimeError('scalar implementation bug')
    monkeypatch.setattr(owner, 'summarize_lens_mass_map', broken)
    data, _ = image()
    gt = torch.as_tensor(data)[None,None]
    with pytest.raises(RuntimeError, match='scalar implementation bug'):
        owner.evaluate_mock_lens_scalars(out_dir=tmp_path,
            config=dict(production=dict(epl=dict(window_comparison=dict(enabled=False)))),
            sample_ids=[0], best_run_idx=[0], selected_run_success=[True], keep_mask=[True], gt_convergence=gt,
            full_convergence_samples=gt[None], convergence_pixel_scale=.06,
            er_gt_arcsec=[.7], er_selected_arcsec=[.7], compute_radial_structure=False)


def test_host_reference_is_distinct_from_total_light_centroid():
    from utils.epl_reference import build_mock_mass_references, resolve_light_reference
    from utils.lens_mass_scalars import model_xy_to_grid_yx
    light = torch.zeros(1, 1, 9, 9)
    light[0, 0, 1, 1] = 100.  # Companion flux must not replace a reviewed/fitted host centre.
    refs = build_mock_mass_references(gt_lens_light=light, reconstructed_lens_light=light[None],
        num_runs=1, num_images=1, light_pixel_scale=.1, measurement_shape_hw=(9,9),
        measurement_pixel_scale=.1, gt_host_center_yx=torch.tensor([[4.,5.]]),
        fitted_geometry=dict(center_yx=torch.tensor([[5.,6.]])), require_fitted_geometry=True)
    np.testing.assert_allclose(refs['gt_xy_arcsec'], [[.1,0]])
    np.testing.assert_allclose(refs['reconstruction_xy_arcsec'], [[[.2,.1]]])
    assert model_xy_to_grid_yx(refs['reconstruction_xy_arcsec'][0,0], shape_hw=(17,17),
                               pixel_scale=.05) == pytest.approx((10,12))
    xy, source = resolve_light_reference(light_image=light[0], light_pixel_scale=.1)
    assert xy == pytest.approx((-.3,-.3)) and source == 'final_lens_light_flux_centroid'
    assert resolve_light_reference() == (None, 'unavailable')
    with pytest.raises(ValueError, match='requires GT host anchors'):
        build_mock_mass_references(gt_lens_light=light, reconstructed_lens_light=light[None],
            num_runs=1, num_images=1, light_pixel_scale=.1, measurement_shape_hw=(9,9),
            measurement_pixel_scale=.1, require_fitted_geometry=True)


def test_reference_window_reuses_headline_fits_without_refitting(monkeypatch):
    import utils.lens_mass_scalars as owner
    data, center = image()
    headline = owner.summarize_lens_mass_map(data, pixel_scale=.06, einstein_radius_arcsec=.7,
        epl_center_yx=center, lens_center_xy_arcsec=(0,0), radial_enabled=False)
    def forbidden(*args, **kwargs):
        raise AssertionError('Reference window must use the headline fit objects')
    monkeypatch.setattr(owner, 'fit_effective_epl', forbidden)
    comparison = mass_window_config({'window_comparison': {'enabled':False}})
    comparison['windows'] = comparison['windows'][:1]
    windows = fit_mass_windows(data, pixel_scale=.06, reference_er_arcsec=.7,
        reference_center_yx=center, comparison=comparison,
        reference_fits=(headline.fixed_fit, headline.free_fit))
    assert windows['reference']['fixed'] is headline.fixed_fit
    assert windows['reference']['free'] is headline.free_fit


def test_fitted_reference_campaign_never_substitutes_a_flux_centroid(tmp_path):
    from utils.mock_lens_scalar_evaluation import evaluate_mock_lens_scalars
    data, _ = image()
    gt = torch.as_tensor(data)[None,None]
    with pytest.raises(ValueError, match='Persisted mass references are required'):
        evaluate_mock_lens_scalars(out_dir=tmp_path,
            config=dict(task=dict(lens_light_reference=dict(enabled=True))),
            sample_ids=[3], best_run_idx=[0], selected_run_success=[True], keep_mask=[True],
            gt_convergence=gt, full_convergence_samples=gt[None],
            convergence_pixel_scale=.06, gt_lens_light=gt,
            full_lens_light_samples_eval=gt[None])
