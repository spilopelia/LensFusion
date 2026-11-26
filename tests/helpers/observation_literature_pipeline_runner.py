"""Actual 2x15 launcher/config -> FITS/precompute -> BOTH -> evaluation -> CLI rebuild.

Uses synthetic local FITS, deterministic initial fields, identity denoisers,
short real sampler/MCMC loops, a small real SciPy fit and low raster DPI.
No inference/evaluation/cache/production integration boundary is replaced.
"""
from __future__ import annotations

import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

# Real Hydra composition/decorator; unrelated telemetry/ODE stubs stay available.
_paths = list(sys.path)
sys.path = [p for p in sys.path if Path(p).resolve() != Path(__file__).resolve().parents[1]/'stubs']
import hydra
sys.path = _paths
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
import numpy as np
import torch
import yaml
from astropy.io import fits
from omegaconf import OmegaConf

import posterior_sample_multi as entry
import sampler
from forward_operator import lens_light_reference as reference_owner
from forward_operator.latent_mappings import parse_operator_latent_mappings, apply_latent_mapping_from_physical
from utils.mge_family_validation import capture_literature_config
from utils.slacs_mge_precompute import precompute_config
from utils.production_report import PRODUCTION_ANALYSIS_VERSION
from lens_light_candidate_production_e2e_runner import _IdentityEDM, _TinyModel

REPO = Path(__file__).resolve().parents[2]


class TinyModel(_TinyModel):
    def __init__(self, channels):
        super().__init__()
        self.channels = int(channels)

    def get_in_shape(self):
        return (self.channels, 32, 32)

    @property
    def device(self):
        return self.anchor.device


def read_rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def rebuild_cli(root, *options):
    # Keep real CPU backend/CLI/consumer. Reduce raster encoding only, using the
    # same test-local plotting budget as fresh inference.
    code = """
import sys
from matplotlib.figure import Figure
original=Figure.savefig
def small(self,*args,**kwargs):
    kwargs['dpi']=18
    return original(self,*args,**kwargs)
Figure.savefig=small
from scripts.production.rebuild_existing_production import main
raise SystemExit(main())
"""
    result = subprocess.run([sys.executable, '-c', code, str(root), '--summary', '-',
                             '--fail-fast', '--traceback', *options],
                            cwd=REPO, text=True, capture_output=True, timeout=60)
    (root.parent / ('rebuild_override.log' if options else 'rebuild_strict.log')).write_text(
        result.stdout + '\n' + result.stderr)
    return result


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    launcher = REPO/'scripts/observation_experiment/cutout_cr_slacs_gold_reprocessed/literature_auto_fov_central_full2x15_pointwise_mge/slacs0008.sh'
    cfg = capture_literature_config(launcher, REPO)
    assert cfg['run_execution']['mode'] == 'flatten_into_batch'
    recipe = cfg['task']['lens_light_reference']
    assert recipe['num_bases'] == 2 and recipe['gaussians_per_basis'] == 15
    y, x = np.indices((65, 65)); rr = (y-32)**2 + (x-32)**2
    image = (.8*np.exp(-.5*((x-32)**2/48+(y-32)**2/32))
             + .04*np.exp(-.5*(np.sqrt(rr)-12)**2)).astype('float32')
    invalid = np.zeros_like(image); invalid[0, 0] = 1
    for name, value in [('image', image), ('noise', np.full_like(image, .05)),
                        ('invalid', invalid), ('psf', np.pad(np.ones((1,1),dtype='float32'),1))]:
        fits.writeto(output/f'{name}.fits', value, overwrite=True)
    arc = ((rr >= 100) & (rr <= 196)); np.save(output/'arc.npy', arc)
    def remap(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(item, str) and item.endswith('arc_mask.npy'):
                    value[key] = str(output/'arc.npy')
                else:
                    remap(item)
        elif isinstance(value, list):
            for item in value:
                remap(item)
    remap(cfg)
    cfg['data'].update(image_paths=str(output/'image.fits'), noise_paths=str(output/'noise.fits'),
        pixel_mask_paths=str(output/'invalid.fits'), psf_path=str(output/'psf.fits'), pixel_scale_arcsec=.1,
        source_shape=[1,32,32], convergence_shape=[1,32,32], lens_light_shape=[1,32,32])
    cfg['task']['operator'].update(pixels=32, src_pixels=32, kappa_pixels=32,
        lens_light_pixels=32, device='cpu', psf_cutout_size=3)
    # Keep both 15-Gaussian families and cache metadata/consumers real.
    recipe.update(scipy_maxiter=1, scipy_tol=.1)
    cfg.update(save_dir=str(output), name='fresh', num_runs=2,
               skip_first_diffusion=True, eval_fn_list=['psnr'])
    mapping = parse_operator_latent_mappings(cfg['task']['operator'])
    yy, xx = torch.meshgrid(torch.arange(32),torch.arange(32),indexing='ij')
    r2 = (xx-15.5)**2 + (yy-15.5)**2
    physical = dict(source=.3*torch.exp(-r2/12), convergence=.02+2.5*torch.exp(-r2/20),
                    lens_light=.8*torch.exp(-r2/60))
    for latent, key in [('source','src_init_path'),('convergence','conv_init_path'),('lens_light','light_init_path')]:
        path=output/f'{latent}_start.npy'
        np.save(path,apply_latent_mapping_from_physical(physical[latent], mapping[latent]).numpy())
        cfg[key]=str(path)
    for key in ('annealing_scheduler_config','annealing_scheduler_source_config',
                'annealing_scheduler_convergence_config'):
        cfg['sampler'][key].update(num_steps=2, sigma_max=.03)
    cfg['sampler']['diffusion_scheduler_config']['num_steps']=2
    cfg['sampler']['pnpdm_annealing_scheduler_config'].update(num_steps=2,rho=.03,rho_min=.015)
    cfg['sampler']['pnpdm_diffusion_scheduler_config']['common_kwargs']['num_steps']=2
    for stage in ('pixel','pnpdm'):
        cfg['task'][stage]['mcmc_sampler_config'].update(num_steps=1,lr=1e-10,lr_source=1e-10,
            lr_conv=1e-10,lr_light=1e-10,mc_algo='langevin',langevin_noise_mode='deterministic')
    cfg['production']['critical_curve']['enabled']=False
    cfg['production']['isodensity_structure']['enabled']=False
    # Other feature owners remain active, including central-image pre/post-PSF,
    # intensity endpoints, per-map mass windows, mode review and subhalo output.
    bad=copy.deepcopy(cfg)
    bad['production']['epl']['window_comparison']['softening_arcsec']=.2
    # A one-plane source-plane control still builds ordinary production; only
    # genuinely multiple planes skip that production contract.
    for planes in (None, dict(enabled=True, source_redshifts=[.6])):
        case=copy.deepcopy(bad)
        if planes is not None:
            case['task']['operator']['source_planes']=planes
        with patch.object(entry,'get_dataset',side_effect=AssertionError('preflight opened observation')):
            try:
                entry.main(OmegaConf.create(case))
            except ValueError as exc:
                assert 'Unknown mass-window options' in str(exc)
            else:
                raise AssertionError('Retired production settings reached inference')
    original=Figure.savefig
    def small(self,*args,**kwargs):
        kwargs['dpi']=18
        return original(self,*args,**kwargs)
    with patch.object(Figure,'savefig',small):
        first=precompute_config(cfg)
        assert Path(first['fit_cache_dir'],'fit_result.npz').is_file()
        recipe['cache_policy']='require_exact'
        with patch.object(reference_owner,'_fit_scipy_full',side_effect=AssertionError('inference refit precomputed MGE')), \
             patch.dict(sys.modules,{'model':SimpleNamespace(get_model=lambda **kw: TinyModel(kw['model_config']['in_channels']))}), \
             patch.object(sampler.StrongLensingDAPS,'_pf_ode',lambda self,model,x,sigma_max,**kw:x.clone()), \
             patch.object(sampler.StrongLensingDAPS,'_pf_ode_polish',lambda self,model,x,sigma_max,**kw:x.clone()), \
             patch.object(sampler.StrongLensingPnPDM,'_get_edm',lambda self,var_name,model:_IdentityEDM()), \
             patch.object(sampler.StrongLensingPnPDM,'_build_edm_from_config',classmethod(lambda cls,cfg,model,device:_IdentityEDM())):
            entry.main(OmegaConf.create(cfg))
    root=output/'fresh'
    failure=root/'postprocess_failures.jsonl'
    assert not failure.exists(), failure.read_text() if failure.exists() else ''
    path=root/'evaluation/evaluation_data.pt'
    cache=torch.load(path,weights_only=False)
    assert cache['full_y_samples'].shape[:2] == (2,1)
    assert cache['canonical_state']=='both_pnpdm_x'
    assert cache['full_y_source_only_pre_psf_samples'] is not None
    assert cache['production_arc_mask'] is not None
    assert cache['lens_light_reference_geometry'] is not None
    assert not list(root.rglob('trajectory_run*.pth'))
    assert not (root/'final').exists()
    assert len(read_rows(root/'production/samples.tsv'))==2
    caps=json.loads((root/'production/capabilities.json').read_text())
    assert caps['production_analysis_version']==PRODUCTION_ANALYSIS_VERSION
    assert caps['build_complete'] is True
    assert (root/'production/mass_windows/window_fits.tsv').is_file()
    assert (root/'production/review.ipynb').is_file()
    (output/'precompute.json').write_text(json.dumps(first,default=str,indent=2))

    # Emulate the observed historical saved metadata, retaining the *actual*
    # producer-written physical tensors, masks, reference geometry and ranking.
    cache['production_config']['epl']['window_comparison'] = dict(enabled=True,
        softening_arcsec=.4,softening_pixels=2.,softening_provenance='historical')
    torch.save(cache,path)
    before=path.read_bytes()
    old_review=root/'production/mass_window_config.yaml'
    old_review.write_text(yaml.safe_dump(cache['production_config']['epl']['window_comparison']))
    strict=rebuild_cli(root)
    assert strict.returncode != 0 and 'Unknown mass-window options' in strict.stderr
    fixed=rebuild_cli(root,'--mass-window-config',str(REPO/'configs/post_eval/mass_windows.yaml'), '--skip-existing')
    assert fixed.returncode==0, fixed.stdout+'\n'+fixed.stderr
    assert 'rebuilt=1' in fixed.stdout
    assert path.read_bytes()==before
    assert yaml.safe_load(old_review.read_text())=={'enabled':True}
    definitions=json.loads((root/'production/mass_windows/window_definitions.json').read_text())
    assert {w['id'] for w in definitions['comparison']['windows']}=={'reference','adaptive'}
    rows=read_rows(root/'production/mass_windows/window_fits.tsv')
    assert any(row['success']=='True' for row in rows)
    for window in ('reference','adaptive'):
        assert (root/f'production/mass_windows/{window}/mass_profile.png').is_file()
    repeat=rebuild_cli(root)
    assert repeat.returncode==0, repeat.stdout+'\n'+repeat.stderr
    assert path.read_bytes()==before
    (output/'complete.txt').write_text('ok\n')


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
