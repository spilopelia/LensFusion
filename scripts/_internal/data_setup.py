"""One-time explicit SLACS staging and downloaded-asset checks."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import h5py
import yaml
from omegaconf import OmegaConf
from scripts._internal.public_config import ROOT,CONFIG


def configured_paths():
    c=OmegaConf.merge(OmegaConf.load(CONFIG/'paths.yaml'),{'repo_root':str(ROOT)})
    OmegaConf.resolve(c)
    return {k:Path(v).expanduser().resolve() for k,v in c.paths.items()}


def clone_slacs():
    paths=configured_paths();manifest=yaml.safe_load((ROOT/'data/manifest.yaml').read_text())
    spec=manifest['slacs_repository'];url=spec.get('url');revision=spec.get('revision')
    if not url or not revision:raise ValueError('Set slacs_repository.url and its pinned revision in data/manifest.yaml first.')
    target=paths['data_root']/'legacy'/'slacs_repository'
    if target.exists():
        actual=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
        wanted=subprocess.check_output(['git','-C',str(target),'rev-parse',str(revision)+'^{commit}'],text=True).strip()
        if actual!=wanted:raise RuntimeError('Existing clone differs from the requested revision; inspect it before changing it.')
    else:
        target.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','--no-checkout',str(url),str(target)],check=True)
        subprocess.run(['git','-C',str(target),'checkout','--detach',str(revision)],check=True)
    return target/str(spec.get('subdir') or '.')


def stage_slacs(source):
    """Copy only configured inputs; never replace a differing reviewed mask."""
    source=Path(source).expanduser().resolve();target=configured_paths()['slacs_root']
    registry=yaml.safe_load((CONFIG/'slacs_systems.yaml').read_text())
    recipe=OmegaConf.load(CONFIG/'slacs.yaml')
    paths=OmegaConf.load(CONFIG/'paths.yaml')
    required=set()
    for sid,row in registry.items():
        cfg=OmegaConf.merge(OmegaConf.load(CONFIG/'inference.yaml'),paths,recipe,{'repo_root':str(ROOT),'system':row})
        OmegaConf.resolve(cfg)
        from scripts._internal.public_config import files
        for value in files(cfg,models=False):
            p=Path(value)
            required.add(p.relative_to(target))
    copied=[]
    for rel in sorted(required):
        src=source/rel;dst=target/rel
        if not src.is_file():
            # Upstream may ship the canonical support as FITS, with explicit MASKPOL.
            if rel.name=='cutout_cr_sci_arc_mask.npy':
                src=src.with_name('cutout_cr_mask_arcs.fits');dst=dst.with_name('cutout_cr_mask_arcs.fits')
            if not src.is_file():raise FileNotFoundError(src)
        if dst.exists():
            with src.open('rb') as f:a=hashlib.file_digest(f,'sha256').hexdigest()
            with dst.open('rb') as f:b=hashlib.file_digest(f,'sha256').hexdigest()
            if a!=b:raise FileExistsError(f'Refusing to overwrite different data/mask: {dst}')
        else:dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        copied.append(str(dst))
    # Conversion owns polarity semantics. Existing canonical NPY masks are preserved.
    if any(target.glob('slacs*/f814W/cutout_cr_mask_arcs.fits')):
        subprocess.run([sys.executable,str(ROOT/'scripts/data/prepare_slacs_gold_reprocessed_arc_masks.py'),'--dataset-root',str(target)],cwd=ROOT,check=True)
    return copied


def check_downloads():
    paths=configured_paths();checks={}
    for filename,keys in [('sources.h5',['galaxies']),('lenses.h5',['kappa','lens_light','redshift'])]:
        p=paths['mock_root']/filename
        if not p.is_file():checks[str(p)]='missing';continue
        with h5py.File(p,'r') as f:
            missing=[k for k in keys if k not in f]
            if missing:raise ValueError(f'{p} is missing HDF5 keys {missing}')
            checks[str(p)]={k:list(f[k].shape) for k in keys}
    for name in ['source.pt','lens.pt','lens_slacs.pt']:
        p=paths['priors_root']/name;checks[str(p)]='present' if p.is_file() else 'missing'
    return checks
