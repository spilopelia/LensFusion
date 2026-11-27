"""Configuration and execution plumbing for the public commands."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs'


def arguments(parser):
    parser.add_argument('--config', type=Path, help='Small YAML overlay merged over the selected workflow preset')
    parser.add_argument('--num-runs', type=int)
    parser.add_argument('--sampling-mode', choices=('Both','DAPS','PnP-DM'))
    parser.add_argument('--save-dir', type=Path, help='Parent directory for --name')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--name', help='Short output directory name')
    parser.add_argument('--trajectory', choices=('off', 'video'))
    parser.add_argument('--dry-run', action='store_true', help='Print resolved configuration without loading assets')


def load(kind, args):
    profile = CONFIG / (kind + '.yaml')
    context = {'repo_root': str(ROOT)}
    execution = OmegaConf.load(CONFIG / 'execution.yaml')
    if kind == 'slacs':
        sid = args.system.lower().removeprefix('slacs')
        if not sid.isdigit() or len(sid) != 4:
            raise ValueError('Use a four-digit SLACS ID, for example 1627')
        sid = 'slacs' + sid
        registry = OmegaConf.load(CONFIG / 'slacs_systems.yaml')
        if sid not in registry:
            raise ValueError(f'Unknown system {sid}; available: {list(registry)}')
        context['system'] = registry[sid]
    cfg = OmegaConf.merge(OmegaConf.load(CONFIG/'paths.yaml'), OmegaConf.load(CONFIG/'inference.yaml'), OmegaConf.load(profile), context)
    if kind == 'mock_sweep':
        cfg.run_output = OmegaConf.merge(cfg.run_output, execution.sweep_output)
    if kind == 'slacs' and getattr(args, 'preview', False):
        cfg = OmegaConf.merge(cfg, execution.slacs_preview)
    if args.config is not None:
        cfg=OmegaConf.merge(cfg,OmegaConf.load(args.config))
    if getattr(args,'save_dir',None) is not None:cfg.save_dir=str(args.save_dir.expanduser().resolve())
    if getattr(args,'gpu',None) is not None:cfg.gpu=args.gpu
    if getattr(args,'start_idx',None) is not None:cfg.start_idx=args.start_idx
    if getattr(args,'execution_mode',None) is not None:cfg.run_execution.mode=args.execution_mode
    if getattr(args,'sampling_mode',None) is not None:
        cfg.sampler.sampling_mode={'Both':'Both','DAPS':'DAPS','PnP-DM':'PnPDM'}[args.sampling_mode]
    for option,key in [('num_runs','num_runs'),('seed','seed'),('name','name')]:
        value = getattr(args,option,None)
        if value is not None:cfg[key]=value
    if getattr(args,'num_images',None) is not None:
        cfg.num_images=args.num_images
        if getattr(args,'batch_size',None) is None:
            cfg.batch_size=min(int(cfg.batch_size),args.num_images)
    if getattr(args,'batch_size',None) is not None:cfg.batch_size=args.batch_size
    if args.seed is not None and 'mock_randomness' in cfg:cfg.mock_randomness.base_seed=args.seed
    if args.trajectory is not None:
        video=args.trajectory=='video'
        cfg.trajectory.record=video;cfg.trajectory.save_video=video;cfg.trajectory.save_raw=False
    if kind=='mock_sweep' and (cfg.trajectory.record or cfg.trajectory.save_video or cfg.trajectory.save_raw):
        raise ValueError('The prepared sweep requires trajectory off; use mock.py for video')
    if int(cfg.num_images)<1 or not 1<=int(cfg.batch_size)<=int(cfg.num_images) or int(cfg.num_runs)<1:
        raise ValueError('Require num-images >= batch-size >= 1 and num-runs >= 1')
    if kind=='slacs' and (int(cfg.num_images)!=1 or int(cfg.batch_size)!=1):
        raise ValueError('SLACS uses one physical observation; control reconstructions with --num-runs')
    if not cfg.name or Path(str(cfg.name)).name!=str(cfg.name) or cfg.name in {'.','..'}:
        raise ValueError('--name must be one directory component')
    if int(cfg.get('start_idx',0))<0:raise ValueError('--start-idx must be nonnegative')
    if str(cfg.sampler.sampling_mode).upper()!='BOTH':
        cfg.task_group='pixel' if str(cfg.sampler.sampling_mode).upper()=='DAPS' else 'pnpdm'
        if cfg.run_execution.mode=='flatten_into_batch' or cfg.run_output.checkpoint.enabled:
            raise ValueError('Single-stage sampling requires serial execution and checkpoint.enabled=false in the overlay')
    OmegaConf.resolve(cfg)
    # Frontend-only variables never enter engine config hashes or constructors.
    for key in ('repo_root','paths','system','hydra'):cfg.pop(key,None)
    return cfg,execution


def show(cfg):print(OmegaConf.to_yaml(cfg,resolve=True))


def root(cfg):return Path(cfg.save_dir).expanduser().resolve()/cfg.name


def atomic(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:f.write(text)
        os.replace(tmp,path)
    finally:Path(tmp).unlink(missing_ok=True)


def files(cfg,models=True):
    fields=('source_root','kappa_root') if cfg.data.name=='hdf5_lens' else ('image_paths','noise_paths','pixel_mask_paths','psf_path')
    values=[]
    for field in fields:
        value=cfg.data.get(field)
        if value is not None:values.extend(list(value) if OmegaConf.is_list(value) else [value])
    if cfg.data.name=='fits_observation':values.append(cfg.task.operator.default_arc_mask_path)
    if models:values.extend(v.model_config.model_path for v in cfg.prior_models.values())
    return sorted(set(str(p) for p in values))


def check_assets(cfg,models=True):
    missing=[p for p in files(cfg,models) if not Path(p).is_file()]
    if missing:raise FileNotFoundError('Missing assets:\n'+'\n'.join(missing)+'\nSee README.md and notebooks/setup_data.ipynb.')


def snapshot(cfg,execution,*,resume=False,models=True):
    """Freeze config, reviewed curation and supplied-file checksums atomically."""
    from utils.mock_curation import freeze_mock_curation_config
    from utils.mock_observation_curation import freeze_config
    out=root(cfg);out.mkdir(parents=True,exist_ok=True)
    raw=freeze_mock_curation_config(OmegaConf.to_container(cfg,resolve=True),repo_root=ROOT)
    raw=freeze_config(raw,repo_root=ROOT)
    path=out/'workflow_config.yaml'
    with (out/'.workflow.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if path.exists():
            saved=OmegaConf.to_container(OmegaConf.load(path),resolve=True)
            saved_compare=dict(saved);raw_compare=dict(raw)
            saved_compare.pop('gpu',None);raw_compare.pop('gpu',None)
            if saved_compare!=raw_compare:raise ValueError(f'Configuration/curation changed at {out}; choose a new --name')
            saved_execution=OmegaConf.load(out/'execution_config.yaml')
            if execution_identity(saved_execution)!=execution_identity(execution):
                raise ValueError(f'Execution settings changed at {out}; choose a new --name')
            if not resume:raise FileExistsError(f'{out} already has a workflow; use --resume for the sweep or a new --name')
        elif resume:raise FileNotFoundError(f'No frozen workflow to resume: {path}')
        elif any(p.name not in {'.workflow.lock'} for p in out.iterdir()):
            raise FileExistsError(f'Refusing to adopt nonempty result directory: {out}')
        manifest=out/'provenance'/'assets.json'
        prior=json.loads(manifest.read_text()) if manifest.exists() else {}
        identities=dict(prior)
        for name in files(cfg,models):
            p=Path(name);st=p.stat();previous=prior.get(name)
            # Avoid hashing many-GB unchanged inputs repeatedly across batch lanes.
            if previous and previous.get('size')==st.st_size and previous.get('mtime_ns')==st.st_mtime_ns:record=previous
            else:
                with p.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
                record={'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':digest}
            if previous and previous['sha256']!=record['sha256']:raise ValueError(f'Input changed: {name}; choose a new --name')
            identities[name]=record
        atomic(manifest,json.dumps(identities,indent=2)+'\n')
        if not path.exists():
            atomic(path,OmegaConf.to_yaml(OmegaConf.create(raw),resolve=True))
            atomic(out/'execution_config.yaml',OmegaConf.to_yaml(execution,resolve=False))
    return path


def execute(command,*,capture=False):
    print('Running:', ' '.join(map(str,command)),flush=True)
    return subprocess.run(list(map(str,command)),cwd=ROOT,check=True,text=True,capture_output=capture)


def hydra(path):
    # Existing chunk workers append runtime overrides after forwarded arguments.
    # Forward a global Hydra config group (all positional overrides), avoiding
    # argparse's rejection of positional overrides after --config-path flags.
    path=Path(path).resolve()
    group=path.parent/'public_snapshot'/(path.stem+'.yaml')
    view=OmegaConf.load(path)
    policy_path=path.parent/'execution_config.yaml'
    if not policy_path.exists() and path.parent.name=='provenance':policy_path=path.parent.parent/'execution_config.yaml'
    if not policy_path.exists():policy_path=CONFIG/'execution.yaml'
    view.hydra=OmegaConf.load(policy_path).hydra
    rendered='# @package _global_\n'+OmegaConf.to_yaml(view,resolve=False)
    if group.exists() and group.read_text()!=rendered:
        raise ValueError(f'Frozen Hydra group changed: {group}')
    if not group.exists():atomic(group,rendered)
    return ['hydra.searchpath=['+json.dumps('file://'+str(path.parent))+']',
            '+public_snapshot='+path.stem]


RESOURCE_KEYS=('mge_workers','precompute_tasks','inference_tasks','gpus_per_job','post_eval_chunk')
def execution_identity(execution):
    result=OmegaConf.to_container(execution,resolve=False)
    return {k:v for k,v in result.items() if k not in RESOURCE_KEYS}

def inline_launch(cfg,execution,*,resume=False):
    if resume and (not cfg.run_output.checkpoint.enabled or cfg.run_execution.mode!='serial' or cfg.trajectory.record):
        raise ValueError('Resume requires a run started with checkpoint.enabled=true, serial execution and trajectory off; it cannot resume an old flattened/video run')
    check_assets(cfg)
    path=snapshot(cfg,execution,resume=resume)
    if resume:
        view=OmegaConf.merge(cfg,{'run_output':{'checkpoint':{'resume':True}}})
        path=path.parent/'provenance/resume.yaml'
        atomic(path,OmegaConf.to_yaml(view,resolve=True))
    execute([sys.executable,ROOT/'posterior_sample_multi.py',*hydra(path)])
