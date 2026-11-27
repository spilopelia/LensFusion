#!/usr/bin/env python3
"""Precompute, infer and evaluate the prepared mock population."""
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from omegaconf import OmegaConf
from scripts._internal.public_config import ROOT,CONFIG,arguments,load,show,root,check_assets,snapshot,execute,hydra,atomic


def campaign(cfg):
    from utils.mock_campaign import resolve_mock_campaign
    return resolve_mock_campaign(OmegaConf.to_container(cfg,resolve=True),repo_root=ROOT)


def ready(cfg):
    from utils.mock_campaign import validate_ready
    c=campaign(cfg)
    if c.review_required_path.exists():raise RuntimeError(f'Precompute requires curation review: {c.review_required_path}')
    validate_ready(c)
    print('Inference root:',c.inference_root,flush=True)
    return c


def run_stage(stage,path,cfg,execution,*,array=False):
    index=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')) if array else 0
    count=int(os.environ.get('SLURM_ARRAY_TASK_COUNT','1')) if array else 1
    owner=ROOT/'scripts/mock_experiment'
    if stage in ['precompute','precompute-worker']:
        view=OmegaConf.merge(cfg,{'run_output':execution.precompute_output})
        stage_path=path.parent/'provenance'/f'materialization_{index}.yaml'
        atomic(stage_path,OmegaConf.to_yaml(view,resolve=True))
        execute([sys.executable,owner/'run_precompute_worker.py','--resolved-config',stage_path,'--array-index',index,'--array-count',count,'--precompute-batch-size',execution.precompute_batch_size,'--mge-workers',execution.mge_workers,'--',*hydra(stage_path)])
        if stage=='precompute':run_stage('finalize',path,cfg,execution)
    elif stage=='finalize':
        execute([sys.executable,owner/'run_precompute_finalize.py','--resolved-config',path])
        # Finalizer exit 0 also means REVIEW_REQUIRED. Never submit inference
        # authority based solely on a successful process exit.
        ready(cfg)
    elif stage=='inference':
        c=ready(cfg)
        if cfg.run_execution.parallel.enabled:
            raise ValueError('The public sweep uses physical-sample chunks; run_execution.parallel.enabled must be false')
        resume=(c.inference_root/'chunk_plan.json').is_file()
        view=OmegaConf.merge(cfg,execution.prepared_inference,{
            'mge_cache':{'root':str(c.mge_cache_root)},
            'mock_precomputed_inputs':{'root':str(c.materialized_root)},
            'run_output':{'checkpoint':{'resume':resume}}})
        stage_path=path.parent/'provenance'/('inference_resume.yaml' if resume else 'inference.yaml')
        rendered=OmegaConf.to_yaml(view,resolve=True)
        if stage_path.exists() and stage_path.read_text()!=rendered:
            raise ValueError(f'Prepared inference configuration changed: {stage_path}')
        if not stage_path.exists():atomic(stage_path,rendered)
        execute([sys.executable,ROOT/'scripts/multi_gpu/run_posterior_sample_multi_chunks.py',
            '--total-images',c.total_images,'--samples-per-gpu',c.inference_batch_size,
            '--num-runs',c.num_runs,'--array-index',index,'--array-count',count,
            '--max-local-workers',execution.gpus_per_job,'--base-seed',c.base_seed,
            '--chunk-root',c.inference_root,'--execution-device','cuda',
            *(['--resume'] if resume else []),'--',*hydra(stage_path)])
    elif stage=='post_eval':
        c=campaign(cfg)
        execute([sys.executable,ROOT/'scripts/evaluate.py','--run-dir',c.inference_root,'--stage','both','--coverage','complete','--chunk-size',execution.post_eval_chunk])
    else:raise ValueError(stage)


def submit(path,cfg,execution):
    def job(stage,dependency=None,array=None):
        cmd=['sbatch','--parsable']
        if dependency:cmd+=['--dependency=afterok:'+dependency]
        if array:cmd+=['--array=0-'+str(int(array)-1)]
        if stage=='inference':cmd+=['--gres=gpu:'+str(execution.gpus_per_job)]
        cmd+=[ROOT/'scripts/_internal'/('sweep_'+stage+'.sh'),'--snapshot',path]
        if execution.get('resource_snapshot') is not None:cmd+=['--execution-snapshot',execution.resource_snapshot]
        result=execute(cmd,capture=True)
        jid=result.stdout.strip().split(';')[0]
        if not jid.isdecimal():raise RuntimeError('Invalid sbatch job ID: '+repr(result.stdout))
        print(stage+': '+jid,flush=True);return jid
    fit=job('precompute',array=execution.precompute_tasks)
    finalize=job('finalize',fit)
    infer=job('inference',finalize,array=execution.inference_tasks)
    job('post_eval',infer)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['all','submit','precompute','precompute-worker','finalize','inference','post_eval'])
    arguments(p);p.add_argument('--num-images',type=int);p.add_argument('--batch-size',type=int)
    p.add_argument('--workers',type=int,help='CPU MGE fitting workers; may change on resume')
    p.add_argument('--gpus-per-job',type=int)
    p.add_argument('--tasks',type=int,help='Number of inference array tasks')
    p.add_argument('--chunk-size',type=int,help='Post-evaluation processing chunk')
    p.add_argument('--execution-snapshot',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--resume',action='store_true',help='Resume an unchanged existing campaign')
    p.add_argument('--snapshot',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.snapshot:
        if any(getattr(a,k) is not None for k in ['config','num_images','num_runs','batch_size','seed','name','trajectory','save_dir','sampling_mode']):p.error('--snapshot cannot be combined with configuration changes')
        path=a.snapshot.expanduser().resolve();cfg=OmegaConf.load(path);execution=OmegaConf.load(a.execution_snapshot or path.parent/'execution_config.yaml')
        if not a.dry_run and a.stage!='post_eval':
            check_assets(cfg,models=a.stage=='inference')
            snapshot(cfg,execution,resume=True,models=a.stage=='inference')
    else:
        cfg,execution=load('mock_sweep',a)
        if a.workers is not None:
            if a.workers<1:p.error('--workers must be positive')
            execution.mge_workers=a.workers
        if a.dry_run:show(cfg);return
        existing=root(cfg)/'workflow_config.yaml'
        if a.stage=='post_eval':
            if not existing.exists():raise FileNotFoundError(existing)
            path=existing;cfg=OmegaConf.load(path);execution=OmegaConf.load(path.parent/'execution_config.yaml')
        else:
            models=a.stage in ['all','submit','inference']
            check_assets(cfg,models=models)
            path=snapshot(cfg,execution,resume=a.resume or a.stage in ['inference','finalize','precompute-worker'],models=models)
            saved_execution=OmegaConf.load(path.parent/'execution_config.yaml')
            from scripts._internal.public_config import RESOURCE_KEYS
            for key in RESOURCE_KEYS:execution[key]=saved_execution[key]
            cfg=OmegaConf.load(path)
    for argument,key in [('workers','mge_workers'),('gpus_per_job','gpus_per_job'),('tasks','inference_tasks'),('chunk_size','post_eval_chunk')]:
        value=getattr(a,argument)
        if value is not None:
            if value<1:p.error('--'+argument.replace('_','-')+' must be positive')
            execution[key]=value
    if not a.dry_run:
        import uuid
        resource_path=path.parent/'provenance'/('execution_'+uuid.uuid4().hex+'.yaml')
        atomic(resource_path,OmegaConf.to_yaml(execution,resolve=False))
    if a.snapshot and a.dry_run:show(cfg);return
    if a.stage=='submit':
        execution.resource_snapshot=str(resource_path)
        submit(path,cfg,execution)
    elif a.stage=='all':
        for stage in ['precompute','inference','post_eval']:run_stage(stage,path,cfg,execution)
    else:run_stage(a.stage,path,cfg,execution,array=bool(a.snapshot))
if __name__=='__main__':main()
