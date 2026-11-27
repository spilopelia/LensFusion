#!/usr/bin/env python3
"""Evaluate an existing mock inference root without loading current inference presets."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts._internal.public_config import ROOT,execute

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True,help='Inference directory containing chunk_plan.json')
    p.add_argument('--stage',choices=['final','daps','both'],default='both')
    p.add_argument('--coverage',choices=['complete','available'],default='complete')
    p.add_argument('--chunk-size',type=int,default=100)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--global-filter-mode')
    p.add_argument('--hlr-filter-mode')
    p.add_argument('--publication-qc-only',action='store_true')
    p.add_argument('--publication-qc-config',type=Path)
    a,extra=p.parse_known_args()
    if (a.output_root or a.publication_qc_only) and a.stage=='both':p.error('Scoped refresh/output-root requires --stage final or daps')
    for key,flag in [('output_root','--output-root'),('global_filter_mode','--global_filter_mode'),('hlr_filter_mode','--hlr_filter_mode'),('publication_qc_config','--publication-qc-config')]:
        if getattr(a,key) is not None:extra += [flag,str(getattr(a,key))]
    if a.publication_qc_only:extra.append('--publication-qc-only')
    if a.chunk_size<1:p.error('--chunk-size must be positive')
    execute([sys.executable,ROOT/'scripts/mock_experiment/run_post_eval.py','--inference-root',a.run_dir.expanduser().resolve(),'--stage',a.stage,'--coverage',a.coverage,'--chunk',a.chunk_size,*extra])
if __name__=='__main__':main()
