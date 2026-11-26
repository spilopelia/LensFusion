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
    a,extra=p.parse_known_args()
    if a.chunk_size<1:p.error('--chunk-size must be positive')
    execute([sys.executable,ROOT/'scripts/mock_experiment/run_post_eval.py','--inference-root',a.run_dir.expanduser().resolve(),'--stage',a.stage,'--coverage',a.coverage,'--chunk',a.chunk_size,*extra])
if __name__=='__main__':main()
