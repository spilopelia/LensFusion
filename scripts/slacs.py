#!/usr/bin/env python3
"""Reconstruct one SLACS system using its saved source bounds and geometry."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts._internal.public_config import ROOT,arguments,load,show,check_assets,snapshot,execute,hydra

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('system');arguments(p)
    p.add_argument('--preview',action='store_true',help='Ten-run video preset from configs/execution.yaml')
    a=p.parse_args();cfg,execution=load('slacs',a)
    if a.dry_run:show(cfg);return
    check_assets(cfg);path=snapshot(cfg,execution)
    execute([sys.executable,ROOT/'posterior_sample_multi.py',*hydra(path)])
if __name__=='__main__':main()
