#!/usr/bin/env python3
"""Run a small mock population with inline MGE preparation."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts._internal.public_config import ROOT,arguments,load,show,check_assets,snapshot,execute,hydra

def main():
    p=argparse.ArgumentParser(description=__doc__);arguments(p)
    p.add_argument('--num-images',type=int);p.add_argument('--batch-size',type=int)
    a=p.parse_args();cfg,execution=load('mock',a)
    if a.dry_run:show(cfg);return
    check_assets(cfg);path=snapshot(cfg,execution)
    execute([sys.executable,ROOT/'posterior_sample_multi.py',*hydra(path)])
if __name__=='__main__':main()
