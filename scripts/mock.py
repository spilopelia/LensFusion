#!/usr/bin/env python3
"""Run a small mock population with inline MGE preparation."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts._internal.public_config import ROOT,arguments,load,show,inline_launch

def main():
    p=argparse.ArgumentParser(description=__doc__);arguments(p)
    p.add_argument('--num-images',type=int);p.add_argument('--batch-size',type=int)
    p.add_argument('--gpu',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--execution-mode',choices=('serial','flatten_into_batch'))
    p.add_argument('--start-idx',type=int)
    a=p.parse_args();cfg,execution=load('mock',a)
    if a.dry_run:show(cfg);return
    inline_launch(cfg,execution,resume=a.resume)
if __name__=='__main__':main()
