#!/usr/bin/env python3
"""Rebuild SLACS production from saved results through the original recovery owner."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts._internal.public_config import ROOT,execute

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True,help='One result directory or a directory to search')
    a,extra=p.parse_known_args()
    execute([sys.executable,ROOT/'scripts/production/rebuild_existing_production.py',a.run_dir.expanduser().resolve(),*extra])
if __name__=='__main__':main()
