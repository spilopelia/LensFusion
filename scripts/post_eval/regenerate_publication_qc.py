#!/usr/bin/env python3
"""Regenerate report/qc from saved results with optional display-selection overrides."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-root', type=Path, required=True)
    parser.add_argument('--report-root', type=Path, help='Existing post-eval output; defaults to inference root')
    parser.add_argument('--config', type=Path, default=REPO_ROOT/'configs/post_eval/publication_qc.yaml')
    parser.add_argument('--rank-jitter', type=int)
    parser.add_argument('--rank-jitter-seed', type=int)
    parser.add_argument('--ranked-system-ids', type=json.loads, help='JSON list; null keeps an automatic slot')
    parser.add_argument('--category-system-ids', type=json.loads, help='JSON object mapping codes 0..7 to ID/null lists')
    parser.add_argument('--ranked-quantiles', type=json.loads, help='JSON list of ranked targets in [0,1]')
    parser.add_argument('--passing-quantiles', type=json.loads)
    parser.add_argument('--failure-quantiles', type=json.loads)
    parser.add_argument('--rows-per-page', type=int)
    parser.add_argument('--show-psnr', action=argparse.BooleanOptionalAction, default=None,
                        help='Show/hide GT-peak PSNR tags; defaults to the config')
    args = parser.parse_args()
    inference = args.inference_root.expanduser().resolve()
    report = (args.report_root or inference).expanduser().resolve()
    config = yaml.safe_load(args.config.expanduser().read_text())
    if not isinstance(config, dict):
        parser.error('--config must contain a YAML mapping')
    for key in ('rank_jitter','rank_jitter_seed','ranked_system_ids','category_system_ids',
                'ranked_quantiles','passing_quantiles','failure_quantiles','rows_per_page','show_psnr'):
        value = getattr(args,key)
        if value is not None:
            config[key] = value
    snapshot = json.loads((report/'provenance/evaluation_snapshot.json').read_text())
    if not (report/'diagnostics/mock_metrics.npz').is_file():
        parser.error('Saved diagnostics/mock_metrics.npz is required; run ordinary post-eval first')
    # A private temporary file freezes effective settings across the child process;
    # each generated caption JSON persists the settings and realized selections.
    # Different Slurm jobs cannot overwrite one another's pending config file.
    with tempfile.TemporaryDirectory(prefix='publication-qc-') as tmp:
        frozen = Path(tmp)/'selection.yaml'
        frozen.write_text(yaml.safe_dump(config,sort_keys=False))
        command = [sys.executable, str(REPO_ROOT/'scripts/mock_experiment/run_post_eval.py'),
                   '--inference-root',str(inference),'--output-root',str(report),
                   '--publication-qc-only','--coverage',snapshot['coverage_policy'],
                   '--publication-qc-config',str(frozen)]
        for key in ('global_filter_mode','hlr_filter_mode','discard_gt_hlr_below_arcsec'):
            command.extend(['--'+key,str(snapshot['evaluation_options'][key])])
        print('[publication-qc] effective selection controls:\n'+yaml.safe_dump(config,sort_keys=False),flush=True)
        subprocess.run(command,cwd=REPO_ROOT,check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
