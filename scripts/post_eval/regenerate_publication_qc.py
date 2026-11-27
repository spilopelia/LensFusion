#!/usr/bin/env python3
"""Regenerate publication QC galleries, reusing canonical image cache when present.

The first run initializes the cache through the existing publication-only
post-evaluation path. Subsequent runs read only metrics and cached images.
Jitter changes system selection, not the canonical reconstruction run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.publication_qc_cache import cache_dir, load_canonical_cache


def _json_arg(value):
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-root', type=Path, help='Original inference root (required for first-time cache creation)')
    parser.add_argument('--report-root', type=Path, help='Existing report; defaults to --inference-root for compatibility')
    parser.add_argument('--config', type=Path, default=REPO_ROOT / 'configs/post_eval/publication_qc.yaml')
    parser.add_argument('--rank-jitter', type=int)
    parser.add_argument('--rank-jitter-seed', type=int)
    parser.add_argument('--ranked-system-ids', type=_json_arg, help='JSON list with explicit IDs or null automatic slots')
    parser.add_argument('--category-system-ids', type=_json_arg, help='JSON dict of category codes to ID/null lists')
    parser.add_argument('--ranked-quantiles', type=_json_arg, help='JSON list')
    parser.add_argument('--passing-quantiles', type=_json_arg, help='JSON list')
    parser.add_argument('--failure-quantiles', type=_json_arg, help='JSON list')
    parser.add_argument('--rows-per-page', type=int)
    parser.add_argument('--show-psnr', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--cache-only', action='store_true', help='Never open inference bundles; error if cache is unavailable')
    parser.add_argument('--export-manuscript-figures', action='store_true', help='Refresh manuscript gallery aliases after rendering')
    parser.add_argument('--paper-export-root', type=Path, help='Defaults to REPORT_ROOT/paper_qc_export')
    args = parser.parse_args(argv)
    if args.report_root is None and args.inference_root is None:
        parser.error('Supply --report-root or --inference-root')
    report = (args.report_root or args.inference_root).expanduser().resolve()
    inference = (args.inference_root or report).expanduser().resolve()
    try:
        snapshot = json.loads((report / 'provenance/evaluation_snapshot.json').read_text())
        with np.load(report / 'diagnostics/mock_metrics.npz', allow_pickle=False) as saved:
            metrics = {key: saved[key] for key in saved.files}
        config = yaml.safe_load(args.config.expanduser().read_text())
    except (OSError, KeyError, ValueError) as exc:
        parser.error(f'Unable to read saved evaluation or QC config: {exc}')
    if not isinstance(config, dict):
        parser.error('--config must be a YAML mapping')
    for key in ('rank_jitter', 'rank_jitter_seed', 'ranked_system_ids', 'category_system_ids',
                'ranked_quantiles', 'passing_quantiles', 'failure_quantiles', 'rows_per_page', 'show_psnr'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    from utils.mock_post_eval_qc import publication_qc_config
    try:
        config = publication_qc_config(config)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))

    image_cache = cache_dir(report, snapshot['snapshot_id'])
    cached = (image_cache / 'manifest.json').is_file()
    if cached:
        # A manifest alone does not establish usable, identity-matched arrays.
        try:
            load_canonical_cache(report, snapshot, metrics)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            parser.error(f'Invalid canonical image cache: {exc}')
    elif args.cache_only:
        parser.error(f'No canonical-run image cache at {image_cache}; initialize it once without --cache-only')
    stage = snapshot.get('evaluation_options', {}).get('stage', 'final')
    if stage not in ('final', 'daps'):
        parser.error(f'Unsupported saved QC stage: {stage}')
    print('[publication-qc] effective selection controls:\n' + yaml.safe_dump(config, sort_keys=False), flush=True)
    with tempfile.TemporaryDirectory(prefix='publication-qc-') as tmp:
        frozen = Path(tmp) / 'selection.yaml'
        frozen.write_text(yaml.safe_dump(config, sort_keys=False))
        if cached:
            command = [sys.executable, str(REPO_ROOT / 'scripts/post_eval/refresh_publication_qc_cached.py'),
                       '--report-root', str(report), '--publication-qc-config', str(frozen)]
            print('[publication-qc] Reusing cached canonical images; no inference bundles loaded.', flush=True)
        else:
            command = [sys.executable, str(REPO_ROOT / 'scripts/mock_experiment/run_post_eval.py'),
                       '--inference-root', str(inference), '--output-root', str(report),
                       '--publication-qc-only', '--stage', stage, '--coverage', snapshot['coverage_policy'],
                       '--publication-qc-config', str(frozen)]
            for key in ('global_filter_mode', 'hlr_filter_mode', 'discard_gt_hlr_below_arcsec'):
                command.extend(['--' + key, str(snapshot['evaluation_options'][key])])
            print('[publication-qc] Initializing canonical image cache from inference bundles.', flush=True)
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    if args.export_manuscript_figures:
        from utils.mock_qc_paper_export import export_publication_qc_for_manuscript
        target = args.paper_export_root or report / 'paper_qc_export'
        output = export_publication_qc_for_manuscript(report / 'report/qc', target.expanduser().resolve())
        print('[publication-qc] manuscript export:', output, flush=True)
    print('[publication-qc] gallery output:', report / 'report/qc', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
