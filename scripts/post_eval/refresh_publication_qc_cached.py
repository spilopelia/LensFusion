#!/usr/bin/env python3
"""Refresh publication QC galleries from the saved canonical-run image cache.

No inference bundles are opened, and no physical images or recovery metrics are
recomputed. The same publication selection and figure renderer are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.mock_post_eval_qc import generate_publication_mock_qc
from utils.post_eval_snapshot import evaluation_output_lock, coverage_label
from utils.post_eval_figure_io import evaluation_figure_context
from utils.post_eval_artifacts import PostEvalArtifactTracker
from utils.publication_qc_cache import load_canonical_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--publication-qc-config", type=Path, required=True)
    args = parser.parse_args()
    report = args.report_root.expanduser().resolve()
    snapshot = json.loads((report / "provenance/evaluation_snapshot.json").read_text())
    with np.load(report / "diagnostics/mock_metrics.npz", allow_pickle=False) as loaded:
        metrics = {k: loaded[k] for k in loaded.files}
    config = yaml.safe_load(args.publication_qc_config.read_text())
    # Check the cache is present and matches the exact post-evaluation snapshot
    # before touching any generated outputs.
    images, raw, nvalid = load_canonical_cache(report, snapshot, metrics)
    with evaluation_output_lock(report, snapshot), evaluation_figure_context(coverage_label(snapshot)):
        tracker = PostEvalArtifactTracker.start(report)
        for path in tracker.previous.artifacts:
            if not path.startswith("report/qc/"):
                tracker.preserve_previous_prefix(path)
        output = generate_publication_mock_qc(
            out_dir=report / "report/qc", metrics=metrics,
            selected_chi2_raw=raw, selected_nvalid=nvalid,
            render_kwargs=images, config=config,
            provenance=dict(snapshot_id=snapshot["snapshot_id"], bundles=snapshot["bundles"]),
            artifact_recorder=tracker.record_file,
            render_run_indices=np.zeros(len(metrics["sample_ids"]), dtype=np.int64),
            page_local_render=True,
        )
        tracker.commit()
    print(f"[publication-qc] regenerated {len(output)} artifacts using canonical-run cache: {report / 'report/qc'}")


if __name__ == "__main__":
    main()
