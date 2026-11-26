#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
# Configuration errors, wrapper forwarding and failure-safe rebuild ownership.
python -m pytest -q tests/test_rebuild_existing_production_script.py tests/test_mass_scalar_windows.py \
  -k 'mass_window_override_cli or rebuild_reads_driver or invalid_production_windows or failed_rebuild_preserves or failed_production_does_not'
# Real FITS/precompute -> exact 2x15 reference -> BOTH/flatten -> persisted
# evaluation/production -> strict and explicitly replaced historical rebuild.
python -m pytest -q tests/test_observation_literature_pipeline.py
printf '[observation-literature-pipeline-gate] PASS\n'
