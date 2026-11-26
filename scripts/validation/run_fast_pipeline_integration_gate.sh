#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
# Deliberately file-explicit: pytest marker selection imports all collected
# modules first and can pull heavy optional dependencies into a fast gate.
python -m pytest -q tests/test_finalized_amplitude_launchers.py tests/test_mock_observation_matched_experiment.py
python -m pytest -q tests/test_artifact_roundtrip_runtime.py -k 'mock and True'
python -m compileall -q tests/helpers/artifact_roundtrip_runner.py tests/test_artifact_roundtrip_runtime.py
printf '[fast-pipeline-gate] PASS\n'
