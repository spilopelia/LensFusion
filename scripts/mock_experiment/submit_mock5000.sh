#!/usr/bin/env bash
# Mock5000 uses the same science baseline; this wrapper selects scheduler resources.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stage="${1:-}"
case "$stage" in
  precompute|post_eval)
    shift
    exec bash "${here}/submit_mock.sh" "$stage" 5000 "$@" ;;
  inference|recover)
    shift
    if [[ "$stage" == recover ]]; then
      set -- "$@" run_output.checkpoint.finalize_only=true run_output.checkpoint.incompatible_policy=error
    fi
    exec bash "${here}/submit_mock5000_10jobs_2gpu.sh" "$@" ;;
  *)
    echo "Usage: bash scripts/mock_experiment/submit_mock5000.sh {precompute|inference|recover|post_eval} [Hydra overrides]" >&2; exit 2 ;;
esac
