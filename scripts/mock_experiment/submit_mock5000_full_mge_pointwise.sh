#!/usr/bin/env bash
# Fresh 2x15, tol=1e-5 campaign with pixelwise fitted-MGE clump/hole baselines.
# Preserve the generic immutable precompute/READY/inference/recovery lifecycle.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# < 1 )); then
  echo "Usage: bash scripts/mock_experiment/submit_mock5000_full_mge_pointwise.sh {precompute|inference|recover|post_eval} [Hydra overrides]" >&2
  exit 2
fi
stage="$1"
shift
case "$stage" in precompute|inference|recover|post_eval) ;; *) echo "Unsupported stage: $stage" >&2; exit 2 ;; esac
# Completed campaigns own their saved scientific config, not today's presets.
if [[ "$stage" == post_eval ]]; then
  for argument in "$@"; do
    if [[ "$argument" == --inference-root ]]; then
      exec bash "${here}/submit_post_eval.sh" "$@"
    fi
  done
fi
exec bash "${here}/submit_mock5000.sh" "$stage" \
  +experiment/full_mge=reference \
  +experiment/full_mge_baseline=pointwise \
  task.operator.regularizers.image_plane.2.mode=pointwise_mge \
  task.operator.regularizers.image_plane.2.baseline_reference=lens_light_reference \
  task.operator.regularizers.image_plane.2.baseline_empty_bin_policy=error \
  task.operator.regularizers.image_plane.3.mode=pointwise_mge \
  task.operator.regularizers.image_plane.3.baseline_reference=lens_light_reference \
  task.operator.regularizers.image_plane.3.baseline_empty_bin_policy=error \
  "$@"
