#!/usr/bin/env bash
# Canonical native-COSMOS mock launcher. Campaign size is execution configuration;
# scientific choices live only in the Hydra experiment profile (or explicit variants).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# < 2 )); then
  echo "Usage: bash scripts/mock_experiment/submit_mock.sh {precompute|inference|recover|post_eval} NUM_IMAGES [Hydra overrides]" >&2
  exit 2
fi
stage="$1"; count="$2"; shift 2
if ! [[ "$count" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: NUM_IMAGES must be positive integer" >&2; exit 2
fi
# Completed campaigns own their saved scientific config, not today's presets.
if [[ "$stage" == post_eval ]]; then
  for argument in "$@"; do
    if [[ "$argument" == --inference-root ]]; then
      exec bash "${here}/submit_post_eval.sh" "$@"
    fi
  done
fi
science=(
  +data=strong-lensing
  +task=strong_lensing_source_fov_trilatent
  +sampler=edm_sl
  +prior_models/source=source_norm_test
  +prior_models/coupled_lens=coupled_lens_redshift_test
  +experiment=mock_observation_matched_population_native_cosmos_v1
  "num_images=${count}"
)
case "$stage" in
  precompute|post_eval)
    exec bash "${here}/submit_${stage}.sh" "${science[@]}" "$@"
    ;;
  inference|recover)
    if [[ "$stage" == recover ]]; then
      set -- "$@" run_output.checkpoint.finalize_only=true run_output.checkpoint.incompatible_policy=error
    fi
    exec bash "${here}/submit_inference.sh" "${science[@]}" "$@"
    ;;
  *)
    echo "ERROR: unsupported mock stage: ${stage}" >&2; exit 2
    ;;
esac
