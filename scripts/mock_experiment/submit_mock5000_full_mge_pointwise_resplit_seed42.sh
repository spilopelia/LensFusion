#!/usr/bin/env bash
# The maintained full mge2x15/pointwise science with a separately curated test
# population and a retrained scalar-conditioned coupled kappa/lens-light prior.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if (( $# < 1 )); then
  echo "Usage: bash scripts/mock_experiment/submit_mock5000_full_mge_pointwise_resplit_seed42.sh {precompute|inference|recover|post_eval} [Hydra overrides or post-eval options]" >&2
  exit 2
fi
stage="$1"
shift
case "${stage}" in
  precompute|inference|recover|post_eval) ;;
  *) echo "ERROR: unsupported stage: ${stage}" >&2; exit 2 ;;
esac

# For completed campaigns, always evaluate the saved scientific configuration.
if [[ "${stage}" == post_eval ]]; then
  for argument in "$@"; do
    if [[ "${argument}" == --inference-root ]]; then
      exec bash "${here}/submit_post_eval.sh" "$@"
    fi
  done
fi

science=(
  +data=strong-lensing-resplit-seed42
  +task=strong_lensing_source_fov_trilatent
  +sampler=edm_sl
  +prior_models/source=source_norm_test
  +prior_models/coupled_lens=coupled_lens_scalar_resplit_seed42
  +experiment=mock_observation_matched_population_native_cosmos_v1
  +experiment/full_mge=reference
  +experiment/full_mge_baseline=pointwise
  +experiment/resplit_seed42=coupled_new_prior
  task.operator.regularizers.image_plane.2.mode=pointwise_mge
  task.operator.regularizers.image_plane.2.baseline_reference=lens_light_reference
  task.operator.regularizers.image_plane.2.baseline_empty_bin_policy=error
  task.operator.regularizers.image_plane.3.mode=pointwise_mge
  task.operator.regularizers.image_plane.3.baseline_reference=lens_light_reference
  task.operator.regularizers.image_plane.3.baseline_empty_bin_policy=error
)

case "${stage}" in
  precompute)
    exec bash "${here}/submit_precompute.sh" "${science[@]}" "$@" ;;
  inference|recover)
    # Eight two-GPU jobs respect the user's 16-concurrent-GPU cap.
    # The complete 50-chunk / ten-logical-run scientific plan is unchanged.
    export MOCK_INFERENCE_ARRAY_TASKS=8
    export MOCK_INFERENCE_GPUS_PER_JOB=2
    max_concurrent="${MOCK_MAX_CONCURRENT_JOBS:-8}"
    if [[ ! "${max_concurrent}" =~ ^[1-8]$ ]]; then
      echo "ERROR: MOCK_MAX_CONCURRENT_JOBS must be an integer from 1 to 8 for the seed-42 two-GPU launcher" >&2
      exit 2
    fi
    export MOCK_MAX_CONCURRENT_JOBS="${max_concurrent}"
    if [[ "${stage}" == recover ]]; then
      set -- "$@" run_output.checkpoint.finalize_only=true run_output.checkpoint.incompatible_policy=error
    fi
    exec bash "${here}/submit_inference.sh" "${science[@]}" "$@" ;;
  post_eval)
    exec bash "${here}/submit_post_eval.sh" "${science[@]}" "$@" ;;
esac
