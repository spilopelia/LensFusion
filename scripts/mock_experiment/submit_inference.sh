#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/workflow_common.sh"
REPO_ROOT="$(mock_workflow_repo_root)"
cd "${REPO_ROOT}"
mkdir -p logs

# Execution resources are separate from the frozen Hydra science identity.
gpus_per_job="${MOCK_INFERENCE_GPUS_PER_JOB:-1}"
if [[ ! "${gpus_per_job}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: MOCK_INFERENCE_GPUS_PER_JOB must be a positive integer" >&2
  exit 2
fi

resolved="$(mktemp "${TMPDIR:-/tmp}/mock-submit-inference.XXXXXX.yaml")"
trap 'rm -f "${resolved}"' EXIT
mock_workflow_compose "${resolved}" "$@"
campaign_assignments="$(mock_workflow_python scripts/mock_experiment/mock_campaign_config.py --resolved-config "${resolved}" --format shell --require-ready)"
eval "${campaign_assignments}"
snapshot="$(mock_workflow_persist_snapshot \
  "${resolved}" "${MOCK_CAMPAIGN_ROOT}" "${MOCK_RESOLVED_CONFIG_SHA256}")"
# Perform the whole-campaign sidecar/provenance scan once before allocating GPU
# array jobs. Workers still use manifest_index + require for the exact samples
# they consume, so a later cache mutation fails explicitly at lookup time.
mock_workflow_python scripts/validation/validate_mge_cache_campaign.py \
  --cache-root "${MOCK_MGE_CACHE_ROOT}" \
  --expected-samples "${MOCK_TOTAL_IMAGES}" \
  --start-index 0 \
  --expected-randomness-policy cpu_per_sample_v1 \
  --expected-base-seed "${MOCK_BASE_SEED}"

chunk_count=$(( (MOCK_TOTAL_IMAGES + MOCK_BATCH_SIZE - 1) / MOCK_BATCH_SIZE ))
array_tasks="${MOCK_INFERENCE_ARRAY_TASKS:-10}"
if [[ ! "${array_tasks}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: MOCK_INFERENCE_ARRAY_TASKS must be a positive integer" >&2
  exit 2
fi
if [[ "${MOCK_RUN_SHARDING:-false}" == true ]]; then
  if (( MOCK_TOTAL_IMAGES != MOCK_BATCH_SIZE || array_tasks * gpus_per_job > MOCK_NUM_RUNS )); then
    echo "ERROR: run sharding requires one complete physical batch and total GPUs <= num_runs" >&2
    exit 2
  fi
elif (( array_tasks > chunk_count )); then
  array_tasks="${chunk_count}"
fi
max_concurrent="${MOCK_MAX_CONCURRENT_JOBS:-8}"
if [[ ! "${max_concurrent}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: MOCK_MAX_CONCURRENT_JOBS must be a positive integer" >&2
  exit 2
fi
if [[ "${MOCK_RUN_SHARDING:-false}" == true ]] && (( max_concurrent < array_tasks )); then
  echo "ERROR: coordinated run-sharded jobs must all be allowed to run concurrently" >&2
  exit 2
fi
if (( max_concurrent > array_tasks )); then
  max_concurrent="${array_tasks}"
fi
last=$(( array_tasks - 1 ))
array_spec="0-${last}%${max_concurrent}"
coordination_options=()
if [[ "${MOCK_RUN_SHARDING:-false}" == true ]] && (( array_tasks > 1 )); then
  # A subset requeue cannot join peers from an earlier fixed-size rendezvous.
  coordination_options+=(--no-requeue)
fi
job="$(sbatch --parsable --array="${array_spec}" \
  "${coordination_options[@]}" \
  --nodes=1 --gres="gpu:${gpus_per_job}" --time=7-00:00:00 \
  scripts/mock_experiment/_inference_job.sh "${snapshot}" "${gpus_per_job}" "$@")"
echo "inference=${job} array=${array_spec} chunks=${chunk_count} batch=${MOCK_BATCH_SIZE} runs=${MOCK_NUM_RUNS} gpus_per_job=${gpus_per_job} config=${MOCK_RESOLVED_CONFIG_SHA256}"
