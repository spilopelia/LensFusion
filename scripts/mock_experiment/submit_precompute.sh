#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/workflow_common.sh"
REPO_ROOT="$(mock_workflow_repo_root)"
cd "${REPO_ROOT}"
mkdir -p logs

resolved="$(mktemp "${TMPDIR:-/tmp}/mock-submit-precompute.XXXXXX.yaml")"
trap 'rm -f "${resolved}"' EXIT
mock_workflow_compose "${resolved}" "$@"
# Validate the generic campaign contract before consuming scheduler slots and
# persist the exact composed config that every array worker/finalizer must use.
campaign_assignments="$(mock_workflow_python scripts/mock_experiment/mock_campaign_config.py \
  --resolved-config "${resolved}" --format shell)"
eval "${campaign_assignments}"
snapshot="$(mock_workflow_persist_snapshot \
  "${resolved}" "${MOCK_CAMPAIGN_ROOT}" "${MOCK_RESOLVED_CONFIG_SHA256}")"

# Optional cross-version reuse: seed only content-addressed MGE sidecars from an
# older immutable precompute version.  Manifests/audit/READY are never copied.
# This is execution policy and does not enter scientific identity.
if [[ -n "${PRECOMPUTE_PARENT_MGE_CACHE_ROOT:-}" ]]; then
  mock_workflow_python scripts/mock_experiment/seed_mge_cache_from_parent.py \
    --parent-cache-root "${PRECOMPUTE_PARENT_MGE_CACHE_ROOT}" \
    --target-cache-root "${MOCK_MGE_CACHE_ROOT}"
fi

er_recovery="${PRECOMPUTE_ER_RECOVERY:-0}"
if [[ "${er_recovery}" != 0 && "${er_recovery}" != 1 ]]; then
  echo "ERROR: PRECOMPUTE_ER_RECOVERY must be 0 or 1" >&2; exit 2
fi
array_tasks="${PRECOMPUTE_ARRAY_TASKS:-8}"
max_concurrent="${MOCK_MAX_CONCURRENT_JOBS:-8}"
max_submitted="${MOCK_MAX_SUBMITTED_JOBS:-10}"
for value_name in array_tasks max_concurrent max_submitted; do
  value="${!value_name}"
  if ! [[ "${value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: ${value_name} must be a positive integer, got ${value}" >&2
    exit 2
  fi
done
# One additional submitted job is always reserved for the afterok finalizer.
if (( array_tasks + 1 + er_recovery > max_submitted )); then
  echo "ERROR: PRECOMPUTE_ARRAY_TASKS=${array_tasks} plus finalizer and optional ER preflight exceeds " \
       "MOCK_MAX_SUBMITTED_JOBS=${max_submitted}" >&2
  exit 2
fi
if (( max_concurrent > array_tasks )); then
  max_concurrent="${array_tasks}"
fi
array_spec="0-$((array_tasks - 1))%${max_concurrent}"

worker_dependency=()
if [[ "${er_recovery}" == 1 ]]; then
  preflight_submission="$(sbatch --parsable --job-name=mock-er-preflight \
    --output=logs/mock-er-preflight_%j.out scripts/mock_experiment/_precompute_worker_job.sh \
    --er-recovery-preflight "${snapshot}" "$@")"
  preflight_job_id="${preflight_submission%%;*}"
  [[ -n "${preflight_job_id}" ]] || { echo "ERROR: missing ER preflight job ID" >&2; exit 3; }
  worker_dependency=("--dependency=afterok:${preflight_job_id}" --kill-on-invalid-dep=yes)
  echo "er_recovery_preflight=${preflight_submission}"
fi
worker_submission="$(sbatch "${worker_dependency[@]}" --parsable --array="${array_spec}" \
  scripts/mock_experiment/_precompute_worker_job.sh "${snapshot}" "$@")"
worker_job_id="${worker_submission%%;*}"
if [[ -z "${worker_job_id}" ]]; then
  echo "ERROR: could not parse precompute worker Slurm job ID from ${worker_submission}" >&2
  exit 3
fi

if finalizer_submission="$(sbatch --parsable \
  --dependency="afterok:${worker_job_id}" \
  --kill-on-invalid-dep=yes \
  scripts/mock_experiment/_precompute_finalize_job.sh "${snapshot}" "$@")"; then
  :
else
  rc=$?
  echo "ERROR: worker array ${worker_submission} was submitted, but the dependent " \
       "precompute finalizer could not be submitted. Worker outputs remain resumable; " \
       "re-run submit_precompute.sh when scheduler slots are available." >&2
  exit "${rc}"
fi

echo "precompute_workers=${worker_submission} array=${array_spec} " \
     "precompute_finalize=${finalizer_submission} dependency=afterok:${worker_job_id} " \
     "config=${MOCK_RESOLVED_CONFIG_SHA256}"
