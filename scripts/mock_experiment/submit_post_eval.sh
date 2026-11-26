#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/workflow_common.sh"
REPO_ROOT="$(mock_workflow_repo_root)"
cd "${REPO_ROOT}"
mkdir -p logs

# Evaluation options never enter Hydra composition or campaign identity.
science=()
evaluation=()
inference_root=""
while (( $# )); do
  case "$1" in
    --inference-root)
      if (( $# < 2 )) || [[ -z "$2" ]]; then echo "ERROR: --inference-root requires a directory" >&2; exit 2; fi
      if [[ -n "$inference_root" ]]; then echo "ERROR: duplicate --inference-root" >&2; exit 2; fi
      inference_root="$2"; shift 2 ;;
    --plots-only|--publication-qc-only)
      evaluation+=("$1"); shift ;;
    --coverage|--output-root|--publication-qc-config|--report-prefix|--stage)
      if (( $# < 2 )); then echo "ERROR: $1 requires a value" >&2; exit 2; fi
      if [[ "$1" == --coverage && "$2" != complete && "$2" != available ]]; then
        echo "ERROR: --coverage must be complete or available" >&2; exit 2
      fi
      evaluation+=("$1" "$2"); shift 2 ;;
    --*) echo "ERROR: unsupported post-evaluation option: $1" >&2; exit 2 ;;
    *) science+=("$1"); shift ;;
  esac
done

if [[ -n "$inference_root" ]]; then
  if (( ${#science[@]} )); then
    echo "ERROR: --inference-root uses saved bundle configuration; Hydra overrides are not accepted" >&2; exit 2
  fi
  if [[ ! -f "$inference_root/chunk_plan.json" ]]; then
    echo "ERROR: inference root must contain chunk_plan.json: $inference_root" >&2; exit 2
  fi
  inference_root="$(cd "$inference_root" && pwd -P)"
  echo "post_eval: using saved campaign $inference_root; using saved bundle configuration"
  job="$(sbatch --parsable scripts/mock_experiment/_post_eval_job.sh \
    --inference-root "$inference_root" "${evaluation[@]}")"
  echo "post_eval=${job} root=${inference_root}"
  exit 0
fi

resolved="$(mktemp "${TMPDIR:-/tmp}/mock-submit-posteval.XXXXXX.yaml")"
trap 'rm -f "${resolved}"' EXIT
mock_workflow_compose "${resolved}" "${science[@]}"
campaign_assignments="$(mock_workflow_python scripts/mock_experiment/mock_campaign_config.py \
  --resolved-config "${resolved}" --format shell --require-ready)"
eval "${campaign_assignments}"
snapshot="$(mock_workflow_persist_snapshot \
  "${resolved}" "${MOCK_CAMPAIGN_ROOT}" "${MOCK_RESOLVED_CONFIG_SHA256}")"
job="$(sbatch --parsable scripts/mock_experiment/_post_eval_job.sh "${snapshot}" "${evaluation[@]}" -- "${science[@]}")"
echo "post_eval=${job} config=${MOCK_RESOLVED_CONFIG_SHA256}"
