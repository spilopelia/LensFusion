#!/bin/bash -l
#SBATCH -p a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
#SBATCH --time=08:00:00
#SBATCH -J mock-posteval

set -euo pipefail
conda activate Lensfusion
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f "post_eval.py" ]]; then
  echo "ERROR: submit from the repository root; SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR}" >&2
  exit 2
fi
if (( $# < 1 )); then
  echo "ERROR: internal post-eval worker requires a resolved-config snapshot or --inference-root" >&2
  exit 2
fi
source_args=()
exact_root=false
if [[ "$1" == --inference-root ]]; then
  if (( $# < 2 )); then echo "ERROR: --inference-root requires a directory" >&2; exit 2; fi
  source_args=(--inference-root "$2")
  exact_root=true
  shift 2
else
  resolved="$1"
  source_args=(--resolved-config "$resolved")
  shift
fi
evaluation=()
while (( $# )) && [[ "$1" != -- ]]; do
  case "$1" in
    --plots-only|--publication-qc-only)
      evaluation+=("$1"); shift ;;
    --coverage|--output-root|--publication-qc-config|--report-prefix|--stage)
      if (( $# < 2 )); then echo "ERROR: $1 requires a value" >&2; exit 2; fi
      evaluation+=("$1" "$2"); shift 2 ;;
    *) echo "ERROR: unexpected evaluation option: $1" >&2; exit 2 ;;
  esac
done
if (( $# )); then shift; fi
source scripts/mock_experiment/workflow_common.sh
if [[ "$exact_root" == false ]]; then
  mock_workflow_verify_snapshot "${resolved}" "$@"
elif (( $# )); then
  echo "ERROR: exact-root evaluation does not accept Hydra overrides" >&2; exit 2
fi
mkdir -p logs

python scripts/mock_experiment/run_post_eval.py \
  "${source_args[@]}" \
  --chunk "${POST_EVAL_CHUNK:-100}" \
  "${evaluation[@]}"
