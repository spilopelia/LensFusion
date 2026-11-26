#!/bin/bash -l
#SBATCH -p b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --time=7-00:00:00
#SBATCH -J mock-inference

set -euo pipefail
conda activate Lensfusion
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f "posterior_sample_multi.py" ]]; then
  echo "ERROR: submit from the repository root; SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR}" >&2
  exit 2
fi
if (( $# < 2 )); then
  echo "ERROR: internal inference worker requires the persisted resolved-config snapshot and GPU worker count" >&2
  exit 2
fi
resolved="$1"
max_local_workers="$2"
shift 2
if [[ ! "${max_local_workers}" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: GPU worker count must be a positive integer" >&2
  exit 2
fi
source scripts/mock_experiment/workflow_common.sh
mock_workflow_verify_snapshot "${resolved}" "$@"
mkdir -p logs

python scripts/mock_experiment/run_inference.py \
  --resolved-config "${resolved}" \
  --max-local-workers "${max_local_workers}" \
  --array-index "${SLURM_ARRAY_TASK_ID:-0}" \
  --array-count "${SLURM_ARRAY_TASK_COUNT:-1}" \
  -- "$@"
