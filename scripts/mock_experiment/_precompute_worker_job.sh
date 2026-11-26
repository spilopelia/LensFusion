#!/bin/bash -l
#SBATCH -p a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --open-mode=append
#SBATCH --time=2-00:00:00
#SBATCH -J mock-precompute-worker

set -euo pipefail
conda activate Lensfusion
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f "posterior_sample_multi.py" ]]; then
  echo "ERROR: submit from the repository root; SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR}" >&2
  exit 2
fi
if (( $# < 1 )); then
  echo "ERROR: internal precompute worker requires the persisted resolved-config snapshot" >&2
  exit 2
fi
er_preflight=0
if [[ "$1" == --er-recovery-preflight ]]; then
  er_preflight=1
  shift
  (( $# >= 1 )) || { echo "ERROR: preflight requires snapshot" >&2; exit 2; }
fi
resolved="$1"
shift
source scripts/mock_experiment/workflow_common.sh
mock_workflow_verify_snapshot "${resolved}" "$@"
mkdir -p logs

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""

if [[ "${er_preflight}" == 1 ]]; then
  exec python scripts/mock_experiment/preflight_mock5000_er_recovery.py --resolved-config "${resolved}"
fi
: "${SLURM_ARRAY_TASK_ID:?precompute worker must run as a Slurm array task}"
: "${SLURM_ARRAY_TASK_COUNT:?precompute worker requires SLURM_ARRAY_TASK_COUNT}"
python scripts/mock_experiment/run_precompute_worker.py \
  --resolved-config "${resolved}" \
  --array-index "${SLURM_ARRAY_TASK_ID}" \
  --array-count "${SLURM_ARRAY_TASK_COUNT}" \
  --precompute-batch-size "${PRECOMPUTE_BATCH_SIZE:-100}" \
  --mge-workers "${MGE_WORKERS:-${SLURM_CPUS_PER_TASK:-16}}" \
  -- "$@"
