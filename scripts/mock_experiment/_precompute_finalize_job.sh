#!/bin/bash -l
#SBATCH -p a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
#SBATCH --time=2-00:00:00
#SBATCH -J mock-precompute-finalize

set -euo pipefail
conda activate Lensfusion
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f "posterior_sample_multi.py" ]]; then
  echo "ERROR: submit from the repository root; SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR}" >&2
  exit 2
fi
if (( $# < 1 )); then
  echo "ERROR: internal precompute finalizer requires the persisted resolved-config snapshot" >&2
  exit 2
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

python scripts/mock_experiment/run_precompute_finalize.py \
  --resolved-config "${resolved}"
