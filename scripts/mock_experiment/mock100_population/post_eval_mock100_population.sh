#!/bin/bash -l
#SBATCH -p a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append
#SBATCH --time=2-00:00:00
#SBATCH -J mock100-pop-post

set -euo pipefail

conda activate Lensfusion
cd "$SLURM_SUBMIT_DIR"
if [[ ! -f "post_eval.py" ]]; then
  echo "ERROR: submit this launcher from the repository root; SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR}" >&2
  exit 2
fi
mkdir -p logs
source scripts/mock_experiment/mock100_population/profile_overrides.sh
mock100_resolve_profile "${MOCK100_PROFILE:-uniform}"

BASE_SEED="${BASE_SEED:-42}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-results/mock100_population_${MOCK100_PROFILE_TAG}_${MOCK100_CENTER_POLICY_TAG}_seed${BASE_SEED}}"
INFERENCE_ROOT="${CAMPAIGN_ROOT}/inference"
POST_EVAL_CHUNK="${POST_EVAL_CHUNK:-100}"

srun python post_eval.py \
  --root "${INFERENCE_ROOT}" \
  --device cpu \
  --chunk "${POST_EVAL_CHUNK}" \
  "$@"
