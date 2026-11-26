#!/bin/bash -l
#SBATCH -p a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=2-00:00:00
#SBATCH -J posteval-mock5000

set -euo pipefail

conda activate Lensfusion
cd "$SLURM_SUBMIT_DIR"

BASE_SEED="${BASE_SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-100}"
CHUNK_ROOT="${CHUNK_ROOT:-results/mock5000_both_coupled_observation_matched_noise_srcfov1p0_clean_seed${BASE_SEED}_b${BATCH_SIZE}}"
POST_EVAL_CHUNK="${POST_EVAL_CHUNK:-100}"

srun python post_eval.py \
  --root "${CHUNK_ROOT}" \
  --device cpu \
  --chunk "${POST_EVAL_CHUNK}" \
  "$@"
