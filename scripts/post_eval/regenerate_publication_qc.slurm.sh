#!/bin/bash -l
#SBATCH -p a
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=mock-publication-qc
#SBATCH --output=logs/%x_%j.out
#SBATCH --open-mode=append

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
if [[ ! -f post_eval.py ]]; then
  echo 'ERROR: SLURM_SUBMIT_DIR must be the repository root' >&2
  exit 2
fi
conda activate Lensfusion

# Editable defaults for the completed mge2x15 mock campaign.
# Command-line arguments after this script override these defaults (last wins).
INFERENCE_ROOT="results/mock_run/mock5000_nativecosmos_full2x15_it35_tol1e5_pointwise_nestedv2_src2.5_selection-arcs-v2_noise-signal-v1_mask-v7-gt-light-centre_amp-r4_core-occluded-r8_bcore-ref-v1_contrast-m2to0p1_cap1p5_seed42/inference/8ac6bc7db833"
RANK_JITTER=0
RANK_JITTER_SEED=42
RANKED_SYSTEM_IDS='[]'       # Six ID/null slots by default, or [] for automatic.
CATEGORY_SYSTEM_IDS='{}'    # E.g. {"7":[null,null,null],"6":[null,null,null]}.

# --report-root defaults to the effective inference root. Supply it explicitly
# for a provisional saved-report snapshot. No inference or scalar fits run.
python scripts/post_eval/regenerate_publication_qc.py \
  --inference-root "$INFERENCE_ROOT" \
  --rank-jitter "$RANK_JITTER" --rank-jitter-seed "$RANK_JITTER_SEED" \
  --ranked-system-ids "$RANKED_SYSTEM_IDS" \
  --category-system-ids "$CATEGORY_SYSTEM_IDS" \
  "$@"
