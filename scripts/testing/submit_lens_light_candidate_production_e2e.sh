#!/usr/bin/env bash
set -euo pipefail

# This wrapper runs before sbatch, so BASH_SOURCE safely identifies the real
# repository file. Change to the repo root before submission so the standalone
# batch launcher receives a correct SLURM_SUBMIT_DIR and Slurm can open logs/.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${here}/../.." && pwd)"
cd "${repo_root}"
mkdir -p logs

launcher="scripts/observation_experiment/slacs1627/lens_light_regularizer_candidates/g_asymmetric_median_eta0p05.sh"
if [[ ! -f "${launcher}" ]]; then
  echo "missing production launcher: ${launcher}" >&2
  exit 2
fi

sbatch --export=ALL,LENS_LIGHT_REGCAND_E2E_SMOKE=1 "${launcher}"
