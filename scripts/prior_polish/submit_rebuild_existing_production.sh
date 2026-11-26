#!/bin/bash -l
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH -J rebuild_production
#SBATCH --output=production_rebuild_%j.out

set -eo pipefail

# CPU-only maintenance job: rebuild literature/production diagnostics from
# existing evaluation/evaluation_data.pt caches. No GPU is requested.

conda activate "${CONDA_ENV:-Lensfusion}"
cd "${REPO_DIR:-${SLURM_SUBMIT_DIR}}"

SEARCH_ROOT="${SEARCH_ROOT:-/home/user/ckwan1/ml_project/strong-lensing-sampling/results/cutout_cr_slacs}"
REBUILD_SCRIPT="${REBUILD_SCRIPT:-scripts/production/rebuild_existing_production.py}"

# Optional filters. Comma-separated keyword variables are expanded into
# repeated --require-keyword / --exclude-keyword arguments.
#
# Examples:
#   REQUIRE_KEYWORDS="crop_7p68_binary_cosine,slacs0216" sbatch ...
#   EXCLUDE_KEYWORDS="reconstruction_replay,debug" sbatch ...
#   INCLUDE_REGEX='slacs(0216|0252)' sbatch ...
REQUIRE_KEYWORDS="${REQUIRE_KEYWORDS:-}"
EXCLUDE_KEYWORDS="${EXCLUDE_KEYWORDS:-}"
INCLUDE_REGEX="${INCLUDE_REGEX:-}"
EXCLUDE_REGEX="${EXCLUDE_REGEX:-}"

# Optional execution controls.
DRY_RUN="${DRY_RUN:-false}"
SKIP_EXISTING="${SKIP_EXISTING:-false}"
FAIL_FAST="${FAIL_FAST:-false}"
TRACEBACK="${TRACEBACK:-false}"
# Recover observation evaluation caches for runs whose inference/final products
# completed but aggregate post-processing failed non-fatally. This does not rerun
# DAPS/PnPDM; set false to retain the legacy cache-only skip behavior.
RECOVER_EVALUATION_FROM_FINAL="${RECOVER_EVALUATION_FROM_FINAL:-true}"
MAX_RUNS="${MAX_RUNS:-}"
SUMMARY="${SUMMARY:-}"

# Prevent BLAS / PyTorch CPU backends from oversubscribing the Slurm allocation.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"

if [[ ! -f "${REBUILD_SCRIPT}" ]]; then
  echo "ERROR: rebuild script not found: ${REBUILD_SCRIPT}" >&2
  exit 2
fi

cmd=(python "${REBUILD_SCRIPT}" "${SEARCH_ROOT}")

if [[ -n "${INCLUDE_REGEX}" ]]; then
  cmd+=(--include-regex "${INCLUDE_REGEX}")
fi
if [[ -n "${EXCLUDE_REGEX}" ]]; then
  cmd+=(--exclude-regex "${EXCLUDE_REGEX}")
fi

if [[ -n "${REQUIRE_KEYWORDS}" ]]; then
  IFS=',' read -r -a required_keywords <<< "${REQUIRE_KEYWORDS}"
  for keyword in "${required_keywords[@]}"; do
    [[ -n "${keyword}" ]] && cmd+=(--require-keyword "${keyword}")
  done
fi

if [[ -n "${EXCLUDE_KEYWORDS}" ]]; then
  IFS=',' read -r -a excluded_keywords <<< "${EXCLUDE_KEYWORDS}"
  for keyword in "${excluded_keywords[@]}"; do
    [[ -n "${keyword}" ]] && cmd+=(--exclude-keyword "${keyword}")
  done
fi

[[ "${DRY_RUN}" == "true" ]] && cmd+=(--dry-run)
[[ "${SKIP_EXISTING}" == "true" ]] && cmd+=(--skip-existing)
[[ "${FAIL_FAST}" == "true" ]] && cmd+=(--fail-fast)
[[ "${TRACEBACK}" == "true" ]] && cmd+=(--traceback)
[[ "${RECOVER_EVALUATION_FROM_FINAL}" == "false" ]] && cmd+=(--no-recover-evaluation)

if [[ -n "${MAX_RUNS}" ]]; then
  cmd+=(--max-runs "${MAX_RUNS}")
fi
if [[ -n "${SUMMARY}" ]]; then
  cmd+=(--summary "${SUMMARY}")
fi

echo "Repository:   $(pwd)"
echo "Search root:  ${SEARCH_ROOT}"
echo "CPUs:         ${SLURM_CPUS_PER_TASK:-8}"
echo "Memory:       ${SLURM_MEM_PER_NODE:-scheduler-defined}"
echo "Command:"
printf '  %q' "${cmd[@]}"
printf '\n'

"${cmd[@]}"
