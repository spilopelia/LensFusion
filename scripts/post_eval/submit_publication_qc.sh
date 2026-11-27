#!/usr/bin/env bash
# Submit publication QC rendering with the same options as the Python CLI.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.."
mkdir -p logs
sbatch --parsable scripts/post_eval/regenerate_publication_qc.slurm.sh "$@"
