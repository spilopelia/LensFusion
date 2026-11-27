#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=mock-publication-qc
#SBATCH --output=logs/%x_%j.out

python scripts/post_eval/regenerate_publication_qc.py "$@"
