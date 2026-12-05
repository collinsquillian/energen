#!/bin/bash
# Generate all figures and LaTeX tables for every completed block of the clean-slate paper suite.
#SBATCH --job-name=energen-report
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:45:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
echo "node=$(hostname)"
.venv/bin/python scripts/paper_suite.py report "$@"
