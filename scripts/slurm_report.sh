#!/bin/bash
# Build the overview figures and tables of evaluated runs into results/ (`energen report`; its arguments).
# These are for reading the runs; the paper's tables and figures are made on a workstation by
# analysis/rebuild.sh from the copied runs (scripts/README.md). From inside energen/:
#   sbatch scripts/slurm_report.sh --runs linear_supervised
#   sbatch scripts/slurm_report.sh --runs cnn_linear_views_fashion --results results/fashion
# It needs no GPU; it asks for one because the gpu partition is the one this project uses.
# On the login node the same is `uv run energen report ...`.
#SBATCH --job-name=energen-report
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:30:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"    # uv

uv run --no-sync energen report "$@"
