#!/bin/bash
# Build figures and tables from the records of evaluated runs. The arguments are those
# of `energen report`. From inside energen/:
#   sbatch scripts/slurm_report.sh --runs linear_supervised
#   sbatch scripts/slurm_report.sh --runs linear_supervised linear_less_supervised \
#          annealed_supervised annealed_less_supervised --paper writing/report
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
