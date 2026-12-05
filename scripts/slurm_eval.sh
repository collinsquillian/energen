#!/bin/bash
# Evaluate every seed of a run on the test split. What follows the run name goes to
# `energen eval`. From inside energen/:
#   sbatch scripts/slurm_eval.sh linear_supervised
#   sbatch scripts/slurm_eval.sh linear_supervised --references exemplars
#   sbatch scripts/slurm_eval.sh annealed_supervised --starts 4 --pick sum
# Usually submitted by scripts/submit.sh or scripts/submit_paper.sh as a job that waits
# for the training jobs. Figures and tables are built by scripts/slurm_report.sh.
#SBATCH --job-name=energen-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=04:00:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
NAME="${1:?usage: sbatch slurm_eval.sh <run-name> [arguments of energen eval]}"
shift

export PATH="$HOME/.local/bin:$PATH"    # uv

echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
uv run --no-sync energen eval --run "$NAME" --device cuda "$@"
