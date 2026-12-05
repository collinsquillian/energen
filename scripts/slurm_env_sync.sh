#!/bin/bash
# Fallback 28 GB Slurm job to sync the `clip` dependency group if the login node's ulimit is too small.
#SBATCH --job-name=energen-env
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:15:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
echo "node=$(hostname): syncing uv --group clip with 28G memory"
UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=2 uv sync --group clip
