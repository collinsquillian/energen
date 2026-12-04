#!/bin/bash
# Evaluate a CLIP baseline (zero-shot or in-span linear probe) on the 3D test views on one GPU node.
# Expects `uv sync --group clip` and pre-fetched ModelNet10 clouds + CLIP weights (`data/clip`).
#   sbatch scripts/slurm_clip.sh configs/clip_l14_sim3d_128.yaml
#   sbatch scripts/slurm_clip.sh configs/clip_l14_sim3d_128_probe.yaml 1
#SBATCH --job-name=energen-clip
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch slurm_clip.sh <config.yaml> [seed]}"

export PATH="$HOME/.local/bin:$PATH"

echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
uv run --no-sync --group clip energen clip --config "$CONFIG" --device cuda ${2:+--seed "$2"}
