#!/bin/bash
# Submit one config to a single L4 node on the cluster:
#   sbatch scripts/slurm_job.sh configs/cifar_robust.yaml
# Sweep several:
#   for c in configs/*.yaml; do sbatch scripts/slurm_job.sh "$c"; done
#
# Adjust partition/account/module lines to match your cluster.
#SBATCH --job-name=energen
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch slurm_job.sh <config.yaml>}"

# --- environment (edit for your cluster) ---
# module load cuda/12.4
source phys-240/bin/activate 2>/dev/null || source ../phys-240/bin/activate

echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
python scripts/run.py --config "$CONFIG" --device cuda
