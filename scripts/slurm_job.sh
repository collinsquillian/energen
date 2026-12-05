#!/bin/bash
# Train one seed of one config on a single GPU node, from inside energen/:
#   mkdir -p experiments                # once: Slurm does not create the log folder
#   sbatch scripts/slurm_job.sh configs/linear_supervised.yaml        # seed from the config
#   sbatch scripts/slurm_job.sh configs/annealed_supervised.yaml 1    # another seed
# A resubmitted job resumes its run from the last checkpoint (the linear model writes
# one every epoch, the annealed model every `annealed.checkpoint_every` steps).
# scripts/submit_paper.sh submits every run of the paper.
# A longer run: sbatch --time=3-00:00:00 scripts/slurm_job.sh <config> (a list of runs asks for it with TIME).
#
# Expects a clone of this repo with `uv sync` run in it and the dataset
# downloaded (`uv run energen data --config ...`).
#SBATCH --job-name=energen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch slurm_job.sh <config.yaml> [seed]}"

export PATH="$HOME/.local/bin:$PATH"    # uv

echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
uv run --no-sync energen train --config "$CONFIG" --device cuda ${2:+--seed "$2"}
