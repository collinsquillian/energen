#!/bin/bash
# Fast end-to-end smoke check on 1 GPU (15 min limit) that scripts/launch_all.sh submits before its arrays
# (228 trainings from scratch at three seeds): trains and evaluates the linear model on MNIST and the annealed
# model with the residual network at 96 px (STL-10), trains the Sim(3) model (rot3d.model: sim3) and its flat
# CNN at 128 px, runs CLIP zero-shot, and builds a report; everything in experiments/_smoke_check/, deleted after.
#SBATCH --job-name=energen-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:15:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
SMOKE_DIR="experiments/_smoke_check"
rm -rf "$SMOKE_DIR"
mkdir -p "$SMOKE_DIR"
echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"

.venv/bin/energen train --config configs/linear_supervised.yaml --epochs 1 --images 30 --out-dir "$SMOKE_DIR" --device cuda
.venv/bin/energen eval --run linear_supervised --images 30 --out-dir "$SMOKE_DIR" --device cuda

.venv/bin/energen train --config configs/annealed_supervised_resnet96_stl10.yaml --steps 4 --images 20 --out-dir "$SMOKE_DIR" --device cuda
.venv/bin/energen eval --run annealed_supervised_resnet96_stl10 --images 20 --out-dir "$SMOKE_DIR" --device cuda

.venv/bin/energen train --config configs/sim3d_vol_extrap_128.yaml --steps 3 --images 16 --out-dir "$SMOKE_DIR" --device cuda
.venv/bin/energen train --config configs/sim3d_cnn_spans_128.yaml --steps 3 --images 16 --out-dir "$SMOKE_DIR" --device cuda
.venv/bin/energen clip --config configs/clip_b32_sim3d_128.yaml --images 16 --out-dir "$SMOKE_DIR" --device cuda

.venv/bin/energen report --runs sim3d_vol_extrap_128 sim3d_cnn_spans_128 clip_b32_sim3d_128 \
  --out-dir "$SMOKE_DIR" --results "$SMOKE_DIR/results_sim3d"

rm -rf "$SMOKE_DIR"
echo "smoke check passed"
