#!/bin/bash
# Fast 10-minute end-to-end smoke check on 1 GPU before launching the full 228-job array:
# verifies 2D linear, 2D annealed (resnet96), 3D Sim(3) 128px (vol + flat), and CLIP Sim(3).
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
