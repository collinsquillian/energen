#!/bin/bash
# A short pass through everything scripts/submit_paper.sh runs, in one job on one GPU
# node: train every configuration of the paper for a moment (2 epochs or 500 steps; a list of
# runs may set CHECK_STEPS),
# run each test evaluation on 200 images, build the report. About half an hour for 22
# runs (the longest lists hold 28). From inside energen/, after `uv sync` and
# `uv run energen data --config configs/linear_supervised.yaml`:
#   mkdir -p experiments
#   sbatch scripts/slurm_test.sh
#   tail -f experiments/slurm-<jobid>.out
# Runs go to experiments/test/<list>/<group>/<name>/, figures and tables to experiments/test/<list>/results/
# (list: paper, fashion, kmnist, cifar, rot3d, rot3d_long); every check starts them afresh. The numbers mean nothing. On another machine: DEVICE=mps bash scripts/slurm_test.sh
# Another list of runs: sbatch --export=ALL,RUNS_FILE=scripts/fashion_runs.sh scripts/slurm_test.sh
#SBATCH --job-name=energen-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
source "${RUNS_FILE:-scripts/paper_runs.sh}"
DEVICE="${DEVICE:-cuda}"
list=$(basename "${RUNS_FILE:-scripts/paper_runs.sh}" _runs.sh)
out="experiments/test/$list"            # the checks of the lists run side by side, each in its own folder
rm -rf "$out"                           # a check of an earlier config would refuse to resume

export PATH="$HOME/.local/bin:$PATH"    # uv

echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
for name in "${RUNS[@]}"; do
  echo "== train $name  $(date +%T)"
  uv run energen train --config "configs/$name.yaml" --out-dir "$out" --seed 0 \
         --epochs 2 --steps "${CHECK_STEPS:-500}" --images 200 --device "$DEVICE"
done
for line in ${EVALS[@]+"${EVALS[@]}"}; do
  echo "== eval ${line/|/ }  $(date +%T)"
  # shellcheck disable=SC2086  # the arguments of energen eval are split on purpose
  uv run energen eval --run "${line%%|*}" --out-dir "$out" --images 200 --device "$DEVICE" ${line#*|}
done
echo "== report  $(date +%T)"
uv run energen report --runs "${RUNS[@]}" --out-dir "$out" --results "$out/results"
echo "== done  $(date +%T)"
