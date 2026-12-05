#!/bin/bash
# A short pass through everything scripts/submit_paper.sh runs, in one job on one GPU
# node (10 min max): train every configuration briefly (1 epoch or 20 steps; a list of
# runs may set CHECK_STEPS / CHECK_EPOCHS / CHECK_IMAGES), run each test evaluation on
# a small sample, and build the report. From inside energen/, after `uv sync` and
# `uv run energen data --config configs/linear_supervised.yaml`:
#   mkdir -p experiments
#   sbatch scripts/slurm_test.sh
#   tail -f experiments/slurm-<jobid>.out
# Runs go to experiments/test/<list>/<group>/<name>/, figures and tables to experiments/test/<list>/results/
# (list: the name of the runs file, e.g. paper, cifar, stl10, rot3d, vol3d, sim3d); every check starts them afresh. The numbers mean nothing. On another machine: DEVICE=mps bash scripts/slurm_test.sh
# Another list of runs: sbatch --export=ALL,RUNS_FILE=scripts/fashion_runs.sh scripts/slurm_test.sh
#SBATCH --job-name=energen-test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=00:10:00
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
         --epochs "${CHECK_EPOCHS:-1}" --steps "${CHECK_STEPS:-20}" --images "${CHECK_IMAGES:-40}" --device "$DEVICE"
done
for line in ${EVALS[@]+"${EVALS[@]}"}; do
  echo "== eval ${line/|/ }  $(date +%T)"
  # shellcheck disable=SC2086  # the arguments of energen eval are split on purpose
  uv run energen eval --run "${line%%|*}" --out-dir "$out" --images "${CHECK_IMAGES:-40}" --device "$DEVICE" ${line#*|}
done
echo "== report  $(date +%T)"
uv run energen report --runs "${RUNS[@]}" --out-dir "$out" --results "$out/results"
echo "== done  $(date +%T)"
