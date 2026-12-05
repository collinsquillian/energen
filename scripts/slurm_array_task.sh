#!/bin/bash
# Execute one task of a `%150`-throttled Slurm job array from a manifest TSV file.
# Each line (1-indexed by SLURM_ARRAY_TASK_ID + 1) has tab-separated fields:
#   train <tab> <config.yaml> <tab> <seed>
#   clip  <tab> <config.yaml> <tab> <seed>
#   eval  <tab> <run_name>    <tab> <optional_eval_args>
# Invokes `.venv/bin/energen` directly so 150 concurrent tasks never contend on `.venv` locks or spawn Rust threads.
#SBATCH --job-name=energen-arr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=1-00:00:00
#SBATCH --output=experiments/slurm-%A_%a.out

set -euo pipefail
MANIFEST="${1:?usage: sbatch --array=0-N%150 slurm_array_task.sh <manifest.tsv>}"

LINE_NUM=$((SLURM_ARRAY_TASK_ID + 1))
LINE=$(sed -n "${LINE_NUM}p" "$MANIFEST")
if [ -z "$LINE" ]; then
  echo "No entry at line $LINE_NUM in $MANIFEST"
  exit 1
fi

IFS=$'\t' read -r KIND TARGET ARG3 <<<"$LINE"
echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
echo "task=${SLURM_ARRAY_TASK_ID} kind=${KIND} target=${TARGET} arg=${ARG3:-}"

case "$KIND" in
  train)
    .venv/bin/energen train --config "$TARGET" --device cuda --seed "$ARG3"
    ;;
  clip)
    .venv/bin/energen clip --config "$TARGET" --device cuda --seed "$ARG3"
    ;;
  eval)
    # shellcheck disable=SC2086
    .venv/bin/energen eval --run "$TARGET" --device cuda ${ARG3:-}
    ;;
  *)
    echo "Unknown task kind: $KIND"
    exit 1
    ;;
esac
