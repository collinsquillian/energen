#!/bin/bash
# Execute one task of a `%150`-throttled Slurm job array from a manifest TSV file,
# with automatic checkpoint continuation on pre-timeout signal (USR1 5 min before walltime).
# Each line (1-indexed by SLURM_ARRAY_TASK_ID + 1) has tab-separated fields:
#   train <tab> <config.yaml> <tab> <seed>
#   clip  <tab> <config.yaml> <tab> <seed>
#   eval  <tab> <run_name>    <tab> <optional_eval_args>
#SBATCH --job-name=energen-arr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=experiments/slurm-%A_%a.out

set -euo pipefail
MANIFEST="${1:?usage: sbatch --array=0-N%150 slurm_array_task.sh <manifest.tsv>}"
MAX_RESTARTS="${MAX_RESTARTS:-3}"
RESTART="${ENERGEN_RESTART:-0}"
PY=".venv/bin/python"
ENERGEN=".venv/bin/energen"

LINE_NUM=$((SLURM_ARRAY_TASK_ID + 1))
LINE=$(sed -n "${LINE_NUM}p" "$MANIFEST")
if [ -z "$LINE" ]; then
  echo "No entry at line $LINE_NUM in $MANIFEST"
  exit 1
fi

IFS=$'\t' read -r KIND TARGET ARG3 <<<"$LINE"

# Skip immediately if a prior pass already completed this task
if [ "$KIND" = "train" ] || [ "$KIND" = "clip" ]; then
  if [ "$("$PY" -m ebm.existing train "$TARGET" "$ARG3")" = "done" ]; then
    echo "task=${SLURM_ARRAY_TASK_ID} already done: $KIND $TARGET seed=$ARG3"
    exit 0
  fi
fi

echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
echo "task=${SLURM_ARRAY_TASK_ID} kind=${KIND} target=${TARGET} arg=${ARG3:-} restart=${RESTART}/${MAX_RESTARTS}"

CHILD=""
if [ "$KIND" = "train" ]; then
  on_pre_timeout() {
    echo "$(date +%H:%M:%S) task=${SLURM_ARRAY_TASK_ID} caught USR1 before walltime: stopping cleanly to resume from checkpoint..."
    if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
      kill -TERM "$CHILD" 2>/dev/null || true
      wait "$CHILD" 2>/dev/null || true
    fi
    NEW_STATE=$("$PY" -m ebm.existing train "$TARGET" "$ARG3")
    [ "$NEW_STATE" = "done" ] && exit 0
    if [ "$NEW_STATE" != "resume" ] || [ "$RESTART" -ge "$MAX_RESTARTS" ]; then
      echo "cannot auto-continue (state=$NEW_STATE, restart=$RESTART/$MAX_RESTARTS)."
      exit 1
    fi
    TASK_JID="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    if command -v scontrol >/dev/null 2>&1 && scontrol requeue "$TASK_JID" 2>/dev/null; then
      echo "requeued array task $TASK_JID via scontrol."
      exit 0
    fi
    if command -v sbatch >/dev/null 2>&1; then
      WALL="${ENERGEN_WALLTIME:-2-00:00:00}"
      MOST=$(sinfo -h -p gpu -o "%l" 2>/dev/null | head -n 1 | tr -d ' ' || true)
      [ -n "$MOST" ] && [[ "$MOST" =~ ^([0-9]+-)?[0-9]+:[0-9]+:[0-9]+$ ]] && WALL="$MOST"
      STEM=$(basename "$TARGET" .yaml)
      CONT_NAME="${STEM}-s${ARG3}-cont"
      if ! squeue -h -u "${USER:-}" -n "$CONT_NAME" 2>/dev/null | grep -q .; then
        NEW_ID=$(sbatch --parsable --job-name="$CONT_NAME" --time="$WALL" \
          --export="ALL,ENERGEN_RESTART=$((RESTART + 1)),ENERGEN_WALLTIME=${WALL}" \
          scripts/slurm_job.sh "$TARGET" "$ARG3")
        echo "submitted continuation job ${NEW_ID%%;*} ($CONT_NAME)."
      fi
      exit 0
    fi
    exit 75
  }
  trap on_pre_timeout USR1
fi

case "$KIND" in
  train)
    "$ENERGEN" train --config "$TARGET" --device cuda --seed "$ARG3" &
    CHILD=$!
    wait "$CHILD"
    ;;
  clip)
    "$ENERGEN" clip --config "$TARGET" --device cuda --seed "$ARG3"
    ;;
  eval)
    # shellcheck disable=SC2086
    "$ENERGEN" eval --run "$TARGET" --device cuda ${ARG3:-}
    ;;
  *)
    echo "Unknown task kind: $KIND"
    exit 1
    ;;
esac
