#!/bin/bash
# Train one seed of one config on a single GPU node, with automatic checkpoint continuation
# if the job approaches Slurm's partition walltime limit (e.g. 48h). From inside energen/, after
# `uv sync` (it runs .venv/bin/energen directly) and with the dataset downloaded:
#   sbatch scripts/slurm_job.sh configs/annealed_supervised.yaml 1          # seed 1; without a seed, seed 0
#   sbatch --time=3-00:00:00 scripts/slurm_job.sh configs/sim3d_vol_extrap_128_long.yaml 2
# Submitted by scripts/submit_paper.sh and scripts/submit.sh, by scripts/arm_continuations.sh, and as a
# continuation by scripts/slurm_array_task.sh and by itself. A finished run exits at once; a stopped one
# resumes from its last checkpoint. Five minutes before its limit (USR1) it stops the training and requeues
# itself (scontrol), or else submits a continuation job; MAX_RESTARTS (3) counts only the latter
# (ENERGEN_RESTART is raised for a submitted continuation, not for a requeue).
#SBATCH --job-name=energen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=experiments/slurm-%j.out

set -euo pipefail
CONFIG="${1:?usage: sbatch slurm_job.sh <config.yaml> [seed]}"
SEED="${2:-0}"
MAX_RESTARTS="${MAX_RESTARTS:-3}"
RESTART="${ENERGEN_RESTART:-0}"

export PATH="$HOME/.local/bin:$PATH"
PY=".venv/bin/python"
ENERGEN=".venv/bin/energen"

# Idempotency guard: if a previous pass already finished this seed, exit cleanly in <0.5s.
STATE=$("$PY" -m ebm.existing train "$CONFIG" "$SEED")
if [ "$STATE" = "done" ]; then
  echo "already done: $CONFIG seed=$SEED"
  exit 0
fi

echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true) restart=${RESTART}/${MAX_RESTARTS} state=${STATE}"

CHILD=""
requeue_or_resubmit() {
  echo "$(date +%H:%M:%S) caught pre-timeout signal USR1: stopping training cleanly to resume from last checkpoint..."
  if [ -n "$CHILD" ] && kill -0 "$CHILD" 2>/dev/null; then
    kill -TERM "$CHILD" 2>/dev/null || true
    wait "$CHILD" 2>/dev/null || true
  fi
  NEW_STATE=$("$PY" -m ebm.existing train "$CONFIG" "$SEED")
  if [ "$NEW_STATE" = "done" ]; then
    echo "training completed just before walltime."
    exit 0
  fi
  if [ "$NEW_STATE" != "resume" ]; then
    echo "no checkpoint written yet (state=$NEW_STATE); not auto-restarting."
    exit 1
  fi
  if [ "$RESTART" -ge "$MAX_RESTARTS" ]; then
    echo "reached MAX_RESTARTS=$MAX_RESTARTS for $CONFIG seed=$SEED; stopping."
    exit 1
  fi
  NEXT=$((RESTART + 1))
  if command -v scontrol >/dev/null 2>&1 && scontrol requeue "$SLURM_JOB_ID" 2>/dev/null; then
    echo "requeued job $SLURM_JOB_ID via scontrol (pass $NEXT)."
    exit 0
  fi
  if command -v sbatch >/dev/null 2>&1; then
    WALL="${ENERGEN_WALLTIME:-2-00:00:00}"
    MOST=$(sinfo -h -p gpu -o "%l" 2>/dev/null | head -n 1 | tr -d ' ' || true)
    [ -n "$MOST" ] && [[ "$MOST" =~ ^([0-9]+-)?[0-9]+:[0-9]+:[0-9]+$ ]] && WALL="$MOST"
    JNAME="${SLURM_JOB_NAME:-energen}"
    NEW_ID=$(sbatch --parsable --job-name="$JNAME" --time="$WALL" \
      --export="ALL,ENERGEN_RESTART=${NEXT},ENERGEN_WALLTIME=${WALL}" \
      scripts/slurm_job.sh "$CONFIG" "$SEED")
    echo "submitted continuation job ${NEW_ID%%;*} (pass $NEXT, walltime $WALL)."
    exit 0
  fi
  echo "neither scontrol requeue nor sbatch available on compute node; exiting for afternotok/afterany continuation."
  exit 75
}

trap requeue_or_resubmit USR1

"$ENERGEN" train --config "$CONFIG" --device cuda --seed "$SEED" &
CHILD=$!
wait "$CHILD"
