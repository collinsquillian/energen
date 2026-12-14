#!/bin/bash
# Arm automatic checkpoint-resume continuation jobs for any currently running training jobs
# so jobs that exceed the partition's max walltime (e.g. 48h) seamlessly continue to completion.
#
# How it works:
#   For each currently running training job <JID>, queues a backup `slurm_job.sh <config> <seed>`
#   with `--dependency=afternotok:<JID> --kill-on-invalid-dep=yes`:
#     - If <JID> finishes inside 48h (COMPLETED), Slurm automatically cancels the backup job (0 GPUs used).
#     - If <JID> hits the 48h walltime (TIMEOUT) or a node preemption, Slurm automatically starts the
#       backup job, which resumes cleanly from `checkpoints/last.pt` (and itself carries USR1 auto-requeue
#       if a 3rd pass is ever needed).
#
# A manual helper: nothing calls it. scripts/slurm_job.sh and scripts/slurm_array_task.sh continue on their
# own (USR1 five minutes before the limit); this is a second safety net, or for trainings submitted otherwise.
# Usage on login node (from inside energen/, or by its path from anywhere; TIME sets the backup's limit, default 2 days):
#   bash scripts/arm_continuations.sh          # arm continuations for all running trainings
#   PLAN=1 bash scripts/arm_continuations.sh   # dry-run preview
set -euo pipefail
cd "$(dirname "$0")/.."

WALL="${TIME:-2-00:00:00}"
seconds() { awk -v t="$1" 'BEGIN { d = 0; if (split(t, p, "-") == 2) { d = p[1]; t = p[2] }; split(t, h, ":"); print d * 86400 + h[1] * 3600 + h[2] * 60 + h[3] }'; }
most=$(sinfo -h -p gpu -o "%l" 2>/dev/null | head -n 1 | tr -d ' ' || true)
if [[ "$most" =~ ^([0-9]+-)?[0-9]+:[0-9]+:[0-9]+$ ]] && [ "$(seconds "$WALL")" -gt "$(seconds "$most")" ]; then
  WALL="$most"
fi

existing_names=$(squeue -h -u "$USER" -o "%j" 2>/dev/null || true)
armed=()

for jid in $(squeue -h -u "$USER" -t R -o "%i"); do
  log="experiments/slurm-${jid}.out"
  [ -f "$log" ] || continue

  cfg=""
  seed=""
  line2=$(sed -n '2p' "$log" 2>/dev/null || true)
  if [[ "$line2" == *"kind=train"* ]]; then
    cfg=$(sed -n 's/.*target=\([^ ]*\).*/\1/p' <<<"$line2")
    seed=$(sed -n 's/.*arg=\([0-9]*\).*/\1/p' <<<"$line2")
  else
    run_name=$(grep -m1 "run='" "$log" 2>/dev/null | sed -n "s/.*run='\([^']*\)'.*/\1/p" || true)
    seed=$(grep -m1 "seed=" "$log" 2>/dev/null | sed -n "s/.*seed=\([0-9]*\).*/\1/p" || true)
    [ -n "$run_name" ] && [ -f "configs/${run_name}.yaml" ] && cfg="configs/${run_name}.yaml"
  fi
  [ -n "$cfg" ] && [ -n "$seed" ] || continue

  stem=$(basename "$cfg" .yaml)
  cname="${stem}-s${seed}-cont"
  if grep -qx "$cname" <<<"$existing_names"; then
    echo "already armed: $jid -> $cname ($cfg seed=$seed)"
    continue
  fi

  left=$(grep -o "left .*" "$log" 2>/dev/null | tail -n 1 || echo "left ?")
  if [ -n "${PLAN:-}" ]; then
    echo "[PLAN] would arm $cname after timeout/failure of $jid ($cfg seed=$seed, $left, walltime=$WALL)"
    continue
  fi

  cid=$(sbatch --parsable \
    --job-name="$cname" \
    --time="$WALL" \
    --dependency="afternotok:${jid}" \
    --kill-on-invalid-dep=yes \
    --export="ALL,ENERGEN_RESTART=1,ENERGEN_WALLTIME=${WALL}" \
    scripts/slurm_job.sh "$cfg" "$seed")
  cid="${cid%%;*}"
  armed+=("$cid")
  echo "armed: $jid ($left) -> backup job $cid ($cname, starts automatically ONLY if $jid hits walltime/fails)"
done

# If an energen-report job is waiting in the queue and we armed new continuations, include them in its afterany list
if [ -z "${PLAN:-}" ] && [ ${#armed[@]} -gt 0 ]; then
  rep_id=$(squeue -h -u "$USER" -t PD -n "energen-report" -o "%i" 2>/dev/null | head -n 1 || true)
  if [ -n "$rep_id" ]; then
    curr_dep=$(scontrol show job "$rep_id" | tr ' ' '\n' | sed -n 's/^Dependency=//p' | head -n 1)
    # Strip (unfulfilled) annotations from current Dependency string and append afterany for new backup jobs
    clean_dep=$(sed 's/([^)]*)//g' <<<"$curr_dep")
    add_dep="afterany:$(IFS=:; echo "${armed[*]}")"
    new_dep="${clean_dep:+${clean_dep},}${add_dep}"
    scontrol update JobId="$rep_id" Dependency="$new_dep" 2>/dev/null || true
    echo "updated report job $rep_id to also wait for backup continuations."
  fi
fi
