#!/bin/bash
# A sweep of the loss weights: one weight at a time moves away from its value in the config,
# everything else stays as the config has it. One script, three uses, from inside energen/ on
# the login node (uv sync run, the datasets downloaded, as for scripts/submit_paper.sh):
#   PLAN=1 bash scripts/slurm_sweep.sh        # print every run of the sweep, submit nothing
#   bash scripts/slurm_sweep.sh               # submit: one array job (a task per run), then a report per set
#   bash scripts/slurm_sweep.sh --3d          # the sweep on objects under 3D rotation instead (as launch_all.sh --3d)
#   SETS="mnist cifar" SEEDS="0 1 2" bash scripts/slurm_sweep.sh     # some sets, more seeds
#   MAX=8 bash scripts/slurm_sweep.sh         # at most 8 tasks of the array at a time
# Which weights and which values is the list SWEEP below ("<config>|<field>|<values>"); a config
# named there is run on every image set of SETS (configs/<config>_<set>.yaml). The runs on objects
# under 3D rotation are a sweep of their own, the list SWEEP_3D on the set rot3d: only with --3d.
# Defaults: the four image sets, seed 0.
#
# A run is `energen train --config configs/<config>.yaml --set <field>=<value>` under the name
# <config>_<field><value> (annealed_supervised_cifar_classify0_1), kept in
# experiments/sweeps/<set>/<name>/seed<k>/ with the value in its config.yaml. Submitted again, a
# run that stopped early resumes from its checkpoint.
#
# Nothing is evaluated on the test split: a weight is chosen on validation. Every run writes its
# validation records as it trains; the report of a set (results/sweeps/<set>/) lists them next to
# the run of the config itself, which is the value in between (experiments/<set>/...; left out
# if it is not there). The report starts when the array has ended, whatever became of its tasks,
# and lists the runs that have validation records.
#
# The plain CNN baselines of the image sets have no weight to sweep (one loss; the pose head of
# the matched CNN is added with weight 1 in ebm/cnn.py).
#SBATCH --job-name=energen-sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --time=08:00:00
#SBATCH --output=experiments/slurm-%A_%a.out
set -euo pipefail

# "<config>|<field>|<values>": the config's own value is not repeated (1 everywhere, 10 for rot3d.match)
SWEEP=(
  "linear_supervised|loss.land|0.1 10 100"          # the class loss against the three losses that draw and turn
  "linear_supervised|loss.auto|0.1 10"
  "linear_supervised|loss.trans|0.1 10"
  "linear_less_supervised|loss.auto|0.1 10"         # no class loss in this regime
  "linear_less_supervised|loss.trans|0.1 10"
  "annealed_supervised|annealed.classify|0.1 10"    # against the slope loss, which has weight 1
  "annealed_supervised|annealed.contrast|0.1 10"
  "annealed_less_supervised|annealed.classify|0.1 10"
  "annealed_less_supervised|annealed.contrast|0.1 10"
)
SWEEP_3D=(                                          # the runs at 32 pixels
  "rot3d_latent|rot3d.pairs|0.1 10"
  "rot3d_latent|rot3d.match|1 100"
  "rot3d_latent_distill|rot3d.distill|0.1 10"
  "rot3d_cnn_pairs|rot3d.contrast|0.1 10"
  "rot3d_cnn_pairs|rot3d.regress|0.1 10"
  "rot3d_cnn_pairs_distill|rot3d.distill|0.1 10"
)
for arg in "$@"; do
  case "$arg" in
    --3d) SETS=rot3d ;;
    *) echo "unknown option $arg (known: --3d)"; exit 1 ;;
  esac
done
export SETS="${SETS:-mnist fashion kmnist cifar}"           # exported: the jobs submitted below build the same list
export SEEDS="${SEEDS:-0}"

export PATH="$HOME/.local/bin:$PATH"    # uv

# every run of the sweep, one line each: "<set>|<config>|<field>|<value>|<seed>|<name>"
tasks() {
  local set line config field value seed
  for set in $SETS; do
    case "$set" in
      rot3d) for line in "${SWEEP_3D[@]}"; do echo "$set|$line"; done ;;
      mnist) for line in "${SWEEP[@]}"; do echo "$set|$line"; done ;;
      fashion|kmnist|cifar) for line in "${SWEEP[@]}"; do echo "$set|${line%%|*}_$set|${line#*|}"; done ;;
      *) echo "unknown set $set: mnist, fashion, kmnist, cifar or rot3d" >&2; return 1 ;;
    esac
  done | while IFS='|' read -r set config field values; do
    [ -f "configs/$config.yaml" ] || { echo "no configs/$config.yaml" >&2; exit 1; }
    for value in $values; do
      for seed in $SEEDS; do
        echo "$set|$config|$field|$value|$seed|${config}_${field##*.}${value//./_}"
      done
    done
  done
}

# whether a run has validation records, in a group of one or two folders under experiments/
validated() {
  { ls -d experiments/*/"$1"/seed*/eval_val.csv experiments/*/*/"$1"/seed*/eval_val.csv 2>/dev/null || true; } \
    | grep -v "^experiments/superseded/" | grep -q .
}

# --- one set's report (a job submitted below) --------------------------------------------
if [ -n "${REPORT_SET:-}" ]; then
  runs=()
  while read -r name; do                # the configs themselves first, then their sweep; only what has records
    if validated "$name"; then
      runs+=("$name")
    else
      echo "not in the report (no validation records): $name"
    fi
  done < <(tasks | awk -F'|' -v s="$REPORT_SET" '$1 == s && !seen[$2]++ {print $2}'; tasks | awk -F'|' -v s="$REPORT_SET" '$1 == s && !seen[$6]++ {print $6}')
  [ ${#runs[@]} -gt 0 ] || { echo "no run of $REPORT_SET has validation records"; exit 1; }
  uv run energen report --runs "${runs[@]}" --split val --results "results/sweeps/$REPORT_SET"
  exit
fi

# --- one run (a task of the array) -------------------------------------------------------
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  line=$(tasks | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
  [ -n "$line" ] || { echo "the sweep has no task $SLURM_ARRAY_TASK_ID"; exit 1; }
  IFS='|' read -r set config field value seed name <<<"$line"
  echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
  echo "sweep: $config with $field = $value, seed $seed -> experiments/sweeps/$set/$name"
  uv run energen train --config "configs/$config.yaml" --device cuda --seed "$seed" --name "$name" \
         --set "$field=$value" --set "group=sweeps/$set"
  exit
fi

# --- the login node: the plan, then the array and the reports ----------------------------
list=$(tasks)
n=$(wc -l <<<"$list" | tr -d ' ')
awk -F'|' '{printf "%4d  %-8s %-34s %-18s = %-5s seed %s\n", NR - 1, $1, $2, $3, $4, $5}' <<<"$list"
echo "== $n runs:$(awk -F'|' '{c[$1]++} END {for (s in c) printf "  %s %d", s, c[s]}' <<<"$list")"
if [ -n "${PLAN:-}" ]; then exit; fi

mkdir -p experiments                    # Slurm does not create the log folder
array=$(sbatch --parsable --array="0-$((n - 1))${MAX:+%$MAX}" "$0")
array="${array%%;*}"
echo "array:    $array ($n tasks; logs experiments/slurm-${array}_<task>.out)"
for set in $SETS; do
  id=$(REPORT_SET="$set" sbatch --parsable --job-name="sweep-report-$set" --time=00:30:00 \
              --output=experiments/slurm-%j.out --dependency="afterany:$array" "$0")
  echo "report:   ${id%%;*} -> results/sweeps/$set (validation; starts when the array has ended)"
done
