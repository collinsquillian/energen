#!/bin/bash
# The runs of the paper at full length: every configuration of scripts/paper_runs.sh,
# three seeds each, their test evaluations, and one report into results/ and
# writing/report/{tables,figures}/. On the login node, from inside energen/, after
# `uv sync` and `uv run energen data --config configs/linear_supervised.yaml`:
#   sbatch scripts/slurm_test.sh              # first: a short pass through all of it, one job
#   bash scripts/submit_paper.sh              # seeds 0 1 2
#   bash scripts/submit_paper.sh 0 1 2 3 4    # other seeds
#   RUNS_FILE=scripts/fashion_runs.sh bash scripts/submit_paper.sh    # another list of runs
#   for f in paper fashion kmnist cifar; do RUNS_FILE=scripts/${f}_runs.sh bash scripts/submit_paper.sh; done
#                                             # MNIST, FashionMNIST, KMNIST and CIFAR-10, each with its own report
#   AFTER=<jobid>[:<jobid>...] bash scripts/submit_paper.sh   # trainings wait for these jobs to succeed
#   TIME=2-00:00:00 bash scripts/submit_paper.sh              # time limit of a training (a list may set it:
#                                             # scripts/rot3d_long_runs.sh); held to what the partition allows
#   EVAL_TIME=08:00:00 bash scripts/submit_paper.sh           # time limit of an evaluation (scripts/stl10_runs.sh sets it)
# Lists: scripts/{paper,fashion,kmnist,cifar,stl10,rot3d,rot3d_long,vol3d,sim3d}_runs.sh. scripts/launch_all.sh
# no longer calls this script: it launches its own lists (scripts/paper_suite.py) as job arrays; see scripts/README.md.
# Every run is kept in experiments/<group>/<name>/seed<k>/, its group set in its config: the dataset
# (mnist, fashion, kmnist, cifar, stl10, rot3d) and the kind (models, baselines, reach, beyond; for
# rot3d also long, vol3d, sim3d), so a group downloads on its own. A run still kept straight under experiments/ (from before groups) is moved
# into its group here, as soon as no job of the run or of the report is queued.
# For every configuration and seed it first looks in experiments/ (ebm/existing.py, no torch):
#   done     the run exists with exactly this config and trained to the end: not submitted again
#   resume   it exists with this config but stopped early: submitted, it resumes from its checkpoint
#   differs  it exists with another config: moved to experiments/superseded/<time>/<group>/<name>/, then submitted
#   new      submitted
# A training or evaluation already queued or running under the same job name is not submitted
# twice; what comes after waits for it. An evaluation is submitted when a training of its run is,
# or when a seed folder lacks its records. The report is always submitted, after the evaluations
# and the trainings (a list may have no evaluations: scripts/rot3d_runs.sh, scripts/rot3d_long_runs.sh).
#   PLAN=1 bash scripts/submit_paper.sh       # only print what would be submitted and moved
# All of it from scratch: 84 training jobs, 48 evaluation jobs that each wait for the trainings
# of their run, and 1 report job that waits for the evaluations. If a job fails, Slurm
# cancels the jobs that wait for it.
#
# A training that was cancelled or ran out of time resumes from its last checkpoint
# when it is submitted again; what was cancelled with it is then run by hand:
#   sbatch scripts/slurm_job.sh configs/annealed_supervised.yaml 1
#   sbatch scripts/slurm_eval.sh annealed_supervised [--starts 4 --pick sum]
#   source scripts/paper_runs.sh && sbatch scripts/slurm_report.sh --runs "${RUNS[@]}" "${REPORT[@]}"
#
# The report reads only the records of the runs. To build it on another machine, copy them group
# by group without the checkpoints and run the same `energen report` there:
#   rsync -aR --exclude checkpoints <cluster>:<path>/energen/./experiments/mnist/models .
#   rsync -aR --exclude checkpoints <cluster>:<path>/energen/./experiments/{mnist,fashion,kmnist,cifar} .
set -euo pipefail
source "${RUNS_FILE:-scripts/paper_runs.sh}"
if [ $# -gt 0 ]; then SEEDS=("$@"); else SEEDS=(0 1 2); fi

export PATH="$HOME/.local/bin:$PATH"    # uv
mkdir -p experiments                    # Slurm does not create the log folder
plan="${PLAN:-}"
stamp=$(date +%Y%m%d-%H%M%S)

existing() { uv run --no-sync python -m ebm.existing "$@"; }
submit() {                              # sbatch, or in a plan a made-up id
  if [ -n "$plan" ]; then echo "planned"; return; fi
  local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"
}
queued=$(squeue -h -u "$USER" -o "%i %j" 2>/dev/null || true)   # "<jobid> <name>" of jobs waiting or running
in_queue() { awk -v n="$1" '$2 == n {print $1; exit}' <<<"$queued"; }

first=()                                # what the trainings wait for, if anything
if [ -n "${AFTER:-}" ]; then first=(--dependency="afterok:$AFTER" --kill-on-invalid-dep=yes); fi
waits() { [ $# -gt 0 ] && echo "--dependency=afterok:$(IFS=:; echo "$*") --kill-on-invalid-dep=yes"; true; }

# A longer time limit for the trainings, if the list or the caller asks for one ([days-]hours:minutes:seconds).
# More than the partition allows would be refused, so it is held to that; such a training stops at the limit
# and resumes from its last checkpoint when this is launched again.
seconds() { awk -v t="$1" 'BEGIN { d = 0; if (split(t, p, "-") == 2) { d = p[1]; t = p[2] }; split(t, h, ":"); print d * 86400 + h[1] * 3600 + h[2] * 60 + h[3] }'; }
long=()
if [ -n "${TIME:-}" ]; then
  [[ "$TIME" =~ ^([0-9]+-)?[0-9]+:[0-9]+:[0-9]+$ ]] || { echo "TIME must be [days-]hours:minutes:seconds, got $TIME"; exit 1; }
  most=$(sinfo -h -p gpu -o "%l" 2>/dev/null | head -n 1 | tr -d ' ' || true)
  if [[ "$most" =~ ^([0-9]+-)?[0-9]+:[0-9]+:[0-9]+$ ]] && [ "$(seconds "$TIME")" -gt "$(seconds "$most")" ]; then
    echo "time limit: $TIME asked, the partition allows $most; a training that runs out of time resumes when this is launched again"
    TIME="$most"
  fi
  long=(--time="$TIME")
fi

evals=() trains=()
trained=0 kept=0 moved=0
report_job="report-$(basename "${RUNS_FILE:-paper_runs.sh}" .sh)"
for name in "${RUNS[@]}"; do
  ids=() notes=()
  # a run kept straight under experiments/ (from before groups) moves into its group, once nothing reads or writes it
  if ! awk -v n="$name-" -v r="$report_job" 'index($2, n) == 1 || $2 == r {f = 1} END {exit !f}' <<<"$queued"; then
    while read -r line; do [ -n "$line" ] && notes+=("$line"); done < <(existing regroup ${plan:+--plan} "configs/$name.yaml")
  fi
  for seed in "${SEEDS[@]}"; do
    job="$name-s$seed"
    if id=$(in_queue "$job") && [ -n "$id" ]; then ids+=("$id"); notes+=("s$seed queued $id"); continue; fi
    state=$(existing train "configs/$name.yaml" "$seed")
    case "$state" in
      done) kept=$((kept + 1)); notes+=("s$seed done"); continue ;;
      differs)
        from=$(existing dir "configs/$name.yaml" "$seed")
        to="experiments/superseded/$stamp/$(dirname "${from#experiments/}")"
        if [ -z "$plan" ]; then mkdir -p "$to" && mv "$from" "$to/"; fi
        moved=$((moved + 1)); notes+=("s$seed had another config, ${plan:+would be }moved to $to") ;;
    esac
    ids+=("$(submit ${first[@]+"${first[@]}"} ${long[@]+"${long[@]}"} --job-name="$job" scripts/slurm_job.sh "configs/$name.yaml" "$seed")")
    trained=$((trained + 1)); notes+=("s$seed $state: ${ids[${#ids[@]}-1]}")
  done
  trains+=(${ids[@]+"${ids[@]}"})
  mine=()
  for line in ${EVALS[@]+"${EVALS[@]}"}; do
    [ "${line%%|*}" = "$name" ] || continue
    args="${line#*|}"
    job="$name-eval$(tr -d ' -' <<<"$args")"
    if id=$(in_queue "$job") && [ -n "$id" ]; then mine+=("$id"); notes+=("eval $args queued $id"); continue; fi
    # shellcheck disable=SC2086  # the arguments of energen eval are split on purpose
    if [ ${#ids[@]} -eq 0 ] && [ "$(existing eval "configs/$name.yaml" "${SEEDS[@]}" -- $args)" = done ]; then
      notes+=("eval ${args:-default} done"); continue
    fi
    # shellcheck disable=SC2086
    mine+=("$(submit $(waits ${ids[@]+"${ids[@]}"}) ${EVAL_TIME:+--time="$EVAL_TIME"} --job-name="$job" scripts/slurm_eval.sh "$name" $args)")
    notes+=("eval ${args:-default}: ${mine[${#mine[@]}-1]}")
  done
  evals+=(${mine[@]+"${mine[@]}"})
  echo "$name:  $(printf '%s;  ' "${notes[@]}")"
done
# shellcheck disable=SC2046
last=$(submit $(waits ${evals[@]+"${evals[@]}"} ${trains[@]+"${trains[@]}"}) --job-name="$report_job" \
       scripts/slurm_report.sh --runs "${RUNS[@]}" "${REPORT[@]}")

echo "trainings: $trained ${plan:+to be }submitted, $kept already done, $moved ${plan:+to be }moved aside (other config)"
if [ ${#long[@]} -gt 0 ]; then echo "time limit of a training: $TIME"; fi
echo "report:   $last (starts when every training and evaluation has succeeded)"
echo "logs:     experiments/slurm-<jobid>.out"
echo "results:  ${REPORT[*]}"
