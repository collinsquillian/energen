#!/bin/bash
# Train one config and, once every training job has succeeded, evaluate on the test
# split and build the report. Run on the login node, from inside energen/:
#   bash scripts/submit.sh configs/linear_supervised.yaml           # the seed in the config
#   bash scripts/submit.sh configs/annealed_supervised.yaml 0 1 2   # one training job per seed
# The evaluation and the report are submitted right away and wait for the jobs before
# them. If one of those fails, Slurm cancels them. The four runs of the paper with all
# their evaluations are submitted together by scripts/submit_paper.sh.
set -euo pipefail
CONFIG="${1:?usage: bash scripts/submit.sh <config.yaml> [seed ...]}"
shift

export PATH="$HOME/.local/bin:$PATH"    # uv
mkdir -p experiments                    # Slurm does not create the log folder
NAME=$(uv run python -c 'import sys; from ebm.config import Config; print(Config.from_yaml(sys.argv[1]).name)' "$CONFIG")

submit() { local id; id=$(sbatch --parsable "$@"); echo "${id%%;*}"; }

ids=()
if [ $# -eq 0 ]; then
  ids+=("$(submit scripts/slurm_job.sh "$CONFIG")")
else
  for seed in "$@"; do
    ids+=("$(submit scripts/slurm_job.sh "$CONFIG" "$seed")")
  done
fi
after=$(IFS=:; echo "${ids[*]}")
test=$(submit --dependency="afterok:$after" --kill-on-invalid-dep=yes scripts/slurm_eval.sh "$NAME")
last=$(submit --dependency="afterok:$test" --kill-on-invalid-dep=yes scripts/slurm_report.sh --runs "$NAME")

echo "run:            $NAME"
echo "training jobs:  ${ids[*]}"
echo "evaluation:     $test (starts when all training jobs have succeeded)"
echo "report:         $last"
echo "logs:           experiments/slurm-<jobid>.out"
echo "results:        results/figures/ and results/tables/"
