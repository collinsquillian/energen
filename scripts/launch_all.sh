#!/bin/bash
# Every run of the paper on MNIST, FashionMNIST, KMNIST and CIFAR-10, and the runs on objects
# under 3D rotation (ModelNet10, scripts/rot3d_runs.sh and, ten times as long, scripts/rot3d_long_runs.sh),
# from one command, on the login node, inside a clone of this repo:
#   bash scripts/launch_all.sh              # seeds 0 1 2
#   bash scripts/launch_all.sh 0 1 2 3 4    # other seeds
#   bash scripts/launch_all.sh --3d         # only the runs on objects under 3D rotation (both lists); seeds may follow
#   NO_CHECK=1 bash scripts/launch_all.sh   # without the short check
#   TIME=1-00:00:00 bash scripts/launch_all.sh --3d    # another time limit for the long 3D runs (see rot3d_long_runs.sh)
#
# 1. Installs the environment (uv sync) and downloads the datasets with ebm/fetch.py, which
#    needs only the standard library: torch is never loaded here. The meshes of ModelNet10
#    become clouds of surface points in a job of their own (scripts/slurm_rot3d_data.sh),
#    once; what needs them waits for it.
# 2. Submits one short pass through everything per list of runs (scripts/slurm_test.sh,
#    about half an hour on one GPU each, all at once), for the lists that have something
#    left to train.
# 3. Submits the full runs of every list (scripts/submit_paper.sh with
#    scripts/{paper,fashion,kmnist,cifar,rot3d,rot3d_long}_runs.sh). Their trainings start once every short
#    pass has succeeded; if one fails, Slurm cancels everything that waits for it.
#    A run that already exists with exactly its config and trained to the end is not submitted
#    again; one with another config is moved to experiments/superseded/ first (see submit_paper.sh).
#   PLAN=1 bash scripts/launch_all.sh       # only print what would be submitted and moved
#
# Logs: experiments/slurm-<jobid>.out. Reports: MNIST into results/ and writing/report/,
# the others into results/fashion/, results/kmnist/, results/cifar/, results/rot3d/ and results/rot3d_long/.
set -euo pipefail
cd "$(dirname "$0")/.."                 # energen/, wherever this is called from
export PATH="$HOME/.local/bin:$PATH"    # uv
LISTS=(paper fashion kmnist cifar rot3d rot3d_long)
DATASETS=(mnist fashion_mnist kmnist cifar10 modelnet10)
seeds=()
for arg in "$@"; do
  case "$arg" in
    --3d) LISTS=(rot3d rot3d_long); DATASETS=(modelnet10) ;;
    -*) echo "unknown option $arg (known: --3d)"; exit 1 ;;
    *) seeds+=("$arg") ;;
  esac
done
set -- ${seeds[@]+"${seeds[@]}"}        # what is left are the seeds

if ! command -v uv >/dev/null; then
  echo "uv is not installed; install it with"
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi
command -v sbatch >/dev/null || { echo "sbatch not found: run this on the cluster's login node"; exit 1; }

echo "== environment"
uv sync

if [ -n "${PLAN:-}" ]; then
  for f in "${LISTS[@]}"; do echo "== plan: $f"; RUNS_FILE="scripts/${f}_runs.sh" bash scripts/submit_paper.sh "$@"; done
  exit 0
fi

echo "== data"
# -I: Python sees neither this folder nor the package, only the standard library
uv run --no-sync python -I ebm/fetch.py --root ./data "${DATASETS[@]}"

mkdir -p experiments                    # Slurm does not create the log folder
todo=() left=0 left3d=0                 # trainings still to submit, per list and over all lists
for f in "${LISTS[@]}"; do
  n=$(PLAN=1 RUNS_FILE="scripts/${f}_runs.sh" bash scripts/submit_paper.sh "$@" | sed -n 's/^trainings: \([0-9]*\) .*/\1/p')
  todo+=("$n")
  left=$((left + n))
  case "$f" in rot3d*) left3d=$((left3d + n)) ;; esac
done
echo "== $left trainings to submit"

clouds=""                               # the job that makes the clouds of ModelNet10, if they are missing and needed
if [ "$left3d" -gt 0 ] && [ ! -f data/ModelNet10/cloud.json ]; then
  clouds=$(squeue -h -u "$USER" -n energen-rot3d-data -o "%i" 2>/dev/null | head -n 1)
  if [ -z "$clouds" ]; then
    clouds=$(sbatch --parsable scripts/slurm_rot3d_data.sh)
    clouds="${clouds%%;*}"
  fi
  echo "== clouds of ModelNet10: job $clouds"
fi

checks=()
if [ -z "${NO_CHECK:-}" ]; then
  for i in "${!LISTS[@]}"; do
    f="${LISTS[$i]}"
    [ "${todo[$i]}" -gt 0 ] || continue
    [ ${#checks[@]} -gt 0 ] || echo "== short check, one job per list with something left to train"
    needs=()
    if [[ "$f" == rot3d* ]] && [ -n "$clouds" ]; then needs=(--dependency="afterok:$clouds" --kill-on-invalid-dep=yes); fi
    id=$(sbatch --parsable ${needs[@]+"${needs[@]}"} --job-name="energen-test-$f" --export=ALL,RUNS_FILE="scripts/${f}_runs.sh" scripts/slurm_test.sh)
    checks+=("${id%%;*}")
    echo "$f: ${id%%;*}"
  done
fi
after=$(IFS=:; echo "${checks[*]-}")

for f in "${LISTS[@]}"; do
  echo "== full runs: $f"
  first="$after"                        # what the trainings of this list wait for
  if [[ "$f" == rot3d* ]] && [ -n "$clouds" ]; then first="${after:+$after:}$clouds"; fi
  RUNS_FILE="scripts/${f}_runs.sh" AFTER="$first" bash scripts/submit_paper.sh "$@"
done

echo
if [ -n "$after" ]; then
  echo "The full runs wait for the short checks ($after); if one fails, they are cancelled."
fi
echo "Watch: squeue -u \$USER     Logs: experiments/slurm-<jobid>.out"
