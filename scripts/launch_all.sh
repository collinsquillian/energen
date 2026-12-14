#!/bin/bash
# Launcher of the paper suite as Slurm job arrays (at most MAX_PARALLEL=150 GPU jobs at once).
# The runs are the lists in scripts/paper_suite.py, not the scripts/*_runs.sh lists of submit_paper.sh:
#   mnist, fashion, kmnist, cifar: the linear model, the annealed model and their CNN baselines; on MNIST 8 of the
#     17 points of the reach and share curves and their two matched CNNs; on CIFAR-10 the annealed runs and their
#     CNNs with the residual network only (*_resnet_cifar) and linear_supervised_land100_cifar
#   stl10:  the annealed runs with the residual network and two of them with the plain one, at 32, 64, 96 px
#           (18 of the 33 runs of scripts/stl10_runs.sh; no linear runs)
#   sim3d:  the Sim(3) runs at 128 px (3D tilt + zoom + shift; scripts/sim3d_runs.sh) and four CLIP jobs
# Not launched here: rot3d, rot3d_long and vol3d (RUNS_FILE=scripts/<list>_runs.sh bash scripts/submit_paper.sh),
# and the VLM configs (`energen vlm`, from the Mac). See scripts/README.md.
#
# Usage on cluster login node (inside energen/):
#   bash scripts/launch_all.sh              # keep what exists (the default): skip finished runs, resume stopped ones;
#                                           #   a run with another config is moved to experiments/superseded/<time>/
#   bash scripts/launch_all.sh --clean      # CLEAN SLATE: deletes ALL of experiments/ and results/, also runs it does
#                                           #   not launch (rot3d, vol3d, sweeps, superseded), then runs everything
#   PLAN=1 bash scripts/launch_all.sh       # print the task counts only; touches nothing, submits nothing
#   bash scripts/launch_all.sh --sim3d      # only the sim3d block (also --stl10, --2d = mnist fashion kmnist cifar;
#                                           #   they combine)
#   bash scripts/launch_all.sh --clip-only  # only the four CLIP jobs (never cleans)
#   bash scripts/launch_all.sh 0            # arguments that are not options are seeds (default 0 1 2)
#   --resume is accepted and is the default.
#   NO_CHECK=1 bash scripts/launch_all.sh   # skip the 1-GPU pre-flight smoke check (scripts/slurm_smoke_paper.sh)
#   TIME=... EVAL_TIME=... MAX_PARALLEL=... # time limit of a training (2 days) and of an evaluation (8 h), held to
#                                           #   the gpu partition's limit; the cap on parallel jobs (at most 150)
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

# Hard parallel GPU node limit (never allocate more than 150 nodes simultaneously)
MAX_PARALLEL="${MAX_PARALLEL:-150}"
if [ "$MAX_PARALLEL" -gt 150 ] || [ "$MAX_PARALLEL" -lt 1 ]; then
  echo "error: MAX_PARALLEL must be between 1 and 150 (got $MAX_PARALLEL)"
  exit 1
fi

TIME="${TIME:-2-00:00:00}"
EVAL_TIME="${EVAL_TIME:-08:00:00}"
CLEAN=0
BLOCKS=()
SEEDS=()

for arg in "$@"; do
  case "$arg" in
    --resume) CLEAN=0 ;;
    --clean) CLEAN=1 ;;
    --sim3d) BLOCKS+=(sim3d) ;;
    --stl10) BLOCKS+=(stl10) ;;
    --2d) BLOCKS+=(mnist fashion kmnist cifar) ;;
    --clip-only) BLOCKS+=(clip); CLEAN=0 ;;
    -*) echo "unknown option $arg (known: --clean, --resume, --sim3d, --stl10, --2d, --clip-only)"; exit 1 ;;
    *) SEEDS+=("$arg") ;;
  esac
done
# --clip-only never cleans, wherever --clean stands on the command line
for b in ${BLOCKS[@]+"${BLOCKS[@]}"}; do [ "$b" = clip ] && CLEAN=0; done
[ ${#SEEDS[@]} -gt 0 ] || SEEDS=(0 1 2)

if ! command -v uv >/dev/null; then
  echo "uv is not installed; install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi
if [ -z "${PLAN:-}" ]; then
  command -v sbatch >/dev/null || { echo "sbatch not found: run this on the cluster login node (or set PLAN=1)"; exit 1; }
fi

# Login nodes often have tight virtual-memory / thread ulimits; pin uv to 1 core and 1 package at a time.
uv_lowmem() {
  (
    ulimit -s 2048 2>/dev/null || true
    export UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1
    export RAYON_NUM_THREADS=1 TOKIO_WORKER_THREADS=1
    if command -v taskset >/dev/null 2>&1; then
      taskset -c 0 uv "$@"
    else
      uv "$@"
    fi
  )
}

echo "== [1/5] environment (MAX_PARALLEL=${MAX_PARALLEL})"
NEEDS_SLURM_ENV=0
if [ -z "${PLAN:-}" ]; then
  if ! uv_lowmem sync --group clip; then
    echo "note: login node ulimit capped --group clip; syncing core env now and delegating --group clip to a 28G Slurm prep job"
    uv_lowmem sync
    NEEDS_SLURM_ENV=1
  fi
fi

# Run Python directly from .venv on the login node so uv's Rust runtime is never spawned again here.
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

if [ -n "${PLAN:-}" ]; then
  "$PY" scripts/paper_suite.py manifest --plan $([ "$CLEAN" -eq 1 ] && echo "--clean") \
    --seeds "${SEEDS[@]}" ${BLOCKS[@]+--blocks "${BLOCKS[@]}"}
  exit 0
fi

# Safety guard before wiping old experiments/
active=$(squeue -h -u "$USER" -o "%i %j" 2>/dev/null | awk '$2 ~ /^energen/ {print $1}' || true)
if [ "$CLEAN" -eq 1 ] && [ -n "$active" ]; then
  echo "error: active energen Slurm jobs found ($active). Cancel them first or drop --clean."
  exit 1
fi

echo "== [2/5] datasets & pretrained CLIP weights (stdlib streaming, zero torch/Rust threads)"
"$PY" -I ebm/fetch.py --root ./data mnist fashion_mnist kmnist cifar10 stl10 modelnet10
"$PY" scripts/paper_suite.py prefetch-clip --root ./data

echo "== [3/5] building job manifests"
"$PY" scripts/paper_suite.py manifest $([ "$CLEAN" -eq 1 ] && echo "--clean") \
  --seeds "${SEEDS[@]}" ${BLOCKS[@]+--blocks "${BLOCKS[@]}"}
mkdir -p experiments

# Clamp TIME and EVAL_TIME to what the `gpu` partition permits
seconds() { awk -v t="$1" 'BEGIN { d = 0; if (split(t, p, "-") == 2) { d = p[1]; t = p[2] }; split(t, h, ":"); print d * 86400 + h[1] * 3600 + h[2] * 60 + h[3] }'; }
most=$(sinfo -h -p gpu -o "%l" 2>/dev/null | head -n 1 | tr -d ' ' || true)
if [[ "$most" =~ ^([0-9]+-)?[0-9]+:[0-9]+:[0-9]+$ ]]; then
  if [ "$(seconds "$TIME")" -gt "$(seconds "$most")" ]; then
    echo "note: clamping training TIME ($TIME) to partition max ($most); unfinished long jobs resume when the suite is launched again"
    TIME="$most"
  fi
  if [ "$(seconds "$EVAL_TIME")" -gt "$(seconds "$most")" ]; then
    EVAL_TIME="$most"
  fi
fi

deps=()
if [ "$NEEDS_SLURM_ENV" -eq 1 ]; then
  env_id=$(sbatch --parsable scripts/slurm_env_sync.sh)
  env_id="${env_id%%;*}"
  deps+=("$env_id")
  echo "== Slurm 28G environment sync job: $env_id"
fi

# Prepare ModelNet10 surface clouds if missing
if [ ! -f data/ModelNet10/cloud.json ]; then
  c_dep=()
  if [ ${#deps[@]} -gt 0 ]; then
    c_dep=(--dependency="afterok:$(IFS=:; echo "${deps[*]}")" --kill-on-invalid-dep=yes)
  fi
  cloud_id=$(sbatch --parsable ${c_dep[@]+"${c_dep[@]}"} scripts/slurm_rot3d_data.sh)
  cloud_id="${cloud_id%%;*}"
  deps+=("$cloud_id")
  echo "== ModelNet10 surface clouds job: $cloud_id"
fi

# Optional fast 1-GPU pre-flight smoke check across all model families + CLIP
if [ -z "${NO_CHECK:-}" ]; then
  smoke_dep=()
  if [ ${#deps[@]} -gt 0 ]; then
    smoke_dep=(--dependency="afterok:$(IFS=:; echo "${deps[*]}")" --kill-on-invalid-dep=yes)
  fi
  smoke_id=$(sbatch --parsable ${smoke_dep[@]+"${smoke_dep[@]}"} scripts/slurm_smoke_paper.sh)
  smoke_id="${smoke_id%%;*}"
  deps=("$smoke_id")
  echo "== [4/5] pre-flight smoke check job: $smoke_id"
else
  echo "== [4/5] skipping pre-flight smoke check (NO_CHECK=1)"
fi

echo "== [5/5] submitting array pipeline (hard limit: <= ${MAX_PARALLEL} parallel GPU nodes)"
N_3D=0
N_2D=0
N_EVAL=0
[ -f experiments/manifests/train_3d.tsv ] && N_3D=$(wc -l < experiments/manifests/train_3d.tsv | tr -d ' ')
[ -f experiments/manifests/train_2d.tsv ] && N_2D=$(wc -l < experiments/manifests/train_2d.tsv | tr -d ' ')
[ -f experiments/manifests/eval_and_clip.tsv ] && N_EVAL=$(wc -l < experiments/manifests/eval_and_clip.tsv | tr -d ' ')

prev_afterok=""
if [ ${#deps[@]} -gt 0 ]; then
  prev_afterok=$(IFS=:; echo "${deps[*]}")
fi

# Reserve CAP_3D slots for long-running 3D tasks so 2D train -> 2D eval/CLIP streams immediately without exceeding MAX_PARALLEL
CAP_3D=$(( N_3D < MAX_PARALLEL ? N_3D : MAX_PARALLEL ))
CAP_2D=$(( MAX_PARALLEL - CAP_3D ))
if [ "$CAP_2D" -lt 1 ]; then CAP_2D=1; CAP_3D=$(( MAX_PARALLEL - 1 )); [ "$CAP_3D" -lt 1 ] && CAP_3D=1; fi
[ "$N_3D" -eq 0 ] && CAP_2D="$MAX_PARALLEL"

train3d_id=""
if [ "$N_3D" -gt 0 ]; then
  t_dep=()
  [ -n "$prev_afterok" ] && t_dep=(--dependency="afterok:${prev_afterok}" --kill-on-invalid-dep=yes)
  train3d_id=$(sbatch --parsable ${t_dep[@]+"${t_dep[@]}"} \
    --job-name="energen-train-3d" \
    --time="$TIME" \
    --export="ALL,ENERGEN_RESTART=0,ENERGEN_WALLTIME=${TIME}" \
    --array="0-$((N_3D - 1))%${CAP_3D}" \
    scripts/slurm_array_task.sh experiments/manifests/train_3d.tsv)
  train3d_id="${train3d_id%%;*}"
  echo "   Phase 1a (3D Trainings):  job $train3d_id  [${N_3D} tasks, max ${CAP_3D} parallel, time ${TIME}]"
fi

train2d_id=""
if [ "$N_2D" -gt 0 ]; then
  t_dep=()
  [ -n "$prev_afterok" ] && t_dep=(--dependency="afterok:${prev_afterok}" --kill-on-invalid-dep=yes)
  train2d_id=$(sbatch --parsable ${t_dep[@]+"${t_dep[@]}"} \
    --job-name="energen-train-2d" \
    --time="$TIME" \
    --array="0-$((N_2D - 1))%${CAP_2D}" \
    scripts/slurm_array_task.sh experiments/manifests/train_2d.tsv)
  train2d_id="${train2d_id%%;*}"
  echo "   Phase 1b (2D/STL10 Train): job $train2d_id  [${N_2D} tasks, max ${CAP_2D} parallel, time ${TIME}]"
fi

eval_id=""
if [ "$N_EVAL" -gt 0 ]; then
  e_dep=()
  if [ -n "$train2d_id" ]; then
    # Waits ONLY on 2D/STL-10 trainings (never held up by 38h 3D runs), sharing CAP_2D slots so CAP_3D + CAP_2D <= MAX_PARALLEL
    e_dep=(--dependency="afterany:${train2d_id}")
  elif [ -n "$prev_afterok" ]; then
    e_dep=(--dependency="afterok:${prev_afterok}" --kill-on-invalid-dep=yes)
  fi
  eval_id=$(sbatch --parsable ${e_dep[@]+"${e_dep[@]}"} \
    --job-name="energen-eval-clip" \
    --time="$EVAL_TIME" \
    --array="0-$((N_EVAL - 1))%${CAP_2D}" \
    scripts/slurm_array_task.sh experiments/manifests/eval_and_clip.tsv)
  eval_id="${eval_id%%;*}"
  echo "   Phase 2 (Eval + CLIP):    job $eval_id  [${N_EVAL} tasks, max ${CAP_2D} parallel, time ${EVAL_TIME}]"
fi

rep_wait=()
[ -n "$train3d_id" ] && rep_wait+=("$train3d_id")
[ -n "$train2d_id" ] && rep_wait+=("$train2d_id")
[ -n "$eval_id" ] && rep_wait+=("$eval_id")
r_dep=()
if [ ${#rep_wait[@]} -gt 0 ]; then
  r_dep=(--dependency="afterany:$(IFS=:; echo "${rep_wait[*]}")")
fi
report_id=$(sbatch --parsable ${r_dep[@]+"${r_dep[@]}"} scripts/slurm_paper_report.sh)
report_id="${report_id%%;*}"
echo "   Phase 3 (Reports):        job $report_id  [writes results/ and results/<block>/]"
echo
echo "Live status & ETAs:  bash scripts/status.sh"
echo "Resume unfinished:   bash scripts/launch_all.sh"
