#!/usr/bin/env bash
# The numbers, tables and data figures of the report, then its PDF. Run from anywhere; it works in the repository root.
#
#     bash analysis/rebuild.sh              # build stage, check, PDF: from analysis/inputs/ alone, about half a minute
#     bash analysis/rebuild.sh --full       # measure and collect first: needs experiments/ and data/ (5.0 GB are read), under half an hour
#     bash analysis/rebuild.sh <step> ...   # only the steps named, in the order given
#
# Steps (analysis/README.md has the table of what each reads and writes):
#   image_runs     measure: plain descent, energy landscapes, CNN with a rotation search and with the exemplar
#                  read-out, example views (about 4 minutes; MPS where there is one, else CUDA or the CPU)
#   psychophysics  measure: steps to upright in 2D and 3D, sheared digits (about 14 minutes; CPU)
#   geometry       measure: where descents end on the sphere, separability of the features (under a minute; MPS where there is one, else the CPU)
#   loops          measure: heading loops of the 3D test's held-out objects (about 1.5 minutes; MPS where there is one, else CUDA or the CPU)
#   cards          measure: pictures of three objects from their meshes, after loops (seconds; no model)
#   collect        copy the evaluation records the report uses from experiments/ into analysis/inputs/records/
#   build          every figure, table and number file -> writing/report/{figures,tables}/
#   check          every number macro of the results is defined, no number is typed by hand
#   pdf            latexmk -> writing/report/build/main.pdf
# The Mac's memory allows one model evaluation at a time, so the steps run one after the other. After --full,
# `git status analysis/inputs` shows whether a measurement or a record moved.
set -euo pipefail
cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplcache}"
PY=(uv run --no-sync python -m)
MEASURE=(image_runs psychophysics geometry loops cards)
ALWAYS=(build check pdf)

case "${1:-}" in
  "")      steps=("${ALWAYS[@]}") ;;
  --full)  [[ $# -eq 1 ]] || { echo "--full takes no step names" >&2; exit 2; }
           steps=("${MEASURE[@]}" collect "${ALWAYS[@]}") ;;
  -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
  *)       steps=("$@") ;;
esac

need() {   # need <path> <what it is, and where it comes from>
  [[ -e "$1" ]] || { echo "missing $1: $2" >&2; exit 1; }
}
runs()     { need experiments/cluster "the runs trained on the cluster (scripts/README.md), copied back with their checkpoints"; }
mnist()    { need data/MNIST "a dataset; uv run energen data --config configs/annealed_supervised.yaml downloads it"; }
clouds()   { need data/ModelNet10/cloud_points.npy "the surface points of ModelNet10; uv run energen data --config configs/rot3d_latent_128.yaml makes them"; }
for step in "${steps[@]}"; do   # fail before anything runs
  case "$step" in
    image_runs)
      runs; mnist
      for set in FashionMNIST KMNIST cifar-10-batches-py; do
        need "data/$set" "a dataset; uv run energen data --config configs/<a run on it>.yaml downloads it"
      done ;;
    psychophysics) runs; mnist; clouds ;;
    geometry|loops) runs; clouds ;;
    cards)
      need data/ModelNet10/ModelNet10 "the meshes of ModelNet10; uv run energen data --config configs/rot3d_latent_128.yaml downloads them" ;;
    collect)
      runs
      need experiments/rot3d/sim3d/vlm_opus_sim3d_128_examples "the Claude run of the 3D test (energen vlm, run from the Mac)" ;;
    build|check|pdf) ;;
    *) echo "no step named $step; there are: ${MEASURE[*]} collect ${ALWAYS[*]}" >&2; exit 2 ;;
  esac
done

for step in "${steps[@]}"; do
  echo "== $step"
  case "$step" in
    geometry) PYTORCH_ENABLE_MPS_FALLBACK=1 "${PY[@]}" analysis.measure.geometry ;;
    image_runs|psychophysics|loops|cards) "${PY[@]}" "analysis.measure.$step" ;;
    collect)  "${PY[@]}" analysis.collect ;;
    build)    "${PY[@]}" analysis.build ;;
    check)    "${PY[@]}" analysis.check_numbers ;;
    pdf)      (cd writing/report && latexmk -pdf -interaction=nonstopmode -halt-on-error -silent main.tex) ||
                { echo "latexmk failed; the errors of writing/report/build/main.log:" >&2
                  grep -n -A4 '^!' writing/report/build/main.log >&2 || true; exit 1; }
              echo "wrote writing/report/build/main.pdf" ;;
  esac
done
