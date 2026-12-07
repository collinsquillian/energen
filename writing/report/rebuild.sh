#!/usr/bin/env bash
# Every number, table and data figure of the final report, from the runs under experiments/cluster (and the Claude
# runs under experiments/rot3d/sim3d), then the PDF. Run from energen/ on the Mac:
#
#     bash writing/report/rebuild.sh            # measurements whose files exist are kept by measure.py only
#     FRESH=1 bash writing/report/rebuild.sh    # also measure the 2D extras of results/report_2d again
#
# Steps (each script's docstring says what it reads and writes):
#   1. writing/interim/measure.py      plain descent, energy landscapes, CNN with a rotation search, example views,
#                                      on the MNIST runs of experiments/cluster        -> results/report_2d/
#   2. writing/interim/results.py      fig_landscape, fig_annealed and the macros of Section 4.1 (numbers.tex)
#                                                                                      -> writing/report/figures/
#   3. figures/measure_halting.py      halting steps across zoom and shift (Fig. 10b)  -> results/psychophysics/
#   4. figures/measure_psychophysics.py  arrival steps 2D/3D and the Shepard test (Fig. 10a, d)
#   5. figures/measure_mental.py       mirror images and decoded paths (Fig. 10c, e, f)
#   6. figures/measure_geometry.py     sphere, clouds, separability, heading loops (Fig. 9, Table 3c) -> results/geometry/
#   7. figures/make_report_assets.py   every other figure and table                    -> writing/report/{figures,tables}/
#   8. figures/check_numbers.py        the numbers typed into the text, against the data (fails if one differs)
#   9. latexmk                         -> writing/report/build/main.pdf
# The Mac's memory limit allows one evaluation at a time, so the steps run one after the other.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplcache}"
PY=(uv run --no-sync python)

[[ "${FRESH:-0}" == 1 ]] && rm -rf results/report_2d
MEASURE_RUNS=experiments/cluster MEASURE_OUT=results/report_2d "${PY[@]}" writing/interim/measure.py
MEASURE_OUT=results/report_2d RESULTS_OUT=writing/report/figures "${PY[@]}" writing/interim/results.py
"${PY[@]}" writing/report/figures/measure_halting.py
"${PY[@]}" writing/report/figures/measure_psychophysics.py
"${PY[@]}" writing/report/figures/measure_mental.py
PYTORCH_ENABLE_MPS_FALLBACK=1 "${PY[@]}" writing/report/figures/measure_geometry.py
"${PY[@]}" writing/report/figures/make_report_assets.py
"${PY[@]}" writing/report/figures/check_numbers.py
(cd writing/report && latexmk -pdf -interaction=nonstopmode main.tex >/dev/null && echo "wrote writing/report/build/main.pdf")
