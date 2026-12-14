#!/bin/sh
# Rebuild the PDF and PNG previews of fig1a_square, fig1b_architecture (Fig. 3 of the report), fig1c_annealed (not in the report,
# read by the slides) and fig8_joint (Fig. 4) from the same TikZ sources the paper inputs.
cd "$(dirname "$0")" || exit 1
mkdir -p build
for f in fig1a_square fig1b_architecture fig1c_annealed fig8_joint; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build "${f}_standalone.tex" >/dev/null || { echo "failed: $f"; exit 1; }
  cp "build/${f}_standalone.pdf" "${f}.pdf"
  pdftoppm -png -r 600 -singlefile "${f}.pdf" "$f"
done
rm -rf build
