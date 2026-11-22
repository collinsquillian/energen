#!/bin/sh
# Rebuild the PNG previews of Figure 1(a) and 1(b) from the same TikZ sources the paper inputs.
cd "$(dirname "$0")" || exit 1
mkdir -p build
for f in fig1a_square fig1b_architecture; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build "${f}_standalone.tex" >/dev/null || { echo "failed: $f"; exit 1; }
  cp "build/${f}_standalone.pdf" "${f}.pdf"
  pdftoppm -png -r 600 -singlefile "${f}.pdf" "$f"
done
rm -rf build
