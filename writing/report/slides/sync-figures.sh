#!/usr/bin/env bash
# Keep the deck's figures current with the final report (called by present.sh and
# export-pdf.sh). presenterm cannot show a PDF, so every figure of the deck is a
# PNG in figures/, made here at 400 dpi from the report's own files:
#
#   whole figures   figures/NAME.png  <-  NAME.pdf in the report's figures/
#   architectures   the report's TikZ sources, compiled on their own with a few changes
#   panels          the 3D panels, the roadmap, the sphere and the ring, drawn by scripts of this folder
#
# A PNG is redone when its source is newer, so the deck shows what the report shows.
# Needs pdftoppm (brew install poppler); without it the PNGs already here are used.
# The architectures also need pdflatex and energen's Python (PIL, to trim the border).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
writing="${ENERGEN_DIR:-$(cd "$here/../../.." && pwd)}/writing"
out="$here/figures"
mkdir -p "$out"

have_pdftoppm=1
command -v pdftoppm >/dev/null 2>&1 || have_pdftoppm=0

stale() {  # stale SOURCE PNG: the source exists and the PNG is missing or older
  [ -f "$1" ] && { [ ! -f "$2" ] || [ "$1" -nt "$2" ]; }
}

missing_tool() {
  echo "warning: $(basename "$1") is older than $2, and pdftoppm is missing (brew install poppler)" >&2
}

# --- whole figures -------------------------------------------------------------------
whole=(
  "report/figures/fig_landscape"          # model I: descent on the original and the smoothed energy
  "report/figures/fig_annealed"           # model II: rotation, zoom, shift on MNIST
)
for rel in "${whole[@]}"; do
  pdf="$writing/$rel.pdf"; png="$out/$(basename "$rel").png"
  stale "$pdf" "$png" || continue
  if [ "$have_pdftoppm" = 0 ]; then missing_tool "$png" "$rel.pdf"; continue; fi
  pdftoppm -r 400 -png -singlefile "$pdf" "${png%.png}"
  echo "updated figures/$(basename "$png") from $rel.pdf"
done

py="${ENERGEN_DIR:-$(cd "$here/../../.." && pwd)}/.venv/bin/python"

# --- the architectures of models I and II, for their slides -----------------------------
# The report's TikZ sources, compiled on their own with a few changes (sed expressions), each at
# 600 dpi with the white border trimmed; redone when the source or the shared styles change.
# variant NAME SOURCE CHECK SED-ARGS...: CHECK is a text the changed source must contain (else the
# source changed under the expressions and a warning says so).
styles="$writing/report/figures/fig1_styles.tex"
variant() {
  local name="$1" src="$2" check="$3"; shift 3
  local png="$out/$name.png"
  { stale "$src" "$png" || stale "$styles" "$png"; } || return 0
  command -v pdflatex >/dev/null 2>&1 && [ "$have_pdftoppm" = 1 ] && [ -x "$py" ] || return 0
  local tmp; tmp="$(mktemp -d)"
  sed "$@" "$src" > "$tmp/fig.tikz"
  grep -q -- "$check" "$tmp/fig.tikz" || echo "warning: $(basename "$src") changed, figures/$name.png may show the report's version" >&2
  cat > "$tmp/fig.tex" <<TEXEOF
\documentclass[10pt,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{times}
\usepackage{xcolor}
\usepackage{amsmath,amssymb}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,shapes.geometric,bbox}
\begin{document}
\input{$styles}
\input{$tmp/fig.tikz}
\end{document}
TEXEOF
  (cd "$tmp" && pdflatex -interaction=nonstopmode -halt-on-error fig.tex >/dev/null && pdftoppm -r 600 -png -singlefile fig.pdf fig) &&
  "$py" -I -c '
import sys
from PIL import Image, ImageChops
image = Image.open(sys.argv[1]).convert("RGB")
box = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
part = image.crop(box)
framed = Image.new("RGB", (part.width + 24, part.height + 24), "white")
framed.paste(part, (12, 12))
framed.save(sys.argv[2])
' "$tmp/fig.png" "$png" && echo "updated figures/$name.png from $(basename "$src")"
  rm -rf "$tmp"
}

# Model I (Fig. 3b): the t_ab arrow on the left bends less, and its curve's control points stay out of
# the bounding box, so the picture is narrower.
variant model_linear_arch "$writing/report/figures/fig1b_architecture.tikz" "bend right=32" \
  -e 's/\\draw\[world\] (-0.36,0.92) to\[out=212, in=148\]/\\draw[world, bezier bounding box] (-0.36,0.92) to[bend right=32]/' \
  -e 's/node\[midway, left=1pt, lbl\]/node[midway, left=-1pt, lbl]/'

# Model II (fig1c_annealed): the architecture alone, without the learned landscapes on its right, and
# without the side labels a first look does not need (warp, label y, soft min, the read-out of the
# class, three steps per level, noise).
variant model_annealed_arch "$writing/report/figures/fig1c_annealed.tikz" 'mathcal{L}_{\\text{slope}}' \
  -e '/% ---- the learned landscapes/,/\\end{scope}/d' \
  -e '/at (w.north) {warp};/d' \
  -e '/{label \$y\$};/d' \
  -e 's/ node\[midway, above=0pt, lbl\] {soft min}//' \
  -e '/hat y=\\arg\\min_c/d' \
  -e '/three steps per level/d' \
  -e '/{noise \$\\varepsilon\$};/d'

# Model III (fig8_joint): the architecture alone, without the sphere of starts on its right and without
# the read-out of the class under the energies. Since 2026-12-12 the report's source is that sketch itself,
# so the two expressions find nothing to remove.
variant model_volumetric_arch "$writing/report/figures/fig8_joint.tikz" 'mathcal{L}_{\\text{slope}}' \
  -e '/% ---- multi-start canonicalization/,/{\$30^\\circ\$};/d' \
  -e '/hat y=\\arg\\min_c E_\\theta/d'

# The 3D panels of model III, drawn by demo/figures3d.py from the report's runs.
if [ -x "$py" ]; then
  for name in model3_tilt model3_upright; do
    if stale "$here/demo/figures3d.py" "$out/$name.png"; then "$here/demo/python.sh" "$here/demo/figures3d.py"; break; fi
  done
fi

# The roadmap of slide 3: the report's Figure 1 with its energy landscapes plotted as matplotlib 3D axes
# (roadmap_slide.py; the report keeps its own). Redone when that script or the report's changes.
assets="$writing/../analysis/build/fig_roadmap.py"
png="$out/fig_roadmap_slide.png"
if [ -x "$py" ] && [ "$have_pdftoppm" = 1 ] && { stale "$here/roadmap_slide.py" "$png" || stale "$assets" "$png"; }; then
  "$py" "$here/roadmap_slide.py" >/dev/null && pdftoppm -r 400 -png -singlefile "$out/fig_roadmap_slide.pdf" "${png%.png}" &&
    rm -f "$out/fig_roadmap_slide.pdf" && echo "updated figures/fig_roadmap_slide.png from roadmap_slide.py"
fi

# The geometry slide: the descent on the sphere (frames, GIF, last frame; demo/sphere.py) and the ring of where
# the descents end, with the chair drawn from its mesh (demo/ring.py), from the report's geometry measurements.
if [ -x "$py" ]; then
  stale "$here/demo/sphere.py" "$out/sphere_flow.png" && "$here/demo/python.sh" "$here/demo/sphere.py"
  stale "$here/demo/ring.py" "$out/geom_ring.png" && "$here/demo/python.sh" "$here/demo/ring.py"
fi
true
