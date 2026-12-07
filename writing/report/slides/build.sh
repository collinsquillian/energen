#!/usr/bin/env bash
# Typeset the slides: deck/deck.typ -> pages/<id>.png, one PNG per slide (called by present.sh
# and export-pdf.sh; presenterm shows the PNGs, slides.md names them).
#
# A terminal draws every character in a cell of the same width, so text in the report's fonts
# has to arrive as a picture. typst sets each slide as a page of the window's shape; the ids
# are the first argument of the #slide(...), #strip(...) and #cover(...) calls, in the order of the file.
# The pages are redone when deck/*.typ, a figure or this script is newer than they are.
# Needs typst (brew install typst) and, for the example strips of the second slide, energen's
# environment and runs (demo/examples.py; skipped when figures/examples exists).
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
"$DIR/sync-figures.sh"
[ -f figures/examples/reads.json ] || demo/python.sh demo/examples.py
# The un-turning strips (demo/unturning.py): the report's decoded paths and, under them, the digit
# and the monitor themselves at the same poses.
[ -f figures/unturning/strips.json ] || demo/python.sh demo/unturning.py
# The sheared digit examples under the generalization plot of the last slide (demo/sheared.py).
[ -f figures/sheared/shears.json ] || demo/python.sh demo/sheared.py
# The heading loops of slide 10 (demo/heading_loops.py): a round table, a chair and a bed spun once,
# from the latents collected in energen/experiments/heading_loops.
[ -f figures/heading_loops/reads.json ] || demo/python.sh demo/heading_loops.py

mapfile_ids() { grep -oE '^#(slide|strip|cover|build)\("[a-z0-9-]+"' deck/deck.typ | cut -d'"' -f2; }
ids=()
while IFS= read -r id; do ids+=("$id"); done < <(mapfile_ids)

newest="$(ls -td deck/*.typ figures/*.png figures/examples/* figures/unturning/* figures/sheared/* figures/heading_loops/*.json figures/heading_loops/*/* demo/loops_gif.py build.sh | head -1)"
fresh=1
for id in "${ids[@]}"; do
  [ -f "pages/$id.png" ] && [ ! "$newest" -nt "pages/$id.png" ] || fresh=0
done
[ -f pages/loops.gif ] && [ ! "$newest" -nt pages/loops.gif ] || fresh=0
[ "$fresh" = 1 ] && exit 0

command -v typst >/dev/null 2>&1 || { echo "error: typst not found (brew install typst)" >&2; exit 1; }
mkdir -p pages
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# 222 pixels per inch: a page of 964 x 600 pt becomes 2972 x 1850 pixels, the window's own.
typst compile --root "$DIR" --ppi 222 deck/deck.typ "$tmp/page-{0p}.png"
i=0
for png in $(ls "$tmp"/page-*.png | sort); do
  [ "$i" -lt "${#ids[@]}" ] || { echo "error: more pages than #slide ids in deck/deck.typ (a slide ran over its page)" >&2; exit 1; }
  mv "$png" "pages/${ids[$i]}.png"
  i=$((i + 1))
done
[ "$i" = "${#ids[@]}" ] || { echo "error: $i pages for ${#ids[@]} slides" >&2; exit 1; }
echo "typeset $i slides into pages/"
# Slide 10 is shown as an animation: deck/loops_anim.typ, the same slide once per heading, joined into pages/loops.gif
# (demo/loops_gif.py); pages/loops.png, the still slide set above, is its last frame and the page of the PDF.
demo/python.sh demo/loops_gif.py
# Where the sphere of the geometry slide is on its page (points), for its animation (demo/flow.py).
typst eval --root "$DIR" 'query(<sphere-at>).first().value' --in deck/deck.typ > pages/.sphere-at.json
