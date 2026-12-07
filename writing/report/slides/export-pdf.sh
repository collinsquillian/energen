#!/usr/bin/env bash
# Export the deck to a PDF you can hand in.
# Usage: ./export-pdf.sh [out.pdf]        (default: slides.pdf)
#
# typst sets the PDF from deck/deck.typ: the typeset slides as they are (text, not pictures
# of text). A live slide cannot be exported running, so its block of slides.md is run here
# once and saves its last frame (LIVE_SAVE, see demo/page.py), which becomes its page.
# Needs typst (brew install typst) and energen's environment, as the live slides do.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$DIR/slides.pdf}"
case "$OUT" in /*) : ;; *) OUT="$PWD/$OUT" ;; esac

"$DIR/build.sh"
cd "$DIR"
trap 'rm -f pages/.export-live2.png pages/.export-live3.png' EXIT

# the id of the live slide in deck/deck.typ, and the module its block imports from
for pair in "live2 live" "live3 live3d"; do
  read -r id module <<<"$pair"
  code="$(demo/python.sh demo/page.py code "$module" 2>/dev/null)" || continue   # a slide the deck skips
  LIVE_SAVE="$DIR/pages/.export-$id.png" demo/python.sh -c "$code"
done

typst compile --root "$DIR" --input export=1 deck/deck.typ "$OUT"
echo "PDF written to $OUT"
