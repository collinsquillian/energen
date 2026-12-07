#!/usr/bin/env bash
# Run a presenterm deck with terminal image rendering.
# Usage: ./present.sh [file.md]   (defaults to slides.md)
#
# The slides are pictures (typeset pages, see build.sh), so they need a
# graphics-capable terminal. Kitty is the pick on macOS. If you launch this
# from a terminal that can't do graphics (Terminal.app, VS Code, etc.), it
# relaunches itself inside Kitty.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
FILE="${1:-slides.md}"
case "$FILE" in /*) : ;; *) FILE="$DIR/$FILE" ;; esac

# Window title = front matter `title:`, else a `window-title:` comment, else file name.
raw="$(awk '
  /^---/ { n++; if (n==2) exit; next }
  n==1 && /^title:[[:space:]]*/ { sub(/^title:[[:space:]]*/, ""); print; exit }
' "$FILE")"
[ -n "$raw" ] || raw="$(awk '
  /window-title:[[:space:]]*/ {
    sub(/^.*window-title:[[:space:]]*/, ""); sub(/[[:space:]]*-->.*$/, ""); print; exit
  }' "$FILE")"
case "$raw" in
  \"*) TITLE="${raw#\"}"; TITLE="${TITLE%%\"*}" ;;   # "double quoted"
  \'*) TITLE="${raw#\'}"; TITLE="${TITLE%%\'*}" ;;   # 'single quoted'
  *)   TITLE="${raw%%#*}" ;;                          # bare: drop trailing # comment
esac
TITLE="${TITLE#"${TITLE%%[![:space:]]*}"}"            # trim leading whitespace
TITLE="${TITLE%"${TITLE##*[![:space:]]}"}"            # trim trailing whitespace
TITLE="${TITLE//\\/}"                                  # unescape markdown (\* -> *)
[ -n "$TITLE" ] || TITLE="$(basename "$FILE" .md)"

# The typeset slides (pages/*.png) are redone when deck/*.typ or a figure changed.
"$DIR/build.sh"

# While the deck runs, a save of deck/*.typ is typeset and shown (watch.sh): presenterm itself
# only reloads for slides.md. Showing the new pages takes a Ctrl+R in the deck, which watch.sh
# sends through Kitty's remote control where there is a socket for it.
# Beside the deck, in its terminal: demo/flow.py plays the sphere of the geometry slide while it is
# shown, and passes the slide events on to the notes window (config.yaml, speaker_notes).
run() {
  "$DIR/watch.sh" "${KITTY_LISTEN_ON:-}" $$ >/dev/null 2>&1 &
  "$DIR/demo/python.sh" "$DIR/demo/flow.py" serve $$ 2>>"$DIR/pages/.flow.log" &
  exec presenterm -c "$DIR/config.yaml" "$FILE"
}

# Already in a graphics-capable terminal? Run directly.
if [ "${TERM:-}" = "xterm-kitty" ] \
   || [ "${TERM_PROGRAM:-}" = "iTerm.app" ] \
   || [ "${TERM_PROGRAM:-}" = "WezTerm" ]; then
  run
fi

# Otherwise relaunch inside Kitty (fixed --title, deck-local kitty.conf).
if command -v kitty >/dev/null 2>&1; then
  echo "Opening \"$TITLE\" in a new Kitty window…"
  # Fullscreen on purpose: kitty.conf's font_size is calibrated against the
  # fullscreen cell grid (106x33 on the built-in display), which is what makes
  # the slides fill the height. In the smaller windowed grid the same font
  # overflows the taller slides. ⌃⌘F leaves fullscreen if you need the desktop.
  SOCKET="unix:/tmp/deck-$$.sock"      # only for watch.sh, to press Ctrl+R after a rebuild
  "$DIR/watch.sh" "$SOCKET" $$ >/dev/null 2>&1 &
  exec kitty \
    --title "$TITLE" \
    --config "$DIR/kitty.conf" \
    --listen-on "$SOCKET" -o allow_remote_control=socket-only \
    --directory "$DIR" \
    --start-as fullscreen \
    bash -c '"$1/demo/python.sh" "$1/demo/flow.py" serve $$ 2>>"$1/pages/.flow.log" & exec presenterm -c "$1/config.yaml" "$2"' \
    deck "$DIR" "$FILE"
fi

echo "warning: no graphics-capable terminal found — images render as ascii blocks." >&2
echo "         Install Kitty:  brew install --cask kitty" >&2
run
