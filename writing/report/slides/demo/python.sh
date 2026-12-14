#!/usr/bin/env bash
# The interpreter of the deck's live Python blocks (config.yaml: snippet.exec.custom.python).
# It is energen's own environment, so a block can `import ebm` and load the trained
# runs of the report; demo/ is on the path for `from live import ...`.
# Also by hand:  demo/python.sh demo/live.py [digit] [rotation] [zoom]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
energen="${ENERGEN_DIR:-$(cd "$here/../../../.." && pwd)}"   # the repository root
py="$energen/.venv/bin/python"
if [ ! -x "$py" ]; then
  echo "no interpreter at $py -- run 'uv sync' at the repository root once" >&2
  exit 1
fi
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore}"
exec "$py" -u "$@"
