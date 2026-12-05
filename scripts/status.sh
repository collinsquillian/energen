#!/bin/bash
# Instant cluster status, live ETAs, and unstarted/stopped task breakdown (stdlib only, <0.3s).
# Works from any working directory:
#   bash ~/energen/scripts/status.sh          # compact summary + running ETAs + unstarted counts
#   bash ~/energen/scripts/status.sh --all    # also list every individual unstarted task
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"
"$PY" -m ebm.cli status "$@"
