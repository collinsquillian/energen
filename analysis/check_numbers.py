"""The numbers of the report's results section are macros, not typed by hand: check that it stays so.

    uv run python -m analysis.check_numbers

The build stage writes writing/report/figures/numbers.tex and numbers_results.tex from analysis/inputs/. This script
reads writing/report/sections/05_results.tex and fails (exit 1) if it uses a number macro that neither file defines,
or if it contains a number with a decimal point that is not one of the constants below (settings, not results).
"""
from __future__ import annotations

import re
import sys

from . import paths

CONSTANTS = {"1.3": "zoom range of the training views"}


def main() -> int:
    defined = {}
    for f in ("numbers.tex", "numbers_results.tex"):
        defined.update(dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}", (paths.REPORT / "figures" / f).read_text())))
    text = (paths.REPORT / "sections" / "05_results.tex").read_text()
    body = re.sub(r"(?<!\\)%.*", "", text)
    body = body.replace("Claude Opus 5.5", "Claude Opus")            # a name, not a number
    used = sorted(set(re.findall(r"\\([A-Z]{4,})\b", body)))
    missing = [m for m in used if m not in defined]
    typed = sorted({n for n in re.findall(r"(?<![\w.{])\d+\.\d+", body)} - set(CONSTANTS))
    print(f"{len(used)} number macros used in 05_results.tex, {len(defined)} defined")
    for m in missing:
        print(f"  XX  \\{m} is not defined in figures/numbers.tex or figures/numbers_results.tex")
    for n in typed:
        print(f"  XX  {n} is typed by hand: make it a macro in analysis/build/numbers_results.py (or add it to CONSTANTS if it is a setting)")
    unused = sorted(set(defined) - set(used))
    print(f"  info  defined but not used in the results: {', '.join(unused) if unused else 'none'}")
    print("all numbers of the results come from the data" if not (missing or typed) else f"{len(missing) + len(typed)} problem(s)")
    return 1 if (missing or typed) else 0


if __name__ == "__main__":
    sys.exit(main())
