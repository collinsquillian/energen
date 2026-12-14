"""Build every figure, table and number file of the report, or the ones named (see the package docstring).

    uv run python -m analysis.build [--out DIR] [name ...]

--out DIR writes into DIR/figures and DIR/tables instead of writing/report (the test of tests/test_analysis.py).
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from .. import paths

OUTPUTS = ["fig_roadmap", "fig_landscape", "fig_pose_tracking", "fig_annealed", "fig_boundary_stl10", "fig_sim3d_and_tax",
           "fig_geometry", "fig_mental_rotation", "numbers", "numbers_results", "tab_linear", "tab_annealed", "tab_sim3d"]


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m analysis.build", description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", metavar="name", help=f"of {', '.join(OUTPUTS)}; default all")
    parser.add_argument("--out", type=Path, default=paths.REPORT, help="folder that takes figures/ and tables/ (default writing/report)")
    args = parser.parse_args()
    if unknown := sorted(set(args.names) - set(OUTPUTS)):
        parser.error(f"no output named {', '.join(unknown)}; there are {', '.join(OUTPUTS)}")
    for name in args.names or OUTPUTS:
        importlib.import_module(f"{__package__}.{name}").build(args.out)


if __name__ == "__main__":
    main()
