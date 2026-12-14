"""The report's numbers follow from the checked-in records: the build stage of analysis/, run where nothing but
analysis/ exists (no experiments/, no data/, no results/), writes the tracked number files and tables again.

The figures are built as well, to show that they need nothing else, but not compared: a PNG depends on the fonts of
the machine. No download and no model evaluation; about ten seconds.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEXT = ["figures/numbers.tex", "figures/numbers_results.tex", "tables/tab_linear.tex", "tables/tab_annealed.tex", "tables/tab_sim3d.tex"]
FIGURES = ["fig_roadmap", "fig_landscape", "fig_pose_tracking", "fig_annealed", "fig_boundary_stl10", "fig_sim3d_and_tax",
           "fig_geometry", "fig_mental_rotation"]


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    work = tmp_path_factory.mktemp("only_analysis")
    (work / "analysis").symlink_to(ROOT / "analysis", target_is_directory=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}                     # no __pycache__ through the link into analysis/
    run = subprocess.run([sys.executable, "-m", "analysis.build", "--out", "out"], cwd=work, env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    return work / "out"


@pytest.mark.parametrize("file", TEXT)
def test_numbers_and_tables_follow_from_the_inputs(built: Path, file: str) -> None:
    assert (built / file).read_text() == (ROOT / "writing/report" / file).read_text(), f"{file} is not what analysis/inputs/ gives"


def test_figures_are_built_from_the_inputs(built: Path) -> None:
    missing = [name for name in FIGURES for ext in ("pdf", "png") if not (built / "figures" / f"{name}.{ext}").exists()]
    assert not missing, missing


def test_every_output_is_covered(built: Path) -> None:
    written = {str(p.relative_to(built)) for p in built.rglob("*") if p.is_file()}
    assert written == set(TEXT) | {f"figures/{name}.{ext}" for name in FIGURES for ext in ("pdf", "png")}
