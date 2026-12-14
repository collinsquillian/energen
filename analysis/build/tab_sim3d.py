"""tab_sim3d.tex (Table 3 of the report): the volumetric model on unseen 3D objects, against its baselines.

    uv run python -m analysis.build.tab_sim3d

Accuracy on upright views (inside the labelled range) and beyond it, their difference, and for the model the share of
views beyond the range whose tilt the descent undoes (`close_tilt` of the run's record: less than `rot3d.close` =
10 degrees left). Rows: the model at 72k steps
(also read without its descent, and given the pose), at 24k steps, and without the ranking loss; three CNNs; CLIP with a
linear probe; Claude Opus with examples. The largest spreads over the seeds go into the caption (\\TABSPREADTD, and
\\TABSPREADTDNODESCENT for the read without descent, written by numbers_results.py), not into the cells.
Reads the records of the sim3d runs (final weights, unseen objects).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import paths
from .records import summarize_sim3d_config
from .tabular import HEADER, delta


def table() -> tuple[list[str], dict[str, float]]:
    """The lines of the table, and the largest spread over seeds of its cells."""
    lines = [HEADER, r"\begin{tabular}{lccrc}", r"\toprule",
             r" & upright & beyond & \multicolumn{1}{c}{$\Delta$} & pose undone \\", r"\midrule"]
    spread: dict[str, float] = {}

    def row(label: str, run: str, kin: str = "in", kout: str = "out", pose: bool = False, bold: bool = False) -> str:
        st = summarize_sim3d_config(run)
        tab = "TDNODESCENT" if kin == "first_in" else "TD"                      # the read without descent varies more between seeds
        spread[tab] = max([spread.get(tab, 0.0)] + [st[k][1] for k in (kin, kout) if st["n_seeds"] > 1 and not np.isnan(st[k][1])])
        fmt = lambda v: "--" if np.isnan(v) else f"{v:.1f}"
        d = "--" if np.isnan(st[kin][0]) or np.isnan(st[kout][0]) else delta(st[kin][0], st[kout][0])
        cells = [fmt(st[kin][0]), fmt(st[kout][0]), d, fmt(st["close_tilt"][0]) if pose else "--"]
        if bold:                                                                # the model of the report: its accuracies and its pose
            assert all(float(cells[i]) > max(others[i]) for i in (0, 1, 3)), f"{label} is not the best of its columns: {cells}"
            cells = [rf"\textbf{{{c}}}" if i != 2 else c for i, c in enumerate(cells)]
        return f"{label} & " + " & ".join(cells) + r" \\"

    # Bold: the volumetric model of the report, which is the best of every column among the rows that are models (the two
    # indented rows under it are the same model read without its descent, and given the pose). `others` holds what it is
    # checked against: upright, beyond and pose undone of every other row that is a model.
    compared = ["sim3d_vol_extrap_128", "sim3d_vol_nce_only_128", "sim3d_cnn_usual_128", "sim3d_cnn_every_pose_128",
                "sim3d_cnn_spans_128", "clip_l14_sim3d_128_probe", "vlm_opus_sim3d_128_examples"]
    summaries = [summarize_sim3d_config(r) for r in compared]
    others = {0: [float(f"{st['in'][0]:.1f}") for st in summaries], 1: [float(f"{st['out'][0]:.1f}") for st in summaries],
              3: [float(f"{st['close_tilt'][0]:.1f}") for st in summaries[:2]]}
    lines += [
        row("Volumetric model, 72k steps", "sim3d_vol_extrap_128_long", pose=True, bold=True),
        row(r"\quad without descent", "sim3d_vol_extrap_128_long", "first_in", "first"),
        row(r"\quad pose given", "sim3d_vol_extrap_128_long", "exact_in", "exact"),
        row("Volumetric model, 24k steps", "sim3d_vol_extrap_128", pose=True),
        row(r"\quad without the ranking loss", "sim3d_vol_nce_only_128", pose=True),
        r"\midrule",
        row("CNN (same views)", "sim3d_cnn_usual_128"),
        row("CNN (oracle)", "sim3d_cnn_every_pose_128"),
        row("CNN (pairs)", "sim3d_cnn_spans_128"),
        r"\addlinespace[4pt]",
        row("CLIP ViT-L/14, linear probe", "clip_l14_sim3d_128_probe"),
        row("Claude Opus 5.5, 30 examples", "vlm_opus_sim3d_128_examples"),
        r"\bottomrule", r"\end{tabular}"]
    return lines, spread


def build(report: Path = paths.REPORT) -> None:
    (report / "tables").mkdir(parents=True, exist_ok=True)
    (report / "tables" / "tab_sim3d.tex").write_text("\n".join(table()[0]) + "\n")
    print("wrote tab_sim3d.tex")


if __name__ == "__main__":
    build()
