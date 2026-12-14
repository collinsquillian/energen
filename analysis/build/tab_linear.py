"""tab_linear.tex (Table 1 of the report): the linear model and its CNN under rotation, on the four image sets.

    uv run python -m analysis.build.tab_linear

Accuracy inside and outside the training range and their difference, means of three seeds; the best of every column
in bold. Rows: the CNN trained on the same views, read by its classification layer and from the nearest of 1,000
upright exemplars; the linear model with supervised prototypes and with the exemplar read-out. The largest spread over
the seeds goes into the caption (\\TABSPREADLIN, written by numbers_results.py), not into the cells.
Reads the records of cnn_linear_views, linear_supervised and linear_less_supervised on every set and the measurement
image_runs/cnn_exemplars.
"""
from __future__ import annotations

from pathlib import Path

from .. import paths
from .records import SETS, summarize_cnn_exemplars, summarize_linear
from .tabular import HEAD, HEADER, delta, spread


def table() -> tuple[list[str], dict[str, float]]:
    """The lines of the table, and the largest spread over seeds of its cells."""
    lines = [HEADER] + HEAD
    group = lambda name: name + " &" * (3 * len(SETS)) + r" \\"
    rows = {("CNN", "classification layer"): [summarize_linear("cnn_linear_views" + sfx, "direct") for sfx in SETS],
            ("CNN", "exemplar read-out"): [summarize_cnn_exemplars("cnn_linear_views" + sfx) for sfx in SETS],
            ("Linear", "supervised prototypes"): [summarize_linear("linear_supervised" + sfx) for sfx in SETS],
            ("Linear", "exemplar read-out"): [summarize_linear("linear_less_supervised" + sfx) for sfx in SETS]}
    # bold: the best accuracy of every column, as printed (a tie is bold in both rows)
    best = [{k: max(f"{stats[i][k][0]:.1f}" for stats in rows.values()) for k in ("in", "out")} for i in range(len(SETS))]
    assert all(len(f"{stats[i][k][0]:.1f}") == 4 for stats in rows.values() for i in range(len(SETS)) for k in ("in", "out"))   # so that the texts order as the numbers

    def row(label: str, stats: list[dict]) -> str:
        acc = lambda i, k: (lambda t: rf"\textbf{{{t}}}" if t == best[i][k] else t)(f"{stats[i][k][0]:.1f}")
        return rf"\quad {label} & " + " & ".join(f"{acc(i, 'in')} & {acc(i, 'out')} & {delta(st['in'][0], st['out'][0])}"
                                                  for i, st in enumerate(stats)) + r" \\"

    for (model, label), stats in rows.items():
        if label == "classification layer":
            lines.append(group("CNN (same views)"))
        if label == "supervised prototypes":
            lines += [r"\addlinespace[2pt]", group("Linear model")]
        lines.append(row(label, stats))
    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines, {"LIN": max(spread(stats) for stats in rows.values())}


def build(report: Path = paths.REPORT) -> None:
    (report / "tables").mkdir(parents=True, exist_ok=True)
    (report / "tables" / "tab_linear.tex").write_text("\n".join(table()[0]) + "\n")
    print("wrote tab_linear.tex")


if __name__ == "__main__":
    build()
