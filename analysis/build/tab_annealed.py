"""tab_annealed.tex (Table 2 of the report): the annealed model and its CNNs under rotation, zoom and shift, on the
four image sets (on CIFAR-10 the runs with the residual network).

    uv run python -m analysis.build.tab_annealed

Accuracy inside and outside the training ranges and their difference, means of three seeds. Rows: the CNN trained on
the same views; the model without its descent, with one descent, with four starts, and with four starts when trained
without the pose; the CNN trained on every tested pose. The largest spread over the seeds goes into the caption
(\\TABSPREADANN, written by numbers_results.py), not into the cells.
Reads the records of cnn_annealed_views, annealed_supervised, annealed_less_supervised and
cnn_annealed_views_every_pose on every set.
"""
from __future__ import annotations

from pathlib import Path

from .. import paths
from .records import FOUR_STARTS, SETS, on_set, summarize_annealed
from .tabular import HEAD, HEADER, delta, spread


def table() -> tuple[list[str], dict[str, float]]:
    """The lines of the table, and the largest spread over seeds of its cells."""
    lines, widest = [HEADER] + HEAD, 0.0
    for label, base, fname, col in [
        ("CNN (same views)", "cnn_annealed_views", "eval_test.csv", "correct"),
        ("head", "Annealed model", "", ""),
        (r"\quad without descent", "annealed_supervised", "eval_test.csv", "first_look"),
        (r"\quad one descent", "annealed_supervised", "eval_test.csv", "correct"),
        (r"\quad four starts", "annealed_supervised", FOUR_STARTS, "correct"),
        (r"\quad four starts, trained without the pose", "annealed_less_supervised", FOUR_STARTS, "correct"),
        ("CNN (oracle)", "cnn_annealed_views_every_pose", "eval_test.csv", "correct"),
    ]:
        if label == "head":
            lines.append(r"\addlinespace[2pt]")
            lines.append(base + " &" * (3 * len(SETS)) + r" \\")
            continue
        if label == "CNN (oracle)":
            lines.append(r"\addlinespace[2pt]")
        stats = [summarize_annealed(on_set(base, sfx), fname, col) for sfx in SETS]
        widest = max(widest, spread(stats))
        lines.append(f"{label} & " + " & ".join(f"{s['in'][0]:.1f} & {s['out'][0]:.1f} & {delta(s['in'][0], s['out'][0])}" for s in stats) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return lines, {"ANN": widest}


def build(report: Path = paths.REPORT) -> None:
    (report / "tables").mkdir(parents=True, exist_ok=True)
    (report / "tables" / "tab_annealed.tex").write_text("\n".join(table()[0]) + "\n")
    print("wrote tab_annealed.tex")


if __name__ == "__main__":
    build()
