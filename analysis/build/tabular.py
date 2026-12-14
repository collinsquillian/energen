"""What the three tables of the report share: the header over the four image sets, and the difference column."""
from __future__ import annotations

from .records import SETS

HEADER = "% written by analysis/build; regenerate rather than edit"

# in, out and their difference under the name of every image set
HEAD = [r"\begin{tabular}{l" + "ccr" * len(SETS) + "}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in SETS.values()) + r" \\",
        " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(SETS))),
        " & " + " & ".join(r"in & out & \multicolumn{1}{c}{$\Delta$}" for _ in SETS) + r" \\", r"\midrule"]


def delta(vin: float, vout: float) -> str:
    """Outside minus inside, of the two printed numbers, so that every row adds up for the reader (taken before
    rounding, a third of the differences would be 0.1 off the columns beside them)."""
    d = round(float(f"{vout:.1f}") - float(f"{vin:.1f}"), 1)
    return "0.0" if d == 0 else f"${'+' if d > 0 else '-'}{abs(d):.1f}$"


def spread(stats: list[dict], keys: tuple[str, ...] = ("in", "out")) -> float:
    """The largest spread over seeds among the entries of a row."""
    return max(s[k][1] for s in stats for k in keys)
