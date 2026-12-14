"""numbers.tex: the number macros of the linear and the annealed model that the report quotes (Sections 4.1 and 4.2).

    uv run python -m analysis.build.numbers

Per cent correct, means of three seeds, inside (`IN`) and outside (`OUT`) the training range. numbers_results.tex
(numbers_results.py) holds the other macros of the results.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import paths
from .records import FOUR_STARTS, accuracy, landscapes, on_set, plain, records, search

HEADER = "% written by analysis/build/numbers.py; regenerate rather than edit"


def macros() -> dict[str, float]:
    def linear(found: pd.DataFrame, readout: str) -> tuple[float, float]:
        r = found[found.readout == readout].assign(outside=lambda d: d.tag == "extrap")
        t = accuracy(r, ["outside"]).set_index("outside")["mean"]
        return t[False], t[True]

    def annealed(run: str, file: str = "eval_test.csv", correct: str = "correct") -> tuple[float, float]:
        t = accuracy(records(run, file), ["inside"], correct).set_index("inside")["mean"]
        return t[True], t[False]

    m: dict[str, float] = {}
    p = plain("linear_less_supervised")
    m["PLAININ"], m["PLAINOUT"] = linear(p, "descent")
    L = landscapes()
    m["PLAINFOUND"], m["SMOOTHFOUND"] = L["plain_found"], L["found"]
    m["SMOOTHIN"], m["SMOOTHOUT"] = linear(records("linear_less_supervised"), "descent")
    m["GRIDOUT"] = linear(records("linear_less_supervised"), "grid")[1]
    m["CNNIN"], m["CNNOUT"] = linear(records("cnn_linear_views"), "direct")
    m["SEARCHIN"], m["SEARCHOUT"] = linear(search(), "direct")
    for name, s in (("LINFASHION", "_fashion"), ("LINCIFAR", "_cifar")):
        m[name] = linear(records("linear_less_supervised" + s), "descent")[0]
    m["ANNIN"], m["ANNOUT"] = annealed("annealed_supervised")
    m["NODOUT"] = annealed("annealed_supervised", correct="first_look")[1]
    m["VIEWSOUT"] = annealed("cnn_annealed_views")[1]
    m["WITHHELD"] = (annealed("annealed_supervised", FOUR_STARTS)[1]
                     - annealed("annealed_less_supervised", FOUR_STARTS)[1])
    m["POSECNN"] = annealed("cnn_annealed_inputs_pose")[1]
    for name, sfx in (("MNIST", ""), ("FASHION", "_fashion"), ("KMNIST", "_kmnist"), ("CIFAR", "_cifar")):   # outside the spans
        m["FOUR" + name] = annealed(on_set("annealed_supervised", sfx), FOUR_STARTS)[1]
        m["EVERY" + name] = annealed(on_set("cnn_annealed_views_every_pose", sfx))[1]
    return m


def build(report: Path = paths.REPORT) -> None:
    (report / "figures").mkdir(parents=True, exist_ok=True)
    (report / "figures" / "numbers.tex").write_text(HEADER + "\n" + "".join(f"\\newcommand{{\\{k}}}{{{v:.1f}}}\n" for k, v in macros().items()))
    print("wrote numbers.tex")


if __name__ == "__main__":
    build()
