"""Results: the run folder, and the figures and tables made from it.

    runs     what a run writes; reading it back; aggregation of evaluation records
    plots    figures
    tables   LaTeX tables

Training and evaluation only write records and this package only reads them,
so figures can be remade without a GPU and without rerunning anything.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .runs import IN_RANGE, READOUTS, Run, aggregate, find_runs, in_range_accuracy, over_seeds


def report(runs: list[Run], split: str, out: str | Path = "results",
           paper: str | Path | None = None) -> list[Path]:
    """Write every figure and table for these runs into out/; optionally copy them into the paper.
    """
    out = Path(out)
    written = _linear(runs, split, out) if runs else []

    if paper is not None:
        for path in written:
            target = Path(paper) / path.parent.name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    return written


def _linear(runs: list[Run], split: str, out: Path) -> list[Path]:
    from . import plots, tables                               # matplotlib only when figures are made

    records = pd.concat([r.selected(split) for r in runs], ignore_index=True)
    inferred = records[records.readout.isin(READOUTS)]        # a plain CNN infers no transformation
    figures = [plots.accuracy_by_angle(records, out / "figures" / f"accuracy_{split}.pdf")]
    if not inferred.empty:
        figures += [plots.steps_by_angle(inferred, out / "figures" / f"steps_{split}.pdf"),
                    plots.error_by_angle(inferred, out / "figures" / f"error_{split}.pdf")]
    if "rel_rotation" in inferred and inferred.n_rel.sum() > 0:
        figures.append(plots.tracking_by_angle(inferred, out / "figures" / f"tracking_{split}.pdf"))
    for name in inferred.run.unique():
        mine = [r for r in runs if r.name == name]
        metrics = pd.concat([r.metrics().assign(seed=r.seed) for r in mine], ignore_index=True)
        val = pd.concat([r.eval("val").assign(seed=r.seed) for r in mine], ignore_index=True)
        per_epoch = (metrics.step / metrics.epoch).iloc[0]
        figures.append(plots.training(metrics, val, out / "figures" / f"training_{name}.pdf", per_epoch))
    # the same checkpoints read against other references (`energen eval --references`): further rows of the table
    other = [r.eval(f"{split}_{refs}").assign(run=f"{r.name}, {refs}", seed=r.seed)
             for r in runs for refs in ("prototypes", "exemplars") if r.eval_path(f"{split}_{refs}").exists()]
    return figures + [tables.accuracy_table(pd.concat([records] + other, ignore_index=True),
                                            out / "tables" / f"accuracy_{split}.tex")]
