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

    Runs of the linear model and of the annealed model are reported separately:
    their records hold different things. A plain CNN baseline (family: cnn) is reported
    with the model whose views it was trained and scored on. Runs on objects under 3D
    rotation (family: rot3d), and the models asked on the same test (vlm, clip), have a table
    of their own, from the records of held-out objects.
    """
    out = Path(out)

    def family(r: Run) -> str:
        cfg = r.read_config()
        return cfg["cnn"]["views"] if cfg.get("family") == "cnn" else cfg.get("family", "linear")

    linear, annealed = [r for r in runs if family(r) == "linear"], [r for r in runs if family(r) == "annealed"]
    rot3d = [r for r in runs if family(r) in ("rot3d", "vlm", "clip") and r.eval_path("val").exists()]   # vlm, clip: models asked on the same test
    written = (_linear(linear, split, out) if linear else []) + (_annealed(annealed, split, out) if annealed else [])
    written += _rot3d(rot3d, out) if rot3d else []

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


def _annealed(runs: list[Run], split: str, out: Path) -> list[Path]:
    from . import plots, tables

    # eval_<split>.csv holds one descent per view; eval_<split>_starts<n><pick>.csv several (`energen eval --starts`)
    records = pd.concat([pd.read_csv(path).assign(run=r.name, seed=r.seed)
                         for r in runs for path in sorted(r.path.glob(f"eval_{split}*.csv"))], ignore_index=True)
    return [plots.annealed_by_value(records[records.starts == records.starts.min()],
                                    out / "figures" / f"annealed_{split}.pdf"),
            tables.annealed_table(records, out / "tables" / f"annealed_{split}.tex")]


def _rot3d(runs: list[Run], out: Path) -> list[Path]:
    import json

    from . import tables

    records = pd.concat([r.eval("val").assign(run=r.name, seed=r.seed) for r in runs], ignore_index=True)
    ends = []                                                 # where the blind descent ends (latent runs): result.json
    for r in runs:
        found = json.loads((r.path / "result.json").read_text()).get("ends") if (r.path / "result.json").exists() else None
        if found:
            ends.append({"run": r.name, "seed": r.seed, **{k: found["all"][k]["share"] / 100 for k in ("stand", "side", "down")}})
    return tables.rot3d_table(records, pd.DataFrame(ends, columns=["run", "seed", "stand", "side", "down"]), out / "tables" / "rot3d_val.tex")
