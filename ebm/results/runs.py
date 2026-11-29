"""The run folder: what a run writes, and how it is read back and aggregated.

    experiments/<group>/<name>/seed<k>/     group as the config names it, e.g. mnist/models
        config.yaml         the full resolved config
        train.log
        metrics.jsonl       one line per logged training step
        eval_val.csv        evaluation records, one block per validation during training
        eval_<split>.csv    records of `energen eval` for the selected checkpoint
        best.json           step and metric of the selected checkpoint
        checkpoints/        last.pt (resume) and best.pt (selected on in-range validation)

Evaluation records are counts and sums (see ebm/eval.py), so they can be added
up over classes, angles and seeds exactly; rates are formed only at the end.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

READOUTS = ("grid", "descent")
IN_RANGE = ("seen", "interp")


class Run:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    @property
    def name(self) -> str:
        return self.path.parent.name

    @property
    def seed(self) -> int:
        return int(self.path.name.removeprefix("seed"))

    @property
    def config_path(self) -> Path:
        return self.path / "config.yaml"

    @property
    def metrics_path(self) -> Path:
        return self.path / "metrics.jsonl"

    @property
    def best_path(self) -> Path:
        return self.path / "best.json"

    def checkpoint(self, which: str) -> Path:
        return self.path / "checkpoints" / f"{which}.pt"

    def eval_path(self, split: str) -> Path:
        return self.path / f"eval_{split}.csv"

    # --- writing ---

    def write_config(self, cfg: dict) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    def log_metrics(self, record: dict) -> None:
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def append_eval(self, split: str, records: pd.DataFrame) -> None:
        path = self.eval_path(split)
        records.to_csv(path, mode="a", header=not path.exists(), index=False)

    def write_eval(self, split: str, records: pd.DataFrame) -> None:
        records.to_csv(self.eval_path(split), index=False)

    def write_best(self, best: dict) -> None:
        self.best_path.write_text(json.dumps(best, indent=2))

    def truncate(self, step: int) -> None:
        """Drop everything logged after `step`: a killed job may have written past its last checkpoint."""
        if self.metrics_path.exists():
            kept = [l for l in self.metrics_path.read_text().splitlines() if json.loads(l)["step"] <= step]
            self.metrics_path.write_text("".join(l + "\n" for l in kept))
        if self.eval_path("val").exists():
            records = self.eval("val")
            self.write_eval("val", records[records.step <= step])

    # --- reading ---

    def read_config(self) -> dict:
        return yaml.safe_load(self.config_path.read_text())

    def metrics(self) -> pd.DataFrame:
        return pd.read_json(self.metrics_path, lines=True)

    def eval(self, split: str) -> pd.DataFrame:
        return pd.read_csv(self.eval_path(split))

    def best(self) -> dict | None:
        return json.loads(self.best_path.read_text()) if self.best_path.exists() else None

    def selected(self, split: str) -> pd.DataFrame:
        """Records of the selected checkpoint: for val, the block of the best step."""
        records = self.eval(split)
        if split == "val":
            records = records[records.step == self.best()["step"]]
        return records.assign(run=self.name, seed=self.seed)


def find_runs(out_dir: str | Path, names: list[str]) -> list[Run]:
    """Every seed of every named run under out_dir: straight under it or in a group of up to three
    folders (out_dir/<group>/<name>), outside out_dir/superseded. A name kept in two places is refused."""
    out, runs = Path(out_dir), []
    for name in names:
        homes = {p.parent.parent for pattern in (name, f"*/{name}", f"*/*/{name}", f"*/*/*/{name}")
                 for p in out.glob(f"{pattern}/seed*/config.yaml") if "superseded" not in p.relative_to(out).parts}
        if len(homes) > 1:
            raise ValueError(f"{name} is kept in more than one folder: {sorted(map(str, homes))}; move one or pass --out-dir")
        runs += [Run(p) for home in homes for p in sorted(home.glob("seed*")) if (p / "config.yaml").exists()]
    missing = set(names) - {r.name for r in runs}
    if missing:
        raise FileNotFoundError(f"no runs under {out_dir} for {sorted(missing)}")
    return runs


def aggregate(records: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Add the counts up within each group of `by`, then form the rates."""
    sums = [c for c in records.columns
            if c in ("n", "correct", "steps", "capped", "n_rel") or c.startswith(("err_", "rel_"))]
    out = records.groupby(by, as_index=False, sort=False)[sums].sum(min_count=1)
    out["accuracy"] = out.correct / out.n
    out["mean_steps"] = out.steps / out.n
    for c in sums:
        if c.startswith("err_"):
            out["mean_" + c] = out[c] / out.n
        if c.startswith("rel_"):                                 # tracking: the untransformed view does not count
            out["mean_" + c] = out[c] / out.n_rel
    return out


def over_seeds(records: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    """Mean and sample spread of a rate across the seeds of each run, per group of `by`."""
    per_seed = aggregate(records, ["run", "seed"] + by)
    stats = per_seed.groupby(["run"] + by, as_index=False, sort=False)[value].agg(["mean", "std", "count"])
    return stats.rename(columns={"count": "seeds"})


def in_range_accuracy(records: pd.DataFrame, readout: str) -> float:
    """Accuracy over the seen and interpolation states only: the quantity models are selected on."""
    rows = records[(records.readout == readout) & records.tag.isin(IN_RANGE)]
    return float(rows.correct.sum() / rows.n.sum())
