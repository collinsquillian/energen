"""What of a run already exists under experiments/: for the launch scripts on a login node (submit_paper.sh,
paper_suite.py, slurm_job.sh, slurm_array_task.sh) and for `energen status`.

Reads only config files and run folders (yaml and the standard library; torch is never loaded).

    python -m ebm.existing train <config.yaml> <seed>
        done     the run exists with exactly this config (epochs included) and trained to the end
        resume   it exists with this config but stopped early or is to train longer: training resumes it
        differs  it exists with another config: it has to be moved aside before training again
        new      there is no run yet
    python -m ebm.existing eval <config.yaml> <seed> [<seed> ...] -- [arguments of energen eval]
        done     every seed folder of the run holds the records this evaluation writes
        missing  otherwise
    python -m ebm.existing dir <config.yaml> <seed>
        the seed folder of the run (out_dir/group/name/seed<k>)
    python -m ebm.existing regroup [--plan] <config.yaml> [...]
        move runs kept straight under out_dir (from before groups) into their group; prints each move
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

from .config import Config, same_run, resumable


def run_dir(config: str | Path, seed: int) -> Path:
    cfg = Config.from_yaml(config)
    cfg.seed = seed
    return cfg.run_dir


def train_status(config: str | Path, seed: int) -> str:
    cfg = Config.from_yaml(config)
    cfg.seed = seed
    path = cfg.run_dir
    has_artifact = (path / "eval_val.csv").exists() if cfg.family == "clip" else (path / "checkpoints" / "last.pt").exists()
    if not has_artifact or not (path / "config.yaml").exists():
        return "new"                                         # training starts it afresh
    saved = yaml.safe_load((path / "config.yaml").read_text())
    wanted = cfg.to_dict()
    if resumable(saved) != resumable(wanted):
        return "differs"
    lines = [line for line in (path / "train.log").read_text().splitlines() if line.strip()] if (path / "train.log").exists() else []
    finished = bool(lines) and " done: " in lines[-1]        # the last line a training writes when it reaches its end
    return "done" if finished and same_run(saved, wanted) else "resume"


def eval_file(config: str | Path, args: list[str]) -> str:
    """The records file `energen eval <args>` writes into every seed folder of the run."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--split", default="test")
    p.add_argument("--references")
    p.add_argument("--starts", type=int)
    p.add_argument("--pick")
    a, _ = p.parse_known_args(args)
    cfg = Config.from_yaml(config)
    if cfg.family == "annealed":
        starts, pick = a.starts or cfg.annealed.starts, a.pick or cfg.annealed.pick
        return f"eval_{a.split}" + (f"_starts{starts}{pick}" if starts > 1 else "") + ".csv"
    if cfg.family == "linear" and a.references:
        return f"eval_{a.split}_{a.references}.csv"
    return f"eval_{a.split}.csv"


def eval_status(config: str | Path, seeds: list[int], args: list[str]) -> str:
    name = eval_file(config, args)
    folders = {run_dir(config, s) for s in seeds} | set(run_dir(config, 0).parent.glob("seed*"))
    return "done" if all((f / name).exists() for f in folders) else "missing"


def supersede(config: str | Path, seed: int, stamp: str) -> Path | None:
    """Move a run that has another config to <out_dir>/superseded/<stamp>/<group>/<name>/; where it went, if it was there."""
    cfg = Config.from_yaml(config)
    cfg.seed = seed
    run, base = cfg.run_dir, Path(cfg.out_dir)
    if not run.exists():
        return None
    to = base / "superseded" / stamp / run.parent.relative_to(base)
    to.mkdir(parents=True, exist_ok=True)
    shutil.move(str(run), str(to / run.name))
    return to / run.name


def regroup(config: str | Path, plan: bool = False) -> str | None:
    """Move out_dir/name to out_dir/group/name; what was moved, or why not, or None if nothing is to move."""
    cfg = Config.from_yaml(config)
    flat, home = Path(cfg.out_dir) / cfg.name, cfg.home
    if not cfg.group or not flat.is_dir():
        return None
    if home.exists():
        return f"{flat} left as is: {home} exists too"
    if not plan:
        home.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(flat), str(home))
    return f"{flat} -> {home}"


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["train"] and len(argv) == 3:
        print(train_status(argv[1], int(argv[2])))
    elif argv[:1] == ["eval"] and len(argv) >= 3:
        rest = argv[2:]
        cut = rest.index("--") if "--" in rest else len(rest)
        print(eval_status(argv[1], [int(s) for s in rest[:cut]], rest[cut + 1:]))
    elif argv[:1] == ["dir"] and len(argv) == 3:
        print(run_dir(argv[1], int(argv[2])))
    elif argv[:1] == ["regroup"] and len(argv) >= 2:
        plan = "--plan" in argv
        for config in (a for a in argv[1:] if a != "--plan"):
            if (moved := regroup(config, plan)):
                print(("would move " if plan and "->" in moved else "") + moved)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
