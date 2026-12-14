"""Copy the evaluation records the report uses from experiments/ into analysis/inputs/records/.

    uv run python -m analysis.collect

For every run listed here, the config and the listed record files of every seed are copied to the same path under
analysis/inputs/records/ as they have under experiments/ (experiments/cluster/mnist/models/<run>/seed0/eval_test.csv
-> analysis/inputs/records/cluster/mnist/models/<run>/seed0/eval_test.csv). Whatever else lies under records/ is
removed, so the folder holds what is listed and nothing more. The build stage reads only these copies; a figure that
needs another run needs it listed here.

The records were written by `energen eval` (runs on images: eval_test.csv, and eval_test_starts4sum.csv with
`--starts 4 --pick sum`) and at the end of a 3D training, by `energen clip` and by `energen vlm` (eval_val.csv).
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ebm.results import find_runs

from . import paths
from .build.records import FOUR_STARTS, SEEDS, SETS, on_set

TEST = "eval_test.csv"


def image_runs() -> dict[str, tuple[str, ...]]:
    """Runs on images under experiments/cluster -> the record files read of each."""
    runs: dict[str, tuple[str, ...]] = {}
    for sfx in SETS:                                             # the four image sets
        for run in ("cnn_linear_views", "linear_supervised", "linear_less_supervised"):
            runs[run + sfx] = (TEST,)
        runs[on_set("cnn_annealed_views", sfx)] = (TEST,)
        runs[on_set("cnn_annealed_views_every_pose", sfx)] = (TEST,)
        runs[on_set("annealed_supervised", sfx)] = (TEST, FOUR_STARTS)
        runs[on_set("annealed_less_supervised", sfx)] = (FOUR_STARTS,)
    runs["cnn_annealed_inputs_pose"] = (TEST,)                   # MNIST: the CNN given the pose of the model's inputs
    for reach in ("1x", "1_25x", "1_5x", "2x"):                  # MNIST: the limit of the training noise
        runs[f"annealed_supervised_reach{reach}"] = (TEST, FOUR_STARTS)
    for px in (32, 64, 96):                                      # STL-10 at three resolutions
        for run in ("annealed_supervised_resnet", "annealed_less_supervised_resnet", "annealed_supervised_plain"):
            runs[f"{run}{px}_stl10"] = (FOUR_STARTS,)
        for run in ("cnn_annealed_views_resnet", "cnn_annealed_views_every_pose_resnet"):
            runs[f"{run}{px}_stl10"] = (TEST,)
    return runs


# Runs on the 3D test: folder under experiments/ -> runs; of each, eval_val.csv.
SIM3D = {
    paths.CLUSTER / "sim3d": ["sim3d_vol_extrap_128_long", "sim3d_vol_extrap_128", "sim3d_vol_nce_only_128", "sim3d_vol_nodistill_128",
                              "sim3d_vol_fullpose_128", "sim3d_cnn_usual_128", "sim3d_cnn_every_pose_128", "sim3d_cnn_spans_128",
                              "sim3d_cnn_fullpose_128", "clip_l14_sim3d_128_probe"],
    paths.CLAUDE_RUNS: ["vlm_opus_sim3d_128_examples",      # one seed: the answers of one batch
                        "vlm_haiku_sim3d_128_examples"],    # read by the slides only (writing/report/slides/demo/figures3d.py)
}


def wanted() -> list[Path]:
    """Every file to copy, as a path under experiments/."""
    files = []
    for run, records in image_runs().items():
        seeds = find_runs(paths.CLUSTER, [run])
        if len(seeds) != SEEDS:
            raise FileNotFoundError(f"{run}: {len(seeds)} seeds under {paths.CLUSTER}, expected {SEEDS}")
        files += [r.path / name for r in seeds for name in ("config.yaml",) + records]
    for home, runs in SIM3D.items():
        for run in runs:
            seeds = sorted((home / run).glob("seed*"))
            if not seeds:
                raise FileNotFoundError(f"no seed of {run} under {home}")
            files += [seed / name for seed in seeds for name in ("config.yaml", "eval_val.csv")]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError("missing under experiments/: " + ", ".join(missing))
    return files


def main() -> None:
    files = wanted()
    kept, changed = set(), 0
    for source in files:
        target = paths.RECORDS / source.relative_to("experiments")
        kept.add(target)
        if not target.exists() or target.read_bytes() != source.read_bytes():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            changed += 1
    stale = [p for p in paths.RECORDS.rglob("*") if p.is_file() and p not in kept]
    for p in stale:
        p.unlink()
    for folder in sorted((p for p in paths.RECORDS.rglob("*") if p.is_dir()), reverse=True):
        if not any(folder.iterdir()):
            folder.rmdir()
    size = sum(p.stat().st_size for p in kept)
    print(f"{paths.RECORDS}: {len(kept)} files, {size / 1e6:.1f} MB; {changed} new or changed, {len(stale)} removed")


if __name__ == "__main__":
    main()
