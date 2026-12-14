"""The folders of the analysis, relative to the repository root, from which every command is run."""
from __future__ import annotations

from pathlib import Path

# Read by the measure stage and by collect only; not tracked.
CLUSTER = Path("experiments/cluster")            # the runs trained on the cluster, as copied back
CLAUDE_RUNS = Path("experiments/rot3d/sim3d")    # the Claude runs on the 3D test: sent from the Mac, in no cluster download
DATASETS = Path("data")

# The hand-over, tracked: everything the build stage reads.
INPUTS = Path("analysis/inputs")
RECORDS = INPUTS / "records"                     # mirrors experiments/: <run folder>/seed<k>/{config.yaml, eval_*.csv}
MEASUREMENTS = INPUTS / "measurements"           # one file or folder per measure step, named after the step

# Written by the build stage, where the report reads it: <REPORT>/figures and <REPORT>/tables.
REPORT = Path("writing/report")


def measurement(relative: str) -> Path:
    """A file of the measure stage; if it is missing, the error names the step that writes it."""
    path = MEASUREMENTS / relative
    if not path.exists():
        step = relative.split("/")[0].removesuffix(".npz")
        raise FileNotFoundError(f"{path} is missing: `bash analysis/rebuild.sh {step}` measures it (needs experiments/ and data/)")
    return path


def measurements(folder: str, pattern: str, count: int) -> list[Path]:
    """The files of a measurement folder that match `pattern`, sorted; there must be `count` of them."""
    files = sorted((MEASUREMENTS / folder).glob(pattern))
    if len(files) != count:
        step = folder.split("/")[0]
        raise FileNotFoundError(f"{len(files)} files {pattern} in {MEASUREMENTS / folder}, expected {count}: "
                                f"`bash analysis/rebuild.sh {step}` measures them (needs experiments/ and data/)")
    return files
