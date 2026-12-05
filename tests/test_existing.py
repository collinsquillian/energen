"""ebm/existing.py: what submit_paper.sh finds under experiments/ before it submits; ebm/status.py, which reports it."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ebm import existing
from ebm.config import Config, resumable
from ebm.results import find_runs

ROOT = Path(__file__).resolve().parents[1]


def config(tmp_path: Path, name: str) -> Path:
    """configs/<name>.yaml with its runs kept under tmp_path."""
    raw = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())
    raw["out_dir"] = str(tmp_path / "experiments")
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def make_run(path: Path, seed: int, finished: bool = True, change=None) -> Path:
    cfg = Config.from_yaml(path)
    cfg.seed = seed
    saved = cfg.to_dict()
    if change:
        change(saved)
    run = cfg.run_dir
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "last.pt").write_bytes(b"")
    (run / "config.yaml").write_text(yaml.safe_dump(saved))
    (run / "train.log").write_text("10:00:00 run='x'\n10:00:01 step 200\n" + (f"10:00:02 done: {run}\n" if finished else ""))
    return run


@pytest.mark.parametrize("name", ["linear_supervised", "annealed_supervised", "cnn_annealed_views", "cnn_linear_views"])
def test_train_status_of_every_family(tmp_path, name):
    path = config(tmp_path, name)
    assert existing.train_status(path, 0) == "new"
    make_run(path, 0)
    assert existing.train_status(path, 0) == "done"
    make_run(path, 1, finished=False)
    assert existing.train_status(path, 1) == "resume"
    section = "annealed" if name.startswith("annealed") or "annealed_views" in name else "train"
    make_run(path, 2, change=lambda c: c[section].update(lr=c[section]["lr"] * 2))
    assert existing.train_status(path, 2) == "differs"


def test_more_epochs_resume_rather_than_count_as_done(tmp_path):
    path = config(tmp_path, "linear_supervised")
    make_run(path, 0, change=lambda c: c["train"].update(epochs=c["train"]["epochs"] - 5))
    assert existing.train_status(path, 0) == "resume"


def test_where_a_run_is_kept_and_its_device_do_not_make_it_another(tmp_path):
    path = config(tmp_path, "annealed_supervised")
    make_run(path, 0, change=lambda c: c.update(out_dir="./elsewhere", device="cuda"))
    assert existing.train_status(path, 0) == "done"


def test_runs_from_before_new_fields_count_as_theirs():
    """A linear run saved with the annealed section of its day (cap) is the same run; an annealed run
    saved before labels scored every input, so it is not a run with labels: inside."""
    linear = Config.from_yaml(ROOT / "configs/linear_supervised.yaml").to_dict()
    old = {**linear, "annealed": {"cap": 0, "pose": "given"}}
    old.pop("cnn")
    assert resumable(old, epochs=True) == resumable(linear, epochs=True)
    annealed = Config.from_yaml(ROOT / "configs/annealed_supervised.yaml").to_dict()
    before = {**annealed, "annealed": {k: v for k, v in annealed["annealed"].items() if k not in ("labels", "reach", "beyond")} | {"cap": 0}}
    assert resumable(before) == resumable({**annealed, "annealed": {**annealed["annealed"], "labels": "all"}})
    assert resumable(before) != resumable(annealed)


def test_eval_file_names_are_those_energen_eval_writes(tmp_path):
    annealed, linear, cnn = (config(tmp_path, n) for n in ("annealed_supervised", "linear_supervised", "cnn_annealed_views"))
    assert existing.eval_file(annealed, []) == "eval_test.csv"
    assert existing.eval_file(annealed, ["--starts", "4", "--pick", "sum"]) == "eval_test_starts4sum.csv"
    assert existing.eval_file(linear, ["--references", "exemplars"]) == "eval_test_exemplars.csv"
    assert existing.eval_file(cnn, []) == "eval_test.csv"


def test_eval_status_needs_the_records_in_every_seed_folder(tmp_path):
    path = config(tmp_path, "annealed_supervised")
    runs = [make_run(path, s) for s in (0, 1, 2)]
    args = ["--starts", "4", "--pick", "sum"]
    assert existing.eval_status(path, [0, 1], args) == "missing"
    for run in runs[:2]:
        (run / "eval_test_starts4sum.csv").write_text("x\n")
    assert existing.eval_status(path, [0, 1], args) == "missing"          # seed 2 is there too: eval runs every seed
    (runs[2] / "eval_test_starts4sum.csv").write_text("x\n")
    assert existing.eval_status(path, [0, 1], args) == "done" and existing.eval_status(path, [0], []) == "missing"


def test_command_line_loads_no_torch(tmp_path):
    path = config(tmp_path, "annealed_supervised")
    code = (f"import sys; from ebm.existing import main; main(['train', {str(path)!r}, '0']); "
            "main(['eval', " + repr(str(path)) + ", '0', '--', '--starts', '4']); assert 'torch' not in sys.modules")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["new", "missing"]


def test_status_counts_the_manifest_and_reads_the_logs_without_loading_torch(tmp_path):
    """`energen status` on a login node: done, running, not started and stopped tasks, and the time left."""
    path = config(tmp_path, "annealed_supervised")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / path.name).write_text(path.read_text())
    make_run(path, 0)
    for seed in (1, 3):
        make_run(path, seed, finished=False)
    out_dir, manifests = tmp_path / "experiments", tmp_path / "manifests"
    manifests.mkdir()
    (manifests / "train.tsv").write_text("".join(f"train\tconfigs/{path.name}\t{s}\n" for s in range(4)))
    (manifests / "eval_and_clip.tsv").write_text("eval\tannealed_supervised\t--starts 4 --pick sum\n")
    (out_dir / "slurm-7_1.out").write_text(
        "node=n1 gpu=NVIDIA L4\ntask=1 kind=train target=configs/annealed_supervised.yaml arg=1 restart=0/3\n"
        "10:01:00 step    400  slope 1.0000  30s  (0.10 s per step)  left 14h 22m\n")
    queue = [{"id": "7_1", "state": "R", "time": "1:00", "name": "energen-train", "reason": "n1"}]
    code = ("import sys; from pathlib import Path; from ebm import status; "
            f"status._query_squeue = lambda user=None: {queue!r}; "
            f"print(status.show_status(Path({str(tmp_path)!r}), Path({str(out_dir)!r}), Path({str(manifests)!r}))); "
            "assert 'torch' not in sys.modules")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert re.search(r"Trainings\s*:\s*4 total \|\s*1 done \|\s*1 running \|\s*1 not started \|\s*1 stopped", out), out
    assert "annealed_supervised [s3]" in out.split("Stopped early")[1].splitlines()[0]
    assert re.search(r"Eval & CLIP\s*:\s*1 total \|\s*0 done \|\s*0 running \|\s*1 not started", out), out
    assert re.search(r"7_1\s+1:00\s+L4\s+step 400\s+14h 22m", out), out
    assert "annealed_supervised [s1]" in out and "restart=" not in out, out      # the label ends before restart=


def test_the_suite_keeps_what_exists_and_moves_a_run_with_another_config_aside(tmp_path, monkeypatch):
    """scripts/paper_suite.py manifest, as launch_all.sh calls it by default: nothing is deleted."""
    monkeypatch.chdir(tmp_path)                              # the configs keep their runs under ./experiments
    path = ROOT / "configs/linear_supervised_fashion.yaml"
    done = make_run(path, 0)
    other = make_run(path, 1, change=lambda c: c["train"].update(lr=c["train"]["lr"] * 2))
    bystander = tmp_path / "experiments" / "rot3d" / "models" / "rot3d_latent" / "seed0"     # a run the suite never launches
    bystander.mkdir(parents=True)
    command = [sys.executable, str(ROOT / "scripts/paper_suite.py"), "manifest", "--blocks", "fashion", "--seeds", "0", "1",
               "--manifest-dir", "manifests"]
    task = "train\tconfigs/linear_supervised_fashion.yaml\t{}\n"

    subprocess.run(command + ["--plan"], check=True, capture_output=True)
    assert other.exists() and not (tmp_path / "manifests").exists()                         # a plan touches nothing

    out = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    tasks = (tmp_path / "manifests" / "train.tsv").read_text()
    assert task.format(1) in tasks and task.format(0) not in tasks                          # done is skipped
    moved = list((tmp_path / "experiments" / "superseded").glob("*/fashion/models/linear_supervised_fashion/seed1"))
    assert len(moved) == 1 and not other.exists() and "moved to" in out
    assert yaml.safe_load((moved[0] / "config.yaml").read_text())["train"]["lr"] == 2 * Config.from_yaml(path).train.lr
    assert (done / "checkpoints" / "last.pt").exists() and bystander.exists()
    assert existing.supersede(path, 5, "x") is None                                         # no such run: nothing to move


def test_runs_are_kept_in_their_group_and_found_by_name(tmp_path):
    path = config(tmp_path, "annealed_supervised")
    run = make_run(path, 0)
    assert run == tmp_path / "experiments" / "mnist" / "models" / "annealed_supervised" / "seed0"
    assert [r.path for r in find_runs(tmp_path / "experiments", ["annealed_supervised"])] == [run]
    assert existing.train_status(path, 0) == "done"


def test_a_run_from_before_groups_stays_put_until_regrouped(tmp_path):
    path = config(tmp_path, "linear_supervised")
    flat = tmp_path / "experiments" / "linear_supervised"
    (flat / "seed0").mkdir(parents=True)
    (flat / "seed0" / "config.yaml").write_text("x: 1\n")
    assert existing.run_dir(path, 1) == flat / "seed1"           # its other seeds go where seed 0 is
    assert existing.regroup(path, plan=True).endswith("mnist/models/linear_supervised") and flat.exists()
    existing.regroup(path)
    home = tmp_path / "experiments" / "mnist" / "models" / "linear_supervised"
    assert not flat.exists() and (home / "seed0" / "config.yaml").exists()
    assert existing.run_dir(path, 1) == home / "seed1" and existing.regroup(path) is None


def test_a_name_kept_in_two_folders_is_refused_and_superseded_runs_are_not_found(tmp_path):
    out = tmp_path / "experiments"
    for where in ("mnist/models", "superseded/20261128-000000/mnist/models", "elsewhere"):
        (out / where / "linear_supervised" / "seed0").mkdir(parents=True)
        (out / where / "linear_supervised" / "seed0" / "config.yaml").write_text("x: 1\n")
    with pytest.raises(ValueError, match="more than one folder"):
        find_runs(out, ["linear_supervised"])
    import shutil
    shutil.rmtree(out / "elsewhere")
    assert [r.path.parent for r in find_runs(out, ["linear_supervised"])] == [out / "mnist/models/linear_supervised"]
