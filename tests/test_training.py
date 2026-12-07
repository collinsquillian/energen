from __future__ import annotations

import json
import logging
import math

import pandas as pd
import pytest
import torch
import yaml

from conftest import synthetic
from ebm.cli import main
from ebm.config import Config, DataConfig, DescentConfig, StateSpec, TrainConfig
from ebm.data import build_data, sources
from ebm.eval import evaluate, tracking_error, transformation_error
from ebm.model import build_model
from ebm.results import Run, aggregate, find_runs, in_range_accuracy, over_seeds, report
from ebm.train import train

LOG = logging.getLogger("test")
RAD = math.pi / 180


def tiny(out_dir, name: str = "tiny", **train_fields) -> Config:
    """500 synthetic training images, 10 steps per epoch, 20 validation images at 12 angles."""
    cfg = Config(name=name, out_dir=str(out_dir))
    cfg.data = DataConfig(val_size=100, batch_size=50, eval_images=20, eval_batch_size=256,
                          eval_states={"rotation": StateSpec([[-180, 180]], 30)})
    cfg.model.channels = [8, 16]
    cfg.model.descent = DescentConfig(max_steps=5)
    cfg.train = TrainConfig(**{"epochs": 2, "log_every": 5, **train_fields})
    return cfg


def fit(cfg: Config) -> Run:
    torch.manual_seed(cfg.seed)
    return train(cfg, torch.device("cpu"), LOG)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One finished two-epoch run, shared by the tests that only read it."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sources, "_official", lambda cfg, train: synthetic(600 if train else 100, 28, int(train)))
        yield fit(tiny(tmp_path_factory.mktemp("runs")))


# --- evaluation --------------------------------------------------------------

def test_transformation_error_takes_the_short_way_round():
    t, phi = torch.tensor([[170.], [-30.], [10.]]) * RAD, torch.tensor([[170.], [30.], [50.]]) * RAD
    circle = transformation_error(t, phi, torch.tensor([2 * math.pi]))
    assert torch.allclose(circle / RAD, torch.tensor([[20.], [0.], [60.]]), atol=1e-3)
    line = transformation_error(t, phi, torch.tensor([0.]))
    assert torch.allclose(line / RAD, torch.tensor([[340.], [0.], [60.]]), atol=1e-3)


def test_tracking_error_ignores_the_tilt_an_image_starts_with():
    circle = torch.tensor([2 * math.pi])
    phi = torch.tensor([[30.], [30.], [170.]]) * RAD            # the views are turned by this much
    t_rest = torch.tensor([[8.], [8.], [-5.]]) * RAD            # what the model says about the unrotated views
    t = torch.tensor([[-22.], [-30.], [175.]]) * RAD
    against_label = transformation_error(t, phi, circle) / RAD
    following = tracking_error(t, t_rest, phi, circle) / RAD
    assert torch.allclose(against_label, torch.tensor([[8.], [0.], [15.]]), atol=1e-3)
    assert torch.allclose(following, torch.tensor([[0.], [8.], [10.]]), atol=1e-3)


def test_evaluation_counts_every_view_once_per_readout(official, tmp_path):
    cfg = tiny(tmp_path)
    data, model = build_data(cfg), build_model(cfg)
    records = evaluate(model, data.probes["val"], cfg.model.descent, "val", 7)
    assert set(records.readout) == {"grid", "descent"} and set(records.step) == {7}
    for readout, rows in records.groupby("readout"):
        assert rows.n.sum() == 20 * 12
        assert (rows.groupby("rotation").n.sum() == 20).all()
        assert sorted(rows.rotation.unique()) == list(range(-180, 180, 30))
    assert (records.correct <= records.n).all() and (records.err_rotation <= 180 * records.n + 1e-6).all()
    grid, descent = records[records.readout == "grid"], records[records.readout == "descent"]
    levels = cfg.model.descent.blur_levels + 1                  # max_steps counts per level
    assert grid.steps.isna().all() and (descent.steps <= 5 * levels * descent.n).all()
    unrotated = records.rotation == 0
    assert (records.n_rel[unrotated] == 0).all() and (records.rel_rotation[unrotated] == 0).all()
    assert (records.n_rel[~unrotated] == records.n[~unrotated]).all()
    assert (records.rel_rotation <= 180 * records.n_rel + 1e-6).all()
    followed = aggregate(records, ["readout"]).set_index("readout")
    assert (followed.mean_rel_rotation == followed.rel_rotation / (20 * 11)).all()
    assert set(records.loc[records.rotation.abs() <= 60, "tag"]) == {"seen"}
    assert set(records.loc[records.rotation.abs() > 60, "tag"]) == {"extrap"}


# --- records -----------------------------------------------------------------

def records(**columns) -> pd.DataFrame:
    return pd.DataFrame(columns)


def test_selection_ignores_out_of_range_states():
    r = records(readout=["descent"] * 3 + ["grid"], tag=["seen", "interp", "extrap", "seen"],
                n=[10, 10, 100, 10], correct=[9, 7, 0, 1])
    assert in_range_accuracy(r, "descent") == pytest.approx(0.8)
    assert in_range_accuracy(r, "grid") == pytest.approx(0.1)


def test_rates_are_formed_after_adding_up_and_spread_is_over_seeds():
    r = records(run="a", seed=[0, 0, 1, 1], tag="seen", readout="grid", cls=[0, 1, 0, 1],
                n=[10, 30, 10, 30], correct=[10, 0, 10, 30], steps=float("nan"))
    assert aggregate(r, ["seed"]).accuracy.tolist() == [0.25, 1.0]     # not the mean of 1.0 and 0.0
    stats = over_seeds(r, ["tag", "readout"], "accuracy").iloc[0]
    assert stats["mean"] == pytest.approx(0.625) and stats["seeds"] == 2
    assert stats["std"] == pytest.approx(0.75 / math.sqrt(2))


# --- training ----------------------------------------------------------------

def test_training_writes_the_run_folder(trained):
    assert trained.path.name == "seed0" and trained.name == "tiny"
    for path in (trained.config_path, trained.metrics_path, trained.eval_path("val"), trained.best_path,
                 trained.checkpoint("last"), trained.checkpoint("best")):
        assert path.exists(), path
    assert trained.metrics().step.tolist() == [5, 10, 15, 20]
    val = trained.eval("val")
    assert sorted(val.step.unique()) == [10, 20] and (val.groupby(["step", "readout"]).n.sum() == 240).all()
    best = trained.best()
    assert best["step"] in (10, 20) and best["select_on"] == "descent"
    assert best["metric"] == pytest.approx(in_range_accuracy(val[val.step == best["step"]], "descent"))
    assert set(trained.selected("val").step) == {best["step"]}
    assert Config.from_yaml(trained.config_path) == tiny(trained.path.parent.parent)


def test_a_resumed_run_ends_where_an_uninterrupted_one_does(official, trained, tmp_path):
    fit(tiny(tmp_path, epochs=1))
    resumed = fit(tiny(tmp_path, epochs=2))
    want = torch.load(trained.checkpoint("last"))
    got = torch.load(resumed.checkpoint("last"))
    assert got["step"] == want["step"] == 20
    for name, weight in want["model"].items():
        assert torch.equal(got["model"][name], weight), name
    assert resumed.metrics().step.tolist() == [5, 10, 15, 20]
    pd.testing.assert_frame_equal(resumed.eval("val"), trained.eval("val"))


def test_resuming_drops_records_written_after_the_checkpoint(official, tmp_path):
    run = fit(tiny(tmp_path, epochs=1))
    run.log_metrics({"step": 13, "epoch": 1.3})                 # as if killed between checkpoints
    resumed = fit(tiny(tmp_path, epochs=2))
    assert resumed.metrics().step.tolist() == [5, 10, 15, 20]


def test_a_run_killed_between_validations_resumes_from_the_last_epoch(official, trained, tmp_path, monkeypatch):
    def killed(*args, **kwargs):
        raise KeyboardInterrupt
    with monkeypatch.context() as patch:                        # validates once, after epoch 2, and dies there
        patch.setattr("ebm.train.evaluate", killed)
        with pytest.raises(KeyboardInterrupt):
            fit(tiny(tmp_path, eval_every=2))
    assert torch.load(tmp_path / "tiny/seed0/checkpoints/last.pt")["step"] == 10
    resumed = fit(tiny(tmp_path, eval_every=2))
    want, got = torch.load(trained.checkpoint("last")), torch.load(resumed.checkpoint("last"))
    assert got["step"] == 20 and resumed.eval("val").step.unique().tolist() == [20]
    for name, weight in want["model"].items():
        assert torch.equal(got["model"][name], weight), name


def test_a_run_folder_refuses_a_different_config(official, tmp_path):
    fit(tiny(tmp_path, epochs=1))
    with pytest.raises(ValueError, match="different config"):
        fit(tiny(tmp_path, epochs=1, lr=5e-4))


def test_less_supervised_run_ends_with_one_validation_against_exemplars(official, tmp_path):
    cfg = tiny(tmp_path, name="less", select_on="last", lr_ramp=5)
    cfg.loss.land, cfg.loss.change = 0.0, "inferred"
    cfg.model.latent.length = 5.0
    cfg.model.readout.references, cfg.model.readout.exemplars = "exemplars", 50
    run = fit(cfg)
    val, best = run.eval("val"), run.best()
    assert best["select_on"] == "last" and best["step"] == 20 and run.checkpoint("best").exists()
    assert (val[val.step == 20].groupby("readout").n.sum() == 240).all()
    # one direction a readout and step (eval.py decides it for each readout; after 20 steps the two need not agree:
    # with other seeds, or other images, they do not)
    assert set(val.mirrored) <= {0, 1} and val.groupby(["step", "readout"]).mirrored.nunique().max() == 1
    assert "change_slope" in run.metrics().columns
    saved = torch.load(run.checkpoint("last"))["model"]
    assert saved["change_rms"] > 0 and saved["unit"] > 0


# --- report and command line -------------------------------------------------

def test_report_is_built_from_the_records(trained, tmp_path):
    written = report([trained], "val", tmp_path / "results", paper=tmp_path / "paper")
    assert sorted(p.name for p in written) == ["accuracy_val.pdf", "accuracy_val.tex", "error_val.pdf",
                                               "steps_val.pdf", "tracking_val.pdf", "training_tiny.pdf"]
    assert all(p.stat().st_size > 500 for p in written if p.suffix == ".pdf")
    assert (tmp_path / "paper/figures/accuracy_val.pdf").exists()
    assert (tmp_path / "paper/tables/accuracy_val.tex").exists()
    acc = aggregate(trained.selected("val"), ["readout", "tag"]).set_index(["readout", "tag"]).accuracy
    table = (tmp_path / "results/tables/accuracy_val.tex").read_text()
    row = next(line for line in table.splitlines() if line.startswith("tiny"))
    cells = [f"{100 * acc[(r, t)]:.1f}" for r in ("grid", "descent") for t in ("seen", "extrap")]
    assert row == "tiny & 1 & " + " & ".join(cells) + " \\\\"


def test_commands_run_end_to_end(official, tmp_path, monkeypatch):
    monkeypatch.setattr("ebm.utils.pick_device", lambda pref="auto": torch.device("cpu"))
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(tiny(tmp_path / "experiments", name="cli", epochs=1).to_dict()))
    for seed in (0, 1):
        main(["train", "--config", str(config), "--seed", str(seed)])
    runs = find_runs(tmp_path / "experiments", ["cli"])
    assert [r.seed for r in runs] == [0, 1] and (runs[0].path / "train.log").exists()
    main(["eval", "--run", "cli", "--out-dir", str(tmp_path / "experiments")])
    test = runs[0].eval("test")
    assert set(test.split) == {"test"} and test.groupby("readout").n.sum().tolist() == [240, 240]
    main(["report", "--runs", "cli", "--out-dir", str(tmp_path / "experiments"),
          "--results", str(tmp_path / "results")])
    table = (tmp_path / "results/tables/accuracy_test.tex").read_text()
    assert "cli & 2 & " in table and "$\\pm$" in table
    assert json.loads(runs[1].best_path.read_text())["step"] == 10
    with pytest.raises(FileNotFoundError):
        find_runs(tmp_path / "experiments", ["missing"])


def test_log_lines_say_what_is_left(monkeypatch):
    """The end of a training's log lines: time spent, per step of this job, and left for the steps to come."""
    from ebm import utils

    clock = [1000.0]
    monkeypatch.setattr(utils.time, "time", lambda: clock[0])
    pace = utils.Pace(88000, 240000)                         # a run resumed at step 88,000
    clock[0] += 170.0
    text = pace(88500)                                       # 500 steps in 170 s: 0.34 s each, 151,500 to go
    assert text == "170s  (0.34 s per step)  left 14h 18m"
    assert pace(240000) == "170s  (0.00 s per step)"         # nothing left at the last step
    assert [utils.span(s) for s in (40, 1380, 51510, 97200)] == ["40s", "23m", "14h 18m", "1d 03h"]
