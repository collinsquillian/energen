"""The plain CNN baseline: matched to its model, trained and scored on the model's views."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import pytest
import torch
import yaml

from conftest import devices, synthetic
from ebm import annealed, cnn
from ebm.cli import main
from ebm.config import AnnealedConfig, CnnConfig, Config, DataConfig, StateSpec, TrainConfig, WarpKind
from ebm.data import BaseImages, build_data
from ebm.model import build_model
from ebm.results import find_runs

ROOT = Path(__file__).resolve().parent.parent
LOG = logging.getLogger("test")
DEG = math.pi / 180
ANNEALED_READ = ("kinds", "spread", "scale", "steps", "batch", "lr", "lr_ramp", "decay", "eval_images", "eval_batch")


def fit(cfg: Config):
    torch.manual_seed(cfg.seed)                                              # as `energen train` seeds before building
    return cnn.train(cfg, torch.device("cpu"), LOG)


# --- matched to the model -------------------------------------------------------------

INPUTS_READ = ("pose", "reach", "beyond", "levels", "wide", "narrow")                 # what draws the annealed network's inputs
SHAPE = {"cnn_annealed_views": CnnConfig("annealed", "spans"), "cnn_annealed_views_every_pose": CnnConfig("annealed", "tested"),
         "cnn_annealed_inputs_pose": CnnConfig("annealed", "inputs", "pose"),
         "cnn_annealed_inputs_labelled": CnnConfig("annealed", "inputs", "label"),
         **{f"cnn_annealed_inputs_pose_reach{r}": CnnConfig("annealed", "inputs", "pose")
            for r in ("1x", "2x_beyond50")}}                                  # the matched CNN at the ends of the curves


@pytest.mark.parametrize("name", list(SHAPE))
def test_annealed_view_config_reads_what_the_annealed_model_has(name):
    matched = "annealed_supervised" + (name[name.index("_reach"):] if "_reach" in name else "")   # the same reach
    base, model = Config.from_yaml(ROOT / f"configs/{name}.yaml"), Config.from_yaml(ROOT / f"configs/{matched}.yaml")
    assert base.family == "cnn" and base.cnn == SHAPE[name]
    assert base.data == model.data
    read = ANNEALED_READ + (INPUTS_READ if "inputs" in name else ())
    assert {f: getattr(base.annealed, f) for f in read} == {f: getattr(model.annealed, f) for f in read}


def test_linear_view_config_reads_what_the_linear_model_has():
    base, model = Config.from_yaml(ROOT / "configs/cnn_linear_views.yaml"), Config.from_yaml(ROOT / "configs/linear_supervised.yaml")
    assert base.family == "cnn" and base.cnn.views == "linear"
    assert base.data == model.data
    assert (base.model.channels, base.model.latent) == (model.model.channels, model.model.latent)
    read = ("epochs", "lr", "lr_ramp", "eval_every")
    assert {f: getattr(base.train, f) for f in read} == {f: getattr(model.train, f) for f in read}
    assert base.train.select_on == "direct"


def test_the_network_is_that_of_the_model_it_is_compared_with():
    count = lambda m: sum(p.numel() for p in m.parameters())
    a = Config.from_yaml(ROOT / "configs/cnn_annealed_views.yaml")
    net, _, _ = annealed.build(Config.from_yaml(ROOT / "configs/annealed_supervised.yaml"), torch.device("cpu"))
    embedding = (net.level.num_embeddings - 1) * net.level.embedding_dim           # one level instead of ten
    assert count(cnn.Classifier(a)) == count(net) - embedding
    posed = Config.from_yaml(ROOT / "configs/cnn_annealed_inputs_pose.yaml")
    assert count(cnn.Classifier(posed)) == count(net) - embedding + 5 * (net.head[-1].in_features + 1)   # the pose head
    l = Config.from_yaml(ROOT / "configs/cnn_linear_views.yaml")
    encoder = build_model(Config.from_yaml(ROOT / "configs/linear_supervised.yaml"), 10).encoder
    assert count(cnn.Classifier(l)) == count(encoder) + 72 * 10 + 10


def test_check_refuses_what_it_cannot_run():
    for fields, match in (({"views": "both"}, "views"), ({"train_on": "all"}, "train_on"),
                          ({"views": "linear", "train_on": "tested"}, "tested"),
                          ({"views": "linear", "train_on": "inputs"}, "inputs"), ({"outside": "half"}, "outside")):
        with pytest.raises(ValueError, match=match):
            cnn.check(Config(family="cnn", cnn=CnnConfig(**fields), train=TrainConfig(select_on="direct")))
    with pytest.raises(ValueError, match="select_on"):
        cnn.check(Config(family="cnn", cnn=CnnConfig("linear")))


# --- the annealed model's views -------------------------------------------------------

def tiny_annealed(out_dir, name: str = "tiny", train_on: str = "spans", outside: str = "label", **fields) -> Config:
    cfg = Config(family="cnn", name=name, out_dir=str(out_dir), cnn=CnnConfig("annealed", train_on, outside))
    cfg.data = DataConfig(val_size=100)
    cfg.annealed = AnnealedConfig(**{
        "kinds": {"rotation": WarpKind(60, 90, [-120.0, 0.0, 45.0]), "zoom": WarpKind(1.3, 1.5, [1.0, 1.5]),
                  "shift": WarpKind(3, 4, [0.0, 6.0])},
        "steps": 12, "batch": 16, "lr_ramp": 3, "decay": True, "log_every": 4, "checkpoint_every": 6,
        "eval_images": 20, **fields})
    return cfg


def test_training_views_are_the_annealed_models():
    cfg = tiny_annealed("x")
    x, y = synthetic(40, 32, 0)
    images = annealed.Uprights(BaseImages(x.unsqueeze(1), y), 0.5)
    warp = cnn.training_warp(cfg, "cpu")
    view, label = cnn.training_batch(cfg, warp, images, 7)
    g = cnn.utils.generator(cfg.seed, 1, 7)                                  # as ebm/annealed/losses.py draws them
    idx = torch.randint(len(images), (16,), generator=g)
    assert torch.equal(view, warp.view(images.x[idx], warp.poses(16, g, 0.0))) and torch.equal(label, images.y[idx])


def test_every_pose_covers_the_tested_range_of_every_kind():
    q = cnn.training_warp(tiny_annealed("x", train_on="tested"), "cpu").poses(4000, torch.Generator().manual_seed(0))
    assert q[:, 0].abs().max() > 115 * DEG                                   # the tiny config tests turns up to 120
    assert q[:, 1].max() > math.log(1.45) and q[:, 1].min() < -math.log(1.45)
    assert q[:, 2].abs().max() * 16 > 5.5
    spans = cnn.training_warp(tiny_annealed("x"), "cpu").poses(4000, torch.Generator().manual_seed(0))
    assert spans[:, 0].abs().max() <= 60 * DEG + 1e-6


def test_inputs_are_what_the_annealed_network_is_shown():
    cfg = tiny_annealed("x", train_on="inputs", batch=200)
    x, y = synthetic(40, 32, 0)
    images = annealed.Uprights(BaseImages(x.unsqueeze(1), y), 0.5)
    warp, sigma = cnn.training_warp(cfg, "cpu"), annealed.levels(cfg.annealed, "cpu")
    shown, label, inside, left = cnn.input_batch(cfg, warp, images, sigma, 7)
    seen = []
    net = annealed.Net(cfg.annealed.levels, 10)
    net.register_forward_hook(lambda module, args, output: seen.append(args[0].detach()))
    annealed.training_losses(net, warp, images, cfg.annealed, sigma, cfg.seed, 7)
    assert torch.allclose(shown, seen[0], atol=1e-6)                         # the first thing the model's loss shows its network
    d = annealed.draw(warp, images, cfg.annealed, sigma, cnn.utils.generator(cfg.seed, 1, 7))
    assert torch.equal(label, images.y[d["idx"]])
    in_units = (warp.limit(1.0) / warp.unit)[:4]
    assert torch.equal(inside, (left[:, :4].abs() <= in_units + 1e-6).all(1))
    assert 0.5 < inside.float().mean() < 0.95                                # the wide levels send some beyond the spans
    assert left[:, 0].abs().max() * 90 > 60


@pytest.mark.parametrize("outside", ["drop", "pose", "label"])
def test_input_runs_train_on_what_their_outside_says(official, tmp_path, outside):
    run = fit(tiny_annealed(tmp_path, f"in_{outside}", train_on="inputs", outside=outside))
    m = run.metrics()
    assert m.step.tolist() == [4, 8, 12]
    assert (m.labelled == 1).all() if outside == "label" else (m.labelled == m.inside).all()
    assert ((0.5 < m.inside) & (m.inside < 1)).all()
    assert ("pose" in m) == (outside == "pose")
    val = run.eval("val")
    assert set(val.pick) == {"direct"} and (val.correct <= val.n).all() and val.n.sum() > 0


def test_annealed_view_run_trains_resumes_and_scores_the_models_conditions(official, tmp_path):
    run = fit(tiny_annealed(tmp_path / "a"))
    assert run.metrics().step.tolist() == [4, 8, 12]
    val = run.eval("val")
    model_conditions = [(k, v, i) for k, v, i in annealed.conditions(tiny_annealed("x").annealed)]
    assert list(zip(val.kind, val.value, val.inside)) == model_conditions
    assert (val.n == 20).all() and (val.correct <= val.n).all() and set(val.pick) == {"direct"}

    class Killed(Exception):
        pass

    def die_after_six(path, model, optim, step, cfg_dict, save=cnn.utils.save_checkpoint, **extra):
        save(path, model, optim, step, cfg_dict, **extra)
        if step == 6:
            raise Killed

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cnn.utils, "save_checkpoint", die_after_six)
        with pytest.raises(Killed):
            fit(tiny_annealed(tmp_path / "b"))
    resumed = fit(tiny_annealed(tmp_path / "b"))
    want, got = torch.load(run.checkpoint("last")), torch.load(resumed.checkpoint("last"))
    for name, weight in want["model"].items():
        assert torch.equal(got["model"][name], weight), name
    with pytest.raises(ValueError, match="different config"):
        fit(tiny_annealed(tmp_path / "b", lr=5e-4))


# --- the linear model's views ---------------------------------------------------------

def tiny_linear(out_dir, name: str = "tiny_lin") -> Config:
    cfg = Config(family="cnn", name=name, out_dir=str(out_dir), cnn=CnnConfig("linear"))
    cfg.data = DataConfig(val_size=100, batch_size=50, eval_images=20, eval_batch_size=256,
                          eval_states={"rotation": StateSpec([[-180, 180]], 30)})
    cfg.model.channels = [8, 16]
    cfg.train = TrainConfig(epochs=2, log_every=5, select_on="direct")
    return cfg


def test_linear_view_records_count_every_view_of_the_probe_once(official, tmp_path):
    cfg = tiny_linear(tmp_path)
    data = build_data(cfg, "cpu")
    records = cnn.evaluate_linear(cnn.Classifier(cfg).eval(), data.probes["val"], "val", 0)
    assert records.n.sum() == len(data.probes["val"]) and set(records.readout) == {"direct"}
    assert set(records.tag) == {"seen", "extrap"}
    assert records.groupby("rotation").n.sum().nunique() == 1


def test_linear_view_run_selects_on_in_range_validation(official, tmp_path):
    run = fit(tiny_linear(tmp_path))
    val = run.eval("val")
    assert sorted(val.step.unique()) == [10, 20]
    assert run.best()["step"] in (10, 20) and run.checkpoint("best").exists()


# --- through the command line, into the report ----------------------------------------

def test_commands_run_end_to_end_into_the_models_tables(official, tmp_path, monkeypatch):
    monkeypatch.setattr("ebm.utils.pick_device", lambda pref="auto": torch.device("cpu"))
    out = tmp_path / "experiments"
    for cfg in (tiny_annealed(out, name="plain_a"), tiny_linear(out, name="plain_l")):
        path = tmp_path / f"{cfg.name}.yaml"
        path.write_text(yaml.safe_dump(cfg.to_dict()))
        main(["train", "--config", str(path)])
        main(["eval", "--run", cfg.name, "--out-dir", str(out)])
    a, = find_runs(out, ["plain_a"])
    assert a.eval("test").n.sum() == 7 * 20
    main(["report", "--runs", "plain_a", "plain_l", "--out-dir", str(out), "--results", str(tmp_path / "results")])
    table = (tmp_path / "results/tables/annealed_test.tex").read_text()
    row, = [line for line in table.splitlines() if line.startswith("plain\\_a")]
    assert row.split(" & ")[2] == "plain CNN" and len(row.split(" & ")) == 11
    linear = (tmp_path / "results/tables/accuracy_test.tex").read_text()
    assert "Plain CNN" in linear and "Descent" not in linear
    assert (tmp_path / "results/figures/accuracy_test.pdf").exists()
    assert (tmp_path / "results/figures/annealed_test.pdf").exists()


@pytest.mark.parametrize("device", devices())
def test_every_device_scores_the_linear_probe(official, tmp_path, device):
    cfg = tiny_linear(tmp_path)
    torch.manual_seed(0)
    model = cnn.Classifier(cfg).eval()
    want = cnn.evaluate_linear(model, build_data(cfg, "cpu").probes["val"], "val", 0)
    got = cnn.evaluate_linear(model.to(device), build_data(cfg, device).probes["val"], "val", 0)
    assert (got.n == want.n).all() and (got.correct - want.correct).abs().sum() <= 2
