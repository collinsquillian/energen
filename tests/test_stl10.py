"""STL-10 at several resolutions: larger images, the residual network, and the six runs of scripts/stl10_runs.sh."""
from __future__ import annotations

import io
import tarfile
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import test_annealed
import test_cnn
import test_training
from ebm import annealed, cnn, fetch
from ebm.config import Config, resumable, same_run
from ebm.data import load_images, sources
from test_data import listed

ROOT = Path(__file__).resolve().parent.parent
SIZES, NETS = (32, 64, 96), ("plain", "resnet")


def photos(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth uint8 images [n, 3, 96, 96] and balanced labels, as STL-10 holds them."""
    g = torch.Generator().manual_seed(seed)
    x = F.interpolate(torch.rand(n, 3, 9, 9, generator=g), size=96, mode="bilinear")
    return (x * 255).to(torch.uint8), torch.arange(n) % 10


@pytest.fixture
def stl(monkeypatch):
    monkeypatch.setattr(sources, "_official", lambda cfg, train: photos(600 if train else 100, int(train)))


def as_stl(cfg, canvas: int, net: str = "plain"):
    cfg.data.dataset, cfg.data.canvas, cfg.annealed.net = "stl10", canvas, net
    return cfg


# --- the images -------------------------------------------------------------------------

@pytest.mark.parametrize("canvas", SIZES)
def test_a_larger_image_is_reduced_to_the_canvas_by_the_mean_of_its_area(stl, canvas):
    cfg = as_stl(test_cnn.tiny_annealed("x"), canvas)
    x = load_images(cfg.data, "test").x
    full = photos(100, 0)[0]
    assert x.shape[1:] == (3, canvas, canvas) and x.dtype == torch.uint8
    if canvas == 96:
        assert torch.equal(x, full)
    if canvas == 32:                                                          # 3 x 3 pixels become one
        assert torch.equal(x, F.avg_pool2d(full.float(), 3).round().to(torch.uint8))


def test_the_files_of_stl10_are_read_column_by_column_with_classes_from_one(tmp_path):
    folder = tmp_path / "stl10_binary"
    folder.mkdir()
    x = np.random.default_rng(0).integers(0, 256, (20, 3, 96, 96), dtype=np.uint8)
    y = np.arange(20, dtype=np.uint8) % 10 + 1
    for part in ("train", "test"):
        x.transpose(0, 1, 3, 2).tofile(folder / f"{part}_X.bin")              # the files hold columns first
        y.tofile(folder / f"{part}_y.bin")
    cfg = as_stl(test_cnn.tiny_annealed("x"), 96)
    cfg.data.root = str(tmp_path)
    images = load_images(cfg.data, "test")
    assert torch.equal(images.x, torch.from_numpy(x)) and images.y.tolist() == (y - 1).tolist()
    cfg.data.root = str(tmp_path / "nowhere")
    with pytest.raises(RuntimeError, match="energen data"):
        load_images(cfg.data, "test")


def test_the_images_without_labels_stay_in_the_archive(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in ("train_X.bin", "unlabeled_X.bin"):
            info = tarfile.TarInfo(f"toy/{name}")
            info.size = 3
            tar.addfile(info, io.BytesIO(b"abc"))
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "toy.tar.gz").write_bytes(buffer.getvalue())
    md5 = hashlib.md5(buffer.getvalue()).hexdigest()
    monkeypatch.setattr(fetch, "ARCHIVES", {"toy": ("toy", [mirror.as_uri() + "/"], "toy.tar.gz", md5, ["train_X.bin"])})
    monkeypatch.setattr(fetch, "LEFT_PACKED", {"toy": ("unlabeled_X.bin",)})
    assert fetch.fetch("toy", tmp_path / "data") is True
    assert sorted(p.name for p in (tmp_path / "data/toy").iterdir()) == ["train_X.bin"]
    assert "stl10" in fetch.NAMES and fetch.LEFT_PACKED != {} and not list((tmp_path / "data").glob("*.part"))


# --- the networks -----------------------------------------------------------------------

@pytest.mark.parametrize("canvas", SIZES)
def test_both_networks_read_every_size(canvas):
    cfg = as_stl(test_annealed.tiny("x"), canvas)
    for net in NETS:
        cfg.annealed.net = net
        built = annealed.network(cfg.annealed, 4, 10, 3, canvas)
        out = built(torch.rand(2, 3, canvas, canvas), torch.tensor([0, 3]))
        assert out.shape == (2, 10) and torch.isfinite(out).all()
    assert isinstance(built, annealed.ResNet) and built.head[0].in_features == 128 * 16 + 64   # does not grow with the image


def test_the_plain_network_at_32_pixels_is_the_network_of_the_runs_before():
    cfg = test_annealed.tiny("x")
    torch.manual_seed(0)
    old = annealed.Net(4, 10, cfg.annealed.scale, 1)
    torch.manual_seed(0)
    new = annealed.network(cfg.annealed, 4, 10, 1, 32)
    assert all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values()))
    with pytest.raises(ValueError, match="annealed.net"):
        cfg.annealed.net = "other"
        annealed.network(cfg.annealed, 4, 10, 1, 32)
    with pytest.raises(ValueError, match="multiple of 32"):
        annealed.ResNet(1, 10, 1, 3, 48)


def test_a_run_from_before_the_second_network_is_still_the_run_of_its_config():
    cfg = Config.from_yaml(ROOT / "configs/annealed_supervised_cifar.yaml").to_dict()
    old = Config.from_yaml(ROOT / "configs/annealed_supervised_cifar.yaml").to_dict()
    del old["annealed"]["net"]
    assert same_run(old, cfg) and "net" not in resumable(cfg)["annealed"]
    cfg["annealed"]["net"] = "resnet"
    assert not same_run(old, cfg)


def test_the_slope_of_the_residual_network_can_be_trained(stl, tmp_path):
    """The annealed model's own losses, which differentiate the slope again, with the residual network."""
    cfg = as_stl(test_annealed.tiny(tmp_path), 32, "resnet")
    cfg.annealed.scale = 1
    run = test_annealed.fit(cfg)
    assert run.eval("val").n.sum() > 0


@pytest.mark.parametrize("net", NETS)
def test_the_classifier_trains_and_is_scored_at_64_pixels(stl, tmp_path, net):
    cfg = as_stl(test_cnn.tiny_annealed(tmp_path, steps=4, log_every=2, checkpoint_every=2), 64, net)
    cfg.annealed.scale = 1
    cfg.annealed.kinds["shift"].span, cfg.annealed.kinds["shift"].unit = 6, 8
    records = test_cnn.fit(cfg).eval("val")
    assert records.n.sum() > 0 and set(records.pick) == {"direct"}


# --- the runs ---------------------------------------------------------------------------

ANNEALED = ("annealed_supervised", "annealed_less_supervised", "cnn_annealed_views", "cnn_annealed_views_every_pose")
LINEAR = ("linear_supervised", "linear_less_supervised", "cnn_linear_views")


def pair(base: str, name: str) -> tuple[dict, dict]:
    """The config of a run on STL-10 and the config on CIFAR-10 it is made from."""
    return (Config.from_yaml(ROOT / f"configs/{name}.yaml").to_dict(),
            Config.from_yaml(ROOT / f"configs/{base}_cifar.yaml").to_dict())


def test_the_list_holds_every_run_of_cifar_at_three_sizes():
    names = [f"{base}_{net}{size}_stl10" for base in ANNEALED for net in NETS for size in SIZES]
    names += [f"{base}_{size}_stl10" for base in LINEAR for size in SIZES]
    assert listed("stl10") == names and len(names) == 33
    assert sorted(names) == sorted(p.stem for p in (ROOT / "configs").glob("*_stl10.yaml"))


@pytest.mark.parametrize("base", ANNEALED)
def test_an_annealed_run_differs_from_its_cifar_config_only_in_what_its_header_says(base):
    kind = "baselines" if base.startswith("cnn_") else "models"
    for net in NETS:
        for size in SIZES:
            name = f"{base}_{net}{size}_stl10"
            cfg, was = pair(base, name)
            assert (cfg.pop("name"), cfg.pop("group")) == (name, f"stl10/{kind}")
            assert [cfg["data"].pop(k) for k in ("dataset", "canvas", "val_size")] == ["stl10", size, 500]
            a, k = cfg["annealed"], size / 32
            assert [a.pop(f) for f in ("net", "steps", "batch", "eval_images")] == [net, 12000, 128, 500]
            if kind == "models":                                               # a quarter of the batch, as before
                assert (a.pop("hard"), was["annealed"].pop("hard")) == (32, 64)
            assert a.pop("eval_batch") <= 1000 * 32 // size                    # fewer views at once for larger images
            shift, old = a["kinds"].pop("shift"), was["annealed"]["kinds"].pop("shift")   # the same share of the image
            assert shift == {"span": old["span"] * k, "unit": old["unit"] * k, "test": [v * k for v in old["test"]]}
            for key in ("name", "group"):
                was.pop(key)
            for section, keys in (("data", ("dataset", "canvas", "val_size")),
                                  ("annealed", ("net", "steps", "batch", "eval_images", "eval_batch"))):
                for key in keys:
                    was[section].pop(key)
            assert cfg == was


@pytest.mark.parametrize("base", LINEAR)
def test_a_linear_run_differs_from_its_cifar_config_only_in_what_its_header_says(base):
    kind = "baselines" if base.startswith("cnn_") else "models"
    for size in SIZES:
        name = f"{base}_{size}_stl10"
        cfg, was = pair(base, name)
        assert (cfg.pop("name"), cfg.pop("group")) == (name, f"stl10/{kind}")
        assert [cfg["data"].pop(k) for k in ("dataset", "canvas", "val_size")] == ["stl10", size, 500]
        once = was["train"]["eval_every"] == was["train"]["epochs"]           # validated once, at the end
        assert (cfg["train"].pop("epochs"), cfg["train"].pop("eval_every")) == (100, 100 if once else 5)
        for key in ("name", "group"):
            was.pop(key)
        for section, keys in (("data", ("dataset", "canvas", "val_size")), ("train", ("epochs", "eval_every"))):
            for key in keys:
                was[section].pop(key)
        assert cfg == was


def test_the_linear_model_trains_on_larger_images(stl, tmp_path):
    cfg = test_training.tiny(tmp_path)
    cfg.data.dataset, cfg.data.canvas, cfg.data.val_size = "stl10", 64, 100
    records = test_training.fit(cfg).eval("val")
    assert records.n.sum() > 0


def test_the_baselines_read_what_their_annealed_model_reads():
    for net in NETS:
        for size in SIZES:
            model = Config.from_yaml(ROOT / f"configs/annealed_supervised_{net}{size}_stl10.yaml")
            for base in ("cnn_annealed_views", "cnn_annealed_views_every_pose"):
                cfg = Config.from_yaml(ROOT / f"configs/{base}_{net}{size}_stl10.yaml")
                assert cfg.data == model.data
                for field in test_cnn.ANNEALED_READ + ("net",):
                    assert getattr(cfg.annealed, field) == getattr(model.annealed, field), field
