"""Colour images (CIFAR-10) go through every family as grey ones do, with three channels."""
from __future__ import annotations

import gzip
import hashlib
import io
import logging
import tarfile

import pytest
import torch
import torch.nn.functional as F

import test_annealed
import test_cnn
import test_training
from ebm import annealed, cnn, fetch
from ebm.data import build_data, load_images, sources
from ebm.data.sources import image_channels
from ebm.model import build_model, compute_losses
from ebm.train import train as train_linear

LOG = logging.getLogger("test")


def colour(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth uint8 images [n, 3, 32, 32], each channel different, and balanced labels."""
    g = torch.Generator().manual_seed(seed)
    x = F.interpolate(torch.rand(n, 3, 7, 7, generator=g), size=32, mode="bilinear")
    return (x * 255).to(torch.uint8), torch.arange(n) % 10


@pytest.fixture
def cifar(monkeypatch):
    monkeypatch.setattr(sources, "_official", lambda cfg, train: colour(600 if train else 100, int(train)))


def as_cifar(cfg):
    cfg.data.dataset = "cifar10"
    return cfg


def test_colour_images_keep_their_three_channels(cifar):
    cfg = as_cifar(test_training.tiny("x"))
    x = load_images(cfg.data, "val").x
    assert x.shape[1:] == (3, 32, 32) and x.dtype == torch.uint8
    assert image_channels("cifar10") == 3 and image_channels("mnist") == 1


def test_the_linear_model_reads_and_draws_colour(cifar, tmp_path):
    cfg = as_cifar(test_training.tiny(tmp_path))
    model, data = build_model(cfg, 10), build_data(cfg, "cpu")
    batch = data.train.batch(0)
    assert model.decode(model.encode(batch.x_a)).shape == batch.x_a.shape == (50, 3, 32, 32)
    assert torch.isfinite(compute_losses(model, batch, cfg.loss).total(cfg.loss))
    torch.manual_seed(0)
    assert train_linear(cfg, torch.device("cpu"), LOG).eval("val").n.sum() > 0


def test_the_annealed_model_and_the_baselines_train_on_colour(cifar, tmp_path):
    cfg = as_cifar(test_annealed.tiny(tmp_path / "a"))
    net, warp, _ = annealed.build(cfg, torch.device("cpu"))
    assert net.features[0].in_channels == 3
    assert test_annealed.fit(cfg).eval("val").n.sum() > 0
    for base in (test_cnn.tiny_annealed(tmp_path / "b"), test_cnn.tiny_linear(tmp_path / "c")):
        assert test_cnn.fit(as_cifar(base)).eval("val").n.sum() > 0


def test_an_archive_dataset_is_fetched_whole_and_once(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in ("a", "b"):
            info = tarfile.TarInfo(f"toy-batches/{name}")
            info.size = 3
            tar.addfile(info, io.BytesIO(name.encode() * 3))
    blob = buffer.getvalue()
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "toy.tar.gz").write_bytes(blob)
    archives = lambda md5: {"toy": ("toy-batches", ["file:///nowhere/", mirror.as_uri() + "/"], "toy.tar.gz", md5, ["a", "b"])}

    monkeypatch.setattr(fetch, "ARCHIVES", archives("0" * 32))
    with pytest.raises(RuntimeError, match="checksum"):
        fetch.fetch("toy", tmp_path / "bad")
    assert not fetch.present("toy", tmp_path / "bad") and not (tmp_path / "bad/toy-batches").exists()

    monkeypatch.setattr(fetch, "ARCHIVES", archives(hashlib.md5(blob).hexdigest()))
    assert fetch.fetch("toy", tmp_path / "data") is True
    assert (tmp_path / "data/toy-batches/b").read_bytes() == b"bbb" and fetch.present("toy", tmp_path / "data")
    assert fetch.fetch("toy", tmp_path / "data") is False
    assert not list((tmp_path / "data").glob("*.part"))
