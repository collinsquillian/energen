"""Base images: download, load into memory, pad, split into train / val / test.

Grey datasets (MNIST, FashionMNIST, KMNIST: 28x28, padded to the canvas) and colour ones
(CIFAR-10: 32x32x3; STL-10: 96x96x3) are held alike, as uint8 [N, C, S, S]; `image_channels` says which C.
An image larger than the canvas is reduced to it, so `data.canvas` sets the resolution STL-10 is used at.

The split is over base images, before any view is rendered, so every view of an
image lives in exactly one split. `test` is the official test set; `val` is a
stratified hold-out from the official train set and `train` is the rest.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from ..config import DataConfig
from ..fetch import fetch
from ..utils import generator

SOURCES = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST, "kmnist": datasets.KMNIST,
           "cifar10": datasets.CIFAR10}
COLOUR = {"cifar10", "stl10"}
BINARY = {"stl10": ("stl10_binary", 96)}                          # read from its own files: (folder, side)


def image_channels(dataset: str) -> int:
    """Channels of a dataset's images: 3 for colour, 1 for grey."""
    return 3 if dataset in COLOUR else 1
SPLITS = ("train", "val", "test")


@dataclass
class BaseImages:
    """Upright images of one split, held on the device."""
    x: torch.Tensor                   # uint8 [N, C, S, S]
    y: torch.Tensor                   # int64 [N]

    def __len__(self) -> int:
        return self.x.shape[0]


def download(name: str, root: str) -> None:
    """Fetch both official splits. Run once, on a machine with internet."""
    fetch(name, root)


def stratified_sample(y: torch.Tensor, n: int, g: torch.Generator) -> torch.Tensor:
    """Sorted indices of n items of y, as close to n / classes per class as possible."""
    classes = y.unique()
    per, rest = divmod(n, len(classes))
    picked = []
    for i, c in enumerate(classes):
        members = (y == c).nonzero().squeeze(1)
        take = per + (i < rest)
        if take > len(members):
            raise ValueError(f"class {c.item()} has {len(members)} items, need {take}")
        picked.append(members[torch.randperm(len(members), generator=g)[:take]])
    return torch.cat(picked).sort().values


def _official(cfg: DataConfig, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 images [N, H, W] (grey) or [N, C, H, W] (colour) and int64 labels [N] of an official split."""
    if cfg.dataset in BINARY:                                     # column by column, classes counted from 1
        folder, side = BINARY[cfg.dataset]
        part = Path(cfg.root) / folder / ("train" if train else "test")
        try:
            x, y = np.fromfile(f"{part}_X.bin", dtype=np.uint8), np.fromfile(f"{part}_y.bin", dtype=np.uint8)
        except FileNotFoundError as e:
            raise RuntimeError(
                f"{cfg.dataset} not found under {cfg.root}; run `uv run energen data --config ...` first"
            ) from e
        x = torch.from_numpy(x.reshape(-1, 3, side, side)).transpose(2, 3).contiguous()
        return x, torch.from_numpy(y.astype(np.int64) - 1)
    try:
        ds = SOURCES[cfg.dataset](cfg.root, train=train, download=False)
    except RuntimeError as e:
        raise RuntimeError(
            f"{cfg.dataset} not found under {cfg.root}; run `uv run energen data --config ...` first"
        ) from e
    if cfg.dataset in COLOUR:                                     # numpy [N, H, W, C] and a list
        return torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(ds.targets)
    return ds.data, ds.targets


def load_images(cfg: DataConfig, split: str, device: torch.device | str = "cpu") -> BaseImages:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    x, y = _official(cfg, train=split != "test")
    if x.dim() == 3:                                              # grey: one channel
        x = x.unsqueeze(1)
    if split != "test":
        val = stratified_sample(y, cfg.val_size, generator(cfg.split_seed, 0))
        keep = torch.zeros(len(y), dtype=torch.bool)
        keep[val] = True
        if split == "train":
            keep = ~keep
        x, y = x[keep], y[keep]
    if x.shape[-1] > cfg.canvas:                                  # every pixel the mean of the area it covers
        x = torch.cat([F.interpolate(part.float(), size=cfg.canvas, mode="area").round().to(torch.uint8)
                       for part in x.split(1000)])
    pad, odd = divmod(cfg.canvas - x.shape[-1], 2)
    if odd:
        raise ValueError(f"canvas {cfg.canvas} must exceed {x.shape[-1]} by an even number")
    x = F.pad(x, (pad, pad, pad, pad))
    return BaseImages(x.to(device), y.to(device))
