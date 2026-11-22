"""Base images: download, load into memory, pad, split into train / val / test.

The split is over base images, before any view is rendered, so every view of an
image lives in exactly one split. `test` is the official test set; `val` is a
stratified hold-out from the official train set and `train` is the rest.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchvision import datasets

from ..config import DataConfig
from ..utils import generator

SOURCES = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}
SPLITS = ("train", "val", "test")


@dataclass
class BaseImages:
    """Upright images of one split, held on the device."""
    x: torch.Tensor                   # uint8 [N, 1, S, S]
    y: torch.Tensor                   # int64 [N]

    def __len__(self) -> int:
        return self.x.shape[0]


def download(name: str, root: str) -> None:
    """Fetch both official splits. Run once, on a machine with internet."""
    for train in (True, False):
        SOURCES[name](root, train=train, download=True)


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
    try:
        ds = SOURCES[cfg.dataset](cfg.root, train=train, download=False)
    except RuntimeError as e:
        raise RuntimeError(
            f"{cfg.dataset} not found under {cfg.root}; run `uv run energen data --config ...` first"
        ) from e
    return ds.data, ds.targets


def load_images(cfg: DataConfig, split: str, device: torch.device | str = "cpu") -> BaseImages:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    x, y = _official(cfg, train=split != "test")
    if split != "test":
        val = stratified_sample(y, cfg.val_size, generator(cfg.split_seed, 0))
        keep = torch.zeros(len(y), dtype=torch.bool)
        keep[val] = True
        if split == "train":
            keep = ~keep
        x, y = x[keep], y[keep]
    pad, odd = divmod(cfg.canvas - x.shape[-1], 2)
    if pad < 0 or odd:
        raise ValueError(f"canvas {cfg.canvas} must exceed {x.shape[-1]} by an even number")
    x = F.pad(x, (pad, pad, pad, pad)).unsqueeze(1)
    return BaseImages(x.to(device), y.to(device))
