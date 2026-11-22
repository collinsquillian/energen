"""Shared fixtures. The tests run on synthetic images, so they need no download."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ebm.data import sources


def devices() -> list[str]:
    out = ["cpu"]
    if torch.backends.mps.is_available():
        out.append("mps")
    if torch.cuda.is_available():
        out.append("cuda")
    return out


def synthetic(n: int, size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth uint8 images [n, size, size] with ink up to the corners, and balanced labels."""
    g = torch.Generator().manual_seed(seed)
    x = F.interpolate(torch.rand(n, 1, 7, 7, generator=g), size=size, mode="bilinear")
    return (x[:, 0] * 255).to(torch.uint8), torch.arange(n) % 10


@pytest.fixture
def official(monkeypatch):
    """Stand-in for the official train / test files: 600 and 100 images of 28x28."""
    monkeypatch.setattr(sources, "_official",
                        lambda cfg, train: synthetic(600 if train else 100, 28, int(train)))
