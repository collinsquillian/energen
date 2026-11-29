"""Shared fixtures. The tests run on synthetic images, so they need no download."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from ebm.config import StateSpec
from ebm.data import BaseImages, PairSampler, Renderer, Rotation, StateSet, disc_mask, sources

# the tensors in these tests are tiny; on the CPU one thread is several times faster than many
torch.set_num_threads(1)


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


def rotation_set(lo, hi, step) -> StateSet:
    return StateSet(StateSpec([[lo, hi]], step), Rotation.period)


def sampler(seed: int = 0, device: str = "cpu", step: float | None = 10) -> PairSampler:
    """Training pairs over 200 synthetic images, rotated within +-60 degrees."""
    x, y = synthetic(200, 32, 0)
    base = BaseImages(x.unsqueeze(1).to(device), y.to(device))
    return PairSampler(base, Renderer([Rotation()], disc_mask(32, device)),
                       [rotation_set(-60, 60, step)], 32, seed)
