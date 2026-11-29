"""The energy: a network that sees an un-warped image and a noise level, and returns one energy per class."""
from __future__ import annotations

import math

import torch
from torch import nn

from ..config import AnnealedConfig
from .warp import Warp


class Net(nn.Module):
    """(image [B, C, 32, 32], level [B]) -> [B, classes], the energy of every class at that level."""

    def __init__(self, levels: int, classes: int, scale: int = 1, image_channels: int = 1):
        super().__init__()
        c, width = 32 * scale, 256 * scale
        self.features = nn.Sequential(nn.Conv2d(image_channels, c, 3, 2, 1), nn.SiLU(), nn.Conv2d(c, 2 * c, 3, 2, 1), nn.SiLU(),
                                      nn.Conv2d(2 * c, 4 * c, 3, 2, 1), nn.SiLU(), nn.Flatten())
        self.level = nn.Embedding(levels, 64)
        self.head = nn.Sequential(nn.Linear(4 * c * 16 + 64, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, classes))

    def forward(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.features(v), self.level(k)], 1))


def levels(cfg: AnnealedConfig, device: torch.device | str) -> torch.Tensor:
    """[K] the noise width of every level in units, falling geometrically from `wide` to `narrow`."""
    return torch.logspace(math.log10(cfg.wide), math.log10(cfg.narrow), cfg.levels, device=device)


def any_class(energies: torch.Tensor) -> torch.Tensor:
    """[B] the energy of "some class": the soft minimum of the class energies [B, C]."""
    return -torch.logsumexp(-energies, 1)


def slope(net: Net, warp: Warp, view: torch.Tensor, u: torch.Tensor, k: torch.Tensor,
          train: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The slope of the any-class energy with respect to the un-warp u [B, 5], through the resampling.

    Returns the slope [B, 5] (zero for parameters no kind owns), the any-class
    energy [B] and the class energies [B, C]. Training makes the slope equal to
    the noise that was added to u. With `train` the result can be differentiated again.
    """
    with torch.enable_grad():
        u = u.detach().requires_grad_(True)
        out = net(warp.unwarp(view, u), k)
        e = any_class(out)
        g, = torch.autograd.grad(e.sum(), u, create_graph=train)
    return (g * warp.active, e, out) if train else (g * warp.active, e.detach(), out.detach())
