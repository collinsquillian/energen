"""The energy: a network that sees an un-warped image and a noise level, and returns one energy per class.

Two networks (`annealed.net`). plain: three convolutions that each halve the image, then dense layers; sized
for digits at 32 pixels. resnet: a residual network that keeps the full image through its first five
convolutions, for photos and for images larger than 32 pixels.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..config import AnnealedConfig
from .warp import Warp


class Net(nn.Module):
    """(image [B, C, S, S], level [B]) -> [B, classes], the energy of every class at that level.

    The map after the three convolutions (S / 8 a side: 4 x 4 at 32 pixels) is read whole by the dense
    layers, so their first layer grows with the image."""

    def __init__(self, levels: int, classes: int, scale: int = 1, image_channels: int = 1, canvas: int = 32):
        super().__init__()
        if canvas % 8:
            raise ValueError(f"canvas {canvas} must be a multiple of 8")
        c, width = 32 * scale, 256 * scale
        self.features = nn.Sequential(nn.Conv2d(image_channels, c, 3, 2, 1), nn.SiLU(), nn.Conv2d(c, 2 * c, 3, 2, 1), nn.SiLU(),
                                      nn.Conv2d(2 * c, 4 * c, 3, 2, 1), nn.SiLU(), nn.Flatten())
        self.level = nn.Embedding(levels, 64)
        self.head = nn.Sequential(nn.Linear(4 * c * (canvas // 8) ** 2 + 64, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, classes))

    def forward(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.features(v), self.level(k)], 1))


class _Block(nn.Module):
    """Two convolutions around which the input is passed on; norm and SiLU come before each (pre-activation)."""

    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.skip = None if stride == 1 and cin == cout else nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(x))
        return (x if self.skip is None else self.skip(h)) + self.c2(F.silu(self.n2(self.c1(h))))


class ResNet(nn.Module):
    """As `Net`, with a residual network before the dense layers: a ResNet-18 of 16, 32, 64, 128 x scale channels.

    Group norm, so the energy of an image depends on that image alone, and SiLU, so the slope can be
    differentiated again. The image keeps its size through the first five convolutions and is halved three
    times after. The last map (S / 8 a side) is averaged down to 4 x 4 and read whole with the level, as
    `Net` reads its own: where things lie stays visible to the slope, and the dense layers do not grow
    with the image. S must be a multiple of 32."""

    def __init__(self, levels: int, classes: int, scale: int = 1, image_channels: int = 1, canvas: int = 32):
        super().__init__()
        if canvas % 32:
            raise ValueError(f"canvas {canvas} must be a multiple of 32 for annealed.net: resnet")
        w, width = 16 * scale, 256 * scale
        layers, cin = [nn.Conv2d(image_channels, w, 3, 1, 1, bias=False)], w
        for cout, stride in [(w, 1), (w, 1), (2 * w, 2), (2 * w, 1), (4 * w, 2), (4 * w, 1), (8 * w, 2), (8 * w, 1)]:
            layers.append(_Block(cin, cout, stride))
            cin = cout
        self.features = nn.Sequential(*layers, nn.GroupNorm(8, cin), nn.SiLU(), nn.AvgPool2d(canvas // 32), nn.Flatten())
        self.level = nn.Embedding(levels, 64)
        self.head = nn.Sequential(nn.Linear(cin * 16 + 64, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, classes))

    def forward(self, v: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.features((v - 0.5) / 0.25), self.level(k)], 1))   # pixels of [0, 1] about zero


NETS = {"plain": Net, "resnet": ResNet}


def network(cfg: AnnealedConfig, levels: int, classes: int, image_channels: int, canvas: int) -> nn.Module:
    """The network `annealed.net` names, for images of `canvas` pixels a side."""
    if cfg.net not in NETS:
        raise ValueError(f"annealed.net must be one of {sorted(NETS)}, got {cfg.net!r}")
    return NETS[cfg.net](levels, classes, cfg.scale, image_channels, canvas)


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
