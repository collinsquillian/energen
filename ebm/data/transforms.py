"""Kinds of change and the renderer that turns upright images into views.

Sign convention, fixed here and tested: a positive rotation turns the image
counter-clockwise on screen. Parameters are radians inside tensors and degrees
in configs.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class Transformation:
    """One kind of change, driven by one scalar per image.

    Geometric kinds return a matrix from `affine`; `render` composes all of them
    and resamples once, because every resampling blurs. Kinds that act on pixel
    values override `pixels` instead.
    """
    name: str
    unit: float = 1.0                 # config units -> parameter units
    period: float | None = None       # in config units; None = not periodic

    def affine(self, t: torch.Tensor) -> torch.Tensor | None:
        return None

    def pixels(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return x


class Rotation(Transformation):
    name = "rotation"
    unit = math.pi / 180
    period = 360.0

    def affine(self, t: torch.Tensor) -> torch.Tensor:
        # maps output coordinates to input coordinates, as affine_grid expects
        c, s, o, i = torch.cos(t), torch.sin(t), torch.zeros_like(t), torch.ones_like(t)
        return torch.stack([c, -s, o, s, c, o, o, o, i], -1).view(-1, 3, 3)


KINDS = {k.name: k for k in (Rotation,)}


def disc_mask(size: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """[1, 1, S, S] mask of the inscribed disc, the region no rotation moves out of frame."""
    ax = torch.arange(size, device=device) - (size - 1) / 2
    return ((ax[:, None] ** 2 + ax[None, :] ** 2).sqrt() <= size / 2).float()[None, None]


def render(x: torch.Tensor, states: torch.Tensor, kinds: list[Transformation],
           mask: torch.Tensor | None = None) -> torch.Tensor:
    """Upright uint8 images [B, 1, S, S] at states [B, n] -> float views in [0, 1].

    Always render from the upright original: rotating a view that was already
    rotated resamples twice and is not the same image.
    """
    x = x.float() / 255
    theta = None
    for i, kind in enumerate(kinds):
        a = kind.affine(states[:, i])
        if a is not None:
            theta = a if theta is None else theta @ a
    if theta is not None:
        grid = F.affine_grid(theta[:, :2], list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    for i, kind in enumerate(kinds):
        x = kind.pixels(x, states[:, i])
    return x if mask is None else x * mask
