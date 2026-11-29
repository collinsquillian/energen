"""Kinds of change and the renderer that turns upright images into views.

Sign convention, fixed here and tested: a positive rotation turns the image
counter-clockwise on screen. Parameters are radians inside tensors and degrees
in configs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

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


def gaussian_smooth(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """x [B, C, S, S] smoothed by an isotropic Gaussian of standard deviation sigma pixels, each channel alike."""
    radius = math.ceil(3 * sigma)
    a = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (a / sigma) ** 2)
    kernel = kernel / kernel.sum()
    shape = x.shape
    x = x.reshape(-1, 1, *shape[-2:])                             # every channel on its own
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0)), kernel[None, None, None, :])
    return F.conv2d(F.pad(x, (0, 0, radius, radius)), kernel[None, None, :, None]).reshape(shape)


def render(x: torch.Tensor, states: torch.Tensor, kinds: list[Transformation],
           mask: torch.Tensor | None = None, samples: int = 1, smooth: float = 0.0) -> torch.Tensor:
    """Upright uint8 images [B, C, S, S] at states [B, n] -> float views in [0, 1].

    Always render from the upright original: rotating a view that was already
    rotated resamples twice and is not the same image.

    With the defaults a view is one bilinear sample per pixel. That blurs a
    rotated view and leaves the unrotated one exact, so sharpness gives the
    angle away. `smooth` first smooths the upright image by a Gaussian of that
    many pixels, and `samples` makes every pixel the mean of samples x samples
    points; with an even number none of them falls on a pixel centre, so the
    unrotated view is resampled like every other.
    """
    x = x.float() / 255
    if smooth > 0:
        x = gaussian_smooth(x, smooth)
    theta = None
    for i, kind in enumerate(kinds):
        a = kind.affine(states[:, i])
        if a is not None:
            theta = a if theta is None else theta @ a
    if theta is not None:
        fine = [x.shape[0], x.shape[1], samples * x.shape[2], samples * x.shape[3]]
        grid = F.affine_grid(theta[:, :2], fine, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        if samples > 1:
            x = F.avg_pool2d(x, samples)
    for i, kind in enumerate(kinds):
        x = kind.pixels(x, states[:, i])
    return x if mask is None else x * mask


@dataclass
class Renderer:
    """How upright images become views: the same for training pairs and for probes."""
    kinds: list[Transformation]
    mask: torch.Tensor | None = None
    samples: int = 1
    smooth: float = 0.0

    def __call__(self, x: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        return render(x, states, self.kinds, self.mask, self.samples, self.smooth)
