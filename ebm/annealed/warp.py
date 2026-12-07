"""The warp: how an upright image becomes a view, and how a view is un-warped.

A pose or an un-warp is five numbers [B, 5]: angle (radians), log zoom, shift
x, shift y (half canvases) and log gain. A kind of change owns some of them:
rotation the angle, zoom the log zoom, shift the two shifts. No kind owns the
gain; it stays at zero.

A view is the upright image resampled at a pose q. An un-warp resamples the
view a second time with parameters u, counted in units of each kind so that
one noise level serves all kinds. `inverse(q)` undoes q exactly, up to the
blur of the two resamplings.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..config import AnnealedConfig, DataConfig
from ..data.sources import BaseImages
from ..data.transforms import CROPS, disc_crop, disc_mask, gaussian_smooth

DEG = math.pi / 180
OWNS = {"rotation": [0], "zoom": [1], "shift": [2, 3]}        # the parameters a kind of change owns


def resample(x: torch.Tensor, p: torch.Tensor, mask: torch.Tensor, samples: int = 2) -> torch.Tensor:
    """x [B, C, S, S] read at the places p [B, 5] names; every pixel is the mean of samples x samples points.

    A positive angle turns the image counter-clockwise, as in ebm.data.transforms.
    """
    c, s, k = torch.cos(p[:, 0]), torch.sin(p[:, 0]), torch.exp(-p[:, 1])
    theta = torch.stack([k * c, -k * s, p[:, 2], k * s, k * c, p[:, 3]], -1).view(-1, 2, 3)   # result -> source
    S = x.shape[-1]
    grid = F.affine_grid(theta, [len(x), x.shape[1], samples * S, samples * S], align_corners=False)
    out = F.avg_pool2d(F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False), samples)
    return out * torch.exp(p[:, 4])[:, None, None, None] * mask


def inverse(q: torch.Tensor) -> torch.Tensor:
    """[B, 5] the un-warp that undoes the pose q exactly."""
    c, s, k = torch.cos(q[:, 0]), torch.sin(q[:, 0]), torch.exp(q[:, 1])
    tx, ty = q[:, 2], q[:, 3]
    return torch.stack([-q[:, 0], -q[:, 1], -k * (c * tx + s * ty), -k * (-s * tx + c * ty), -q[:, 4]], -1)


def left_over(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """[B, 5] the pose still left after the un-warp p of a view at pose q; zero when p undoes q."""
    c, s, k = torch.cos(q[:, 0]), torch.sin(q[:, 0]), torch.exp(-q[:, 1])
    angle = q[:, 0] + p[:, 0]
    angle = angle - 2 * math.pi * torch.round(angle / (2 * math.pi))
    return torch.stack([angle, q[:, 1] + p[:, 1], k * (c * p[:, 2] - s * p[:, 3]) + q[:, 2],
                        k * (s * p[:, 2] + c * p[:, 3]) + q[:, 3], q[:, 4] + p[:, 4]], -1)


def toward(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """[B, 5] the un-warp p that leaves the pose r of a view at pose q: left_over(q, toward(q, r)) == r."""
    c, s, k = torch.cos(q[:, 0]), torch.sin(q[:, 0]), torch.exp(-q[:, 1])
    dx, dy = r[:, 2] - q[:, 2], r[:, 3] - q[:, 3]
    return torch.stack([r[:, 0] - q[:, 0], r[:, 1] - q[:, 1], (c * dx + s * dy) / k, (-s * dx + c * dy) / k,
                        r[:, 4] - q[:, 4]], -1)


class Warp:
    """The kinds of change of a run: their units, their training spans and the two resamplings.

    unit [5] and span [5] are in parameter measure (radians, log factor, half
    canvases). `turn` is a full turn in units of rotation, 4 when the unit is
    90 degrees.
    """

    def __init__(self, cfg: AnnealedConfig, data: DataConfig, device: torch.device | str):
        unknown = set(cfg.kinds) - set(OWNS)
        if unknown:
            raise ValueError(f"kinds of change must be among {sorted(OWNS)}, got {sorted(unknown)}")
        half = data.canvas / 2
        measure = {"rotation": lambda v: v * DEG, "zoom": math.log, "shift": lambda v: v / half}
        unit = [90 * DEG, math.log(1.5), 4 / half, 4 / half, math.log(2.0)]
        self.kinds, self.span, self.active = list(cfg.kinds), {}, torch.zeros(5, device=device)
        for name, kind in cfg.kinds.items():
            self.span[name] = measure[name](kind.span)
            for j in OWNS[name]:
                unit[j] = measure[name](kind.unit)
                self.active[j] = 1
        self.unit = torch.tensor(unit, device=device)
        self.turn = 360 / cfg.kinds["rotation"].unit if "rotation" in cfg.kinds else 4.0
        self.half, self.samples = half, data.samples
        self.mask = disc_mask(data.canvas, device)
        self.device = device

    def value(self, kind: str, v: float) -> float:
        """A config value (degrees, a zoom factor, pixels) in parameter measure."""
        return v * DEG if kind == "rotation" else math.log(v) if kind == "zoom" else v / self.half

    def view(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return resample(x, q, self.mask, self.samples)

    def unwarp(self, view: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """u [B, 5] in units of each kind."""
        return resample(view, u * self.unit, self.mask, self.samples)

    def limit(self, reach: float) -> torch.Tensor:
        """[5] how far from upright a pose may lie, `reach` times the span of every kind (parameter
        measure); infinite for a parameter no kind owns, or a turn that reaches round the circle."""
        out = torch.full((5,), math.inf, device=self.device)
        for kind in self.kinds:
            for j in OWNS[kind]:
                out[j] = reach * self.span[kind]
        if out[0] >= math.pi:
            out[0] = math.inf
        return out

    def within(self, q: torch.Tensor, u: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
        """[B] whether the un-warp u (units) of views at poses q leaves a pose within `limit` of upright."""
        return (left_over(q, u * self.unit).abs() <= limit + 1e-6).all(1)

    def pull_in(self, q: torch.Tensor, u: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
        """The un-warp u (units), changed as little as each parameter allows to leave a pose within `limit`."""
        r = left_over(q, u * self.unit)
        kept = torch.maximum(torch.minimum(r, limit), -limit)
        out = toward(q, kept) / self.unit
        out[:, 0] = u[:, 0] + (kept[:, 0] - r[:, 0]) / self.unit[0]          # the turn moves by what was cut, never round the circle
        return torch.where(self.active.bool(), out, u)

    def poses(self, n: int, g: torch.Generator, spread: float = 0.0) -> torch.Tensor:
        """[n, 5] poses within the span of every kind.

        Evenly, or with `spread` (degrees of turn; the other kinds in the same
        share of their span) around the upright pose, as the frames of a stream
        that keeps near upright. A draw beyond the span is folded back into it.
        """
        q = torch.zeros(n, 5)
        for kind in self.kinds:
            for j in OWNS[kind]:
                if spread:
                    x = torch.randn(n, generator=g) * spread / 60             # in spans
                    q[:, j] = (1 - ((x + 1) % 4 - 2).abs()) * self.span[kind]
                else:
                    q[:, j] = (2 * torch.rand(n, generator=g) - 1) * self.span[kind]
        return q.to(self.device)


class Uprights:
    """Upright images of one split on the device, smoothed as every view of the package is.

    With `crop` = disc (`data.crop`) they are cut to the inscribed disc here (`disc_crop`: its edge fades over two pixels), before any pose is applied to
    them: a view that is zoomed out or shifted then shows a smaller or a moved disc, never the straight edge
    of the square, whose slant would give the rotation away.
    """

    def __init__(self, images: BaseImages, smooth: float, crop: str = "none"):
        if crop not in CROPS:
            raise ValueError(f"crop must be one of {CROPS}, got {crop!r}")
        self.x = gaussian_smooth(images.x.float() / 255, smooth) if smooth > 0 else images.x.float() / 255
        if crop == "disc":
            self.x = self.x * disc_crop(self.x.shape[-1], self.x.device)
        self.y = images.y

    def __len__(self) -> int:
        return len(self.x)
