"""Rotations, the usual pose, and pictures of the objects at any rotation.

Poses. A usual view shows the object standing, from any side, seen from slightly above. The
tilt of a view is the angle between the object's top and where the top points in a usual view.
The descent looks for the nearest usual pose: the shortest turn that brings the top back, with
the heading left as it is.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from . import prep

ELEVATION = math.radians(20)                 # a usual view looks down on the object by this much
TILTS = list(range(0, 181, 15))              # the tilts the test sweeps, in degrees
DIRECTIONS = {"towards": 0.0, "sideways": math.pi / 2, "away": math.pi}    # which way the top leans, seen by the viewer
# The frame of the picture: x right, y up, z towards the viewer. In a usual view the top points along TOP.
TOP = (0.0, math.cos(ELEVATION), math.sin(ELEVATION))
N1 = (1.0, 0.0, 0.0)                                         # a turn about N1 leans the top towards the viewer
N2 = (0.0, math.sin(ELEVATION), -math.cos(ELEVATION))        # a turn about N2 leans it sideways


def hat(v: torch.Tensor) -> torch.Tensor:
    """[..., 3] -> [..., 3, 3], the matrix of the cross product with v."""
    o = torch.zeros_like(v[..., 0])
    return torch.stack([o, -v[..., 2], v[..., 1], v[..., 2], o, -v[..., 0], -v[..., 1], v[..., 0], o], -1).unflatten(-1, (3, 3))


def rot(v: torch.Tensor) -> torch.Tensor:
    """[B, 3] -> [B, 3, 3], the rotation about v by the angle |v|."""
    angle = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)[..., None]
    K = hat(v) / angle
    return torch.eye(3, device=v.device) + angle.sin() * K + (1 - angle.cos()) * K @ K


def lean(direction: torch.Tensor) -> torch.Tensor:
    """[B] -> [B, 3], the axis of a tilt whose top leans in this direction. Always at a right angle to TOP."""
    n1, n2 = (torch.tensor(n, device=direction.device) for n in (N1, N2))
    return direction.cos()[:, None] * n1 + direction.sin()[:, None] * n2


def tilt(angle: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    return rot(angle[:, None] * lean(direction))


def usual(heading: torch.Tensor) -> torch.Tensor:
    """The object standing, turned about its own vertical by `heading`, seen from ELEVATION above."""
    up, side = (torch.tensor(a, device=heading.device).expand(len(heading), 3) for a in ((0.0, 1.0, 0.0), N1))
    return rot(ELEVATION * side) @ rot(heading[:, None] * up)


def draw(n: int, g: torch.Generator, limit: float, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Heading, tilt and direction of n poses, even over all poses tilted by at most `limit` radians."""
    r = torch.rand(3, n, generator=g).to(device)
    return 2 * math.pi * r[0], torch.acos(1 - r[1] * (1 - math.cos(limit))), 2 * math.pi * r[2]


def top_tilt(R: torch.Tensor) -> torch.Tensor:
    """[B] degrees between TOP and where the turn R takes it: for R = (un-turn) @ (tilt), the tilt left over."""
    top = torch.tensor(TOP, device=R.device)
    return torch.acos(((R @ top) * top).sum(-1).clamp(-1, 1)) * 180 / math.pi


class Shapes:
    """Clouds of surface points, drawn as pictures at any rotation.

    A view is an orthographic picture with the light at the viewer: a point of the surface is
    brighter the more it faces the viewer, and the nearest point of a pixel hides the others.
    `fit` and `val` are objects of the official training split; its test objects are not touched.
    """

    def __init__(self, points: torch.Tensor, normals: torch.Tensor, labels: list[int], classes: list[str], split: list[str],
                 canvas: int = 32, fill: int = 3, fine: int = 2, val_share: float = 0.2, split_seed: int = 0):
        self.points, self.normals = points, normals        # [M, N, 3] half; [M, N, 3] int8, times 127
        self.device = points.device
        self.y = torch.tensor(labels, device=self.device)
        self.classes, self.canvas, self.fill, self.fine = classes, canvas, fill, fine
        # A share of the training objects of every class is held out; the same for every run.
        g = torch.Generator().manual_seed(split_seed)
        train = torch.tensor([s == "train" for s in split])
        fit, val = [], []
        for c in range(len(classes)):
            ids = torch.nonzero(train & (self.y.cpu() == c)).flatten()
            ids = ids[torch.randperm(len(ids), generator=g)]
            cut = round(val_share * len(ids))
            val.append(ids[:cut])
            fit.append(ids[cut:])
        self.fit, self.val = torch.cat(fit).to(self.device), torch.cat(val).to(self.device)

    @classmethod
    def load(cls, cfg: Config, device) -> "Shapes":
        a, folder = cfg.rot3d, Path(cfg.data.root) / prep.FOLDER
        if not prep.present(cfg.data.root, a.points):
            raise FileNotFoundError(f"no clouds of {a.points} points under {folder}: run `energen data --config <this config>`")
        meta = json.loads((folder / "cloud.json").read_text())
        # the first `points` points of every object, read from the file without loading the rest
        first = lambda file: torch.from_numpy(np.array(np.load(folder / file, mmap_mode="r")[:, :a.points])).to(device)
        return cls(first("cloud_points.npy"), first("cloud_normals.npy"), meta["labels"], meta["classes"], meta["split"],
                   a.canvas, a.fill, split_seed=cfg.data.split_seed)

    def at(self, canvas: int, fill: int) -> "Shapes":
        """The same objects drawn at another size."""
        other = object.__new__(Shapes)
        other.__dict__.update(self.__dict__)
        other.canvas, other.fill = canvas, fill
        return other

    def view(
        self,
        idx: torch.Tensor,
        R: torch.Tensor,
        chunk: int = 256,
        zoom: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        base_scale: float = 1.0,
    ) -> torch.Tensor:
        """Objects idx [B] at rotations R [B, 3, 3] -> [B, 1, canvas, canvas] in [0, 1].

        Optional Sim(3) viewport parameters:
          zoom:       [B] log-zoom zeta = log(gamma)
          shift:      [B, 2] 2D shift (tx, ty) in half-canvas units (shift_px / (canvas / 2))
          base_scale: scalar base object radius inside [-1, 1]^3
        """
        if len(idx) > chunk:                        # the points of a view take far more room than its picture
            return torch.cat([
                self.view(
                    idx[i:i + chunk],
                    R[i:i + chunk],
                    chunk=chunk,
                    zoom=None if zoom is None else zoom[i:i + chunk],
                    shift=None if shift is None else shift[i:i + chunk],
                    base_scale=base_scale,
                )
                for i in range(0, len(idx), chunk)
            ])
        B, S = len(idx), self.canvas * self.fine
        pts = self.points[idx].float()
        if base_scale != 1.0:
            pts = pts * base_scale
        p = pts @ R.transpose(1, 2)
        if zoom is not None:
            p = p * torch.exp(zoom)[:, None, None]
        if shift is not None:
            p = p + F.pad(shift, (0, 1))[:, None, :]
        facing = ((self.normals[idx].float() / 127) * R[:, None, 2, :]).sum(-1).abs().clamp(0, 1)
        col_raw = ((p[..., 0] + 1) / 2 * S).floor().long()
        row_raw = ((1 - p[..., 1]) / 2 * S).floor().long()
        col = col_raw.clamp(0, S - 1)
        row = row_raw.clamp(0, S - 1)
        near = ((p[..., 2] + 1) / 2).clamp(0, 1)
        # One number per point that orders by nearness and carries the brightness; the largest of a pixel wins.
        key = 1 + (near * 4095).round() * 256 + (facing * 255).round()
        if zoom is not None or shift is not None:
            in_bounds = (col_raw >= 0) & (col_raw < S) & (row_raw >= 0) & (row_raw < S)
            key = torch.where(in_bounds, key, torch.zeros_like(key))
        cell = (torch.arange(B, device=idx.device)[:, None] * S * S + row * S + col).flatten()
        buf = torch.zeros(B * S * S, device=idx.device).scatter_reduce(0, cell, key.flatten(), "amax", include_self=True)
        # The surface is a cloud, so a fine pixel can miss it and show what lies behind: it takes the
        # nearest point of its fill x fill neighbours instead.
        buf = F.max_pool2d(buf.view(B, 1, S, S), self.fill, 1, self.fill // 2)
        shade = torch.where(buf > 0, 0.3 + 0.7 * ((buf - 1) % 256) / 255, torch.zeros_like(buf))
        return F.avg_pool2d(shade, self.fine)
