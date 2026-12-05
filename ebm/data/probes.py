"""Deterministic evaluation sets: every image at every state of the eval grid.

Each view is tagged by how its state relates to the training states (see
`states.py`). Model selection uses validation views with tag != EXTRAP only;
out-of-range validation accuracy is logged but never selected on, so that
extrapolation is a result and not something that was tuned for.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from ..utils import generator
from .sources import BaseImages, stratified_sample
from .states import StateSet
from .transforms import Renderer


@dataclass
class ViewBatch:
    x: torch.Tensor                   # [B, C, S, S] in [0, 1]; C: 1 grey, 3 colour
    phi: torch.Tensor                 # [B, n] state; 0 = upright
    y: torch.Tensor                   # [B] label
    idx: torch.Tensor                 # [B] index into the base images
    tag: torch.Tensor                 # [B] SEEN / INTERP / EXTRAP
    state: torch.Tensor               # [B] index into the probe's grid of states


class Probe:
    """A fixed set of images, each rendered at the product of the eval grids."""

    def __init__(self, images: BaseImages, renderer: Renderer,
                 eval_sets: list[StateSet], train_sets: list[StateSet], batch_size: int,
                 max_images: int | None = None, seed: int = 0):
        if any(s.points is None for s in eval_sets):
            raise ValueError("eval states need a step: a probe is a fixed grid")
        self.images, self.renderer, self.batch_size = images, renderer, batch_size
        kinds = renderer.kinds
        device = images.x.device
        if max_images is None or max_images >= len(images):
            self.idx = torch.arange(len(images), device=device)
        else:
            self.idx = stratified_sample(images.y.cpu(), max_images, generator(seed, 2)).to(device)
        grid = torch.cartesian_prod(*[s.points for s in eval_sets]).view(-1, len(kinds))
        tags = torch.stack([s.tag(grid[:, i]) for i, s in enumerate(train_sets)], 1)
        unit = torch.tensor([k.unit for k in kinds], dtype=torch.float64)
        self.grid = grid                                  # [G, n] config units, for reporting
        self.states = (grid * unit).float().to(device)    # [G, n] parameter units
        self.tags = tags.max(1).values.to(device)         # a view is as far out as its worst kind

    def __len__(self) -> int:
        return len(self.idx) * len(self.states)

    def __iter__(self) -> Iterator[ViewBatch]:
        """Views in image-major order: view k is image k // G at state k % G."""
        G = len(self.states)
        for start in range(0, len(self), self.batch_size):
            k = torch.arange(start, min(start + self.batch_size, len(self)), device=self.idx.device)
            idx, s = self.idx[k // G], k % G
            phi = self.states[s]
            yield ViewBatch(self.renderer(self.images.x[idx], phi),
                            phi, self.images.y[idx], idx, self.tags[s], s)
