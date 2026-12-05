"""Training data of the linear latent model: one image under two sampled states."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..utils import generator
from .sources import BaseImages
from .states import StateSet
from .transforms import Renderer


@dataclass
class PairBatch:
    """Two views, a and b, of the same images.

    Everything that belongs to a view carries its letter: image x_a, state
    phi_a. Subscripts on a transformation say where it leads: one letter is
    from that view back to the upright exemplar (the landscape targets), two
    letters are from the first view to the second (the square losses). All
    three are derived from the two states, and t_ab = t_a - t_b. Differences of
    states are only valid for kinds of change that commute.
    """
    x_a: torch.Tensor                 # [B, C, S, S] in [0, 1]; C: 1 grey, 3 colour
    x_b: torch.Tensor
    phi_a: torch.Tensor               # [B, n] state of each view; 0 = upright
    phi_b: torch.Tensor
    y: torch.Tensor                   # [B] label
    idx: torch.Tensor                 # [B] index into the base images

    @property
    def t_a(self) -> torch.Tensor:    # x_a -> upright
        return -self.phi_a

    @property
    def t_b(self) -> torch.Tensor:    # x_b -> upright
        return -self.phi_b

    @property
    def t_ab(self) -> torch.Tensor:   # x_a -> x_b
        return self.phi_b - self.phi_a


class PairSampler:
    """Training batches as a pure function of (seed, step).

    Each epoch visits every image once in a fresh order and draws two fresh
    states per image. To resume, call `batch` with the step from the checkpoint.
    """

    def __init__(self, images: BaseImages, renderer: Renderer, state_sets: list[StateSet],
                 batch_size: int, seed: int):
        self.images, self.renderer, self.state_sets = images, renderer, state_sets
        self.batch_size, self.seed = batch_size, seed
        self.steps_per_epoch = len(images) // batch_size
        if self.steps_per_epoch == 0:
            raise ValueError(f"batch_size {batch_size} exceeds the {len(images)} images")
        self._epoch, self._order = -1, None

    def _states(self, g: torch.Generator) -> torch.Tensor:
        cols = [s.sample(self.batch_size, g) * k.unit
                for s, k in zip(self.state_sets, self.renderer.kinds)]
        return torch.stack(cols, 1).float().to(self.images.x.device)

    def batch(self, step: int) -> PairBatch:
        epoch, i = divmod(step, self.steps_per_epoch)
        if epoch != self._epoch:
            self._order = torch.randperm(len(self.images), generator=generator(self.seed, 0, epoch))
            self._epoch = epoch
        idx = self._order[i * self.batch_size:(i + 1) * self.batch_size].to(self.images.x.device)
        g = generator(self.seed, 1, step)
        phi_a, phi_b = self._states(g), self._states(g)
        x = self.images.x[idx]
        return PairBatch(self.renderer(x, phi_a), self.renderer(x, phi_b),
                         phi_a, phi_b, self.images.y[idx], idx)
