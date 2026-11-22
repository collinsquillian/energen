"""Which states a kind of change takes, and how an eval state relates to training.

Everything here is in config units (degrees for rotation) and float64, so grid
points and comparisons are exact; callers convert to parameter units.
"""
from __future__ import annotations

import math

import torch

from ..config import StateSpec

# relation of an eval state to the training states
SEEN, INTERP, EXTRAP = 0, 1, 2        # trained on · inside the range, untrained · outside
TAGS = ("seen", "interp", "extrap")
_TOL = 1e-6


class StateSet:
    """A union of closed intervals, optionally restricted to multiples of `step`.

    Multiples of the step rather than offsets from the lower bound, so that 0,
    the upright state, is on the grid whenever it is in range.
    """

    def __init__(self, spec: StateSpec, period: float | None = None):
        self.intervals = torch.tensor(spec.range, dtype=torch.float64).view(-1, 2)
        if (self.intervals[:, 0] > self.intervals[:, 1]).any():
            raise ValueError(f"intervals must be [lo, hi] with lo <= hi, got {spec.range}")
        self.step, self.period = spec.step, period
        self.points = None if spec.step is None else self._grid(spec.step)

    def _grid(self, step: float) -> torch.Tensor:
        pts = [torch.arange(math.ceil(lo / step - _TOL), math.floor(hi / step + _TOL) + 1,
                            dtype=torch.float64) * step for lo, hi in self.intervals.tolist()]
        pts = torch.cat(pts).unique()
        if self.period is not None:   # -180 and 180 are one rotation: keep the lower
            twin = ((pts[:, None] - pts[None, :] - self.period).abs() < _TOL).any(1)
            pts = pts[~twin]
        if len(pts) == 0:
            raise ValueError(f"no multiple of {step} lies in {self.intervals.tolist()}")
        return pts

    def sample(self, n: int, g: torch.Generator) -> torch.Tensor:
        """n states drawn uniformly: over the grid points, or over the intervals."""
        if self.points is not None:
            return self.points[torch.randint(len(self.points), (n,), generator=g)]
        length = self.intervals[:, 1] - self.intervals[:, 0]
        if length.sum() == 0:         # only degenerate intervals: pick among them
            return self.intervals[torch.randint(len(length), (n,), generator=g), 0]
        k = torch.multinomial(length, n, replacement=True, generator=g)
        u = torch.rand(n, generator=g, dtype=torch.float64)
        return self.intervals[k, 0] + u * length[k]

    def _images(self, t: torch.Tensor) -> torch.Tensor:
        """t and its periodic copies, [..., 1 or 3]."""
        shifts = [0.0] if self.period is None else [-self.period, 0.0, self.period]
        return t.double().unsqueeze(-1) + torch.tensor(shifts, dtype=torch.float64)

    def _within(self, t: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        t = self._images(t).unsqueeze(-1)
        return ((t >= lo - _TOL) & (t <= hi + _TOL)).flatten(-2).any(-1)

    def tag(self, t: torch.Tensor) -> torch.Tensor:
        """SEEN / INTERP / EXTRAP for each state in t, relative to this (training) set."""
        if self.points is None:
            seen = self._within(t, self.intervals[:, 0], self.intervals[:, 1])
        else:
            d = self._images(t).unsqueeze(-1) - self.points
            seen = (d.abs() < _TOL).flatten(-2).any(-1)
        hull = self._within(t, self.intervals[:, 0].min()[None], self.intervals[:, 1].max()[None])
        tag = torch.full(t.shape, EXTRAP, dtype=torch.long)
        tag[hull] = INTERP
        tag[seen] = SEEN
        return tag
