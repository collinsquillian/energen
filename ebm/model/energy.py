"""The energy E(x, t, r) = || rho(t) f(x) - r ||^2 and everything it is made of."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .action import Action
from .nets import Decoder, Encoder


class EnergyModel(nn.Module):
    """Encoder, decoder, action, one prototype per class and the inverse temperature.

    `grid` [G, n] holds the candidate transformations t_j of the landscape
    loss, in parameter units. `units` [n] converts config units to parameter
    units and `periods` [n] is the period of each kind (0 = not periodic).
    With `length` every embedding is scaled to that length. `unit` is the
    typical size of a change between two views, in parameter units, to which
    inferred changes are rescaled (0 = not rescaled); `change_rms` is the
    running typical size of the changes the model has inferred so far.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder, action: Action, n_classes: int,
                 grid: torch.Tensor, units: torch.Tensor, periods: torch.Tensor,
                 kinds: list[str], beta_init: float = 1.0, length: float | None = None, unit: float = 0.0):
        super().__init__()
        self.encoder, self.decoder, self.action, self.kinds = encoder, decoder, action, kinds
        self.length = length
        self.register_buffer("unit", torch.tensor(float(unit)))
        self.register_buffer("change_rms", torch.tensor(0.0))
        self.prototypes = nn.Parameter(torch.randn(n_classes, action.dim) / math.sqrt(action.dim))
        self.log_beta = nn.Parameter(torch.tensor(math.log(beta_init)))
        self.register_buffer("grid", grid)
        self.register_buffer("units", units)
        self.register_buffer("periods", periods)

    @property
    def beta(self) -> torch.Tensor:
        return self.log_beta.exp()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return z if self.length is None else F.normalize(z, dim=-1) * self.length

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def energy(self, z: torch.Tensor, t: torch.Tensor, r: torch.Tensor,
               blur: torch.Tensor | None = None) -> torch.Tensor:
        """|| rho(t) z - r ||^2 for z [..., D], t [..., n], r [..., D], broadcast together.

        With `blur` [n], the energy averaged over a Gaussian cloud of
        transformations of that width around t. The action preserves length, so
        the average only damps the cross term.
        """
        moved = self.action(z, t)
        if blur is None:
            return (moved - r).pow(2).sum(-1)
        return z.pow(2).sum(-1) + r.pow(2).sum(-1) - 2 * (r * self.action.damp(moved, blur)).sum(-1)

    def grid_energy(self, z: torch.Tensor, refs: torch.Tensor | None = None) -> torch.Tensor:
        """Energy of every candidate (t_j, r) for z [B, D] -> [B, G, R]; the references are the prototypes unless given."""
        if refs is None:
            return self.energy(z[:, None, None], self.grid[:, None], self.prototypes)
        moved = self.action(z[:, None], self.grid[None])         # [B, G, D]; the same energy without a [B, G, R, D] tensor
        return z.pow(2).sum(-1)[:, None, None] + refs.pow(2).sum(-1) - 2 * moved @ refs.T

    def grid_index(self, t: torch.Tensor) -> torch.Tensor:
        """Index [B] of the grid point nearest to t [B, n], around the circle for periodic kinds."""
        d = t[:, None] - self.grid                               # [B, G, n]
        wrapped = d - self.periods * torch.round(d / self.periods.clamp(min=1e-12))
        d = torch.where(self.periods > 0, wrapped, d)
        return d.pow(2).sum(-1).argmin(1)
