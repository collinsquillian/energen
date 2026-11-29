"""The four training losses on a pair of views (Table 1 of the report).

Squared errors are summed over the elements of an image or embedding and
averaged over the batch, so each loss is the report's squared norm.

In the supervised regime the change between the two views, their states and
their label are given. In the less supervised regime (`loss.change: inferred`,
`loss.land: 0`) the model infers the change itself and none of the three is read.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..config import LossConfig
from ..data import PairBatch
from .energy import EnergyModel


@dataclass
class Losses:
    auto: torch.Tensor                # || g(f(x_a)) - x_a ||^2
    trans: torch.Tensor               # || rho(t_ab) f(x_a) - f(x_b) ||^2
    pred: torch.Tensor                # || g(rho(t_ab) f(x_a)) - x_b ||^2
    land: torch.Tensor                # cross-entropy over the candidates (t_j, c_y)
    # diagnostics, never optimized
    oracle: torch.Tensor              # || g(f(x_b)) - x_b ||^2
    land_acc: torch.Tensor            # share of views whose lowest candidate is the true one
    class_acc: torch.Tensor           # share whose lowest candidate has the true class
    z_norm: torch.Tensor              # mean length of an embedding; nothing in the objective fixes it unless model.latent.length does
    change_slope: torch.Tensor        # the change used per unit of true change (least squares); 1 when given, +-1 when inferred well

    def total(self, w: LossConfig) -> torch.Tensor:
        return self.pred + w.auto * self.auto + w.trans * self.trans + w.land * self.land

    def floats(self) -> dict[str, float]:
        return {k: v.item() for k, v in vars(self).items()}


def landscape_loss(energy: torch.Tensor, beta: torch.Tensor, j: torch.Tensor,
                   y: torch.Tensor) -> torch.Tensor:
    """-log p(t_j, c_y | x) under the Boltzmann distribution of energy [N, G, C].

    Its gradient with respect to the energy of a candidate is beta (q - p) / N,
    with q one-hot at the true candidate: a descent step lowers the true
    candidate's energy and raises every competitor's by its Boltzmann weight.
    """
    return F.cross_entropy(-beta * energy.flatten(1), j * energy.shape[2] + y)


@torch.no_grad()
def infer_change(model: EnergyModel, z_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
    """[B, 1] the change after which view a, decoded, looks most like view b; no label, no state.

    Every candidate change of the grid is tried in the image, and the answer
    may lie between two candidates: it is the lowest point of the parabola
    through the best candidate and its two neighbours round the circle.
    One periodic kind of change only.
    """
    grid, G = model.grid, len(model.grid)
    drawn = model.decode(model.action(z_a[:, None], grid[None]).flatten(0, 1)).unflatten(0, (len(z_a), G))
    cost = (drawn - x_b[:, None]).flatten(2).pow(2).sum(-1)       # [B, G]
    j = cost.argmin(1, keepdim=True)
    lo, mid, hi = (cost.gather(1, (j + d) % G) for d in (-1, 0, 1))
    shift = (0.5 * (lo - hi) / (lo - 2 * mid + hi).clamp(min=1e-12)).clamp(-0.5, 0.5)
    return grid[j[:, 0]] + shift * (grid[1] - grid[0])


def to_unit(model: EnergyModel, t: torch.Tensor) -> torch.Tensor:
    """Inferred changes rescaled so that their typical size is the model's unit.

    Without it "nothing changed" satisfies the objective. The typical size is a
    running root mean square, kept with the model so that a resumed run continues it.
    """
    if model.unit == 0:
        return t
    rms = t.pow(2).mean().sqrt()
    if model.training:
        model.change_rms.copy_(rms if model.change_rms == 0 else 0.98 * model.change_rms + 0.02 * rms)
    return t * (model.unit / model.change_rms.clamp(min=1e-6))


def compute_losses(model: EnergyModel, batch: PairBatch, cfg: LossConfig | None = None) -> Losses:
    cfg = cfg or LossConfig()
    sq = lambda d: d.flatten(1).pow(2).sum(1).mean()
    B = batch.x_a.shape[0]
    z = model.encode(torch.cat([batch.x_a, batch.x_b]))
    z_a, z_b = z[:B], z[B:]
    t_ab = batch.t_ab if cfg.change == "given" else to_unit(model, infer_change(model, z_a, batch.x_b))
    moved = model.action(z_a, t_ab)

    auto = sq(model.decode(z_a) - batch.x_a)
    trans = sq(moved - z_b)
    pred = sq(model.decode(moved) - batch.x_b)

    nan = z.new_full((), float("nan"))
    land, land_acc, class_acc = z.new_zeros(()), nan, nan
    if cfg.land:
        # each view on its own: its way back to upright and its label
        energy = model.grid_energy(z)                            # [2B, G, C]
        j, y = model.grid_index(torch.cat([batch.t_a, batch.t_b])), torch.cat([batch.y, batch.y])
        land = landscape_loss(energy, model.beta, j, y)
        with torch.no_grad():
            lowest = energy.flatten(1).argmin(1)
            C = energy.shape[2]
            land_acc = (lowest == j * C + y).float().mean()
            class_acc = (lowest % C == y).float().mean()

    with torch.no_grad():
        oracle = sq(model.decode(z_b) - batch.x_b)
        true = batch.t_ab.flatten()
        slope = t_ab.flatten() @ true / (true @ true).clamp(min=1e-12)
    return Losses(auto, trans, pred, land, oracle, land_acc, class_acc, z.detach().norm(dim=1).mean(), slope)
