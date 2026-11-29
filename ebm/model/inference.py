"""Recognition at test time: minimize the energy over t for every class.

`descend` is the model's inference. It starts on the energy blurred over
transformations, where only the slowly turning parts of the embedding count
and far-away answers are still downhill, and sharpens the blur level by level
until it descends on the energy itself. `grid_readout` takes the minimum over
the candidate grid instead and is a diagnostic: where the grid is right and
descent is wrong, the landscape is fine and the search failed.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import DescentConfig
from .energy import EnergyModel


@dataclass
class References:
    """What a view is compared with: embeddings r [R, D] and the class each one stands for, names [R].

    The trained prototypes are one reference per class. A model trained without
    labels has none; its references are labelled upright images embedded after
    training, several per class.
    """
    r: torch.Tensor
    names: torch.Tensor

    @property
    def n_classes(self) -> int:
        return int(self.names.max()) + 1


def prototypes(model: EnergyModel) -> References:
    protos = model.prototypes.detach()
    return References(protos, torch.arange(len(protos), device=protos.device))


@dataclass
class Readout:
    pred: torch.Tensor                # [B] class with the lowest final energy
    t: torch.Tensor                   # [B, n] inferred transformation of that class
    energy: torch.Tensor              # [B, C] final energy of every class: of its lowest reference
    t_all: torch.Tensor               # [B, C, n] final transformation of every class
    steps: torch.Tensor | None = None  # [B, C] accepted steps (descent only)
    capped: torch.Tensor | None = None  # [B, C] ran out of steps at some level (descent only)
    path: torch.Tensor | None = None   # [K + 1, B, R, n] if recorded (descent only), per reference


def _pick(energy: torch.Tensor, t_all: torch.Tensor, refs: References, **per_ref) -> Readout:
    """From one value per reference [B, R, ...] to one per class: that of the class's lowest reference."""
    B, C = energy.shape[0], refs.n_classes
    if energy.shape[1] != C or (refs.names != torch.arange(C, device=energy.device)).any():
        own = refs.names[None, :, None] == torch.arange(C, device=energy.device)             # [1, R, C]
        best = torch.where(own, energy[:, :, None], torch.inf).argmin(1)                    # [B, C] reference index
        rows = torch.arange(B, device=energy.device)[:, None]
        energy, t_all = energy[rows, best], t_all[rows, best]
        per_ref = {k: v if v is None else v[rows, best] for k, v in per_ref.items()}
    pred = energy.argmin(1)
    return Readout(pred, t_all[torch.arange(B, device=pred.device), pred], energy, t_all, **per_ref)


def blur_schedule(model: EnergyModel, cfg: DescentConfig) -> list[tuple[torch.Tensor | None, torch.Tensor]]:
    """(blur, largest step) per level, in parameter units; the last level is the energy itself.

    A step is never larger than the blur of its level: adjustments happen at
    the scale that is currently being resolved.
    """
    per_kind = lambda d: torch.tensor([d[k] for k in model.kinds], device=model.units.device) * model.units
    bound, blur, levels = per_kind(cfg.delta_max), per_kind(cfg.blur), []
    for _ in range(cfg.blur_levels):
        levels.append((blur, torch.minimum(bound, blur)))
        blur = blur * cfg.blur_decay
    return levels + [(None, torch.minimum(bound, blur) if cfg.blur_levels else bound)]


@torch.enable_grad()
def descend(model: EnergyModel, z: torch.Tensor, cfg: DescentConfig,
            record_path: bool = False, refs: References | None = None) -> Readout:
    """Descent on t from t = 0, in parallel for every reference, level by level of `blur_schedule`.

    The references are the class prototypes unless given.

    Within a level every step has the same length, the level's largest step,
    in the downhill direction: the size of the slope plays no role, so nothing
    depends on the scale of the embedding. A step that lowers the energy by
    less than tol times the level's initial energy is not taken and the reference's
    step is halved; after `halvings` of these the reference has settled at this
    level and continues from there at the next.
    """
    refs = prototypes(model) if refs is None else refs
    z, protos = z.detach(), refs.r.detach()

    def energy_and_slope(t: torch.Tensor, blur: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        t = t.detach().requires_grad_(True)
        energy = model.energy(z[:, None], t, protos, blur)       # [B, C]
        (slope,) = torch.autograd.grad(energy.sum(), t)
        return energy.detach(), slope

    t = torch.zeros(z.shape[0], protos.shape[0], len(model.kinds), device=z.device)
    steps = torch.zeros(t.shape[:2], dtype=torch.long, device=z.device)
    capped = torch.zeros(t.shape[:2], dtype=torch.bool, device=z.device)
    path = [t]
    for blur, bound in blur_schedule(model, cfg):
        energy, slope = energy_and_slope(t, blur)
        floor = cfg.tol * energy
        scale = torch.ones_like(energy)
        active = torch.ones_like(energy, dtype=torch.bool)
        for _ in range(cfg.max_steps):
            downhill = -slope * bound                            # the slope per largest step of each kind
            downhill = downhill / downhill.norm(dim=-1, keepdim=True).clamp(min=1e-30)
            moved = t + downhill * bound * scale[..., None]
            lower, slope_there = energy_and_slope(moved, blur)
            taken = active & (energy - lower > floor)
            t = torch.where(taken[..., None], moved, t)
            energy = torch.where(taken, lower, energy)
            slope = torch.where(taken[..., None], slope_there, slope)
            steps += taken
            scale = torch.where(active & ~taken, scale / 2, scale)
            active = active & (scale > 0.5 ** (cfg.halvings + 0.5))
            if record_path:
                path.append(t)
            if not active.any():
                break
        else:
            capped |= active
    out = _pick(energy, t, refs, steps=steps, capped=capped)
    out.path = torch.stack(path) if record_path else None
    return out


@torch.no_grad()
def grid_readout(model: EnergyModel, z: torch.Tensor, refs: References | None = None) -> Readout:
    """The lowest candidate on the grid, per reference."""
    refs = prototypes(model) if refs is None else refs
    energy, j = model.grid_energy(z, refs.r).min(1)              # [B, R] each
    return _pick(energy, model.grid[j], refs)


@torch.no_grad()
def exemplars(model: EnergyModel, images, renderer, n: int, seed: int) -> References:
    """n labelled upright images of `images`, balanced over classes and embedded by the model."""
    from ..data.sources import stratified_sample
    from ..utils import generator

    idx = stratified_sample(images.y.cpu(), n, generator(seed, 21)).to(images.x.device)
    rest = torch.zeros(len(idx), len(renderer.kinds), device=images.x.device)
    r = torch.cat([model.encode(renderer(images.x[i], rest[:len(i)])) for i in idx.split(1000)])
    return References(r, images.y[idx])
