"""The linear latent model: recognition as energy minimization over a transformation (report, Sections 3.1 to 3.3).

    nets        encoder f and decoder g
    action      the linear latent action rho(t): a fixed block rotation
    energy      EnergyModel: f, g, rho, prototypes, beta; energy on the candidate grid
    losses      the four training losses on a pair of views; the change between the views given or inferred
    inference   descent over t from t = 0 on a blurred energy that sharpens; grid readout as a diagnostic;
                the references a view is compared with (class prototypes or labelled exemplars)
"""
from __future__ import annotations

import warnings

import torch

from ..config import Config
from ..data.sources import image_channels
from ..data.states import SEEN, StateSet
from ..data.transforms import KINDS
from .action import Action, BlockRotation
from .energy import EnergyModel
from .inference import Readout, References, blur_schedule, descend, exemplars, grid_readout, prototypes
from .losses import Losses, compute_losses, infer_change, landscape_loss, to_unit
from .nets import Decoder, Encoder


def build_model(cfg: Config, n_classes: int = 10) -> EnergyModel:
    m, kinds = cfg.model, list(cfg.data.train_states)
    if kinds != ["rotation"]:
        raise NotImplementedError(f"the fixed action covers rotation only, got {kinds}")
    if list(m.grid) != kinds:
        raise ValueError(f"model.grid must list the kinds of change {kinds}, got {list(m.grid)}")
    action = BlockRotation(m.latent)

    sets = [StateSet(m.grid[k], KINDS[k].period) for k in kinds]
    if any(s.points is None for s in sets):
        raise ValueError("model.grid needs a step: the candidates are a fixed grid")
    units = torch.tensor([KINDS[k].unit for k in kinds], dtype=torch.float64)
    grid = (torch.cartesian_prod(*[s.points for s in sets]).view(-1, len(kinds)) * units).float()
    periods = torch.tensor([KINDS[k].period or 0.0 for k in kinds], dtype=torch.float64) * units

    # the landscape target of a view at state phi is t = -phi, snapped to the grid
    for k, grid_set in zip(kinds, sets):
        train = StateSet(cfg.data.train_states[k], KINDS[k].period)
        if train.points is None or (grid_set.tag(-train.points) != SEEN).any():
            warnings.warn(f"{k}: some training states are not on the candidate grid; "
                          "their landscape targets are snapped to the nearest grid point")

    w = cfg.loss
    if w.change not in ("given", "inferred"):
        raise ValueError(f"loss.change must be given or inferred, got {w.change!r}")
    if m.readout.references not in ("prototypes", "exemplars"):
        raise ValueError(f"model.readout.references must be prototypes or exemplars, got {m.readout.references!r}")
    if w.change == "inferred" and w.land:
        raise ValueError("loss.land needs the state and the label of every view; set it to 0 with loss.change: inferred")
    if not w.land and m.readout.references == "prototypes":
        raise ValueError("without the landscape loss no prototype is trained; set model.readout.references: exemplars")
    unit = 0.0
    if w.change == "inferred":
        unit = typical_change(cfg) if w.unit is None else w.unit
    c = image_channels(cfg.data.dataset)
    return EnergyModel(Encoder(m.channels, m.latent.dim, cfg.data.canvas, c),
                       Decoder(m.channels, m.latent.dim, cfg.data.canvas, c),
                       action, n_classes, grid, units.float(), periods.float(), kinds, m.beta_init,
                       m.latent.length, unit * float(units[0]))


def typical_change(cfg: Config, pairs: int = 200_000) -> float:
    """Root mean square of the change between two views drawn from the training states, in config units."""
    from ..utils import generator

    (kind, spec), = cfg.data.train_states.items()
    states, g = StateSet(spec, KINDS[kind].period), generator(0, 7)
    return float((states.sample(pairs, g) - states.sample(pairs, g)).pow(2).mean().sqrt())
