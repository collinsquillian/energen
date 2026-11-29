"""Evaluate a model on a probe, with both readouts.

One record per eval state, true class and readout, holding counts and sums:

    n        views
    correct  views whose predicted class is the true one
    err_<kind>  summed absolute error of the transformation inferred for the
             true class against the true way back to upright, in config units
    rel_<kind>  the same error after subtracting what the model infers for the
             untransformed view of the same image: does the estimate follow the
             transformation, whatever pose the image started in
    n_rel    views that enter rel_<kind>: all but the untransformed view itself
    steps    summed descent steps of the predicted class (descent only)
    capped   descents of the predicted class that ran out of steps at some level

    mirrored 1 if the errors are measured against the transformation counted the
             other way round (see below), else 0

The label calls every image upright as it was written, so err_<kind> also
counts each image's own tilt against the class prototype. rel_<kind> does not.

A model that infers the change between views itself is free to count it in
either direction. For such a model both directions are scored and the one with
the smaller tracking error over the whole probe is reported.
"""
from __future__ import annotations

import pandas as pd
import torch

from .config import DescentConfig
from .data import TAGS, Probe
from .model import EnergyModel, References, descend, grid_readout, prototypes


def transformation_error(t: torch.Tensor, phi: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
    """|t - (-phi)| per kind of change, the short way around for periodic kinds."""
    d = t + phi
    wrapped = d - periods * torch.round(d / periods.clamp(min=1e-12))
    return torch.where(periods > 0, wrapped, d).abs()


def tracking_error(t: torch.Tensor, t_rest: torch.Tensor, phi: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
    """The error of the change in the estimate, t - t_rest, against the change in the view, -phi.

    t_rest is what was inferred for the untransformed view of the same image.
    """
    return transformation_error(t - t_rest, phi, periods)


@torch.no_grad()
def evaluate(model: EnergyModel, probe: Probe, cfg: DescentConfig, split: str, step: int,
             refs: References | None = None) -> pd.DataFrame:
    """`refs` are what a view is compared with; the class prototypes unless given."""
    refs = prototypes(model) if refs is None else refs
    G, C = len(probe.states), refs.n_classes
    periods, units = model.periods.cpu(), model.units.cpu()
    views = {k: [] for k in ("state", "cls", "idx", "phi")}
    inferred = {r: {k: [] for k in ("t", "correct", "steps", "capped")} for r in ("grid", "descent")}
    for v in probe:
        z = model.encode(v.x)
        rows = torch.arange(len(v.y), device=z.device)
        for key, value in (("state", v.state), ("cls", v.y), ("idx", v.idx), ("phi", v.phi)):
            views[key].append(value.cpu())
        for readout, out in (("grid", grid_readout(model, z, refs)), ("descent", descend(model, z, cfg, refs=refs))):
            got = inferred[readout]
            got["t"].append(out.t_all[rows, v.y].cpu())                      # of the true class
            got["correct"].append((out.pred == v.y).float().cpu())
            if out.steps is None:
                got["steps"].append(torch.full((len(rows),), float("nan")))
                got["capped"].append(torch.zeros(len(rows)))
            else:
                got["steps"].append(out.steps[rows, out.pred].float().cpu())
                got["capped"].append(out.capped[rows, out.pred].float().cpu())
    state, cls, idx, phi = (torch.cat(views[k]) for k in ("state", "cls", "idx", "phi"))

    rest = (probe.states == 0).all(1).nonzero().flatten().cpu()                # the untransformed state, if evaluated
    at_rest = state == rest[0] if len(rest) else torch.zeros_like(state, dtype=torch.bool)
    measures = (["n", "correct", "steps", "capped"] + [f"err_{k}" for k in model.kinds]
                + ["n_rel"] + [f"rel_{k}" for k in model.kinds])
    rows_of = torch.arange(G).repeat_interleave(C)
    frames = []
    free_direction = bool(model.unit != 0)                       # the model inferred its changes itself

    def errors(t: torch.Tensor, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        err = transformation_error(t, phi, periods) / units
        if len(rest):
            t_rest = torch.zeros(int(idx.max()) + 1, t.shape[1])
            t_rest[idx[at_rest]] = t[at_rest]
            rel = tracking_error(t, t_rest[idx], phi, periods) / units
            rel[at_rest] = 0
            return err, rel, (~at_rest).float()
        return err, torch.full_like(err, float("nan")), torch.zeros(len(t))

    for readout, got in inferred.items():
        t = torch.cat(got["t"])
        err, rel, counted = errors(t, phi)
        mirrored = 0
        if free_direction:
            other = errors(t, -phi)
            size = lambda e: (e[1] if len(rest) else e[0]).sum()
            if size(other) < size((err, rel)):
                (err, rel, counted), mirrored = other, 1
        values = torch.stack([torch.ones(len(t)), torch.cat(got["correct"]), torch.cat(got["steps"]),
                              torch.cat(got["capped"]), *err.T, counted, *rel.T], 1).double()
        total = torch.zeros(G * C, len(measures), dtype=torch.float64).index_add_(0, state * C + cls, values)
        frame = pd.DataFrame({"split": split, "step": step,
                              **{k: probe.grid[rows_of, i].numpy() for i, k in enumerate(model.kinds)},
                              "tag": [TAGS[t] for t in probe.tags.cpu()[rows_of].tolist()],
                              "cls": torch.arange(C).repeat(G).numpy(), "readout": readout, "mirrored": mirrored,
                              **{m: total[:, i].numpy() for i, m in enumerate(measures)}})
        frames.append(frame[frame.n > 0])
    return pd.concat(frames, ignore_index=True)
