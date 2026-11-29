"""Evaluate the annealed model: one kind of change is swept across and beyond its training span.

A test condition fixes one kind at a value (degrees of rotation, a zoom
factor, pixels of shift to the side) and draws the other kinds within their
training spans. One record per condition:

    n           views
    correct     views read as their true class after the descent
    first_look  views read as their true class without any descent, on the widest level
    close       descents that end with less than `close` left over (all parameters, in units)
    left_deg    median size of the turn left over, degrees
    left        median size of what is left over, all parameters together, in units

Counts add up over conditions and seeds; the two medians are per condition.
"""
from __future__ import annotations

import math

import pandas as pd
import torch

from ..config import AnnealedConfig
from ..utils import generator
from .energy import Net
from .inference import descend, read
from .warp import OWNS, Uprights, Warp, left_over


def conditions(cfg: AnnealedConfig) -> list[tuple[str, float, bool]]:
    """(kind, value, inside the training span) for every test value of every kind, in the order of the config."""
    out = []
    for name, kind in cfg.kinds.items():
        size = (lambda v: abs(math.log(v))) if name == "zoom" else abs
        limit = math.log(kind.span) if name == "zoom" else kind.span
        out += [(name, v, size(v) <= limit + 1e-6) for v in kind.test]
    return out


@torch.no_grad()
def evaluate(net: Net, warp: Warp, images: Uprights, cfg: AnnealedConfig, sigma: torch.Tensor,
             split: str, step: int) -> pd.DataFrame:
    device, N = sigma.device, len(images)
    close, last = cfg.close * warp.turn / 360, len(sigma) - 1
    rows = []
    for i, (kind, value, inside) in enumerate(conditions(cfg)):
        q = warp.poses(N, generator(0, 5, i))
        q[:, OWNS[kind][0]] = warp.value(kind, value)
        left, correct, first_look = [], 0, 0
        for part in torch.arange(N, device=device).split(cfg.eval_batch):
            view, y = warp.view(images.x[part], q[part]), images.y[part]
            u, _ = descend(net, warp, view, sigma, cfg)
            left.append(left_over(q[part], u * warp.unit) / warp.unit)        # in units of each kind
            correct += (read(net, warp, view, u, last) == y).sum().item()
            first_look += (read(net, warp, view, torch.zeros_like(u), 0) == y).sum().item()
        left = torch.cat(left)                                                # [N, 5]
        size = left.norm(dim=1)
        rows.append({"split": split, "step": step, "kind": kind, "value": value, "inside": inside, "n": N,
                     "correct": correct, "first_look": first_look, "close": (size < close).sum().item(),
                     "left_deg": (left[:, 0].abs() * 360 / warp.turn).median().item(),
                     "left": size.median().item(), "starts": cfg.starts, "pick": cfg.pick})
    return pd.DataFrame(rows)


def summary(records: pd.DataFrame) -> pd.DataFrame:
    """Accuracy with and without the descent and what the descent leaves over, inside and outside the
    training spans: over all conditions and for each kind of change."""
    def one(name: str, r: pd.DataFrame) -> dict:
        out = {"kind": name}
        for where, rows in (("inside", r[r.inside]), ("outside", r[~r.inside])):
            n = rows.n.sum() or float("nan")                                  # no condition on this side: no rate
            out[f"accuracy_{where}"] = rows.correct.sum() / n
            out[f"first_look_{where}"] = rows.first_look.sum() / n
            out[f"close_{where}"] = rows.close.sum() / n
            out[f"left_deg_{where}"] = rows.left_deg.mean()
        return out

    return pd.DataFrame([one("all", records)] + [one(k, records[records.kind == k]) for k in records.kind.unique()])
