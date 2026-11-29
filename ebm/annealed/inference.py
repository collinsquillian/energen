"""Recognition at test time: descend on the un-warp from the view as given, then read the class.

The descent runs level by level, widest first, `steps` steps a level; a step
moves the un-warp by rate x sigma_k x slope, which at rate 1 jumps to where the
level's landscape says the answer is. The class is the one with the lowest
energy at the end, on the narrowest level.

With `starts` > 1 the descent is run from that many un-turns spread evenly
round the circle and the end with the lowest energy is kept.
"""
from __future__ import annotations

import torch

from ..config import AnnealedConfig
from .energy import Net, any_class, slope
from .warp import Warp


@torch.no_grad()
def descend_once(net: Net, warp: Warp, view: torch.Tensor, sigma: torch.Tensor, steps: int, rate: float,
                 start: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The un-warp u [B, 5] at the end and after every level [K, B, 5]."""
    u = torch.zeros(len(view), 5, device=view.device) if start is None else start.clone()
    after = []
    for k in range(len(sigma)):
        level = torch.full((len(view),), k, device=view.device)
        for _ in range(steps):
            u = u - rate * sigma[k] * slope(net, warp, view, u, level)[0]
        after.append(u)
    return u, torch.stack(after)


@torch.no_grad()
def end_energy(net: Net, warp: Warp, view: torch.Tensor, u: torch.Tensor, sigma: torch.Tensor, pick: str) -> torch.Tensor:
    """[B] the any-class energy of the un-warp u: on the narrowest level (last) or summed over all levels (sum)."""
    which = {"last": [len(sigma) - 1], "sum": range(len(sigma))}[pick]
    return sum(any_class(net(warp.unwarp(view, u), torch.full((len(view),), k, device=view.device))) for k in which)


@torch.no_grad()
def descend(net: Net, warp: Warp, view: torch.Tensor, sigma: torch.Tensor, cfg: AnnealedConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """As `descend_once`, from `cfg.starts` starts, keeping per view the end with the lowest energy."""
    if cfg.starts <= 1:
        return descend_once(net, warp, view, sigma, cfg.descent_steps, cfg.rate)
    best = None
    for j in range(cfg.starts):
        start = torch.zeros(len(view), 5, device=view.device)
        start[:, 0] = warp.turn * j / cfg.starts
        u, after = descend_once(net, warp, view, sigma, cfg.descent_steps, cfg.rate, start)
        e = end_energy(net, warp, view, u, sigma, cfg.pick)
        if best is None:
            best = [u, after, e]
        else:
            lower = e < best[2]
            best = [torch.where(lower[:, None], u, best[0]), torch.where(lower[None, :, None], after, best[1]),
                    torch.where(lower, e, best[2])]
    return best[0], best[1]


@torch.no_grad()
def read(net: Net, warp: Warp, view: torch.Tensor, u: torch.Tensor, level: int) -> torch.Tensor:
    """[B] the class with the lowest energy at the un-warp u on `level`."""
    return net(warp.unwarp(view, u), torch.full((len(view),), level, device=view.device)).argmin(1)
