"""The training objective of the annealed model, on one batch of views.

    slope      the answer plus noise of a random level: the slope of the any-class energy
               there must equal the noise (denoising score matching on the un-warp)
    classify   at the same noised un-warp the true class has the lowest energy (cross-entropy);
               with labels: inside only where that un-warp leaves the view within the spans
    contrast   the same un-warp turned far the wrong way costs more than the noised answer
    hard       far turns the model itself descends from: an end that is still far costs more

The answer is the un-warp that undoes the pose of the view when the pose is
given. When it is withheld the answer is "no un-warp": the view as it comes.
A turn then counts as wrong only if it leaves the training span from any view
inside it, that is beyond twice the span.

Two controls of how much pose the network is shown beyond the training spans: with `reach`
nothing it is shown, noised, turned far or descended, lies further from upright than reach
times the span of any kind; with `beyond` that share of its noised inputs lies beyond the
spans (and within the reach), the rest within them.

Batches are a pure function of (seed, step).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..config import AnnealedConfig
from ..utils import generator
from .energy import Net, any_class, slope
from .warp import Uprights, Warp, inverse, left_over


def draw(warp: Warp, images: Uprights, cfg: AnnealedConfig, sigma: torch.Tensor, g: torch.Generator) -> dict[str, torch.Tensor]:
    """One batch of what the network is shown, before any far turn: images idx, poses q, views,
    the answer (units), levels k and noise eps; the noised un-warp is answer + sigma[k] * eps.

    With `reach` no noised un-warp leaves a pose further from upright than reach times the span
    of any kind. With `beyond` exactly that share of the batch (rows picked at random) leaves the
    view beyond the spans and the rest within them. Noise that breaks either is drawn again (for a
    row that is to lie beyond, its level too, as narrow levels never get there); what still breaks
    them after that is pulled in (eps then names the change made).
    """
    device, B, active = sigma.device, cfg.batch, warp.active
    idx = torch.randint(len(images), (B,), generator=g).to(device)
    q = warp.poses(B, g, cfg.spread)
    view = warp.view(images.x[idx], q)
    answer = torch.zeros(B, 5, device=device) if cfg.pose == "withheld" else inverse(q) / warp.unit
    k = torch.randint(len(sigma), (B,), generator=g).to(device)
    eps = torch.randn(B, 5, generator=g).to(device) * active
    if not cfg.reach and cfg.beyond is None:
        return {"idx": idx, "q": q, "view": view, "answer": answer, "k": k, "eps": eps}
    if cfg.beyond is not None and not 0 <= cfg.beyond <= 1:
        raise ValueError(f"annealed.beyond is a share of the batch, got {cfg.beyond}")
    if cfg.beyond and cfg.reach and cfg.reach <= 1:
        raise ValueError("annealed.beyond > 0 needs annealed.reach beyond 1 (or 0, no limit)")
    limit = (warp.limit(cfg.reach) if cfg.reach else torch.full((5,), math.inf, device=device)).expand(B, 5)
    wanted = torch.zeros(B, dtype=torch.bool, device=device)                  # the rows that are to lie beyond the spans
    if cfg.beyond is not None:
        wanted[torch.randperm(B, generator=g)[:round(cfg.beyond * B)].to(device)] = True
        limit = torch.where(wanted[:, None], limit, warp.limit(1.0))
    breaks = lambda k, eps: (~warp.within(q, answer + sigma[k, None] * eps, limit)
                             | (wanted & warp.within(q, answer + sigma[k, None] * eps, warp.limit(1.0))))
    for _ in range(100):
        bad = breaks(k, eps)
        if not bad.any():
            break
        eps = torch.where(bad[:, None], torch.randn(B, 5, generator=g).to(device) * active, eps)
        if wanted.any():
            k = torch.where(bad & wanted, torch.randint(len(sigma), (B,), generator=g).to(device), k)
    far = ~warp.within(q, answer + sigma[k, None] * eps, limit)
    if far.any():
        u = warp.pull_in(q, answer + sigma[k, None] * eps, limit)
        eps = torch.where(far[:, None], (u - answer) / sigma[k, None] * active, eps)
    return {"idx": idx, "q": q, "view": view, "answer": answer, "k": k, "eps": eps}


def _apart(centre: torch.Tensor, gap: torch.Tensor, limit: float, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turns (units) within +-limit of upright and at least `gap` from `centre`, one per row, placed
    by u in [0, 1) evenly over what is allowed; and whether anything is allowed (where not: the centre)."""
    left, right = (centre - gap + limit).clamp(min=0), (limit - centre - gap).clamp(min=0)
    t, allowed = u * (left + right), (left + right) > 0
    return torch.where(allowed, torch.where(t < left, -limit + t, centre + gap + (t - left)), centre), allowed


def training_losses(net: Net, warp: Warp, images: Uprights, cfg: AnnealedConfig, sigma: torch.Tensor,
                    seed: int, step: int) -> dict[str, torch.Tensor]:
    g = generator(seed, 1, step)
    device, B, active = sigma.device, cfg.batch, warp.active
    withheld = cfg.pose == "withheld"
    d = draw(warp, images, cfg, sigma, g)
    q, view, answer, k, eps = d["q"], d["view"], d["answer"], d["k"], d["eps"]
    label = images.y[d["idx"]]
    limit = warp.limit(cfg.reach) if cfg.reach else None
    turn_limit = (limit[0] / warp.unit[0]).item() if cfg.reach else math.inf      # in units of rotation

    noised = answer + sigma[k, None] * eps
    got, _, energies = slope(net, warp, view, noised, k, train=True)
    per = (got - eps).pow(2).sum(1)                                           # predicting nothing costs the number of active parameters
    within = warp.within(q, noised, warp.limit(1.0))                         # the inputs that leave the view within the spans
    scored = within if cfg.labels == "inside" else torch.ones_like(within)
    classify = F.cross_entropy(-energies[scored], label[scored]) if scored.any() else energies.sum() * 0
    out = {"slope": per.mean(), "classify": classify, "inside": within.float().mean(), "labelled": scored.float().mean(),
           "per_level": torch.zeros(len(sigma), device=device).index_add_(0, k, per.detach()),
           "count": torch.bincount(k, minlength=len(sigma))}

    if cfg.contrast and active[0]:
        turn, half = warp.turn, warp.turn / 2
        reach = 2 * warp.span["rotation"] / warp.unit[0].item() if withheld else 0.0
        ok = (3 * sigma[k] < half).float()                                    # levels too wide to have a far side are left out
        gap = (3 * sigma[k].clamp(max=half / 3)).clamp(min=reach)             # further than three widths of the level's noise
        wrong = answer + sigma[k, None] * eps
        place = torch.rand(B, generator=g).to(device)
        if turn_limit < half:                                                 # the far turn stays within the reach
            now = left_over(q, wrong * warp.unit)[:, 0] / warp.unit[0]
            to, allowed = _apart(now, gap, turn_limit, place)
            wrong[:, 0] = wrong[:, 0] + to - now
            ok = ok * allowed.float()
        else:
            wrong[:, 0] = wrong[:, 0] + gap + place * (turn - 2 * gap)
        f_wrong = any_class(net(warp.unwarp(view, wrong), k))
        f_right = any_class(energies)
        out["contrast"] = (F.softplus(f_right - f_wrong) * ok).sum() / ok.sum().clamp(min=1)
        if cfg.hard:
            # The first `hard` answers of the batch are turned far round, noised and descended from the first
            # level that has a far side down to the narrowest, one step a level.
            n, first = cfg.hard, int((3 * sigma < half).float().argmax())
            u = answer[:n] + sigma[first] * torch.randn(n, 5, generator=g).to(device) * active
            place = torch.rand(n, generator=g).to(device)
            started = torch.ones(n, device=device)
            if turn_limit < half:                                             # starts and descents stay within the reach
                u = warp.pull_in(q[:n], u, limit)
                now = left_over(q[:n], u * warp.unit)[:, 0] / warp.unit[0]
                aim = left_over(q[:n], answer[:n] * warp.unit)[:, 0] / warp.unit[0]
                away = torch.full((n,), reach if withheld else turn / 8, device=device)
                to, allowed = _apart(aim, away, turn_limit, place)
                u[:, 0] = u[:, 0] + to - now
                started = allowed.float()
            else:
                u[:, 0] = u[:, 0] + (reach + (turn - 2 * reach) * place if withheld else turn / 4 + half * place)
            ends = torch.zeros(len(sigma), n, 5, device=device)
            for j in range(first, len(sigma)):
                level = torch.full((n,), j, device=device)
                u = (u - sigma[j] * slope(net, warp, view[:n], u, level)[0]).detach()
                if limit is not None:
                    u = warp.pull_in(q[:n], u, limit)
                ends[j] = u
            end = ends[k[:n], torch.arange(n, device=device)]                 # each one's end on its own level
            turned = (end[:, 0] - answer[:n, 0] + half) % turn - half
            far = ((turned.abs() > (reach if withheld else turn / 8)) & (k[:n] >= first)).float() * started
            f_end = any_class(net(warp.unwarp(view[:n], end), k[:n]))
            out["hard"] = (F.softplus(f_right[:n] - f_end) * far).sum() / far.sum().clamp(min=1)
            out["hard_share"] = far.sum() / (k[:n] >= first).float().sum().clamp(min=1)   # of the far turns, how many stay far
    return out


def total(out: dict[str, torch.Tensor], cfg: AnnealedConfig) -> torch.Tensor:
    return (out["slope"] + cfg.contrast * (out.get("contrast", 0.0) + out.get("hard", 0.0))
            + cfg.classify * out["classify"])
