"""What a training step asks of the model, or of the baseline. Batches are a function of (seed, step).

The vol model's step is vol.training_losses_vol; the sim3 model's, and the baseline's when zoom or shift
are on, is sim3_losses.training_losses_sim3. `total` weighs the losses of all of them."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .. import utils
from ..annealed.energy import any_class
from ..config import Rot3dConfig
from .model import Flat, Latent, descents, slope
from .views import N1, N2, TOP, Shapes, draw, rot, tilt, top_tilt, usual


def distance(model: Latent, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared distance of two latents relative to their squared length, for the part that stays and the part that turns.

    A plain squared distance can be made small by making the latent small, or by keeping what
    should turn small next to what stays. Relative to the length of each part it cannot.
    """
    n = model.sizes[0]
    rel = lambda x, y: ((x - y).pow(2).sum(1) / (0.5 * (x.pow(2).sum(1) + y.pow(2).sum(1)) + 1e-8)).mean()
    return rel(a[:, :n], b[:, :n]) + rel(a[:, n:], b[:, n:])


def pair_views(shapes: Shapes, g: torch.Generator, batch: int, limit: float, pair_usual: bool):
    """Two views of an object and their rotations; no label. The first is anywhere. So is the second,
    unless `pair_usual`: then it is a usual view (tilted by at most `limit`), which uses that its pose is known to be usual."""
    device = shapes.device
    idx = shapes.fit[torch.randint(len(shapes.fit), (batch,), generator=g).to(device)]
    (Ta, Ha), (Tb, Hb) = ((tilt(a, d), usual(h)) for h, a, d in (draw(batch, g, far, device) for far in (math.pi, limit if pair_usual else math.pi)))
    Ra, Rb = Ta @ Ha, Tb @ Hb
    return Ra, Rb, shapes.view(idx, Ra), shapes.view(idx, Rb), Ta, Tb


def training_losses(model: Latent | Flat, shapes: Shapes, a: Rot3dConfig, sigma: torch.Tensor, seed: int, step: int) -> dict[str, torch.Tensor]:
    if a.model == "vol":
        from .vol import training_losses_vol
        return training_losses_vol(model, shapes, a, sigma, seed, step)
    if a.model == "sim3" or (isinstance(model, Flat) and (a.zoom_span > 1.0 or a.shift_span > 0.0 or a.pose_zoom > 1.0 or a.pose_shift > 0.0)):
        from .sim3_losses import training_losses_sim3
        return training_losses_sim3(model, shapes, a, sigma, seed, step)
    g, device, batch = utils.generator(seed, 1, step), shapes.device, a.batch
    limit, pose_limit = math.radians(a.label_tilt), math.radians(a.pose_tilt)
    n1, n2, top = (torch.tensor(v, device=device) for v in (N1, N2, TOP))
    idx = shapes.fit[torch.randint(len(shapes.fit), (batch,), generator=g).to(device)]
    heading, angle, direction = draw(batch, g, limit, device)
    labelled = torch.ones(batch, dtype=torch.bool, device=device)
    if pose_limit > limit:          # half of the views up to pose_limit: their pose is given, their label is not
        labelled = torch.arange(batch, device=device) < batch // 2
        angle = torch.where(labelled, angle, draw(batch, g, pose_limit, device)[1])
    T = tilt(angle, direction)
    view = shapes.view(idx, T @ usual(heading))

    if isinstance(model, Flat):
        z, f = model.encode(view)
        out = {"classify": F.cross_entropy(model.head(z[labelled]), shapes.y[idx][labelled])}
        if a.regress:           # the given poses: where the top points
            out["regress"] = (model.pose(f) - T @ top).pow(2).sum(1).mean()
        if a.contrast:          # the pairs: the two views of a pair agree, against the views of the other pairs
            _, _, va, vb, _, _ = pair_views(shapes, g, batch, limit, a.pair_usual)
            ua, ub = (model.encode(v)[0] for v in (va, vb))
            za, zb = F.normalize(ua, dim=1), F.normalize(ub, dim=1)
            logits, same = za @ zb.T / 0.1, torch.arange(batch, device=device)
            out["contrast"] = 0.5 * (F.cross_entropy(logits, same) + F.cross_entropy(logits.T, same))
            if a.distill:       # the reading of the usual view of a pair is the target for the other view
                out["distill"] = F.cross_entropy(model.head(ua), model.head(ub).detach().softmax(1))
        return out

    z = model.prepare(view)
    # The answer undoes the tilt. Noise leans the top away from it; the slope has to point the short way back.
    k = torch.randint(len(sigma), (batch,), generator=g).to(device)
    e = torch.randn(batch, 2, generator=g).to(device)
    eps = e[:, :1] * n1 + e[:, 1:] * n2
    turn = sigma[k, None] * eps
    size = turn.norm(dim=1, keepdim=True)
    short = (size + math.pi) % (2 * math.pi) - math.pi
    target = eps * short / size.clamp_min(1e-8)
    got, energies = slope(model, z, rot(turn) @ T.transpose(1, 2), k, train=True)
    out = {"slope": (got - target).pow(2).sum(1).mean(),
           "classify": F.cross_entropy(-energies[labelled], shapes.y[idx][labelled])}
    if a.pairs or a.distill:
        Ra, Rb, va, vb, Ta, Tb = pair_views(shapes, g, batch, limit, a.pair_usual)
        za, zb = model.prepare(va), model.prepare(vb)
    if a.distill:
        # The model's own reading of the usual view, at its un-tilt and the narrowest level, is the target for
        # the first view, read as a labelled view is: near its un-tilt, at a random level. No label.
        with torch.no_grad():
            wanted = (-model.energies(zb, Tb.transpose(1, 2), torch.full((batch,), len(sigma) - 1, device=device))).softmax(1)
        k2 = torch.randint(len(sigma), (batch,), generator=g).to(device)
        e2 = torch.randn(batch, 2, generator=g).to(device)
        near = rot(sigma[k2, None] * (e2[:, :1] * n1 + e2[:, 1:] * n2))
        out["distill"] = F.cross_entropy(-model.energies(za, near @ Ta.transpose(1, 2), k2), wanted)
    if a.pairs:
        sq = lambda d: d.flatten(1).pow(2).sum(1).mean()
        # the pictures the decoder is held to, at `decode` pixels whatever the size of a view
        small = (lambda v: F.avg_pool2d(v, a.canvas // a.decode)) if a.canvas > a.decode else (lambda v: v)
        moved = model.turn(za, Rb @ Ra.transpose(1, 2))
        # A view is decoded from its own turning part and the staying part of the other view,
        # so the pose cannot be carried by the part that stays.
        n = model.sizes[0]
        out["auto"] = sq(model.decoder(torch.cat([zb[:, :n], za[:, n:]], 1)) - small(va))
        out["trans"] = distance(model, moved, zb)
        out["pred"] = sq(model.decoder(moved) - small(vb))
    if a.rank:
        # The slope alone never compares the energy of two poses. So the model descends as in its test, from every
        # fixed start, and where it comes to rest far from standing, the energy there is to be above the energy at
        # the answer (noised at the narrowest level), both read at that level. No label; the poses are used.
        S = a.starts
        ends = descents(model, z.detach(), sigma, a.descent_steps, S, a.descend_from).flatten(0, 1)        # [S * batch, 3, 3]
        wrong = (top_tilt(ends @ T.repeat(S, 1, 1)) > a.far).float()
        last = torch.full((S * batch,), len(sigma) - 1, device=device)
        e = torch.randn(batch, 2, generator=g).to(device)
        near = rot(sigma[-1] * (e[:, :1] * n1 + e[:, 1:] * n2)) @ T.transpose(1, 2)
        at_answer = any_class(model.energies(z, near, last[:batch])).repeat(S)
        at_rest = any_class(model.energies(z.repeat(S, 1), ends, last))
        out["rank"] = (F.softplus(at_answer - at_rest) * wrong).sum() / wrong.sum().clamp(min=1)
        out["rank_share"] = wrong.mean()                # logged: the share of descents that rest far from standing
    return out


def total(out: dict[str, torch.Tensor], a: Rot3dConfig) -> torch.Tensor:
    """The slope and class losses have weight 1."""
    loss = out.get("slope", 0) + out["classify"] + a.distill * out.get("distill", 0)
    loss = loss + a.contrast * out.get("contrast", 0) + a.regress * out.get("regress", 0) + a.rank * out.get("rank", 0)
    if a.nce:
        loss = loss + a.nce * out.get("nce", 0)
    if "trans" in out:
        recon = out["auto"] + out["pred"]
        if a.per_area:
            recon = recon * (32 / a.decode) ** 2
        loss = loss + a.pairs * (recon + a.match * out["trans"])
    return loss

