"""The test of a model over tilts. Runs with zoom or shift (model sim3, or flat with their spans) are
tested by sim3_eval.evaluate_sim3 instead, and their records and summaries are those of sim3_eval.py."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..config import Rot3dConfig
from .model import Flat, Latent, descents, lowest
from .views import DIRECTIONS, TILTS, Shapes, tilt, top_tilt, usual

# shares of the views of a record
RATES = ["accuracy", "accuracy_blind", "accuracy_starts", "first_look", "exact", "close", "close_blind", "close_starts", "some_close"]
KEYS = RATES + ["left_deg", "equiv"]


def test_objects(shapes: Shapes, a: Rot3dConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """The objects of a test, the same for every run: `eval_objects` seen in training and as many held out."""
    g = torch.Generator().manual_seed(0)
    some = lambda ids: ids[torch.randperm(len(ids), generator=g)[:a.eval_objects].to(shapes.device)]
    return some(shapes.fit), some(shapes.val)


def test_views(shapes: Shapes, objects: torch.Tensor, seed: int = 0):
    """The views of a test, the same for every run: one of every object per tilt and direction, at a random
    heading. Yields (tilt in degrees, name of the direction, the tilts [N, 3, 3], the headings [N]); the
    picture is shapes.view(objects, tilts @ usual(headings))."""
    N, g = len(objects), torch.Generator().manual_seed(seed)
    for degrees in TILTS:
        for name, direction in DIRECTIONS.items():
            heading = 2 * math.pi * torch.rand(N, generator=g).to(shapes.device)
            yield degrees, name, tilt(torch.full((N,), math.radians(degrees), device=shapes.device), torch.full((N,), direction, device=shapes.device)), heading


@torch.no_grad()
def evaluate(model: Latent | Flat, shapes: Shapes, objects: torch.Tensor, a: Rot3dConfig, sigma: torch.Tensor, seed: int = 0) -> list[dict]:
    """One record per tilt and direction, over a view of every object at a random heading.

    accuracy          after the descent of the run's test (`starts` fixed starts from level `descend_from`, the end
                      with the lowest energy), read at the narrowest level
    accuracy_blind    after the descent from the view as given through every level (the test of a run with one start)
    accuracy_starts   the same from six starts, the end with the lowest energy
    first_look        without descent, at the widest level
    exact             read at the exact un-turn (the pose is told)
    close             the descent of the run's test ended within `close` degrees of the usual pose; left_deg: the
                      median left over. close_blind, close_starts: the same of the other two descents
    some_close        some start of the run's test ended there, whichever end the energy picked
    equiv             how far the turned-back latent of the view is from the latent of the standing object
    by_class          the shares by class
    """
    if a.model == "sim3" or (isinstance(model, Flat) and (a.zoom_span > 1.0 or a.shift_span > 0.0 or a.pose_zoom > 1.0 or a.pose_shift > 0.0)):
        from .sim3_eval import evaluate_sim3
        return evaluate_sim3(model, shapes, objects, a, sigma, seed)
    device, N, y = shapes.device, len(objects), shapes.y[objects]
    member = F.one_hot(y, len(shapes.classes)).float()
    by_class = lambda flag: ((flag.float()[:, None] * member).sum(0) / member.sum(0).clamp_min(1)).tolist()
    rows = []
    for degrees, name, T, heading in test_views(shapes, objects, seed):
        view = shapes.view(objects, T @ usual(heading))
        row = {"tilt": degrees, "direction": name, "n": N}
        if isinstance(model, Flat):
            right = model(view).argmin(1) == y
            row.update({"accuracy": right.float().mean().item(), "by_class": {"accuracy": by_class(right)}})
            rows.append(row)
            continue
        z, eye = model.prepare(view), torch.eye(3, device=device).expand(N, 3, 3)
        first, last = torch.zeros(N, dtype=torch.long, device=device), torch.full((N,), len(sigma) - 1, device=device)
        read = lambda u, k: model.energies(z, u, k)
        right = lambda e: e.argmin(1) == y
        hit = lambda e: right(e).float().mean().item()
        share = lambda flag: flag.float().mean().item()
        through = descents(model, z, sigma, a.descent_steps, 6)                    # six starts through every level; the first is the blind one
        blind, six = through[0], lowest(model, z, through, sigma)
        if (a.starts, a.descend_from) == (1, 0):
            mine = through[:1]
        else:
            mine = descents(model, z, sigma, a.descent_steps, a.starts, a.descend_from)
        own = lowest(model, z, mine, sigma)
        left = top_tilt(own @ T)
        upright = model.prepare(shapes.view(objects, usual(heading)))
        row.update({
            "accuracy": hit(read(own, last)), "accuracy_blind": hit(read(blind, last)), "accuracy_starts": hit(read(six, last)),
            "first_look": hit(read(eye, first)), "exact": hit(read(T.transpose(1, 2), last)),
            "left_deg": left.median().item(), "close": share(left < a.close),
            "close_blind": share(top_tilt(blind @ T) < a.close), "close_starts": share(top_tilt(six @ T) < a.close),
            "some_close": share((top_tilt(mine @ T) < a.close).any(0)),
            "equiv": ((model.turn(z, T.transpose(1, 2)) - upright).norm(dim=1) / upright.norm(dim=1)).median().item(),
            "by_class": {"accuracy": by_class(right(read(own, last))), "first_look": by_class(right(read(eye, first))),
                         "exact": by_class(right(read(T.transpose(1, 2), last))), "close": by_class(left < a.close)}})
        rows.append(row)
    return rows


def summary(rows: list[dict], limit: float) -> dict[str, float]:
    """Every number of the records, averaged over the tilts up to `limit` degrees (`_in`) and beyond (`_out`)."""
    if rows and "op" in rows[0]:
        from .sim3_eval import summary_sim3
        return summary_sim3(rows)
    out = {}
    for key in KEYS:
        if key in rows[0]:
            for where, inside in (("in", True), ("out", False)):
                vals = [r[key] for r in rows if (r["tilt"] <= limit) == inside]
                out[f"{key}_{where}"] = sum(vals) / len(vals) if vals else float("nan")
    return out


def show(s: dict[str, float]) -> str:
    """A summary as one line, up to the limit / beyond it; shares in per cent."""
    if "joint_ood" in s or "zoom_out" in s:
        from .sim3_eval import show_sim3
        return show_sim3(s)
    cell = lambda k: (f"{s[k + '_in']:.2f}/{s[k + '_out']:.2f}" if k == "equiv" else f"{s[k + '_in']:.1f}/{s[k + '_out']:.1f}" if k == "left_deg"
                      else f"{100 * s[k + '_in']:.1f}/{100 * s[k + '_out']:.1f}")
    return "  ".join(f"{k} {cell(k)}" for k in KEYS if f"{k}_in" in s)
