"""The test of a run with zoom or shift (model sim3, or flat with their spans): sweeps of tilt, zoom and shift,
one at a time, and joint out-of-span views. eval.py hands such runs on to `evaluate_sim3`, `summary_sim3` and
`show_sim3`; the vlm and clip runs of the sim3d configs take the same views (`is_sim3_config`, `sim3_test_views`).

The model and its descent are in sim3.py; the poses are drawn by sim3_losses.draw_sim3_pose.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..config import Rot3dConfig
from .model import Flat
from .sim3 import Sim3VolumetricLatent, descents_sim3, lowest_sim3, sim3_inv
from .sim3_losses import draw_sim3_pose
from .views import Shapes, tilt, top_tilt, usual

SIM3_TILTS = [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]
SIM3_ZOOMS = [0.55, 0.65, 0.77, 0.88, 1.0, 1.14, 1.3, 1.4, 1.5]
SIM3_SHIFTS = [-6.0, -4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5, 6.0]
SIM3_JOINT_OOD = [(90.0, 0.6, 5.0), (90.0, 1.45, 5.0), (150.0, 0.6, 5.0), (150.0, 1.45, 5.0)]

SIM3_RATES = [
    "accuracy", "accuracy_blind", "accuracy_starts", "first_look", "exact",
    "close", "close_tilt", "close_blind", "close_starts", "some_close",
]
SIM3_KEYS = SIM3_RATES + ["left_deg", "left_zoom", "left_shift", "equiv"]


def is_sim3_config(a: Rot3dConfig) -> bool:
    """Whether a Rot3dConfig uses Sim(3) views/evaluation (either `sim3` model or `flat` baseline with zoom/shift)."""
    return a.model == "sim3" or a.zoom_span > 1.0 or a.shift_span > 0.0 or a.pose_zoom > 1.0 or a.pose_shift > 0.0


def _eval_spans(a: Rot3dConfig) -> tuple[float, float, float]:
    """Reference in-span limits (tilt_deg, zoom_factor, shift_px_32eq) used for Sim(3) sweeps and inside/outside split."""
    if a.split_tilt is not None:
        return a.split_tilt, 1.3, 3.0
    return a.label_tilt, (a.zoom_span if a.zoom_span > 1.0 else 1.3), (a.shift_span if a.shift_span > 0.0 else 3.0)


def sim3_test_views(shapes: Shapes, objects: torch.Tensor, a: Rot3dConfig, seed: int = 0):
    """Yield (op, value, inside, T [N, 3, 3], heading [N], zeta [N], shift [N, 2]) for Sim(3) sweeps."""
    N, device = len(objects), shapes.device
    g = torch.Generator().manual_seed(seed)
    in_tilt, in_zoom, in_shift = _eval_spans(a)
    in_tilt_rad = math.radians(in_tilt)

    # 1. Tilt sweep (zoom and shift drawn inside labelled spans)
    for deg in SIM3_TILTS:
        heading, _, zeta, shift = draw_sim3_pose(N, g, 0.0, in_zoom, in_shift, device)
        direction = 2.0 * math.pi * torch.rand(N, generator=g).to(device)
        T = tilt(torch.full((N,), math.radians(deg), device=device), direction)
        yield "tilt", float(deg), (deg <= in_tilt + 1e-6), T, heading, zeta, shift

    # 2. Zoom sweep (tilt and shift drawn inside labelled spans)
    for zf in SIM3_ZOOMS:
        heading, T, _, shift = draw_sim3_pose(N, g, in_tilt_rad, 1.0, in_shift, device)
        zeta = torch.full((N,), math.log(zf), device=device)
        inside = (1.0 / in_zoom - 1e-3) <= zf <= (in_zoom + 1e-3)
        yield "zoom", float(zf), inside, T, heading, zeta, shift

    # 3. Shift sweep: a signed shift along x with shift_y = 0, tilt and zoom drawn inside the labelled spans
    # (the annealed model's test, ebm/annealed/eval.py, also sets x but draws y within its span)
    for sx in SIM3_SHIFTS:
        heading, T, zeta, _ = draw_sim3_pose(N, g, in_tilt_rad, in_zoom, 0.0, device)
        shift = torch.zeros(N, 2, device=device)
        shift[:, 0] = sx / 16.0
        inside = abs(sx) <= in_shift + 1e-6
        yield "shift", float(sx), inside, T, heading, zeta, shift

    # 4. Joint OOD stress test: simultaneous out-of-span tilt, zoom, and shift
    for idx_j, (deg, zf, s_px) in enumerate(SIM3_JOINT_OOD):
        heading = 2.0 * math.pi * torch.rand(N, generator=g).to(device)
        direction = 2.0 * math.pi * torch.rand(N, generator=g).to(device)
        T = tilt(torch.full((N,), math.radians(deg), device=device), direction)
        zeta = torch.full((N,), math.log(zf), device=device)
        ang_s = 2.0 * math.pi * torch.rand(N, generator=g).to(device)
        shift = torch.stack([ang_s.cos(), ang_s.sin()], dim=1) * (s_px / 16.0)
        yield "joint_ood", float(idx_j), False, T, heading, zeta, shift


@torch.no_grad()
def evaluate_sim3(
    model: Sim3VolumetricLatent | Flat,
    shapes: Shapes,
    objects: torch.Tensor,
    a: Rot3dConfig,
    sigma: torch.Tensor,
    seed: int = 0,
) -> list[dict]:
    """Evaluate a Sim3VolumetricLatent or Flat baseline across tilt, zoom, shift, and joint OOD sweeps."""
    device, N, y = shapes.device, len(objects), shapes.y[objects]
    member = F.one_hot(y, len(shapes.classes)).float()
    by_class = lambda flag: ((flag.float()[:, None] * member).sum(0) / member.sum(0).clamp_min(1)).tolist()
    rows = []

    for op, value, inside, T, heading, zeta, shift in sim3_test_views(shapes, objects, a, seed):
        view = shapes.view(objects, T @ usual(heading), zoom=zeta, shift=shift, base_scale=a.base_scale)
        row: dict = {"op": op, "value": value, "inside": inside, "tilt": value if op == "tilt" else 0.0, "n": N}
        if isinstance(model, Flat):
            right = model(view).argmin(1) == y
            row.update({"accuracy": right.float().mean().item(), "by_class": {"accuracy": by_class(right)}})
            rows.append(row)
            continue

        assert isinstance(model, Sim3VolumetricLatent)
        z = model.prepare(view)
        eye = torch.eye(3, device=device).expand(N, 3, 3)
        z0 = torch.zeros(N, device=device)
        t0 = torch.zeros(N, 2, device=device)
        first = torch.zeros(N, dtype=torch.long, device=device)
        last = torch.full((N,), len(sigma) - 1, dtype=torch.long, device=device)

        uz_star = -zeta / model.unit_zoom
        ut_star = -shift / model.unit_shift

        read = lambda R_, uz_, ut_, k_: model.energies(z, R_, uz_, ut_, k_)
        right = lambda e: e.argmin(1) == y
        hit = lambda e: right(e).float().mean().item()
        share = lambda flag: flag.float().mean().item()

        through = descents_sim3(model, z, sigma, a.descent_steps, 6)
        blind = (through[0][0], through[1][0], through[2][0])
        six = lowest_sim3(model, z, through, sigma)
        if (a.starts, a.descend_from) == (1, 0):
            mine = (through[0][:1], through[1][:1], through[2][:1])
        elif (a.starts, a.descend_from) == (6, 0):
            mine = through
        else:
            mine = descents_sim3(model, z, sigma, a.descent_steps, a.starts, a.descend_from)
        own = lowest_sim3(model, z, mine, sigma)

        def is_close(R_, uz_, ut_):
            return (
                (top_tilt(R_ @ T) < a.close)
                & ((uz_ - uz_star).abs() < 0.25)
                & ((ut_ - ut_star).norm(dim=-1) < 0.35)
            )

        left_deg = top_tilt(own[0] @ T)
        left_zoom = (torch.exp((own[1] - uz_star) * model.unit_zoom) - 1.0).abs()
        left_shift = (own[2] - ut_star).norm(dim=1) * a.shift_unit

        # Pointwise Sim(3) equivariance back to the canonical upright view
        t3 = F.pad(shift, (0, 1))
        g_inv = sim3_inv(T, zeta, t3)
        upright = model.prepare(shapes.view(objects, usual(heading), base_scale=a.base_scale))
        equiv = ((model.warp_vol(z, *g_inv) - upright).norm(dim=1) / upright.norm(dim=1).clamp_min(1e-8)).median().item()

        some_close_flag = torch.stack([is_close(mine[0][s], mine[1][s], mine[2][s]) for s in range(len(mine[0]))]).any(0)
        own_close = is_close(*own)
        row.update({
            "accuracy": hit(read(*own, last)),
            "accuracy_blind": hit(read(*blind, last)),
            "accuracy_starts": hit(read(*six, last)),
            "first_look": hit(read(eye, z0, t0, first)),
            "exact": hit(read(T.transpose(1, 2), uz_star, ut_star, last)),
            "left_deg": left_deg.median().item(),
            "left_zoom": left_zoom.median().item(),
            "left_shift": left_shift.median().item(),
            "close": share(own_close),
            "close_tilt": share(left_deg < a.close),
            "close_blind": share(is_close(*blind)),
            "close_starts": share(is_close(*six)),
            "some_close": share(some_close_flag),
            "equiv": equiv,
            "by_class": {
                "accuracy": by_class(right(read(*own, last))),
                "first_look": by_class(right(read(eye, z0, t0, first))),
                "exact": by_class(right(read(T.transpose(1, 2), uz_star, ut_star, last))),
                "close": by_class(own_close),
            },
        })
        rows.append(row)
    return rows


def summary_sim3(rows: list[dict]) -> dict[str, float]:
    """Average Sim(3) metrics over inside/outside spans, plus per-operator accuracy."""
    out: dict[str, float] = {}
    for key in SIM3_KEYS:
        if key in rows[0]:
            for where, inside in (("in", True), ("out", False)):
                vals = [r[key] for r in rows if r["inside"] == inside]
                out[f"{key}_{where}"] = sum(vals) / len(vals) if vals else float("nan")
    for op in ("tilt", "zoom", "shift"):
        for where, inside in (("in", True), ("out", False)):
            vals = [r["accuracy"] for r in rows if r["op"] == op and r["inside"] == inside]
            if vals:
                out[f"{op}_{where}"] = sum(vals) / len(vals)
    j_vals = [r["accuracy"] for r in rows if r["op"] == "joint_ood"]
    if j_vals:
        out["joint_ood"] = sum(j_vals) / len(j_vals)
    return out


def show_sim3(s: dict[str, float]) -> str:
    """Compact one-line summary for Sim(3) runs."""
    parts = []
    if "accuracy_in" in s:
        parts.append(f"acc {100 * s['accuracy_in']:.1f}/{100 * s['accuracy_out']:.1f}")
    if "first_look_in" in s:
        parts.append(f"first {100 * s['first_look_in']:.1f}/{100 * s['first_look_out']:.1f}")
    if "exact_in" in s:
        parts.append(f"exact {100 * s['exact_in']:.1f}/{100 * s['exact_out']:.1f}")
    for op in ("tilt", "zoom", "shift"):
        if f"{op}_out" in s:
            parts.append(f"{op} {100 * s[f'{op}_in']:.1f}/{100 * s[f'{op}_out']:.1f}")
    if "joint_ood" in s:
        parts.append(f"joint {100 * s['joint_ood']:.1f}")
    if "close_out" in s:
        parts.append(f"close {100 * s['close_in']:.1f}/{100 * s['close_out']:.1f}")
    if "equiv_out" in s:
        parts.append(f"equiv {s['equiv_in']:.2f}/{s['equiv_out']:.2f}")
    return "  ".join(parts)
