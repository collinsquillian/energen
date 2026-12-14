"""What a training step asks of the Sim(3) model (`rot3d.model: sim3`), or of the baseline when zoom or shift
are on: losses.training_losses hands both on to `training_losses_sim3`. Batches are a function of (seed, step).

The views are drawn with a full Sim(3) pose (`draw_sim3_pose`: heading, tilt, zoom, shift), which the test
(sim3_eval.py) and the CLIP probe (clip.py) draw with as well. The model, the group operations and the
descent are in sim3.py; `losses.total` weighs the losses.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .. import utils
from ..config import Rot3dConfig
from .model import Flat, starts
from .sim3 import Sim3VolumetricLatent, descents_sim3, sim3_compose, sim3_inv, slope_sim3
from .views import N1, N2, TOP, Shapes, draw, rot, tilt, top_tilt, usual
from .vol import rel_dist


def draw_sim3_pose(
    n: int, g: torch.Generator, tilt_rad: float, zoom_span: float, shift_span: float, device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw (heading, T [n, 3, 3], zeta [n], shift [n, 2] in half-canvas units)."""
    heading, angle, direction = draw(n, g, tilt_rad, device)
    T = tilt(angle, direction)
    log_z = math.log(max(zoom_span, 1.0))
    zeta = ((2.0 * torch.rand(n, generator=g) - 1.0) * log_z).to(device) if log_z > 0 else torch.zeros(n, device=device)
    s_half = max(shift_span, 0.0) / 16.0
    shift = ((2.0 * torch.rand(n, 2, generator=g) - 1.0) * s_half).to(device) if s_half > 0 else torch.zeros(n, 2, device=device)
    return heading, T, zeta, shift


def pair_views_sim3(shapes: Shapes, g: torch.Generator, batch: int, a: Rot3dConfig):
    """Two views of the same object with their full Sim(3) poses; no labels."""
    device = shapes.device
    idx = shapes.fit[torch.randint(len(shapes.fit), (batch,), generator=g).to(device)]
    pose_tilt = math.radians(a.pose_tilt)
    pose_zoom = max(a.pose_zoom, a.zoom_span)
    pose_shift = max(a.pose_shift, a.shift_span)
    ha, Ta, za_log, sa = draw_sim3_pose(batch, g, pose_tilt, pose_zoom, pose_shift, device)
    if a.pair_usual:
        hb, Tb, zb_log, sb = draw_sim3_pose(batch, g, math.radians(a.label_tilt), a.zoom_span, a.shift_span, device)
    else:
        hb, Tb, zb_log, sb = draw_sim3_pose(batch, g, pose_tilt, pose_zoom, pose_shift, device)
    Ra, Rb = Ta @ usual(ha), Tb @ usual(hb)
    va = shapes.view(idx, Ra, zoom=za_log, shift=sa, base_scale=a.base_scale)
    vb = shapes.view(idx, Rb, zoom=zb_log, shift=sb, base_scale=a.base_scale)
    return Ra, za_log, sa, Ta, Rb, zb_log, sb, Tb, va, vb


def nce_sim3_loss(
    model: Sim3VolumetricLatent,
    z: torch.Tensor,
    T: torch.Tensor,
    uz_star: torch.Tensor,
    ut_star: torch.Tensor,
    sigma: torch.Tensor,
    g: torch.Generator,
    far_deg: float = 30.0,
    n_rand_rot: int = 3,
    n_wrong_zt: int = 2,
    margin: float = 0.5,
) -> torch.Tensor:
    """Sim(3) pose InfoNCE: 1 positive vs 10 negatives (5 cube faces + 3 random far tilts at true (u_z*, u_t*),
    plus 2 wrong zoom/shift offsets of norm in [0.6, 1.4] units at true T^T).
    """
    device, B, K = z.device, len(z), len(sigma)
    n1, n2, top = (torch.tensor(v, device=device) for v in (N1, N2, TOP))
    w = sigma / model.unit_rot
    first = min(K - 1, int((3.0 * sigma < math.pi).float().argmax()))
    k = torch.randint(first, K, (B,), generator=g).to(device)
    k[: B // 2] = K - 1
    Rt = T.transpose(1, 2)

    # Positive near (T^T, uz*, ut*)
    e_pos = torch.randn(B, 2, generator=g).to(device)
    w_pos_rot = sigma[k].clamp(max=math.radians(far_deg) / 2.5)[:, None]
    R_pos = rot(w_pos_rot * (e_pos[:, :1] * n1 + e_pos[:, 1:] * n2)) @ Rt
    w_pos_zt = w[k].clamp(max=0.15)
    uz_pos = uz_star + w_pos_zt * torch.randn(B, generator=g).to(device)
    ut_pos = ut_star + w_pos_zt[:, None] * torch.randn(B, 2, generator=g).to(device)

    R_list, uz_list, ut_list = [R_pos], [uz_pos], [ut_pos]

    # 5 non-standing cube-face rotations at true (uz*, ut*)
    for cs in starts(6, device)[1:]:
        e_j = torch.randn(B, 2, generator=g).to(device)
        jit = rot((0.15 * sigma[k])[:, None] * (e_j[:, :1] * n1 + e_j[:, 1:] * n2))
        R_list.append(jit @ cs.unsqueeze(0) @ Rt)
        uz_list.append(uz_star)
        ut_list.append(ut_star)

    # 3 random far tilts at true (uz*, ut*)
    gap = (3.0 * sigma[k]).clamp(min=math.radians(far_deg), max=math.radians(150.0))
    for _ in range(n_rand_rot):
        u_ang = gap + torch.rand(B, generator=g).to(device) * (math.pi - gap)
        u_dir = 2.0 * math.pi * torch.rand(B, generator=g).to(device)
        u_spin = 2.0 * math.pi * torch.rand(B, generator=g).to(device)
        axis = u_dir.cos()[:, None] * n1 + u_dir.sin()[:, None] * n2
        R_list.append(rot(u_ang[:, None] * axis) @ rot(u_spin[:, None] * top) @ Rt)
        uz_list.append(uz_star)
        ut_list.append(ut_star)

    # 2 wrong zoom/shift offsets of norm in [0.6, 1.4] units at true T^T
    for _ in range(n_wrong_zt):
        v = torch.randn(B, 3, generator=g).to(device)
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-8)
        r = (0.6 + 0.8 * torch.rand(B, 1, generator=g)).to(device)
        off = v * r
        R_list.append(Rt)
        uz_list.append(uz_star + off[:, 0])
        ut_list.append(ut_star + off[:, 1:])

    M = len(R_list)
    R_all = torch.stack(R_list, dim=1).reshape(B * M, 3, 3)
    uz_all = torch.stack(uz_list, dim=1).reshape(B * M)
    ut_all = torch.stack(ut_list, dim=1).reshape(B * M, 2)
    z_all = z.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)
    k_all = k.unsqueeze(1).expand(B, M).reshape(B * M)

    f_all = model.pose_energies(z_all, R_all, uz_all, ut_all, k_all).reshape(B, M)
    logits = torch.cat([-(f_all[:, :1] + margin), -f_all[:, 1:]], dim=1)
    return F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device))


def training_losses_sim3(
    model: Sim3VolumetricLatent | Flat,
    shapes: Shapes,
    a: Rot3dConfig,
    sigma: torch.Tensor,
    seed: int,
    step: int,
) -> dict[str, torch.Tensor]:
    g, device, batch = utils.generator(seed, 1, step), shapes.device, a.batch
    limit, pose_limit = math.radians(a.label_tilt), math.radians(a.pose_tilt)
    pose_zoom = max(a.pose_zoom, a.zoom_span)
    pose_shift = max(a.pose_shift, a.shift_span)
    n1, n2, top = (torch.tensor(v, device=device) for v in (N1, N2, TOP))

    idx = shapes.fit[torch.randint(len(shapes.fit), (batch,), generator=g).to(device)]
    heading, T, zeta, shift = draw_sim3_pose(batch, g, limit, a.zoom_span, a.shift_span, device)
    labelled = torch.ones(batch, dtype=torch.bool, device=device)
    has_unlabelled = (pose_limit > limit) or (pose_zoom > a.zoom_span) or (pose_shift > a.shift_span)
    if has_unlabelled:
        labelled = torch.arange(batch, device=device) < (batch // 2)
        h_u, T_u, z_u, s_u = draw_sim3_pose(batch, g, pose_limit, pose_zoom, pose_shift, device)
        heading = torch.where(labelled, heading, h_u)
        T = torch.where(labelled[:, None, None], T, T_u)
        zeta = torch.where(labelled, zeta, z_u)
        shift = torch.where(labelled[:, None], shift, s_u)

    view = shapes.view(idx, T @ usual(heading), zoom=zeta, shift=shift, base_scale=a.base_scale)

    if isinstance(model, Flat):
        z, f = model.encode(view)
        out: dict[str, torch.Tensor] = {"classify": F.cross_entropy(model.head(z[labelled]), shapes.y[idx][labelled])}
        if a.regress:
            uz_t = -zeta / math.log(a.zoom_unit)
            ut_t = -shift / (a.shift_unit / 16.0)
            pose_target = torch.cat([T @ top, uz_t[:, None], ut_t], dim=1)
            out["regress"] = (model.pose(f) - pose_target).pow(2).sum(1).mean()
        if a.contrast:
            _, _, _, _, _, _, _, _, va, vb = pair_views_sim3(shapes, g, batch, a)
            ua, ub = model.encode(va)[0], model.encode(vb)[0]
            za, zb = F.normalize(ua, dim=1), F.normalize(ub, dim=1)
            logits, same = za @ zb.T / 0.1, torch.arange(batch, device=device)
            out["contrast"] = 0.5 * (F.cross_entropy(logits, same) + F.cross_entropy(logits.T, same))
            if a.distill:
                out["distill"] = F.cross_entropy(model.head(ua), model.head(ub).detach().softmax(1))
        return out

    assert isinstance(model, Sim3VolumetricLatent)
    z = model.prepare(view)
    w = sigma / model.unit_rot
    uz_star = -zeta / model.unit_zoom
    ut_star = -shift / model.unit_shift

    # 1. 6-DOF denoising score matching (`slope`) across all K levels
    k = torch.randint(len(sigma), (batch,), generator=g).to(device)
    e_r = torch.randn(batch, 2, generator=g).to(device)
    eps_r = e_r[:, :1] * n1 + e_r[:, 1:] * n2
    turn = (w[k] * model.unit_rot)[:, None] * eps_r
    size = turn.norm(dim=1, keepdim=True)
    short = (size + math.pi) % (2.0 * math.pi) - math.pi
    target_rot = eps_r * short / size.clamp_min(1e-8)

    eps_z = torch.randn(batch, generator=g).to(device)
    eps_t = torch.randn(batch, 2, generator=g).to(device)

    R_tilde = rot(turn) @ T.transpose(1, 2)
    uz_tilde = uz_star + w[k] * eps_z
    ut_tilde = ut_star + w[k, None] * eps_t
    g_rot, g_z, g_t, _ = slope_sim3(model, z, R_tilde, uz_tilde, ut_tilde, k, train=True)

    slope_loss = (
        (g_rot - target_rot).pow(2).sum(1)
        + (g_z - eps_z).pow(2)
        + (g_t - eps_t).pow(2).sum(1)
    ).mean()

    # 2. Classification on labelled views near standing only
    n_lab = int(labelled.sum())
    last_k = torch.full((n_lab,), len(sigma) - 1, dtype=torch.long, device=device)
    e_cls = torch.randn(n_lab, 2, generator=g).to(device)
    R_cls = rot(sigma[-1] * (e_cls[:, :1] * n1 + e_cls[:, 1:] * n2)) @ T[labelled].transpose(1, 2)
    uz_cls = uz_star[labelled] + w[-1] * torch.randn(n_lab, generator=g).to(device)
    ut_cls = ut_star[labelled] + w[-1] * torch.randn(n_lab, 2, generator=g).to(device)
    e_stand = model.energies(z[labelled], R_cls, uz_cls, ut_cls, last_k)

    out = {
        "slope": slope_loss,
        "classify": F.cross_entropy(-e_stand, shapes.y[idx][labelled]),
    }

    if a.pairs or a.distill:
        Ra, za_log, sa, Ta, Rb, zb_log, sb, Tb, va, vb = pair_views_sim3(shapes, g, batch, a)
        za, zb = model.prepare(va), model.prepare(vb)

    if a.distill:
        last_b = torch.full((batch,), len(sigma) - 1, dtype=torch.long, device=device)
        with torch.no_grad():
            wanted = (-model.energies(zb, Tb.transpose(1, 2), -zb_log / model.unit_zoom, -sb / model.unit_shift, last_b)).softmax(1)
        e_d = torch.randn(batch, 2, generator=g).to(device)
        near_Ra = rot(sigma[-1] * (e_d[:, :1] * n1 + e_d[:, 1:] * n2)) @ Ta.transpose(1, 2)
        near_uza = -za_log / model.unit_zoom + w[-1] * torch.randn(batch, generator=g).to(device)
        near_uta = -sa / model.unit_shift + w[-1] * torch.randn(batch, 2, generator=g).to(device)
        out["distill"] = F.cross_entropy(-model.energies(za, near_Ra, near_uza, near_uta, last_b), wanted)

    if a.pairs:
        sq = lambda d_img: d_img.flatten(1).pow(2).sum(1).mean()
        small = (lambda v: F.avg_pool2d(v, a.canvas // a.decode)) if a.canvas > a.decode else (lambda v: v)
        t3a = F.pad(sa, (0, 1))
        t3b = F.pad(sb, (0, 1))
        g_ba = sim3_compose(Rb, zb_log, t3b, *sim3_inv(Ra, za_log, t3a))
        g_ab = sim3_inv(*g_ba)
        moved_ab = model.warp_vol(za, *g_ba)
        moved_ba = model.warp_vol(zb, *g_ab)
        out["auto"] = 0.5 * (sq(model.decode(za) - small(va)) + sq(model.decode(zb) - small(vb)))
        out["pred"] = 0.5 * (sq(model.decode(moved_ab) - small(vb)) + sq(model.decode(moved_ba) - small(va)))
        out["trans"] = 0.5 * (rel_dist(moved_ab, zb) + rel_dist(moved_ba, za))

    if a.nce:
        out["nce"] = nce_sim3_loss(model, z, T, uz_star, ut_star, sigma, g, far_deg=a.far)

    if a.rank:
        S = a.starts
        ends_R, ends_uz, ends_ut = descents_sim3(model, z.detach(), sigma, a.descent_steps, S, a.descend_from)
        R_end = ends_R.flatten(0, 1)
        uz_end = ends_uz.flatten(0, 1)
        ut_end = ends_ut.flatten(0, 1)
        wrong = (
            (top_tilt(R_end @ T.repeat(S, 1, 1)) > a.far)
            | ((uz_end - uz_star.repeat(S)).abs() > 0.35)
            | ((ut_end - ut_star.repeat(S, 1)).norm(dim=1) > 0.5)
        ).float()
        last = torch.full((S * batch,), len(sigma) - 1, dtype=torch.long, device=device)
        e_r2 = torch.randn(batch, 2, generator=g).to(device)
        R_near = rot(sigma[-1] * (e_r2[:, :1] * n1 + e_r2[:, 1:] * n2)) @ T.transpose(1, 2)
        uz_near = uz_star + w[-1] * torch.randn(batch, generator=g).to(device)
        ut_near = ut_star + w[-1] * torch.randn(batch, 2, generator=g).to(device)
        at_answer = model.pose_energies(z, R_near, uz_near, ut_near, last[:batch]).repeat(S)
        at_rest = model.pose_energies(z.repeat(S, 1), R_end, uz_end, ut_end, last)
        out["rank"] = (F.softplus(at_answer - at_rest) * wrong).sum() / wrong.sum().clamp(min=1)
        out["rank_share"] = wrong.mean()

    return out
