"""3D Volumetric Latent Warp (`rot3d.model: vol`): lifts a 2D view into a spherical-masked
8x8x8 3D voxel feature grid rotated via trilinear resampling, scored by a cylindrical
TOP-aligned energy head that is invariant to compass heading spin around TOP, and supervised
with orthographic ray-collapse view decoding.

Rotation only, as the latent model: the model's descent, test and pose page (model.py, eval.py,
poses.py) serve it unchanged; its training step is `training_losses_vol` below. sim3.py reuses the
sampler and the 3D convolution from here, sim3_losses.py `rel_dist`.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .. import utils
from ..config import Rot3dConfig
from .model import Block, descents, slope, starts
from .views import ELEVATION, N1, N2, TOP, Shapes, draw, rot, tilt, top_tilt, usual

_CHUNK = 1024  # caps peak VRAM during large batched test/poses evaluations


def sample3d(V: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Differentiable trilinear sampler supporting double-backward on CPU, CUDA, and MPS.

    V:   [B, C, Gz, Gy, Gx] with z in [-1, 1] (far->near), y in [+1, -1] (top->bottom), x in [-1, 1] (left->right).
    pts: [B, M, 3] query points (x, y, z) in [-1, 1]^3.
    Returns [B, C, M], zero-padded outside [-1, 1]^3.
    """
    if V.device.type != "mps":
        g = torch.stack([pts[..., 0], -pts[..., 1], pts[..., 2]], dim=-1)[:, :, None, None, :]
        return F.grid_sample(V, g, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(-1).squeeze(-1)

    B, C, Gz, Gy, Gx = V.shape
    Vp = F.pad(V, (1, 1, 1, 1, 1, 1))
    P, Sy, Sx = Gz + 2, Gy + 2, Gx + 2
    ux = ((pts[..., 0] + 1.0) * (0.5 * Gx) + 0.5).clamp(0.0, Gx + 0.9999)
    uy = ((1.0 - pts[..., 1]) * (0.5 * Gy) + 0.5).clamp(0.0, Gy + 0.9999)
    uz = ((pts[..., 2] + 1.0) * (0.5 * Gz) + 0.5).clamp(0.0, Gz + 0.9999)
    inside = ((pts.abs() <= 1.0 + 1.0 / Gx).all(dim=-1)).unsqueeze(1).float()

    x0, y0, z0 = ux.long(), uy.long(), uz.long()
    fx = (ux - x0.float()).unsqueeze(1)
    fy = (uy - y0.float()).unsqueeze(1)
    fz = (uz - z0.float()).unsqueeze(1)
    wx0, wy0, wz0 = 1.0 - fx, 1.0 - fy, 1.0 - fz

    flat = Vp.reshape(B, C, P * Sy * Sx)
    base = z0 * (Sy * Sx) + y0 * Sx + x0
    dz, dy = Sy * Sx, Sx
    gth = lambda off: flat.gather(2, (base + off).unsqueeze(1).expand(B, C, -1))
    out = (
        wz0 * (wy0 * (wx0 * gth(0) + fx * gth(1)) + fy * (wx0 * gth(dy) + fx * gth(dy + 1)))
        + fz * (wy0 * (wx0 * gth(dz) + fx * gth(dz + 1)) + fy * (wx0 * gth(dz + dy) + fx * gth(dz + dy + 1)))
    )
    return out * inside


def conv3d_via_2d(x: torch.Tensor, conv2d: nn.Conv2d, circular_last: bool = False) -> torch.Tensor:
    """Exact 3x3x3 3D convolution backed by Conv2d so CUDA cuDNN and Apple MPS share identical
    weights and guaranteed double-backward (`create_graph=True`) support.
    """
    B, C, D, H, W = x.shape
    xp = F.pad(x, (0, 0, 0, 0, 1, 1), mode="constant", value=0.0)
    stacked = torch.cat([xp[:, :, :-2], xp[:, :, 1:-1], xp[:, :, 2:]], dim=1)
    flat = stacked.permute(0, 2, 1, 3, 4).reshape(B * D, 3 * C, H, W)
    if circular_last:
        flat = torch.cat([flat[..., -1:], flat, flat[..., :1]], dim=-1)
        flat = F.pad(flat, (0, 0, 1, 1), mode="constant", value=0.0)
    else:
        flat = F.pad(flat, (1, 1, 1, 1), mode="constant", value=0.0)
    out = conv2d(flat)
    return out.reshape(B, D, -1, H, W).permute(0, 2, 1, 3, 4).contiguous()


class Block3d(nn.Module):
    """3x3x3 residual block with GroupNorm and SiLU."""

    def __init__(self, c: int, hidden: int | None = None):
        super().__init__()
        h = hidden or c
        self.n1 = nn.GroupNorm(min(8, c), c)
        self.c1 = nn.Conv2d(3 * c, h, 3, 1, 0)
        self.n2 = nn.GroupNorm(min(8, h), h)
        self.c2 = nn.Conv2d(3 * h, c, 3, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = conv3d_via_2d(F.silu(self.n1(x)), self.c1, circular_last=False)
        h = conv3d_via_2d(F.silu(self.n2(h)), self.c2, circular_last=False)
        return x + h


class CylBlock(nn.Module):
    """3x3x3 conv over cylindrical (y, r, theta) with exact circular padding on azimuth theta."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, cin), cin)
        self.conv = nn.Conv2d(3 * cin, cout, 3, 1, 0)
        self.skip = None if cin == cout else nn.Linear(cin, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = conv3d_via_2d(F.silu(self.norm(x)), self.conv, circular_last=True)
        res = x if self.skip is None else self.skip(x.movedim(1, -1)).movedim(-1, 1)
        return res + h


class VolumetricLatent(nn.Module):
    """2D->3D volumetric encoder, trilinear SO(3) turn, cylindrical TOP-aligned energy head,
    and orthographic ray-collapse decoder. Has the `prepare`, `turn` and `energies` of
    ebm.rot3d.model.Latent, so its descent and test are the latent model's; not its losses.

    `energies` = pose energy (with the level) minus the class log-probabilities (without it), so the
    any-class energy is the pose energy alone (`pose_energies`).
    """

    def __init__(
        self,
        classes: int,
        a: Rot3dConfig,
        grid_size: int = 8,
        n_y: int = 8,
        n_r: int = 4,
        n_theta: int = 12,
    ):
        super().__init__()
        vol_channels = a.vol_channels
        self.G = grid_size
        self.C = vol_channels
        self.n_y, self.n_r, self.n_theta = n_y, n_r, n_theta
        self.chunk_eval = _CHUNK

        c = 32 * a.scale
        side = a.canvas // (2 ** a.stem)
        if side * (2 ** a.stem) != a.canvas or side < 8 or (side & (side - 1)):
            raise ValueError(f"rot3d.canvas {a.canvas} with stem {a.stem} must leave power of two >= 8")

        layers: list[nn.Module] = []
        last = 1
        for i in range(a.stem):
            width = max(8, c // (2 ** (a.stem - 1 - i)))
            layers += [nn.Conv2d(last, width, 3, 2, 1), nn.SiLU()]
            last = width
        layers.append(nn.Conv2d(last, c, 3, 1, 1))
        last = c
        for i in range(int(math.log2(side // 8))):
            width = c * (2 ** min(i + 1, 2))
            layers += [Block(last), nn.Conv2d(last, width, 3, 2, 1)]
            last = width
        layers += [Block(last), nn.GroupNorm(min(8, last), last), nn.SiLU()]
        self.enc2d = nn.Sequential(*layers)

        self.lift = nn.Conv2d(last, vol_channels * grid_size, 1)
        self.enc3d = nn.Sequential(
            Block3d(vol_channels, 2 * vol_channels),
            Block3d(vol_channels, 2 * vol_channels),
        )

        tz = torch.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size)
        ty = torch.linspace(1.0 - 1.0 / grid_size, -1.0 + 1.0 / grid_size, grid_size)
        tx = torch.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size)
        zz, yy, xx = torch.meshgrid(tz, ty, tx, indexing="ij")
        grid_pts = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
        r3d = grid_pts.norm(dim=-1).reshape(1, 1, grid_size, grid_size, grid_size)
        ball_mask = ((1.15 - r3d) / 0.25).clamp(0.0, 1.0)
        self.register_buffer("grid_pts", grid_pts)
        self.register_buffer("ball_mask", ball_mask)

        ys = torch.linspace(-0.85, 0.85, n_y)
        rs = torch.linspace(0.15, 0.85, n_r)
        thetas = torch.arange(n_theta, dtype=torch.float32) * (2.0 * math.pi / n_theta)
        gy, gr, gt = torch.meshgrid(ys, rs, thetas, indexing="ij")
        cyl_pts = torch.stack([gr * gt.cos(), gy, gr * gt.sin()], dim=-1).reshape(-1, 3)
        elev = rot(torch.tensor([[ELEVATION * N1[0], ELEVATION * N1[1], ELEVATION * N1[2]]]))[0]
        self.register_buffer("cyl_pts", cyl_pts)
        self.register_buffer("elev_t", elev.T.contiguous())

        hc = 2 * vol_channels
        self.cyl_net = nn.Sequential(
            CylBlock(vol_channels, hc),
            CylBlock(hc, 2 * hc),
            nn.GroupNorm(min(8, 2 * hc), 2 * hc),
            nn.SiLU(),
        )
        self.cyl_proj = nn.Sequential(nn.Conv2d(4 * hc, hc, 1), nn.SiLU(), nn.Flatten())
        feat_dim = hc * n_y * n_r
        width = 192 * a.scale

        self.trunk = nn.Sequential(nn.Linear(feat_dim, width), nn.SiLU())
        self.level = nn.Embedding(a.levels, 64)
        self.pose_head = nn.Sequential(nn.Linear(width + 64, width), nn.SiLU(), nn.Linear(width, 1))
        self.cls_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, classes))

        # Orthographic ray-collapse decoder: 8 x 8 -> a.decode x a.decode (supports 16, 32, 64, 128)
        if a.decode < 8 or (a.decode & (a.decode - 1)):
            raise ValueError(f"rot3d.decode must be a power of two >= 8, got {a.decode}")
        dec_layers: list[nn.Module] = [
            nn.Conv2d(vol_channels * grid_size, 2 * c, 3, 1, 1),
            nn.GroupNorm(min(8, 2 * c), 2 * c),
            nn.SiLU(),
        ]
        cur_c = 2 * c
        for _ in range(int(math.log2(a.decode // 8))):
            nxt_c = max(16, cur_c // 2)
            dec_layers += [
                nn.ConvTranspose2d(cur_c, nxt_c, 4, 2, 1),
                nn.GroupNorm(min(8, nxt_c), nxt_c),
                nn.SiLU(),
            ]
            cur_c = nxt_c
        dec_layers += [nn.Conv2d(cur_c, 1, 3, 1, 1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec_layers)

    def prepare(self, view: torch.Tensor) -> torch.Tensor:
        if len(view) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([self.prepare(view[i : i + _CHUNK]) for i in range(0, len(view), _CHUNK)], 0)
        B = view.shape[0]
        f2d = self.enc2d(view)
        V = self.lift(f2d).reshape(B, self.C, self.G, self.G, self.G)
        V = self.enc3d(V) * self.ball_mask
        rms = (V.flatten(1).pow(2).mean(1).sqrt() + 1e-6).reshape(B, 1, 1, 1, 1)
        V = (V / rms) * self.ball_mask
        return V.flatten(1)

    def unflatten_vol(self, z: torch.Tensor) -> torch.Tensor:
        return z.reshape(z.shape[0], self.C, self.G, self.G, self.G)

    def turn(self, z: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([self.turn(z[i : i + _CHUNK], R[i : i + _CHUNK]) for i in range(0, len(z), _CHUNK)], 0)
        V = self.unflatten_vol(z)
        src = self.grid_pts.unsqueeze(0) @ R
        return sample3d(V, src).reshape_as(V).flatten(1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([self.decode(z[i : i + _CHUNK]) for i in range(0, len(z), _CHUNK)], 0)
        return self.decoder(self.unflatten_vol(z).flatten(1, 2))

    def _trunk_features(self, z: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        V = self.unflatten_vol(z)
        B = V.shape[0]
        R_upright = self.elev_t.unsqueeze(0) @ R
        src = self.cyl_pts.unsqueeze(0) @ R_upright
        cyl = sample3d(V, src).reshape(B, self.C, self.n_y, self.n_r, self.n_theta)
        h = self.cyl_net(cyl)
        h_mean = h.mean(dim=-1)
        h_rms = (h.pow(2).mean(dim=-1) + 1e-6).sqrt()
        inv = self.cyl_proj(torch.cat([h_mean, h_rms], dim=1))
        return self.trunk(inv)

    def pose_energies(self, z: torch.Tensor, R: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([self.pose_energies(z[i : i + _CHUNK], R[i : i + _CHUNK], k[i : i + _CHUNK]) for i in range(0, len(z), _CHUNK)], 0)
        trunk = self._trunk_features(z, R)
        return self.pose_head(torch.cat([trunk, self.level(k)], dim=1)).squeeze(1)

    def energies(self, z: torch.Tensor, R: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([self.energies(z[i : i + _CHUNK], R[i : i + _CHUNK], k[i : i + _CHUNK]) for i in range(0, len(z), _CHUNK)], 0)
        trunk = self._trunk_features(z, R)
        f_pose = self.pose_head(torch.cat([trunk, self.level(k)], dim=1))
        log_p = F.log_softmax(self.cls_head(trunk), dim=-1)
        return f_pose - log_p


def rel_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b).pow(2).sum(1) / (0.5 * (a.pow(2).sum(1) + b.pow(2).sum(1)) + 1e-8)).mean()


def nce_pose_loss(
    model: VolumetricLatent,
    z: torch.Tensor,
    T: torch.Tensor,
    sigma: torch.Tensor,
    g: torch.Generator,
    far_deg: float = 30.0,
    n_rand: int = 3,
    margin: float = 0.5,
) -> torch.Tensor:
    """S^2 pose InfoNCE against the 5 non-standing cube faces + random far tilts (poses only, zero labels).

    Half the batch is scored at the narrowest readout level `K - 1` (the level that selects among
    multi-start ends at test time), and the other half across intermediate levels `first..K-1`.
    """
    device, B, K = z.device, len(z), len(sigma)
    n1, n2, top = (torch.tensor(v, device=device) for v in (N1, N2, TOP))
    first = min(K - 1, int((3.0 * sigma < math.pi).float().argmax()))
    k = torch.randint(first, K, (B,), generator=g).to(device)
    k[: B // 2] = K - 1  # focus half of NCE capacity on the exact test-time selection level
    Rt = T.transpose(1, 2)

    e_pos = torch.randn(B, 2, generator=g).to(device)
    w_pos = sigma[k].clamp(max=math.radians(far_deg) / 2.5)[:, None]
    R_pos = rot(w_pos * (e_pos[:, :1] * n1 + e_pos[:, 1:] * n2)) @ Rt

    cube_starts = starts(6, device)[1:]
    negs = []
    for cs in cube_starts:
        e_j = torch.randn(B, 2, generator=g).to(device)
        jit = rot((0.15 * sigma[k])[:, None] * (e_j[:, :1] * n1 + e_j[:, 1:] * n2))
        negs.append(jit @ cs.unsqueeze(0) @ Rt)

    gap = (3.0 * sigma[k]).clamp(min=math.radians(far_deg), max=math.radians(150.0))
    for _ in range(n_rand):
        u_ang = gap + torch.rand(B, generator=g).to(device) * (math.pi - gap)
        u_dir = 2.0 * math.pi * torch.rand(B, generator=g).to(device)
        u_spin = 2.0 * math.pi * torch.rand(B, generator=g).to(device)
        axis = u_dir.cos()[:, None] * n1 + u_dir.sin()[:, None] * n2
        negs.append(rot(u_ang[:, None] * axis) @ rot(u_spin[:, None] * top) @ Rt)

    M = 1 + len(negs)
    R_all = torch.stack([R_pos] + negs, dim=1).reshape(B * M, 3, 3)
    z_all = z.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)
    k_all = k.unsqueeze(1).expand(B, M).reshape(B * M)

    f_all = model.pose_energies(z_all, R_all, k_all).reshape(B, M)
    logits = torch.cat([-(f_all[:, :1] + margin), -f_all[:, 1:]], dim=1)
    return F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device))


def training_losses_vol(
    model: VolumetricLatent, shapes: Shapes, a: Rot3dConfig, sigma: torch.Tensor, seed: int, step: int
) -> dict[str, torch.Tensor]:
    g, device, batch = utils.generator(seed, 1, step), shapes.device, a.batch
    limit, pose_limit = math.radians(a.label_tilt), math.radians(a.pose_tilt)
    n1, n2 = (torch.tensor(v, device=device) for v in (N1, N2))

    idx = shapes.fit[torch.randint(len(shapes.fit), (batch,), generator=g).to(device)]
    heading, angle, direction = draw(batch, g, limit, device)
    labelled = torch.ones(batch, dtype=torch.bool, device=device)
    if pose_limit > limit:
        labelled = torch.arange(batch, device=device) < (batch // 2)
        angle = torch.where(labelled, angle, draw(batch, g, pose_limit, device)[1])
    T = tilt(angle, direction)
    view = shapes.view(idx, T @ usual(heading))
    z = model.prepare(view)

    # 1. Denoising score matching (`slope`) across all K levels
    k = torch.randint(len(sigma), (batch,), generator=g).to(device)
    e = torch.randn(batch, 2, generator=g).to(device)
    eps = e[:, :1] * n1 + e[:, 1:] * n2
    turn = sigma[k, None] * eps
    size = turn.norm(dim=1, keepdim=True)
    target = eps * ((size + math.pi) % (2.0 * math.pi) - math.pi) / size.clamp_min(1e-8)
    got, _ = slope(model, z, rot(turn) @ T.transpose(1, 2), k, train=True)

    # 2. Classification on labelled views (<= label_tilt) near standing only
    n_lab = int(labelled.sum())
    last_k = torch.full((n_lab,), len(sigma) - 1, device=device)
    e_cls = torch.randn(n_lab, 2, generator=g).to(device)
    R_cls = rot(sigma[-1] * (e_cls[:, :1] * n1 + e_cls[:, 1:] * n2)) @ T[labelled].transpose(1, 2)
    e_stand = model.energies(z[labelled], R_cls, last_k)

    out: dict[str, torch.Tensor] = {
        "slope": (got - target).pow(2).sum(1).mean(),
        "classify": F.cross_entropy(-e_stand, shapes.y[idx][labelled]),
    }

    if a.pairs or a.distill:
        from .losses import pair_views

        Ra, Rb, va, vb, Ta, Tb = pair_views(shapes, g, batch, limit, a.pair_usual)
        za, zb = model.prepare(va), model.prepare(vb)

    if a.distill:
        last_b = torch.full((batch,), len(sigma) - 1, device=device)
        with torch.no_grad():
            wanted = (-model.energies(zb, Tb.transpose(1, 2), last_b)).softmax(1)
        e_d = torch.randn(batch, 2, generator=g).to(device)
        near_a = rot(sigma[-1] * (e_d[:, :1] * n1 + e_d[:, 1:] * n2)) @ Ta.transpose(1, 2)
        out["distill"] = F.cross_entropy(-model.energies(za, near_a, last_b), wanted)

    if a.pairs:
        sq = lambda d_img: d_img.flatten(1).pow(2).sum(1).mean()
        small = (lambda v: F.avg_pool2d(v, a.canvas // a.decode)) if a.canvas > a.decode else (lambda v: v)
        R_ba = Rb @ Ra.transpose(1, 2)
        R_ab = R_ba.transpose(1, 2)
        moved_ab = model.turn(za, R_ba)
        moved_ba = model.turn(zb, R_ab)
        out["auto"] = 0.5 * (sq(model.decode(za) - small(va)) + sq(model.decode(zb) - small(vb)))
        out["pred"] = 0.5 * (sq(model.decode(moved_ab) - small(vb)) + sq(model.decode(moved_ba) - small(va)))
        out["trans"] = 0.5 * (rel_dist(moved_ab, zb) + rel_dist(moved_ba, za))

    if a.nce:
        out["nce"] = nce_pose_loss(model, z, T, sigma, g, far_deg=a.far)

    if a.rank:
        S = a.starts
        ends = descents(model, z.detach(), sigma, a.descent_steps, S, a.descend_from).flatten(0, 1)
        wrong = (top_tilt(ends @ T.repeat(S, 1, 1)) > a.far).float()
        last = torch.full((S * batch,), len(sigma) - 1, device=device)
        e_r = torch.randn(batch, 2, generator=g).to(device)
        near = rot(sigma[-1] * (e_r[:, :1] * n1 + e_r[:, 1:] * n2)) @ T.transpose(1, 2)
        at_answer = model.pose_energies(z, near, last[:batch]).repeat(S)
        at_rest = model.pose_energies(z.repeat(S, 1), ends, last)
        out["rank"] = (F.softplus(at_answer - at_rest) * wrong).sum() / wrong.sum().clamp(min=1)
        out["rank_share"] = wrong.mean()

    return out
