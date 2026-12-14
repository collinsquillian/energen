"""Joint 3D Rotation, Zoom, and 2D Viewport Translation (`Sim(3)`) Volumetric Latent Warp (`rot3d.model: sim3`).

Lifts a 2D view into an 8x8x8 3D voxel feature grid that ends in a GroupNorm (statistics per group
of channels over the whole grid; no origin ball_mask and no division by one global RMS, unlike vol.py),
warps it under exact Sim(3) trilinear resampling, and scores decoupled (R, u_z, u_t) hypotheses in a
single-pass C12 heading-invariant cylindrical head.

A sibling of vol.py, not its successor: vol.py is left as it was so that its runs stay valid. Here are
the model, the group operations and its 6-DOF descent (rotation from the fixed starts of model.py, zoom
and shift from 0), as model.py holds them for the latent model. Its losses are in sim3_losses.py and its
test in sim3_eval.py. A Sim(3) run writes no poses.html.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..config import Rot3dConfig
from .model import Block, starts
from .views import ELEVATION, N1, hat, rot
from .vol import sample3d, conv3d_via_2d


def _gn(c: int) -> nn.GroupNorm:
    """GroupNorm with the largest group count <= 8 dividing c (supports c=12 as well as powers of 2)."""
    for g in (8, 6, 4, 3, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


class _Sim3Block3d(nn.Module):
    """3x3x3 residual block with divisible GroupNorm and SiLU."""

    def __init__(self, c: int, hidden: int | None = None):
        super().__init__()
        h = hidden or c
        self.n1 = _gn(c)
        self.c1 = nn.Conv2d(3 * c, h, 3, 1, 0)
        self.n2 = _gn(h)
        self.c2 = nn.Conv2d(3 * h, c, 3, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = conv3d_via_2d(F.silu(self.n1(x)), self.c1, circular_last=False)
        h = conv3d_via_2d(F.silu(self.n2(h)), self.c2, circular_last=False)
        return x + h


class _Sim3CylBlock(nn.Module):
    """3x3x3 conv over cylindrical (y, r, theta) with exact circular padding on azimuth theta."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm = _gn(cin)
        self.conv = nn.Conv2d(3 * cin, cout, 3, 1, 0)
        self.skip = None if cin == cout else nn.Linear(cin, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = conv3d_via_2d(F.silu(self.norm(x)), self.conv, circular_last=True)
        res = x if self.skip is None else self.skip(x.movedim(1, -1)).movedim(-1, 1)
        return res + h


_CHUNK = 1024
UNIT_ROT = math.pi / 2.0


def sim3_compose(
    R2: torch.Tensor, z2: torch.Tensor, t2: torch.Tensor,
    R1: torch.Tensor, z1: torch.Tensor, t1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Composition g2 o g1 for g = (R, zeta, t3) acting via g . x = exp(zeta) R x + t3."""
    R = R2 @ R1
    z = z2 + z1
    t = torch.exp(z2)[:, None] * (R2 @ t1.unsqueeze(-1)).squeeze(-1) + t2
    return R, z, t


def sim3_inv(
    R: torch.Tensor, z: torch.Tensor, t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse g^{-1} = (R^T, -zeta, -exp(-zeta) R^T t3)."""
    Rt = R.transpose(-1, -2)
    z_inv = -z
    t_inv = -torch.exp(-z)[:, None] * (Rt @ t.unsqueeze(-1)).squeeze(-1)
    return Rt, z_inv, t_inv


class Sim3VolumetricLatent(nn.Module):
    """2D->3D volumetric encoder with per-voxel GroupNorm, exact Sim(3) voxel resampling,
    single-pass C12 heading-invariant cylindrical energy head, and orthographic view decoder.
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
        self.unit_rot = UNIT_ROT
        self.unit_zoom = math.log(a.zoom_unit)
        self.unit_shift = a.shift_unit / 16.0  # 32px-eq pixels -> half-canvas units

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
        # End with GroupNorm instead of vol.py's ball_mask and global RMS division. Its statistics are taken per
        # group of channels over the whole grid, so they still depend on how much of the grid the object fills.
        self.enc3d = nn.Sequential(
            _Sim3Block3d(vol_channels, 2 * vol_channels),
            _Sim3Block3d(vol_channels, 2 * vol_channels),
            _gn(vol_channels),
        )

        tz = torch.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size)
        ty = torch.linspace(1.0 - 1.0 / grid_size, -1.0 + 1.0 / grid_size, grid_size)
        tx = torch.linspace(-1.0 + 1.0 / grid_size, 1.0 - 1.0 / grid_size, grid_size)
        zz, yy, xx = torch.meshgrid(tz, ty, tx, indexing="ij")
        grid_pts = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
        self.register_buffer("grid_pts", grid_pts)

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
            _Sim3CylBlock(vol_channels, hc),
            _Sim3CylBlock(hc, 2 * hc),
            _gn(2 * hc),
            nn.SiLU(),
        )
        self.cyl_proj = nn.Sequential(nn.Conv2d(4 * hc, hc, 1), nn.SiLU(), nn.Flatten())
        feat_dim = hc * n_y * n_r
        width = 192 * a.scale

        self.trunk = nn.Sequential(nn.Linear(feat_dim, width), nn.SiLU())
        self.level = nn.Embedding(a.levels, 64)
        self.pose_head = nn.Sequential(nn.Linear(width + 64, width), nn.SiLU(), nn.Linear(width, 1))
        self.cls_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, classes))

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
            return torch.cat([self.prepare(view[i:i + _CHUNK]) for i in range(0, len(view), _CHUNK)], 0)
        B = view.shape[0]
        f2d = self.enc2d(view)
        V = self.lift(f2d).reshape(B, self.C, self.G, self.G, self.G)
        V = self.enc3d(V)
        return V.flatten(1)

    def unflatten_vol(self, z: torch.Tensor) -> torch.Tensor:
        return z.reshape(z.shape[0], self.C, self.G, self.G, self.G)

    def warp_vol(self, z: torch.Tensor, R: torch.Tensor, zeta: torch.Tensor, t3: torch.Tensor) -> torch.Tensor:
        """Exact Sim(3) pushforward (g . V)(x) = V(g^{-1} . x) on the 8x8x8 voxel grid."""
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([
                self.warp_vol(z[i:i + _CHUNK], R[i:i + _CHUNK], zeta[i:i + _CHUNK], t3[i:i + _CHUNK])
                for i in range(0, len(z), _CHUNK)
            ], 0)
        V = self.unflatten_vol(z)
        src = torch.exp(-zeta)[:, None, None] * ((self.grid_pts.unsqueeze(0) - t3[:, None, :]) @ R)
        return sample3d(V, src).reshape_as(V).flatten(1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([self.decode(z[i:i + _CHUNK]) for i in range(0, len(z), _CHUNK)], 0)
        return self.decoder(self.unflatten_vol(z).flatten(1, 2))

    def _trunk_features(self, z: torch.Tensor, R: torch.Tensor, u_z: torch.Tensor, u_t: torch.Tensor) -> torch.Tensor:
        V = self.unflatten_vol(z)
        B = V.shape[0]
        R_upright = self.elev_t.unsqueeze(0) @ R                                      # [B, 3, 3]
        pts = self.cyl_pts.unsqueeze(0) @ R_upright                                   # [B, 384, 3]
        pts = torch.exp(-u_z * self.unit_zoom)[:, None, None] * pts
        pts = pts - F.pad(u_t * self.unit_shift, (0, 1))[:, None, :]
        cyl = sample3d(V, pts).reshape(B, self.C, self.n_y, self.n_r, self.n_theta)
        h = self.cyl_net(cyl)
        h_mean = h.mean(dim=-1)
        h_rms = (h.pow(2).mean(dim=-1) + 1e-6).sqrt()
        inv = self.cyl_proj(torch.cat([h_mean, h_rms], dim=1))
        return self.trunk(inv)

    def pose_energies(
        self, z: torch.Tensor, R: torch.Tensor, u_z: torch.Tensor, u_t: torch.Tensor, k: torch.Tensor
    ) -> torch.Tensor:
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([
                self.pose_energies(
                    z[i:i + _CHUNK], R[i:i + _CHUNK], u_z[i:i + _CHUNK], u_t[i:i + _CHUNK], k[i:i + _CHUNK]
                )
                for i in range(0, len(z), _CHUNK)
            ], 0)
        trunk = self._trunk_features(z, R, u_z, u_t)
        return self.pose_head(torch.cat([trunk, self.level(k)], dim=1)).squeeze(1)

    def energies(
        self, z: torch.Tensor, R: torch.Tensor, u_z: torch.Tensor, u_t: torch.Tensor, k: torch.Tensor
    ) -> torch.Tensor:
        if len(z) > _CHUNK and not torch.is_grad_enabled():
            return torch.cat([
                self.energies(
                    z[i:i + _CHUNK], R[i:i + _CHUNK], u_z[i:i + _CHUNK], u_t[i:i + _CHUNK], k[i:i + _CHUNK]
                )
                for i in range(0, len(z), _CHUNK)
            ], 0)
        trunk = self._trunk_features(z, R, u_z, u_t)
        f_pose = self.pose_head(torch.cat([trunk, self.level(k)], dim=1))
        log_p = F.log_softmax(self.cls_head(trunk), dim=-1)
        return f_pose - log_p


def slope_sim3(
    model: Sim3VolumetricLatent,
    z: torch.Tensor,
    R: torch.Tensor,
    u_z: torch.Tensor,
    u_t: torch.Tensor,
    k: torch.Tensor,
    train: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """6-DOF slope (g_rot [B, 3], g_z [B], g_t [B, 2]) of pose_energies wrt dimensionless (d_rot, d_z, d_t)."""
    chunk = getattr(model, "chunk_eval", 0)
    if not train and chunk and len(z) > chunk:
        parts = [
            slope_sim3(model, z[i:i + chunk], R[i:i + chunk], u_z[i:i + chunk], u_t[i:i + chunk], k[i:i + chunk])
            for i in range(0, len(z), chunk)
        ]
        return (
            torch.cat([p[0] for p in parts]),
            torch.cat([p[1] for p in parts]),
            torch.cat([p[2] for p in parts]),
            torch.cat([p[3] for p in parts]),
        )
    with torch.enable_grad():
        B, device = len(z), z.device
        d_rot = torch.zeros(B, 3, device=device, requires_grad=True)
        d_z = torch.zeros(B, device=device, requires_grad=True)
        d_t = torch.zeros(B, 2, device=device, requires_grad=True)
        R_p = (torch.eye(3, device=device) + hat(model.unit_rot * d_rot)) @ R
        f_pose = model.pose_energies(z, R_p, u_z + d_z, u_t + d_t, k)
        g_rot, g_z, g_t = torch.autograd.grad(f_pose.sum(), (d_rot, d_z, d_t), create_graph=train)
    if train:
        return g_rot, g_z, g_t, f_pose
    return g_rot.detach(), g_z.detach(), g_t.detach(), f_pose.detach()


def descend_sim3(
    model: Sim3VolumetricLatent,
    z: torch.Tensor,
    R: torch.Tensor,
    u_z: torch.Tensor,
    u_t: torch.Tensor,
    sigma: torch.Tensor,
    steps: int,
    first: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Annealed 6-DOF descent over levels `first..K-1`, `steps` updates per level."""
    w = sigma / model.unit_rot
    for j in range(first, len(sigma)):
        k = torch.full((len(z),), j, dtype=torch.long, device=z.device)
        for _ in range(steps):
            g_rot, g_z, g_t, _ = slope_sim3(model, z, R, u_z, u_t, k, train=False)
            R = rot(-w[j] * model.unit_rot * g_rot) @ R
            u_z = u_z - w[j] * g_z
            u_t = u_t - w[j] * g_t
    return R, u_z, u_t


def descents_sim3(
    model: Sim3VolumetricLatent,
    z: torch.Tensor,
    sigma: torch.Tensor,
    steps: int,
    count: int,
    first: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run `count` fixed rotation starts (each starting at u_z=0, u_t=0): returns ([S, N, 3, 3], [S, N], [S, N, 2])."""
    N, device = len(z), z.device
    R0 = starts(count, device).repeat_interleave(N, 0)
    uz0 = torch.zeros(count * N, device=device)
    ut0 = torch.zeros(count * N, 2, device=device)
    R, uz, ut = descend_sim3(model, z.repeat(count, 1), R0, uz0, ut0, sigma, steps, first)
    return R.unflatten(0, (count, N)), uz.unflatten(0, (count, N)), ut.unflatten(0, (count, N))


def lowest_sim3(
    model: Sim3VolumetricLatent,
    z: torch.Tensor,
    ends: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the end with the lowest pose energy at the narrowest level K - 1."""
    ends_R, ends_uz, ends_ut = ends
    N, device = len(z), z.device
    last = torch.full((N,), len(sigma) - 1, dtype=torch.long, device=device)
    with torch.no_grad():
        energy = torch.stack([
            model.pose_energies(z, ends_R[s], ends_uz[s], ends_ut[s], last) for s in range(len(ends_R))
        ])
    best = energy.argmin(0)
    ar = torch.arange(N, device=device)
    return ends_R[best, ar], ends_uz[best, ar], ends_ut[best, ar]
