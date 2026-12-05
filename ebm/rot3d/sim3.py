"""Joint 3D Rotation, Zoom, and 2D Viewport Translation (`Sim(3)`) Volumetric Latent Warp (`rot3d.model: sim3`).

Lifts a 2D view into an 8x8x8 3D voxel feature grid that ends in a GroupNorm (statistics per group
of channels over the whole grid; no origin ball_mask and no division by one global RMS, unlike vol.py),
warps it under exact Sim(3) trilinear resampling, and scores decoupled (R, u_z, u_t) hypotheses in a
single-pass C12 heading-invariant cylindrical head.

A sibling of vol.py, not its successor: vol.py is left as it was so that its runs stay valid. Everything
of the Sim(3) runs lives here: the model, its 6-DOF descent (rotation from the fixed starts of model.py,
zoom and shift from 0), its losses, and its test (sweeps of tilt, zoom and shift, one at a time, and joint
out-of-span views), which the flat baseline with zoom or shift spans and the vlm and clip runs of the
sim3d configs share. A Sim(3) run writes no poses.html.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .. import utils
from ..config import Rot3dConfig
from .model import Block, Flat, starts
from .views import ELEVATION, N1, N2, TOP, Shapes, draw, hat, rot, tilt, top_tilt, usual
from .vol import rel_dist, sample3d, conv3d_via_2d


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
