"""The latent model and the feed-forward baseline built on the same encoder.

`build` returns any model of `rot3d.model`: latent and flat from here, vol from vol.py, sim3 from sim3.py.
The descent below (slope, descend, descents, lowest) serves the latent and the vol model; sim3 has its own.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..annealed.energy import any_class
from ..config import Rot3dConfig
from ..model.nets import Decoder
from .views import hat, rot, tilt


class Block(nn.Module):
    """Two convolutions added to their input."""

    def __init__(self, c: int):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1), nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.f(x)


def encoder(a: Rot3dConfig) -> nn.Sequential:
    """[B, 1, canvas, canvas] -> [B, out_features]: 4 x 4 positions of up to 128 * scale channels.

    `stem` plain convolutions halve the picture first; then blocks with skips and normalisation,
    a halving between them, down to 4 x 4. With canvas 128 and stem 2 the blocks work on the
    32 x 32 they work on with canvas 32, so the cost is that of the small picture.
    """
    c, side = 32 * a.scale, a.canvas // 2 ** a.stem
    if side * 2 ** a.stem != a.canvas or side < 8 or side & (side - 1):
        raise ValueError(f"rot3d.canvas {a.canvas} with stem {a.stem} must leave a power of two of at least 8")
    layers, last = [], 1
    for i in range(a.stem):
        width = c // 2 ** (a.stem - 1 - i)
        layers += [nn.Conv2d(last, width, 3, 2, 1), nn.SiLU()]
        last = width
    layers.append(nn.Conv2d(last, c, 3, 1, 1))
    last = c
    for width in [c * 2 ** min(i, 2) for i in range(int(math.log2(side // 4)))]:
        layers += [Block(last), nn.Conv2d(last, width, 3, 2, 1)]
        last = width
    net = nn.Sequential(*layers, Block(last), nn.GroupNorm(8, last), nn.SiLU(), nn.Flatten())
    net.out_features = last * 16
    return net


def _head(inputs: int, scale: int, classes: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, 256 * scale), nn.SiLU(), nn.Linear(256 * scale, 256 * scale), nn.SiLU(),
                         nn.Linear(256 * scale, classes))


class Latent(nn.Module):
    """Encoder, fixed turn of the latent, energy head with levels, decoder for the pair losses.

    The latent holds numbers that stay under a turn, triples that turn as vectors, and 3 x 3
    blocks that turn as matrices. The blocks are symmetric with trace 0: a block's trace would
    stay under every turn and its antisymmetric part would turn like a triple, so neither is kept
    and nothing in the turning part can stay in place.
    """

    def __init__(self, classes: int, a: Rot3dConfig):
        super().__init__()
        self.sizes = (a.invariant, 3 * a.vectors, 9 * a.matrices)
        dim, c = sum(self.sizes), 32 * a.scale
        self.features = encoder(a)
        self.to_latent = nn.Linear(self.features.out_features, dim)
        self.level = nn.Embedding(a.levels, 64)
        self.head = _head(dim + 64, a.scale, classes)
        self.decoder = Decoder([c, 2 * c, 4 * c], dim, a.decode)

    def prepare(self, view: torch.Tensor) -> torch.Tensor:
        s, v, m = self.to_latent(self.features(view)).split(self.sizes, 1)
        m = m.unflatten(1, (-1, 3, 3))
        m = (m + m.transpose(2, 3)) / 2
        m = m - m.diagonal(dim1=2, dim2=3).mean(-1)[..., None, None] * torch.eye(3, device=view.device)
        return torch.cat([s, v, m.flatten(1)], 1)

    def turn(self, z: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """The latent of the object turned by R: some numbers stay, triples v go to R v, blocks Z to R Z R^T."""
        s, v, m = z.split(self.sizes, 1)
        Rt = R.transpose(1, 2)
        v = v.unflatten(1, (-1, 3)) @ Rt
        m = R[:, None] @ m.unflatten(1, (-1, 3, 3)) @ Rt[:, None]
        return torch.cat([s, v.flatten(1), m.flatten(1)], 1)

    def energies(self, z: torch.Tensor, R: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.turn(z, R), self.level(k)], 1))


class Flat(nn.Module):
    """The baseline: the encoder, latent size and head width of `Latent`; no turn, no descent.

    Matched to `latent` only. The voxel models (`vol`, `sim3`) have encoders of their own and about half its
    parameters (3.2M, or 4.1M with 32 voxel channels, against 6.0M at 128 pixels), so against them this
    baseline is the larger network.
    """

    def __init__(self, classes: int, a: Rot3dConfig):
        super().__init__()
        self.features = encoder(a)
        self.to_latent = nn.Linear(self.features.out_features, a.invariant + 3 * a.vectors + 9 * a.matrices)
        self.head = _head(self.to_latent.out_features, a.scale, classes)
        # where the top points (and zoom/shift units under Sim(3)), for the baselines that are given the poses
        pose_dim = 6 if (a.zoom_span > 1.0 or a.shift_span > 0.0 or a.pose_zoom > 1.0 or a.pose_shift > 0.0) else 3
        self.pose = nn.Sequential(nn.Linear(self.features.out_features, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, pose_dim))

    def encode(self, view: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The latent and the encoder's features."""
        f = self.features(view)
        return self.to_latent(f), f

    def forward(self, view: torch.Tensor) -> torch.Tensor:
        return -self.head(self.encode(view)[0])           # energies, as the model returns them


def build(classes: int, a: Rot3dConfig):
    if a.model not in ("latent", "flat", "vol", "sim3"):
        raise ValueError(f"rot3d.model must be latent, flat, vol or sim3, got {a.model!r}")
    if a.distill and not a.pair_usual:
        raise ValueError("rot3d.distill needs rot3d.pair_usual")
    if a.starts not in (1, 6, 14):
        raise ValueError(f"rot3d.starts must be 1, 6 or 14, got {a.starts}")
    if not 0 <= a.descend_from < a.levels:
        raise ValueError(f"rot3d.descend_from must be a level, 0 to {a.levels - 1}, got {a.descend_from}")
    if a.rank and a.model == "flat":
        raise ValueError("rot3d.rank is a loss of the latent, vol or sim3 model")
    if a.nce and a.model not in ("vol", "sim3"):
        raise ValueError("rot3d.nce is a loss of the vol or sim3 model")
    if a.model == "vol":
        from .vol import VolumetricLatent
        return VolumetricLatent(classes, a)
    if a.model == "sim3":
        from .sim3 import Sim3VolumetricLatent
        return Sim3VolumetricLatent(classes, a)
    return Latent(classes, a) if a.model == "latent" else Flat(classes, a)


def slope(model: Latent, z: torch.Tensor, R: torch.Tensor, k: torch.Tensor, train: bool = False):
    """Slope [B, 3] of the any-class energy with respect to a small further turn of the hypothesis R, and the energies there."""
    chunk = getattr(model, "chunk_eval", 0)
    if not train and chunk and len(z) > chunk:
        parts = [slope(model, z[i : i + chunk], R[i : i + chunk], k[i : i + chunk]) for i in range(0, len(z), chunk)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    with torch.enable_grad():
        d = torch.zeros(len(z), 3, device=z.device, requires_grad=True)
        out = model.energies(z, (torch.eye(3, device=z.device) + hat(d)) @ R, k)
        g, = torch.autograd.grad(any_class(out).sum(), d, create_graph=train)
    return (g, out) if train else (g.detach(), out.detach())


# Tilt and direction of the first hypotheses of a descent, in degrees. The first is the view as given (the blind
# start); the first six also lay the object on each of four sides and upside down, so that the top of any pose is
# within 55 degrees of one of them; the fourteen add the eight poses in between (within 36 degrees).
_BETWEEN = math.degrees(math.acos(1 / math.sqrt(3)))
STARTS = ([(0.0, 0.0), (90.0, 0.0), (90.0, 90.0), (90.0, 180.0), (90.0, 270.0), (180.0, 0.0)]
          + [(t, d) for t in (_BETWEEN, 180.0 - _BETWEEN) for d in (45.0, 135.0, 225.0, 315.0)])


def starts(count: int, device) -> torch.Tensor:
    """[count, 3, 3] the first `count` of the fixed first hypotheses."""
    s, d = torch.tensor(STARTS[:count], device=device).deg2rad().unbind(1)
    return tilt(s, d)


def descend(model: Latent, z: torch.Tensor, u: torch.Tensor, sigma: torch.Tensor, steps: int, first: int = 0) -> torch.Tensor:
    """The levels from `first` (0: the widest) to the narrowest, `steps` steps each; a step turns the hypothesis by the level's width times the slope."""
    for j in range(first, len(sigma)):
        k = torch.full((len(z),), j, device=z.device)
        for _ in range(steps):
            u = rot(-sigma[j] * slope(model, z, u, k)[0]) @ u
    return u


def descents(model: Latent, z: torch.Tensor, sigma: torch.Tensor, steps: int, count: int, first: int = 0) -> torch.Tensor:
    """The descent of every view from each of `count` fixed starts: the ends [count, N, 3, 3]. No slope passes through them."""
    N = len(z)
    return descend(model, z.repeat(count, 1), starts(count, z.device).repeat_interleave(N, 0), sigma, steps, first).unflatten(0, (count, N))


def lowest(model: Latent, z: torch.Tensor, ends: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Of the ends [S, N, 3, 3] of a view, the one [N, 3, 3] with the lowest any-class energy at the narrowest level."""
    last = torch.full((len(z),), len(sigma) - 1, device=z.device)
    with torch.no_grad():
        energy = torch.stack([any_class(model.energies(z, u, last)) for u in ends])
    return ends[energy.argmin(0), torch.arange(len(z), device=z.device)]


def levels(a: Rot3dConfig, device) -> torch.Tensor:
    """[K] noise widths in radians, falling geometrically from `wide` to `narrow` degrees."""
    return torch.logspace(math.log10(a.wide), math.log10(a.narrow), a.levels, device=device) * math.pi / 180
