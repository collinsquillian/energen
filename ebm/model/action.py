"""The linear latent action rho(t) = exp(sum_i t_i A_i) on R^D."""
from __future__ import annotations

import torch
from torch import nn

from ..config import LatentConfig


class Action(nn.Module):
    """rho(t) for generators A [n, D, D], applied to embeddings.

    `forward(z, t)` broadcasts z [..., D] against t [..., n]. This base class
    takes the matrix exponential, which holds for any generators; fixed
    generators with a closed form override `forward` and `damp`, and
    tests/test_model.py checks them against this general form.
    """

    def __init__(self, generators: torch.Tensor):
        super().__init__()
        self.register_buffer("generators", generators)

    @property
    def n(self) -> int:
        return self.generators.shape[0]

    @property
    def dim(self) -> int:
        return self.generators.shape[-1]

    def matrix(self, t: torch.Tensor) -> torch.Tensor:
        """rho(t) as [..., D, D] for t [..., n]."""
        return torch.linalg.matrix_exp(torch.einsum("...i,ijk->...jk", t, self.generators))

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (self.matrix(t) @ z.unsqueeze(-1)).squeeze(-1)

    def damp(self, v: torch.Tensor, blur: torch.Tensor) -> torch.Tensor:
        """The mean of rho(eps) v over eps ~ N(0, blur^2) per kind of change, blur [n].

        What is left of v [..., D] when it is blurred over transformations: parts
        that move fast under the action are washed out, parts that do not move
        stay. Exact for generators that commute.
        """
        A = self.generators
        mean = torch.linalg.matrix_exp(0.5 * torch.einsum("i,ijk,ikl->jl", blur ** 2, A, A))
        return v @ mean.T


class BlockRotation(Action):
    """The fixed rotation generator, n = 1.

    z holds `invariant` dims that stay in place, then 2-dim blocks; a block of
    frequency k turns by k t. Frequencies are integers, so a full turn is the
    identity. A positive t turns each block counter-clockwise.
    """

    def __init__(self, latent: LatentConfig):
        freq = torch.tensor(latent.frequencies, dtype=torch.float32).repeat_interleave(latent.copies)
        A = torch.zeros(latent.dim, latent.dim)
        for b, k in enumerate(freq.tolist()):
            i = latent.invariant + 2 * b
            A[i, i + 1], A[i + 1, i] = -k, k
        super().__init__(A[None])
        self.invariant = latent.invariant
        self.register_buffer("freq", freq)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        angle = t * self.freq                                   # [..., blocks]
        c, s = torch.cos(angle), torch.sin(angle)
        still, turning = z[..., :self.invariant], z[..., self.invariant:].unflatten(-1, (-1, 2))
        u, v = turning[..., 0], turning[..., 1]
        turned = torch.stack([c * u - s * v, s * u + c * v], -1).flatten(-2)
        return torch.cat([still.expand(*turned.shape[:-1], -1), turned], -1)

    def damp(self, v: torch.Tensor, blur: torch.Tensor) -> torch.Tensor:
        keep = torch.exp(-0.5 * (blur * self.freq) ** 2).repeat_interleave(2)   # a block of frequency k keeps exp(-(blur k)^2 / 2)
        return torch.cat([v[..., :self.invariant], v[..., self.invariant:] * keep], -1)
