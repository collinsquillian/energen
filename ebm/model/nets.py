"""Encoder f and decoder g: a small convolutional network and its mirror.

No batch norm: the embedding of a view must be a function of that view alone,
during training as at test time.
"""
from __future__ import annotations

import torch
from torch import nn


def _side(canvas: int, channels: list[int]) -> int:
    side, rest = divmod(canvas, 2 ** len(channels))
    if rest or side == 0:
        raise ValueError(f"canvas {canvas} must be a multiple of {2 ** len(channels)}")
    return side


class Encoder(nn.Module):
    """x [B, C, S, S] -> z [B, D]; every convolution halves the side. C: 1 grey, 3 colour."""

    def __init__(self, channels: list[int], dim: int, canvas: int, image_channels: int = 1):
        super().__init__()
        side, layers = _side(canvas, channels), []
        for c_in, c_out in zip([image_channels] + channels, channels):
            layers += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1), nn.ReLU()]
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(channels[-1] * side * side, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))


class Decoder(nn.Module):
    """z [B, D] -> x [B, C, S, S] in [0, 1]; every transposed convolution doubles the side."""

    def __init__(self, channels: list[int], dim: int, canvas: int, image_channels: int = 1):
        super().__init__()
        side, layers = _side(canvas, channels), []
        self.stem = nn.Sequential(nn.Linear(dim, channels[-1] * side * side), nn.ReLU(),
                                  nn.Unflatten(1, (channels[-1], side, side)))
        down = channels[::-1]
        for c_in, c_out in zip(down, down[1:]):
            layers += [nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1), nn.ReLU()]
        layers += [nn.ConvTranspose2d(down[-1], image_channels, 4, stride=2, padding=1), nn.Sigmoid()]
        self.features = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.features(self.stem(z))
