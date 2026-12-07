"""Data of the linear latent model: base images, kinds of change, training pairs and evaluation probes.

The annealed model (ebm/annealed) reads its images through `sources` and draws its own views.

    sources     load, reduce or pad to the canvas, train / val / test split (downloading: ebm/fetch.py)
    transforms  kinds of change (rotation) and the on-device renderer, which blurs every angle alike
    states      which states are trained and evaluated; seen / interp / extrap
    pairs       training batches: one image under two states
    probes      deterministic evaluation sets

The batch contract: states are [B, n] with one column per kind of change.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import Config
from .pairs import PairBatch, PairSampler
from .probes import Probe, ViewBatch
from .sources import SPLITS, BaseImages, load_images
from .states import EXTRAP, INTERP, SEEN, TAGS, StateSet
from .transforms import CROPS, KINDS, Renderer, Rotation, Transformation, disc_crop, disc_mask, render, warn_uncropped


@dataclass
class Data:
    train: PairSampler
    probes: dict[str, Probe]          # train / val / test; test is for final numbers only
    kinds: list[Transformation]


def build_data(cfg: Config, device: torch.device | str = "cpu") -> Data:
    d = cfg.data
    if d.train_states.keys() != d.eval_states.keys():
        raise ValueError("train_states and eval_states must list the same kinds of change")
    if d.mask not in ("circular", "none"):
        raise ValueError(f"mask must be circular or none, got {d.mask!r}")
    if d.crop not in CROPS:
        raise ValueError(f"crop must be one of {CROPS}, got {d.crop!r}")
    kinds = [KINDS[name]() for name in d.train_states]
    train_sets = [StateSet(d.train_states[k.name], k.period) for k in kinds]
    eval_sets = [StateSet(d.eval_states[k.name], k.period) for k in kinds]
    mask = disc_mask(d.canvas, device) if d.mask == "circular" else None
    renderer = Renderer(kinds, mask, d.samples, d.smooth, disc_crop(d.canvas, device) if d.crop == "disc" else None)

    images = {split: load_images(d, split, device) for split in SPLITS}
    train = PairSampler(images["train"], renderer, train_sets, d.batch_size, cfg.seed)
    probes = {split: Probe(images[split], renderer, eval_sets, train_sets, d.eval_batch_size,
                           d.eval_images, d.split_seed) for split in SPLITS}
    return Data(train, probes, kinds)
