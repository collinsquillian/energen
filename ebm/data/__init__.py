"""Data: base images, kinds of change, training pairs and evaluation probes.

    sources     download, load, pad, train / val / test split
    transforms  kinds of change (rotation) and the on-device renderer
    states      which states are trained and evaluated; seen / interp / extrap
    pairs       rung-1 training batches: one image under two states
    probes      deterministic evaluation sets

Later rungs add to these (streams, more kinds, more sources) without changing
the batch contract: states are [B, n] with one column per kind of change.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import Config
from .pairs import PairBatch, PairSampler
from .probes import Probe, ViewBatch
from .sources import SPLITS, BaseImages, download, load_images
from .states import EXTRAP, INTERP, SEEN, TAGS, StateSet
from .transforms import KINDS, Rotation, Transformation, disc_mask, render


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
    kinds = [KINDS[name]() for name in d.train_states]
    train_sets = [StateSet(d.train_states[k.name], k.period) for k in kinds]
    eval_sets = [StateSet(d.eval_states[k.name], k.period) for k in kinds]
    mask = disc_mask(d.canvas, device) if d.mask == "circular" else None

    images = {split: load_images(d, split, device) for split in SPLITS}
    train = PairSampler(images["train"], kinds, train_sets, d.batch_size, cfg.seed, mask)
    probes = {split: Probe(images[split], kinds, eval_sets, train_sets, d.eval_batch_size,
                           mask, d.eval_images, d.split_seed) for split in SPLITS}
    return Data(train, probes, kinds)
