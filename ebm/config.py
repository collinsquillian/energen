"""Experiment configuration: one dataclass, loaded from YAML.

Deliberately minimal. Add fields here as the experiment roadmap is defined —
a run should be fully described by its config file.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml


@dataclass
class StateSpec:
    """States one kind of change may take, in config units (degrees for rotation)."""
    range: list[list[float]]          # union of closed intervals [lo, hi]
    step: float | None = None         # multiples of step inside range; None = continuous


def _rotation(lo: float, hi: float, step: float | None):
    return lambda: {"rotation": StateSpec([[lo, hi]], step)}


@dataclass
class DataConfig:
    dataset: str = "mnist"            # mnist | fashion_mnist
    root: str = "./data"
    canvas: int = 32                  # 28x28 images are zero-padded to canvas x canvas
    mask: str = "circular"            # circular | none; the same disc on every view
    val_size: int = 5000              # stratified hold-out from the official train set
    split_seed: int = 0               # separate from the run seed: all runs share one split
    batch_size: int = 128

    # one entry per kind of change; rung 1 has rotation only
    train_states: dict[str, StateSpec] = field(default_factory=_rotation(-60, 60, 10))
    eval_states: dict[str, StateSpec] = field(default_factory=_rotation(-180, 180, 5))
    eval_images: int | None = 2000    # images per probe, stratified; None = all
    eval_batch_size: int = 512

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "DataConfig":
        raw = dict(raw)
        for key in ("train_states", "eval_states"):
            if key in raw:
                raw[key] = {kind: StateSpec(**spec) for kind, spec in raw[key].items()}
        return cls(**raw)             # an unknown key is a typo: let it raise


@dataclass
class Config:
    # --- identity ---
    name: str = "debug"
    seed: int = 0

    # --- data ---
    data: DataConfig = field(default_factory=DataConfig)

    # --- io / hardware ---
    out_dir: str = "./experiments"
    device: str = "auto"              # auto | mps | cuda | cpu

    # everything experiment-specific goes here until it earns a first-class field
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        extra = {k: v for k, v in raw.items() if k not in cls.__dataclass_fields__}
        if "data" in known:
            known["data"] = DataConfig.from_dict(known["data"] or {})
        cfg = cls(**known)
        cfg.extra.update(extra)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name
