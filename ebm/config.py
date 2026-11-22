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
class Config:
    # --- identity ---
    name: str = "debug"
    seed: int = 0

    # --- data ---
    dataset: str = "mnist"
    data_root: str = "./data"
    batch_size: int = 128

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
        cfg = cls(**known)
        cfg.extra.update(extra)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name
