"""Experiment configuration: one dataclass, loaded from YAML.

A run is fully described by its config file. `family` names the model:

    linear     encoder, linear latent action and decoder (report, Sections 3.1 to 3.3);
               sections data, model, loss, train
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict, is_dataclass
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
    dataset: str = "mnist"            # mnist | fashion_mnist | kmnist | cifar10; modelnet10 for family rot3d
    root: str = "./data"
    canvas: int = 32                  # 28x28 images are zero-padded to canvas x canvas
    mask: str = "circular"            # circular | none; the same disc on every view
    # A view is drawn from the upright image smoothed by `smooth` pixels, each pixel the mean
    # of samples x samples points. Without both, only rotated views are blurred and
    # sharpness tells the model the angle.
    samples: int = 2
    smooth: float = 0.5
    val_size: int = 5000              # stratified hold-out from the official train set
    split_seed: int = 0               # separate from the run seed: all runs share one split
    batch_size: int = 128

    # one entry per kind of change; the linear latent model has rotation only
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
class LatentConfig:
    """Layout of z under the fixed rotation action: blocks that turn at integer frequencies."""
    invariant: int = 8                # dims the action leaves in place
    frequencies: list[int] = field(default_factory=lambda: list(range(1, 9)))
    copies: int = 4                   # 2-dim blocks per frequency
    # Every embedding is scaled to this length; None leaves it free. Needed when the change
    # between views is inferred: nothing else then bounds the embedding.
    length: float | None = None

    @property
    def dim(self) -> int:
        return self.invariant + 2 * self.copies * len(self.frequencies)


@dataclass
class DescentConfig:
    """Test-time inference: descent on t from t = 0, for every class, on a blurred energy that sharpens."""
    delta_max: dict[str, float] = field(default_factory=lambda: {"rotation": 10.0})  # length of one step, config units
    max_steps: int = 100              # per level
    tol: float = 1e-4                 # a step must gain more than tol x the level's initial energy
    halvings: int = 3                 # a step that gains too little is halved; after this many the level is settled
    # The energy is first averaged over a cloud of transformations of this width (config
    # units), then the width shrinks by `blur_decay` per level, and the last level is the
    # energy itself. blur_levels: 0 is plain descent.
    blur: dict[str, float] = field(default_factory=lambda: {"rotation": 90.0})
    blur_decay: float = 0.5
    blur_levels: int = 5


@dataclass
class ReadoutConfig:
    """What a view is compared with at test time.

    prototypes: the class prototypes the landscape loss trained (supervised regime).
    exemplars:  upright training images, embedded after training, each with its label;
                the only labels a model trained without them ever sees.
    """
    references: str = "prototypes"    # prototypes | exemplars
    exemplars: int = 1000             # labelled upright images, balanced over classes


@dataclass
class ModelConfig:
    latent: LatentConfig = field(default_factory=LatentConfig)
    channels: list[int] = field(default_factory=lambda: [32, 64, 128])  # one stride-2 conv each
    # candidate transformations t_j of the landscape loss, per kind of change
    grid: dict[str, StateSpec] = field(default_factory=_rotation(-180, 180, 10))
    beta_init: float = 1.0            # inverse temperature; learned
    descent: DescentConfig = field(default_factory=DescentConfig)
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelConfig":
        raw = dict(raw)
        if "latent" in raw:
            raw["latent"] = LatentConfig(**raw["latent"])
        if "descent" in raw:
            raw["descent"] = DescentConfig(**raw["descent"])
        if "readout" in raw:
            raw["readout"] = ReadoutConfig(**raw["readout"])
        if "grid" in raw:
            raw["grid"] = {kind: StateSpec(**spec) for kind, spec in raw["grid"].items()}
        return cls(**raw)


@dataclass
class LossConfig:
    """Weights of the objective; the prediction loss has weight 1. Untuned.

    `change` says where the change between the two views of a pair comes from.
    given:    from the data (supervised regime).
    inferred: the model takes the candidate change after which view a, decoded, looks most
              like view b. Labels and states are then never read; set land: 0, since the
              landscape loss needs both.
    """
    auto: float = 1.0
    trans: float = 1.0
    land: float = 1.0
    change: str = "given"             # given | inferred
    # Inferred changes are rescaled so that their typical size (root mean square, running)
    # is this many config units. The one number the model is given about the changes;
    # None = the typical size of the changes the training states produce.
    unit: float | None = None


@dataclass
class TrainConfig:
    epochs: int = 30
    lr: float = 1e-3                  # Adam
    lr_ramp: int = 0                  # steps over which the learning rate rises from zero
    log_every: int = 50               # steps between lines in metrics.jsonl
    eval_every: int = 1               # epochs between validations; last.pt is written every epoch
    # Readout whose in-range validation accuracy picks best.pt: descent | grid. Selection
    # reads validation labels; `last` selects nothing and keeps the final model.
    select_on: str = "descent"


@dataclass
class Config:
    # --- identity ---
    family: str = "linear"            # linear: which model the run trains
    name: str = "debug"
    seed: int = 0

    # --- data ---
    data: DataConfig = field(default_factory=DataConfig)

    # --- model and objective ---
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # --- io / hardware ---
    out_dir: str = "./experiments"
    group: str = ""                   # the folder under out_dir the run is kept in, e.g. mnist/models ("": out_dir itself)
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
        if "model" in known:
            known["model"] = ModelConfig.from_dict(known["model"] or {})
        if "loss" in known:
            known["loss"] = LossConfig(**(known["loss"] or {}))
        if "train" in known:
            known["train"] = TrainConfig(**(known["train"] or {}))
        cfg = cls(**known)
        if cfg.family != "linear":
            raise ValueError(f"family must be linear, got {cfg.family!r}")
        cfg.extra.update(extra)
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def set(self, name: str, value: Any) -> None:
        """Set one field by its dotted name, e.g. `loss.land` or `group`; a name the config does not have is refused.
        A whole number for a field that holds a float is kept as a float, as a YAML file would give it."""
        *sections, leaf = name.split(".")
        holder = self
        for section in sections:
            holder = getattr(holder, section, None)
        if not is_dataclass(holder) or leaf not in holder.__dataclass_fields__ or is_dataclass(getattr(holder, leaf)):
            raise ValueError(f"the config has no field {name!r}")
        if isinstance(getattr(holder, leaf), float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        setattr(holder, leaf, value)

    @property
    def run_dir(self) -> Path:
        """out_dir/group/name/seed<k>. A run already kept straight under out_dir (from before groups)
        stays there until it is moved (python -m ebm.existing regroup), so its seeds never split."""
        flat = Path(self.out_dir) / self.name
        home = flat if not self.group or flat.exists() else Path(self.out_dir) / self.group / self.name
        return home / f"seed{self.seed}"

    @property
    def home(self) -> Path:
        """Where the run belongs: out_dir/group/name."""
        return Path(self.out_dir) / self.group / self.name


# --- when two configs describe the same run -------------------------------------------
_READS = {"linear": ("data", "model", "loss", "train")}


def resumable(cfg: dict[str, Any], epochs: bool = False) -> dict[str, Any]:
    """What must agree for a run to be resumed: the sections its family reads, without the device, the
    folder it is kept in (out_dir, group) and (unless `epochs`) the number of epochs, which a resumed run may raise.
    Fields added since a run started compare equal at the value runs before them had."""
    cfg = copy.deepcopy(cfg)
    cfg.pop("device", None)
    cfg.pop("out_dir", None)
    cfg.pop("group", None)
    reads = _READS[cfg["family"]]
    for section in ("data", "model", "loss", "train"):
        if section not in reads:
            cfg.pop(section, None)
    if "train" in cfg and not epochs:
        cfg["train"].pop("epochs", None)
    return cfg


def same_run(saved: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """Whether a run that holds `saved` is exactly the run `wanted` describes, epochs included."""
    return resumable(saved, epochs=True) == resumable(wanted, epochs=True)
