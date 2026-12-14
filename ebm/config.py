"""Experiment configuration: one dataclass, loaded from YAML.

A run is fully described by its config file. `family` names the model:

    linear     encoder, linear latent action and decoder (report, Section 3.1);
               sections data, model, loss, train
    annealed   an energy over the parameters of a warp, learned at several noise
               levels (report, Section 3.2); sections data, annealed
    cnn        a plain feed-forward classifier, the baseline of either model (ebm/cnn.py);
               section cnn, and the sections of the model it is compared with
    rot3d      objects under 3D rotation (ebm/rot3d): a latent that turns with the object (latent), a voxel
               grid turned by resampling (vol), the same grid under rotation, zoom and shift (sim3; report,
               Section 3.3), or a feed-forward baseline (flat); section rot3d
    vlm        a vision-language model asked on the test views of rot3d; nothing is trained
               (ebm/rot3d/vlm.py); sections rot3d, vlm
    clip       CLIP on the same views, zero-shot or a linear layer on its frozen features (ebm/rot3d/clip.py);
               sections rot3d, clip

`resumable` and `same_run` at the end decide when a saved run is the run a config describes;
a field added later must compare equal at the value the runs before it had.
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
    dataset: str = "mnist"            # mnist | fashion_mnist | kmnist | cifar10 | stl10; modelnet10 for family rot3d
    root: str = "./data"
    canvas: int = 32                  # 28x28 images are zero-padded to canvas x canvas; larger ones (stl10: 96x96) are reduced to it
    mask: str = "circular"            # circular | none; the same disc on every view
    # disc: the upright image is cut to the inscribed disc before any change is applied to it (after the
    # smoothing; the edge fades over two pixels, data.transforms.disc_crop). none: the image stays square, and a
    # view that is zoomed out or shifted shows the edge of the square inside the disc, a straight line whose
    # slant gives the rotation away. On images with an empty background (MNIST, FashionMNIST, KMNIST) the edge
    # cannot be seen; a photograph (CIFAR-10, STL-10) fills its square, and three in four training poses of the
    # annealed model show it. The 2D runs of the report were trained with none, and every config in configs/
    # names none, so that it retrains them; their saved configs do not hold the field (it is the default, and
    # `resumable` drops it at none), and a training with none says so in its log.
    crop: str = "none"                # none | disc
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
    # Readout whose in-range validation accuracy picks best.pt: descent | grid (the CNN baseline on
    # linear views: direct). Selection reads validation labels; `last` selects nothing and keeps the final model.
    select_on: str = "descent"


@dataclass
class WarpKind:
    """One kind of change of the annealed model, in its own measure: degrees (rotation),
    a factor (zoom) or pixels (shift)."""
    span: float                       # training views lie within +-span (zoom: between 1/span and span)
    unit: float                       # noise of width sigma moves this kind by sigma units
    test: list[float] = field(default_factory=list)   # values the evaluation sweeps, inside and beyond the span


def _turning():
    return {"rotation": WarpKind(60.0, 90.0, [float(a) for a in range(-180, 180, 15)])}


@dataclass
class AnnealedConfig:
    """The annealed model: an energy over the parameters of a warp, one landscape per noise level.

    Uses `data` for the images (dataset, canvas, smooth, samples, split) and nothing else of
    the linear model's sections.
    """
    kinds: dict[str, WarpKind] = field(default_factory=_turning)   # rotation | zoom | shift, in this order

    # --- supervision ---
    # given:    the pose of every training view is known; noise is added to the un-warp that undoes it.
    # withheld: noise is added to the view as it comes, so the descent learns to return to the
    #           usual pose of the training views. Labels are used in both cases.
    pose: str = "given"
    # Poses of the training views: spread around upright with this standard deviation (degrees
    # of turn; the other kinds in the same share of their span), folded back at the span.
    # 0 = evenly over the span.
    spread: float = 0.0
    # A control on what the network is shown: no input, noised, turned far or descended, lies
    # further from upright than `reach` times the span of any kind (rotation, zoom, shift);
    # noise that would is drawn again. 0 = no limit (the widest level then turns 90 degrees).
    reach: float = 0.0
    # The other control: this share of the noised inputs (exactly, in every batch) lies beyond the
    # spans, the rest within them; noise is drawn again until it does. None = as the noise falls
    # (about a fifth beyond with no reach). Needs reach 0 or above 1.
    beyond: float | None = None

    # --- noise levels, in units of each kind ---
    levels: int = 10
    wide: float = 1.0                 # the widest level: one unit (90 degrees of turn)
    narrow: float = 2 / 90            # the narrowest: 2 degrees of turn

    scale: int = 1                    # multiplies the network's channels and widths
    # plain: three convolutions that each halve the image, then dense layers (sized for digits at 32 pixels).
    # resnet: a residual network that keeps the full image through its first convolutions (photos, larger images).
    net: str = "plain"

    # --- objective; the slope loss has weight 1 ---
    classify: float = 1.0             # cross-entropy over the class energies at the noised un-warp
    # Which noised un-warps the cross-entropy scores. all: every one, also those that leave the
    # view beyond the spans (the training views themselves are always within them). inside: only
    # those within the spans, so that no label reaches beyond the training range.
    labels: str = "all"
    # The same un-warp turned far the wrong way must cost more (weight). 0 = off.
    contrast: float = 0.0
    hard: int = 0                     # with contrast: far turns the model itself descends from, per step

    # --- training ---
    steps: int = 12000
    batch: int = 256
    lr: float = 1e-3                  # Adam
    lr_ramp: int = 200                # steps over which the learning rate rises from zero
    decay: bool = False               # the learning rate then falls to zero along a cosine
    log_every: int = 200
    checkpoint_every: int = 2000

    # --- test-time descent, from the view as given ---
    descent_steps: int = 3            # per level
    rate: float = 1.0                 # a step is rate x sigma_k x slope
    starts: int = 1                   # descents per view, from un-turns spread evenly round the circle
    pick: str = "last"                # what picks among starts: the energy at the end on the narrowest level (last) or summed over all (sum)

    # --- evaluation ---
    eval_images: int = 1000           # images per test condition, balanced over classes
    eval_batch: int = 1000            # views descended at once
    close: float = 10.0               # a descent ended close if less than this is left over, in degrees of turn

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AnnealedConfig":
        raw = dict(raw)
        if raw.pop("cap", 0):                 # runs from before `reach` replaced it hold cap: 0
            raise ValueError("annealed.cap was replaced by annealed.reach")
        if "kinds" in raw:
            raw["kinds"] = {name: WarpKind(**kind) for name, kind in raw["kinds"].items()}
        return cls(**raw)             # an unknown key is a typo: let it raise


@dataclass
class CnnConfig:
    """The plain CNN baseline (family: cnn). Everything else it reads from the sections of the
    model it is compared with, so that network size, views and training budget are that model's.

    views:    annealed  the annealed model's network, views and test conditions (section annealed)
              linear    the linear model's encoder, training pairs and probes (sections data, model, train)
    train_on: spans     training views as the model's
              tested    training poses over the whole tested range of every kind (annealed views only):
                        a classifier that has seen every pose; inside / outside still refer to the spans
              inputs    what the annealed network is shown: its views un-warped by the answer plus the
                        noise of a random level (annealed views only); see `outside`
    outside:  what an input beyond the spans brings (train_on: inputs)
              drop      nothing: only inputs within the spans are trained on, with their labels
              pose      its pose, no label: every input teaches the pose left over (a second head),
                        labels come only with inputs within the spans
              label     its label, as every input within the spans
    """
    views: str = "annealed"           # annealed | linear
    train_on: str = "spans"           # spans | tested | inputs
    outside: str = "label"            # drop | pose | label


@dataclass
class Rot3dConfig:
    """Objects under 3D rotation (family: rot3d): ModelNet10 objects drawn at any rotation.

    Uses `data.root` (where the clouds are) and `data.split_seed` (which objects are held out)
    and nothing else of the other sections. Angles are in degrees.
    """
    # latent: a latent that turns with the object, an energy head with levels, a descent over the rotation.
    # vol:    an 8 x 8 x 8 spherical voxel latent turned by 3D resampling, a cylindrical TOP-aligned energy head.
    # sim3:   an 8 x 8 x 8 voxel latent warped by joint 3D rotation, zoom, and 2D viewport shift (Sim(3)).
    # flat:   a feed-forward classifier with the encoder, latent size and head width of `latent` (6.0M parameters at
    #         128 pixels); vol and sim3 have about 3.2M, so against them the baseline is about twice as large.
    model: str = "latent"

    # --- pictures ---
    canvas: int = 32                  # side of a view in pixels
    points: int = 16384               # surface points per object the views are drawn from (65536 for 128 pixels)
    fill: int = 3                     # a fine pixel shows the nearest point among fill x fill neighbours (5 where the cloud is thin)
    base_scale: float = 1.0           # base object scale inside [-1, 1]^3 (< 1 leaves margin for zoom and shift)

    # --- supervision ---
    label_tilt: float = 30.0          # labels only for views tilted by at most this
    # Poses, not labels, are also given for views up to this tilt: half of the views of a step are
    # then labelled ones and half are these. At or below label_tilt: every view is labelled.
    pose_tilt: float = 180.0
    zoom_span: float = 1.0            # labelled views zoom in [1/zoom_span, zoom_span]; 1.0 = off
    pose_zoom: float = 1.0            # unlabelled / pair views zoom up to [1/pose_zoom, pose_zoom]
    zoom_unit: float = 1.5            # natural zoom unit (log(zoom_unit) at noise width w = 1)
    shift_span: float = 0.0           # labelled views shift in [-shift_span, shift_span] (32px-eq pixels); 0.0 = off
    pose_shift: float = 0.0           # unlabelled / pair views shift up to +-pose_shift (32px-eq pixels)
    shift_unit: float = 4.0           # natural shift unit in 32px-eq pixels (shift_unit / 16 half-canvases at w = 1)
    # The second view of a pair is a usual view (tilted by at most label_tilt); otherwise both are anywhere.
    pair_usual: bool = False
    # Weight of: a tilted view is read as the model itself reads the usual view of the same object.
    # No label is used, but the poses of both views of a pair are. Needs pair_usual.
    distill: float = 0.0

    # --- network ---
    scale: int = 2                    # multiplies the channels and widths
    stem: int = 0                     # plain convolutions that halve the picture before the encoder's blocks
    invariant: int = 16               # numbers of the latent that stay under a turn
    vectors: int = 16                 # triples, which turn as vectors
    matrices: int = 8                 # 3 x 3 blocks, which turn as matrices
    vol_channels: int = 16            # channels of the 8 x 8 x 8 voxel latent (model: vol and sim3)
    decode: int = 32                  # side of the pictures the pair losses decode, pooled from the views

    # --- noise levels (latent) ---
    levels: int = 10
    wide: float = 90.0
    narrow: float = 2.0

    # --- objective; the slope and class losses have weight 1 ---
    # latent: two views of one object with the rotation between them. Each of: a view decoded from its
    # latent, the latent of one turned to the other (times `match`), the other view decoded from that.
    pairs: float = 1.0
    match: float = 10.0
    # flat: what the baseline is given besides the labels. contrast: the two views of a pair agree,
    # against the other pairs. regress: where the top points, from the given poses.
    contrast: float = 0.0
    regress: float = 0.0
    # latent, vol, sim3: weight of the ranking of resting poses, as `contrast` with `hard` of the annealed model. At every step
    # the model descends as in its test (`starts`, `descend_from`) from every view of the batch; where it comes to
    # rest further than `far` degrees from standing, the energy there is to be above the energy at the answer.
    rank: float = 0.0
    nce: float = 0.0                  # vol, sim3: weight of the pose InfoNCE against cube faces and random far tilts (sim3: also wrong zoom and shift)
    per_area: bool = False            # scale pair auto/pred MSE by (32 / decode)^2 when decode != 32
    far: float = 30.0

    # --- training ---
    steps: int = 12000
    batch: int = 256
    lr: float = 1e-3                  # Adam; rises over lr_ramp steps, then falls to zero along a cosine
    lr_ramp: int = 200
    ema: float = 0.0                  # decay of the averaged weights, which are then the model of the run; 0 = none
    log_every: int = 500
    checkpoint_every: int = 1000
    eval_every: int = 0               # the test on held-out objects every so many steps, into metrics.jsonl (val_*); 0 = only at the end

    # --- test ---
    # The descent of a latent run's test: from `starts` fixed first hypotheses (1: the view as given; 6 or 14: poses
    # spread over all tilts as well), from level `descend_from` on (0: the widest); the end with the lowest energy is read.
    starts: int = 1
    descend_from: int = 0
    descent_steps: int = 3            # per level
    eval_objects: int = 800           # objects per test, seen and held out
    close: float = 10.0               # a descent found the pose if less than this tilt is left over
    # The summary splits the tilts here; None = at label_tilt. When set, the Sim(3) test also splits zoom at 1.3 and
    # shift at 3.0 instead of at the run's spans (sim3_eval._eval_spans), so a run trained on wider spans is read as the others.
    split_tilt: float | None = None


@dataclass
class VlmConfig:
    """A vision-language model asked for the class of the test views of the 3D runs (family: vlm).

    Nothing is trained. The pictures and the test are those of the `rot3d` section (canvas, points,
    fill, eval_objects, label_tilt): the held-out objects and views every rot3d run is scored on.
    Asked through Anthropic's batch interface; the key is read from ANTHROPIC_API_KEY.
    """
    model: str = "claude-haiku-5-5"
    effort: str = "medium"            # how much the model may reason before it answers: low | medium | high | xhigh | max
    max_tokens: int = 2048            # reasoning and answer together; an answer cut off here counts as wrong
    # What is asked with every picture; {classes} becomes the class names. The answer is held to one of them.
    prompt: str = ("This is a picture of one 3D object, drawn in grey on a black background. The object may be shown "
                   "in any orientation, for example lying on a side or upside down. Which of these is it: {classes}?")
    upscale: int = 1                  # every pixel repeated this many times a side before the picture is sent
    # Labelled examples before the picture in question: this many training objects of every class (never a held-out
    # one), drawn by `seed`, each standing upright at a random heading, its class name before it. 0: none.
    examples: int = 0
    examples_prompt: str = ("Each of the following {n} pictures shows one 3D object, drawn in grey on a black background "
                            "and standing upright. The name of the object comes before its picture.")
    # How many of the views of the test are asked, drawn at random over all of them by `seed` (0: all). The draw is
    # an order of all views of which the first `views` are taken, so a run asked for more later keeps its answers.
    views: int = 0
    batch: int = 5000                 # views per batch request
    poll: float = 30.0                # seconds between looks at the batches


@dataclass
class ClipConfig:
    """CLIP on the test views of the 3D runs (family: clip): a pretrained pair of encoders, one for pictures and one
    for text, that places a picture near the text that describes it. It is never trained here.

    The pictures and the test are those of the `rot3d` section, as for `vlm`. Two ways to read a class:
    zero-shot (`probe: 0`), the class whose texts lie nearest to the picture; or a linear layer on the frozen
    picture features, fit on labelled views of the training objects tilted by at most `rot3d.label_tilt`.
    """
    arch: str = "ViT-B-32-quickgelu"  # the model and its weights, as open_clip names them (OpenAI's weights: the -quickgelu models)
    pretrained: str = "openai"
    # zero-shot: the texts of a class, {name} its name; the class is placed at the mean of their features
    prompts: list[str] = field(default_factory=lambda: ["a 3D rendering of a {name}.", "a picture of a {name}."])
    probe: int = 0                    # labelled views per training object the linear layer is fit on, drawn by `seed` (0: zero-shot)
    probe_steps: int = 1000           # iterations of L-BFGS on all of them at once, at most
    # Weight on the squared weights of the layer. Of several, the one that reads best on a fifth of the training
    # objects left out of a first fit (their labelled views; no held-out object, no larger tilt); then all are fit.
    probe_decay: list[float] = field(default_factory=lambda: [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9])
    batch: int = 256                  # pictures a pass through the encoder


@dataclass
class Config:
    # --- identity ---
    family: str = "linear"            # linear | annealed | cnn | rot3d | vlm | clip: which model the run trains (vlm: asks; clip: reads frozen features)
    name: str = "debug"
    seed: int = 0

    # --- data ---
    data: DataConfig = field(default_factory=DataConfig)

    # --- model and objective ---
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    # --- the annealed model (family: annealed); the three sections above are then unused ---
    annealed: AnnealedConfig = field(default_factory=AnnealedConfig)

    # --- the plain CNN baseline (family: cnn) ---
    cnn: CnnConfig = field(default_factory=CnnConfig)

    # --- objects under 3D rotation (family: rot3d) ---
    rot3d: Rot3dConfig = field(default_factory=Rot3dConfig)

    # --- a vision-language model on the test views of the 3D runs (family: vlm) ---
    vlm: VlmConfig = field(default_factory=VlmConfig)

    # --- CLIP on the test views of the 3D runs (family: clip) ---
    clip: ClipConfig = field(default_factory=ClipConfig)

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
        if "annealed" in known:
            known["annealed"] = AnnealedConfig.from_dict(known["annealed"] or {})
        if "cnn" in known:
            known["cnn"] = CnnConfig(**(known["cnn"] or {}))
        if "rot3d" in known:
            known["rot3d"] = Rot3dConfig(**(known["rot3d"] or {}))
        if "vlm" in known:
            known["vlm"] = VlmConfig(**(known["vlm"] or {}))
        if "clip" in known:
            known["clip"] = ClipConfig(**(known["clip"] or {}))
        cfg = cls(**known)
        if cfg.family not in ("linear", "annealed", "cnn", "rot3d", "vlm", "clip"):
            raise ValueError(f"family must be linear, annealed, cnn, rot3d, vlm or clip, got {cfg.family!r}")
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
_READS = {"linear": ("data", "model", "loss", "train"), "annealed": ("data", "annealed"), "rot3d": ("rot3d",),
          "vlm": ("rot3d", "vlm"), "clip": ("rot3d", "clip")}


def resumable(cfg: dict[str, Any], epochs: bool = False) -> dict[str, Any]:
    """What must agree for a run to be resumed: the sections its family reads, without the device, the
    folder it is kept in (out_dir, group) and (unless `epochs`) the number of epochs, which a resumed run may raise.
    Fields added since a run started compare equal at the value runs before them had."""
    cfg = copy.deepcopy(cfg)
    cfg.pop("device", None)
    cfg.pop("out_dir", None)
    cfg.pop("group", None)
    views = (cfg.get("cnn") or {}).get("views")
    reads = _READS.get(cfg["family"]) or (("data", "annealed", "cnn") if views == "annealed"
                                          else ("data", "model", "loss", "train", "cnn"))
    for section in ("data", "model", "loss", "train", "annealed", "cnn", "rot3d", "vlm", "clip"):
        if section not in reads:
            cfg.pop(section, None)
    if "train" in cfg and not epochs:
        cfg["train"].pop("epochs", None)
    if "data" in cfg and cfg["data"].get("crop", "none") == "none":   # the report's runs were saved without the field
        cfg["data"].pop("crop", None)
    if "annealed" in cfg:
        a = cfg["annealed"]
        if not a.get("reach") and not a.get("cap"):       # runs from before `reach` replaced `cap` hold cap: 0
            a.pop("reach", None)
            a.pop("cap", None)
        if a.get("labels", "all") == "all":               # runs from before `labels` scored every input
            a.pop("labels", None)
        if a.get("beyond") is None:
            a.pop("beyond", None)
        if a.get("net", "plain") == "plain":              # runs from before there was a second network
            a.pop("net", None)
    if "rot3d" in cfg:
        r = cfg["rot3d"]
        r.pop("eval_every", None)                         # how often the test is looked at, not what is trained
        if not r.get("rank"):                             # runs from before the ranking of resting poses had none
            r.pop("rank", None)
            r.pop("far", None)
        if r.get("starts", 1) == 1:                       # runs from before descended from the view as given ...
            r.pop("starts", None)
        if not r.get("descend_from"):                     # ... through every level
            r.pop("descend_from", None)
        if r.get("model") not in ("vol", "sim3"):         # runs before the volumetric model had none of its fields
            r.pop("vol_channels", None)
        if not r.get("nce"):
            r.pop("nce", None)
        if not r.get("per_area"):
            r.pop("per_area", None)
        if r.get("zoom_span", 1.0) == 1.0 and not r.get("shift_span") and r.get("base_scale", 1.0) == 1.0:
            for key in ("zoom_span", "pose_zoom", "zoom_unit", "shift_span", "pose_shift", "shift_unit", "base_scale"):
                r.pop(key, None)
    if "vlm" in cfg:
        for key in ("batch", "poll", "views"):            # how the views are sent and how many, not what is asked
            cfg["vlm"].pop(key, None)
        if not cfg["vlm"].get("examples"):                # runs from before examples could be shown had none
            cfg["vlm"].pop("examples", None)
            cfg["vlm"].pop("examples_prompt", None)
    if "clip" in cfg:
        cfg["clip"].pop("batch", None)                    # how many pictures a pass, not what is computed
    if "cnn" in cfg and cfg["cnn"].get("train_on") != "inputs":
        cfg["cnn"].pop("outside", None)                   # runs from before it was added lack it
    return cfg


def same_run(saved: dict[str, Any], wanted: dict[str, Any]) -> bool:
    """Whether a run that holds `saved` is exactly the run `wanted` describes, epochs included."""
    return resumable(saved, epochs=True) == resumable(wanted, epochs=True)
