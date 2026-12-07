"""The plain CNN baseline: a feed-forward classifier, trained with labels on the views a model
is trained on and scored on the views that model is scored on.

Nothing is inferred about the transformation: the class is read from the view as it is.
The network, the training views and the training budget are those of the model it is
compared with, taken from that model's sections of the config (`cnn.views`):

    annealed  the annealed model's network (annealed.net, annealed.scale) with a single level and no
              descent; views drawn by its warp (annealed.kinds, annealed.spread); the
              budget of section annealed (steps, batch, lr, lr_ramp, decay); the final
              model is scored under every test condition of ebm/annealed/eval.py, on the
              same images at the same poses. Records as the annealed model's, with
              first_look, close, left_deg and left empty and pick "direct".
    linear    the linear model's encoder (model.channels, model.latent) and one layer to the
              classes; both views of every training pair of the linear model; the budget of
              section train; best.pt picked on in-range validation accuracy, as the
              supervised linear model's (train.select_on: direct; last picks nothing).
              Scored on the linear model's probes. Records as the linear model's, readout "direct".

With `cnn.train_on: tested` (annealed views only) the training poses cover the whole tested
range of every kind instead of the spans: a classifier that has seen every pose. Inside
and outside still refer to the spans.

With `cnn.train_on: inputs` the baseline is trained on what the annealed network is shown
(ebm/annealed/losses.py `draw`): each view un-warped by the answer plus the noise of a random
level, some of which lie beyond the spans. `cnn.outside` says what those bring: nothing (drop),
their pose only (pose: a second head regresses the pose left over in units, on every input; labels
only within the spans), or their label (label). The class is read from the view as given.

Batches are a function of (seed, step), so a run resumes from last.pt as the models do.
"""
from __future__ import annotations

import copy
import logging
import math

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from . import utils
from .annealed.energy import levels, network
from .annealed.eval import conditions
from .annealed.losses import draw
from .annealed.warp import OWNS, Uprights, Warp, left_over
from .config import Config, resumable
from .data import TAGS, Probe, warn_uncropped
from .data.sources import image_channels, load_images
from .model.nets import Encoder
from .results.runs import Run, aggregate, in_range_accuracy

READOUT = "direct"


class Classifier(nn.Module):
    """View [B, C, S, S] -> class scores [B, classes], with the network of the model it is compared with."""

    def __init__(self, cfg: Config, classes: int = 10):
        super().__init__()
        self.views, c = cfg.cnn.views, image_channels(cfg.data.dataset)
        self.classes, self.posed = classes, cfg.cnn.train_on == "inputs" and cfg.cnn.outside == "pose"
        if self.views == "annealed":
            self.net = network(cfg.annealed, 1, classes + 5 * self.posed, c, cfg.data.canvas)   # its level embedding is one constant vector
        else:
            dim = cfg.model.latent.dim
            self.net = nn.Sequential(Encoder(cfg.model.channels, dim, cfg.data.canvas, c), nn.ReLU(), nn.Linear(dim, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.both(x)[0]

    def both(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Class scores [B, C] and, with a pose head, the pose left over [B, 5] in units."""
        if self.views == "annealed":
            out = self.net(x, torch.zeros(len(x), dtype=torch.long, device=x.device))
            return -out[:, :self.classes], (out[:, self.classes:] if self.posed else None)   # its class outputs are energies
        return self.net(x), None


def check(cfg: Config) -> None:
    c = cfg.cnn
    if c.views not in ("annealed", "linear"):
        raise ValueError(f"cnn.views must be annealed or linear, got {c.views!r}")
    if c.train_on not in ("spans", "tested", "inputs"):
        raise ValueError(f"cnn.train_on must be spans, tested or inputs, got {c.train_on!r}")
    if c.train_on != "spans" and c.views == "linear":
        raise ValueError(f"cnn.train_on: {c.train_on} needs cnn.views: annealed; for linear views widen data.train_states")
    if c.outside not in ("drop", "pose", "label"):
        raise ValueError(f"cnn.outside must be drop, pose or label, got {c.outside!r}")
    if c.views == "linear" and cfg.train.select_on not in (READOUT, "last"):
        raise ValueError(f"train.select_on must be {READOUT} or last for the baseline, got {cfg.train.select_on!r}")


_resumable = resumable


def train(cfg: Config, device: torch.device, log: logging.Logger) -> Run:
    check(cfg)
    warn_uncropped(cfg.data.crop, log)
    run = Run(cfg.run_dir)
    model = Classifier(cfg).to(device)                                       # first: its start depends on the seed alone
    on = cfg.cnn.train_on + (f", outside the spans: {cfg.cnn.outside}" if cfg.cnn.train_on == "inputs" else "")
    log.info(f"plain CNN, {cfg.cnn.views} views, trained on the {on}: "
             f"{sum(p.numel() for p in model.parameters()):,} parameters")
    return (_train_annealed if cfg.cnn.views == "annealed" else _train_linear)(cfg, model, run, device, log)


def _resume(cfg: Config, run: Run, model: nn.Module, optim, log: logging.Logger, total: int) -> tuple[int, dict | None]:
    step, best = 0, None
    if run.checkpoint("last").exists():
        if _resumable(run.read_config()) != _resumable(cfg.to_dict()):
            raise ValueError(f"{run.path} holds a run with a different config; use another name or seed")
        ckpt = utils.load_checkpoint(run.checkpoint("last"), model, optim)
        step, best = ckpt["step"], ckpt.get("best")
        run.truncate(step)
        log.info(f"resuming {run.path} at step {step} of {total}")
    run.write_config(cfg.to_dict())
    return step, best


# --- the annealed model's views -------------------------------------------------------

def training_warp(cfg: Config, device: torch.device | str) -> Warp:
    """The warp that draws the training poses: the model's, or one whose spans cover every tested value."""
    a = cfg.annealed
    if cfg.cnn.train_on == "tested":
        a = copy.deepcopy(a)
        for name, kind in a.kinds.items():
            kind.span = max(max(kind.test), 1 / min(kind.test)) if name == "zoom" else max(abs(v) for v in kind.test)
    return Warp(a, cfg.data, device)


def training_batch(cfg: Config, warp: Warp, images: Uprights, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Views and labels of one step, drawn as the annealed model draws its training views."""
    g = utils.generator(cfg.seed, 1, step)
    idx = torch.randint(len(images), (cfg.annealed.batch,), generator=g).to(warp.device)
    q = warp.poses(cfg.annealed.batch, g, cfg.annealed.spread)
    return warp.view(images.x[idx], q), images.y[idx]


def input_batch(cfg: Config, warp: Warp, images: Uprights, sigma: torch.Tensor, step: int):
    """What the annealed network is shown at this step, as ebm/annealed/losses.py draws it: inputs,
    labels, whether each lies within the spans, and the pose left over in units [B, 5]."""
    d = draw(warp, images, cfg.annealed, sigma, utils.generator(cfg.seed, 1, step))
    u = d["answer"] + sigma[d["k"], None] * d["eps"]
    left = left_over(d["q"], u * warp.unit)
    inside = (left.abs() <= warp.limit(1.0) + 1e-6).all(1)
    return warp.unwarp(d["view"], u), images.y[d["idx"]], inside, left / warp.unit * warp.active


def _train_annealed(cfg: Config, model: Classifier, run: Run, device, log) -> Run:
    from .annealed import probe_images

    a = cfg.annealed
    warp, inputs = training_warp(cfg, device), cfg.cnn.train_on == "inputs"
    sigma = levels(a, device)
    images = Uprights(load_images(cfg.data, "train", device), cfg.data.smooth, cfg.data.crop)
    optim = torch.optim.Adam(model.parameters(), a.lr)
    step, _ = _resume(cfg, run, model, optim, log, a.steps)
    pace, loss_sum, right, seen, pose_sum, shown, within = utils.Pace(step, a.steps), 0.0, 0, 0, 0.0, 0, 0
    while step < a.steps:
        rate = a.lr * min(1.0, (step + 1) / max(1, a.lr_ramp))
        if a.decay:
            rate *= 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for group in optim.param_groups:
            group["lr"] = rate
        if inputs:
            x, y, inside, left = input_batch(cfg, warp, images, sigma, step)
            labelled = inside if cfg.cnn.outside in ("drop", "pose") else torch.ones_like(inside)
            within += int(inside.sum())
        else:
            x, y = training_batch(cfg, warp, images, step)
            labelled, left = torch.ones_like(y, dtype=torch.bool), None
        scores, pose = model.both(x)
        n = int(labelled.sum())
        loss = F.cross_entropy(scores[labelled], y[labelled]) if n else scores.sum() * 0
        if pose is not None:
            miss = (pose * warp.active - left).pow(2).sum(1).mean()
            loss = loss + miss
            pose_sum += miss.item() * len(y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        step += 1
        loss_sum += (loss.item() - (miss.item() if pose is not None else 0.0)) * n
        right, seen, shown = right + (scores[labelled].argmax(1) == y[labelled]).sum().item(), seen + n, shown + len(y)
        if step % a.log_every == 0 or step == a.steps:
            record = {"step": step, "loss": loss_sum / max(seen, 1), "train_accuracy": right / max(seen, 1)}
            if inputs:                    # of the inputs shown, the share within the spans and the share labelled
                record["inside"], record["labelled"] = within / shown, seen / shown
            if pose is not None:
                record["pose"] = pose_sum / shown
            run.log_metrics(record)
            log.info(f"step {step:6d}  " + "  ".join(f"{k.replace('_', ' ')} {v:.4f}" for k, v in record.items() if k != "step")
                     + f"  {pace(step)}")
            loss_sum, right, seen, pose_sum, shown, within = 0.0, 0, 0, 0.0, 0, 0
        if step % a.checkpoint_every == 0 or step == a.steps:
            utils.save_checkpoint(run.checkpoint("last"), model, optim, step, cfg.to_dict())
    model.eval()
    records = evaluate_annealed(model, cfg, probe_images(cfg, "val", device), "val", step)
    run.write_eval("val", records)
    log.info("validation, inside / outside the training spans:\n" + show_annealed(records))
    log.info(f"done: {run.path}")
    return run


@torch.no_grad()
def evaluate_annealed(model: Classifier, cfg: Config, images: Uprights, split: str, step: int) -> pd.DataFrame:
    """Every test condition of the annealed model, on the same images at the same poses."""
    a = cfg.annealed
    warp = Warp(a, cfg.data, images.x.device)
    N, rows = len(images), []
    for i, (kind, value, inside) in enumerate(conditions(a)):
        q = warp.poses(N, utils.generator(0, 5, i))                          # the generator of ebm/annealed/eval.py
        q[:, OWNS[kind][0]] = warp.value(kind, value)
        correct = 0
        for part in torch.arange(N, device=images.x.device).split(a.eval_batch):
            correct += (model(warp.view(images.x[part], q[part])).argmax(1) == images.y[part]).sum().item()
        rows.append({"split": split, "step": step, "kind": kind, "value": value, "inside": inside, "n": N,
                     "correct": correct, "first_look": math.nan, "close": math.nan, "left_deg": math.nan,
                     "left": math.nan, "starts": 1, "pick": READOUT})
    return pd.DataFrame(rows)


def show_annealed(records: pd.DataFrame) -> str:
    lines = [f"{'':10s}{'accuracy':>16s}"]
    for kind, r in [("all", records)] + [(k, records[records.kind == k]) for k in records.kind.unique()]:
        rate = lambda rows: 100 * rows.correct.sum() / rows.n.sum() if len(rows) else math.nan
        lines.append(f"{kind:10s}{rate(r[r.inside]):9.1f}/{rate(r[~r.inside]):<6.1f}")
    return "\n".join(lines)


# --- the linear model's views ---------------------------------------------------------

def _train_linear(cfg: Config, model: Classifier, run: Run, device, log) -> Run:
    from .data import build_data

    data = build_data(cfg, device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    per_epoch = data.train.steps_per_epoch
    total = cfg.train.epochs * per_epoch
    step, best = _resume(cfg, run, model, optim, log, total)
    pace, loss_sum, right, seen = utils.Pace(step, total), 0.0, 0, 0
    while step < total:
        if cfg.train.lr_ramp:
            for group in optim.param_groups:
                group["lr"] = cfg.train.lr * min(1.0, (step + 1) / cfg.train.lr_ramp)
        b = data.train.batch(step)
        x, y = torch.cat([b.x_a, b.x_b]), torch.cat([b.y, b.y])              # both views of every pair
        scores = model(x)
        loss = F.cross_entropy(scores, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        step += 1
        loss_sum, right, seen = loss_sum + loss.item() * len(y), right + (scores.argmax(1) == y).sum().item(), seen + len(y)
        if step % cfg.train.log_every == 0 or step == total:
            run.log_metrics({"step": step, "epoch": step / per_epoch, "loss": loss_sum / seen,
                             "train_accuracy": right / seen})
            loss_sum, right, seen = 0.0, 0, 0
        if step % (cfg.train.eval_every * per_epoch) == 0 or step == total:
            model.eval()
            records = evaluate_linear(model, data.probes["val"], "val", step)
            model.train()
            run.append_eval("val", records)
            last = cfg.train.select_on == "last"
            metric = in_range_accuracy(records, READOUT)
            if best is None or last or metric > best["metric"]:
                best = {"step": step, "metric": metric, "select_on": cfg.train.select_on}
                utils.save_checkpoint(run.checkpoint("best"), model, optim, step, cfg.to_dict(), best=best)
                run.write_best(best)
            acc = aggregate(records, ["tag"]).set_index("tag").accuracy
            log.info(f"epoch {step / per_epoch:5.1f}  val seen/interp/extrap  "
                     + "/".join(f"{acc.get(t, math.nan):.3f}" for t in TAGS)
                     + f"  best {best['metric']:.3f} @ step {best['step']}  {pace(step)}")
        if step % per_epoch == 0 or step == total:
            utils.save_checkpoint(run.checkpoint("last"), model, optim, step, cfg.to_dict(), best=best)
    log.info(f"done: {run.path}")
    return run


@torch.no_grad()
def evaluate_linear(model: Classifier, probe: Probe, split: str, step: int) -> pd.DataFrame:
    """One record per eval state and true class, in the columns of ebm/eval.py; nothing is inferred."""
    kinds = [k.name for k in probe.renderer.kinds]
    G, C = len(probe.states), int(probe.images.y.max()) + 1
    n, correct = torch.zeros(G * C, dtype=torch.float64), torch.zeros(G * C, dtype=torch.float64)
    for v in probe:
        key = (v.state * C + v.y).cpu()
        n.index_add_(0, key, torch.ones(len(key), dtype=torch.float64))
        correct.index_add_(0, key, (model(v.x).argmax(1) == v.y).cpu().double())     # MPS has no float64
    rows_of = torch.arange(G).repeat_interleave(C)
    frame = pd.DataFrame({"split": split, "step": step,
                          **{k: probe.grid[rows_of, i].numpy() for i, k in enumerate(kinds)},
                          "tag": [TAGS[t] for t in probe.tags.cpu()[rows_of].tolist()],
                          "cls": torch.arange(C).repeat(G).numpy(), "readout": READOUT, "mirrored": 0,
                          "n": n.numpy(), "correct": correct.numpy(), "steps": math.nan, "capped": 0.0,
                          **{f"err_{k}": math.nan for k in kinds}, "n_rel": 0.0,
                          **{f"rel_{k}": math.nan for k in kinds}})
    return frame[frame.n > 0].reset_index(drop=True)
