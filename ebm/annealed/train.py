"""Train the annealed model: optimize, checkpoint, resume, evaluate once at the end.

Batches are a function of (seed, step), so a run resumes from last.pt with the
step, the weights and the optimizer state. Nothing is selected: the final
model is the model. The run folder is the one of ebm/results/runs.py, with
eval_val.csv holding the records of the final model.
"""
from __future__ import annotations

import logging
import math

import torch

from .. import utils
from ..config import Config, resumable
from ..data.sources import image_channels, load_images, stratified_sample
from ..data.transforms import warn_uncropped
from ..results.runs import Run
from .energy import Net, levels, network
from .eval import evaluate, summary
from .losses import total, training_losses
from .warp import Uprights, Warp


def build(cfg: Config, device: torch.device) -> tuple[Net, Warp, torch.Tensor]:
    a = cfg.annealed
    if a.pose not in ("given", "withheld"):
        raise ValueError(f"annealed.pose must be given or withheld, got {a.pose!r}")
    if a.labels not in ("all", "inside"):
        raise ValueError(f"annealed.labels must be all or inside, got {a.labels!r}")
    if a.pick not in ("last", "sum"):
        raise ValueError(f"annealed.pick must be last or sum, got {a.pick!r}")
    if a.hard and not a.contrast:
        raise ValueError("annealed.hard needs annealed.contrast > 0")
    if a.hard > a.batch:
        raise ValueError(f"annealed.hard {a.hard} exceeds the batch of {a.batch}")
    net = network(a, a.levels, 10, image_channels(cfg.data.dataset), cfg.data.canvas)
    return net.to(device), Warp(a, cfg.data, device), levels(a, device)


def probe_images(cfg: Config, split: str, device: torch.device) -> Uprights:
    """`annealed.eval_images` images of a split, balanced over classes; the same for every run."""
    images = load_images(cfg.data, split, device)
    if cfg.annealed.eval_images < len(images):
        keep = stratified_sample(images.y.cpu(), cfg.annealed.eval_images, utils.generator(cfg.data.split_seed, 3)).to(device)
        images.x, images.y = images.x[keep], images.y[keep]
    return Uprights(images, cfg.data.smooth, cfg.data.crop)


_resumable = resumable


def train(cfg: Config, device: torch.device, log: logging.Logger) -> Run:
    a, run = cfg.annealed, Run(cfg.run_dir)
    net, warp, sigma = build(cfg, device)                                     # the network first: its start depends on the seed alone
    warn_uncropped(cfg.data.crop, log)
    images = Uprights(load_images(cfg.data, "train", device), cfg.data.smooth, cfg.data.crop)
    optim = torch.optim.Adam(net.parameters(), a.lr)

    step = 0
    if run.checkpoint("last").exists():
        if _resumable(run.read_config()) != _resumable(cfg.to_dict()):
            raise ValueError(f"{run.path} holds a run with a different config; use another name or seed")
        step = utils.load_checkpoint(run.checkpoint("last"), net, optim)["step"]
        run.truncate(step)
        log.info(f"resuming {run.path} at step {step} of {a.steps}")
    run.write_config(cfg.to_dict())

    pace = utils.Pace(step, a.steps)
    sums, counts = torch.zeros(a.levels, device=device), torch.zeros(a.levels, device=device)
    while step < a.steps:
        rate = a.lr * min(1.0, (step + 1) / max(1, a.lr_ramp))
        if a.decay:
            rate *= 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for group in optim.param_groups:
            group["lr"] = rate
        out = training_losses(net, warp, images, a, sigma, cfg.seed, step)
        optim.zero_grad(set_to_none=True)
        total(out, a).backward()
        optim.step()
        step += 1
        sums, counts = sums + out["per_level"], counts + out["count"]

        if step % a.log_every == 0 or step == a.steps:
            record = {"step": step, "slope": sums.sum().item() / counts.sum().item(),
                      **{k: out[k].item() for k in ("classify", "contrast", "hard", "hard_share") if k in out},
                      "inside": out["inside"].item(), "labelled": out["labelled"].item(),
                      "per_level": (sums / counts.clamp(min=1)).tolist()}
            run.log_metrics(record)
            log.info(f"step {step:6d}  " + "  ".join(f"{k} {v:.4f}" for k, v in record.items() if k not in ("step", "per_level"))
                     + "  per level " + " ".join(f"{v:.3f}" for v in record["per_level"]) + f"  {pace(step)}")
            sums, counts = torch.zeros_like(sums), torch.zeros_like(counts)
        if step % a.checkpoint_every == 0 or step == a.steps:
            utils.save_checkpoint(run.checkpoint("last"), net, optim, step, cfg.to_dict())

    net.eval()
    records = evaluate(net, warp, probe_images(cfg, "val", device), a, sigma, "val", step)
    run.write_eval("val", records)
    log.info("validation, inside / outside the training spans:\n" + show(summary(records)))
    log.info(f"done: {run.path}")
    return run


def show(table) -> str:
    cols = ["accuracy", "first_look", "close", "left_deg"]
    lines = [f"{'':10s}" + "".join(f"{c:>16s}" for c in cols)]
    for _, r in table.iterrows():
        cell = lambda c: (f"{r[c + '_inside']:9.1f}/{r[c + '_outside']:<6.1f}" if c == "left_deg"
                          else f"{100 * r[c + '_inside']:9.1f}/{100 * r[c + '_outside']:<6.1f}")
        lines.append(f"{r['kind']:10s}" + "".join(cell(c) for c in cols))
    return "\n".join(lines)
