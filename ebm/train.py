"""The training loop: optimize the objective, validate, checkpoint, resume.

Batches are a function of (seed, step), so a run resumes from its last
checkpoint with nothing but the step, the weights and the optimizer state.
last.pt is written at the end of every epoch, validated or not.
best.pt is the checkpoint with the highest in-range validation accuracy; the
accuracy at out-of-range states is logged and never selected on. With
`train.select_on: last` nothing is selected and best.pt is the final model, so
that a model trained without labels is not chosen with them. The test split
is not touched here.
"""
from __future__ import annotations

import logging

import torch

from . import utils
from .config import Config, resumable
from .data import build_data, warn_uncropped
from .eval import evaluate
from .model import References, build_model, compute_losses, exemplars, prototypes
from .results.runs import READOUTS, Run, aggregate, in_range_accuracy


_resumable = resumable


def references(cfg: Config, model, data) -> References:
    """What views are compared with at test time: the trained prototypes, or labelled upright training images."""
    if cfg.model.readout.references == "prototypes":
        return prototypes(model)
    was_training = model.training
    model.eval()
    refs = exemplars(model, data.train.images, data.train.renderer, cfg.model.readout.exemplars, cfg.data.split_seed)
    model.train(was_training)
    return refs


def train(cfg: Config, device: torch.device, log: logging.Logger) -> Run:
    if cfg.train.select_on not in READOUTS + ("last",):
        raise ValueError(f"train.select_on must be one of {READOUTS + ('last',)}, got {cfg.train.select_on!r}")
    run = Run(cfg.run_dir)
    warn_uncropped(cfg.data.crop, log)
    data = build_data(cfg, device)
    model = build_model(cfg, int(data.train.images.y.max()) + 1).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    per_epoch = data.train.steps_per_epoch
    total = cfg.train.epochs * per_epoch

    step, best = 0, None
    if run.checkpoint("last").exists():
        if _resumable(run.read_config()) != _resumable(cfg.to_dict()):
            raise ValueError(f"{run.path} holds a run with a different config; use another name or seed")
        ckpt = utils.load_checkpoint(run.checkpoint("last"), model, optim)
        step, best = ckpt["step"], ckpt["best"]
        run.truncate(step)
        log.info(f"resuming {run.path} at step {step} of {total}")
    run.write_config(cfg.to_dict())

    pace = utils.Pace(step, total)
    while step < total:
        if cfg.train.lr_ramp:
            for group in optim.param_groups:
                group["lr"] = cfg.train.lr * min(1.0, (step + 1) / cfg.train.lr_ramp)
        losses = compute_losses(model, data.train.batch(step), cfg.loss)
        optim.zero_grad(set_to_none=True)
        losses.total(cfg.loss).backward()
        optim.step()
        step += 1

        if step % cfg.train.log_every == 0 or step == total:
            run.log_metrics({"step": step, "epoch": step / per_epoch, **losses.floats(),
                             "total": losses.total(cfg.loss).item(), "beta": model.beta.item(),
                             "proto_norm": model.prototypes.detach().norm(dim=1).mean().item()})

        if step % (cfg.train.eval_every * per_epoch) == 0 or step == total:
            model.eval()
            records = evaluate(model, data.probes["val"], cfg.model.descent, "val", step, references(cfg, model, data))
            model.train()
            run.append_eval("val", records)
            last = cfg.train.select_on == "last"
            metric = in_range_accuracy(records, "descent" if last else cfg.train.select_on)
            if best is None or last or metric > best["metric"]:
                best = {"step": step, "metric": metric, "select_on": cfg.train.select_on}
                utils.save_checkpoint(run.checkpoint("best"), model, optim, step, cfg.to_dict(), best=best)
                run.write_best(best)

            acc = aggregate(records, ["readout", "tag"]).set_index(["readout", "tag"]).accuracy
            shown = "  ".join(f"{r} " + "/".join(f"{acc.get((r, t), float('nan')):.3f}"
                                                 for t in ("seen", "interp", "extrap")) for r in READOUTS)
            log.info(f"epoch {step / per_epoch:5.1f}  total {losses.total(cfg.loss).item():8.3f}  "
                     f"val seen/interp/extrap  {shown}  best {best['metric']:.3f} @ step {best['step']}  "
                     f"{pace(step)}")
        if step % per_epoch == 0 or step == total:              # every epoch, validated or not: a killed job resumes here
            utils.save_checkpoint(run.checkpoint("last"), model, optim, step, cfg.to_dict(), best=best)
    log.info(f"done: {run.path}")
    return run
