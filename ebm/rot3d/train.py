"""Train any model of the family (latent, vol, sim3, flat): optimize, checkpoint, resume, evaluate once at the end.

Batches are a function of (seed, step), so a run resumes from last.pt with the step, the weights,
the averaged weights and the optimizer state. Nothing is selected: the final model is the model,
and with `ema` that is the average of the weights. The run folder is the one of ebm/results/runs.py:

    eval_val.csv     one record per tilt and direction (Sim(3) runs: per operator and value), for objects
                     seen in training and held out (and for the raw weights on held-out objects, if the
                     weights are averaged)
    metrics.jsonl    the losses every `log_every` steps and, with `eval_every`, the summary of the test on
                     held-out objects along the way (val_*), to see whether a run has converged
    result.json      the same with the shares by class, the summaries, and where the descent ends
    poses.html       the standard look at a latent or vol run (poses.py), with poses_fragment.html and clips/
"""
from __future__ import annotations

import copy
import json
import logging
import math

import pandas as pd
import torch

from .. import utils
from ..config import Config, resumable
from ..results.runs import Run
from . import poses
from .eval import evaluate, show, summary, test_objects
from .losses import total, training_losses
from .model import build, levels
from .views import Shapes


def train(cfg: Config, device: torch.device, log: logging.Logger) -> Run:
    a, run = cfg.rot3d, Run(cfg.run_dir)
    shapes = Shapes.load(cfg, device)
    sigma = levels(a, device)
    model = build(len(shapes.classes), a).to(device)                          # its start depends on the seed alone
    optim = torch.optim.Adam(model.parameters(), a.lr)
    average = copy.deepcopy(model) if a.ema else None

    step = 0
    if run.checkpoint("last").exists():
        if resumable(run.read_config()) != resumable(cfg.to_dict()):
            raise ValueError(f"{run.path} holds a run with a different config; use another name or seed")
        state = utils.load_checkpoint(run.checkpoint("last"), model, optim)
        step = state["step"]
        if average is not None:
            average.load_state_dict(state["average"])
        run.truncate(step)
        log.info(f"resuming {run.path} at step {step} of {a.steps}")
    run.write_config(cfg.to_dict())
    log.info(f"{len(shapes.fit)} objects to fit, {len(shapes.val)} held out, {len(shapes.classes)} classes, "
             f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, views of {a.canvas} pixels")

    limit = a.label_tilt if a.split_tilt is None else a.split_tilt
    pace = utils.Pace(step, a.steps)
    while step < a.steps:
        rate = a.lr * min(1.0, (step + 1) / max(1, a.lr_ramp)) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for group in optim.param_groups:
            group["lr"] = rate
        out = training_losses(model, shapes, a, sigma, cfg.seed, step)
        optim.zero_grad(set_to_none=True)
        total(out, a).backward()
        optim.step()
        if average is not None:
            with torch.no_grad():
                decay = min(a.ema, (1 + step) / (10 + step))
                for mean, now in zip(average.parameters(), model.parameters()):
                    mean.lerp_(now, 1 - decay)
        step += 1

        if step % a.log_every == 0 or step == a.steps:
            record = {"step": step, **{k: v.item() for k, v in out.items()}}
            run.log_metrics(record)
            log.info(f"step {step:6d}  " + "  ".join(f"{k} {v:.4f}" for k, v in record.items() if k != "step") + f"  {pace(step)}")
        if a.eval_every and step % a.eval_every == 0 and step < a.steps:
            # the test of the end of training, on the held-out objects, with the weights that would be the model now
            now = summary(evaluate(average if average is not None else model, shapes, test_objects(shapes, a)[1], a, sigma), limit)
            run.log_metrics({"step": step, **{f"val_{k}": v for k, v in now.items()}})
            log.info(f"step {step:6d}  unseen objects, tilt up to {limit:.0f} / beyond:  " + show(now))
        if step % a.checkpoint_every == 0 or step == a.steps:
            utils.save_checkpoint(run.checkpoint("last"), model, optim, step, cfg.to_dict(),
                                  average=average.state_dict() if average is not None else None)

    final = average if average is not None else model
    final.eval(), model.eval()
    seen, unseen = test_objects(shapes, a)
    result, records = {"name": cfg.name, "seed": cfg.seed, "step": step}, []
    tests = [("seen", "final", final, seen), ("unseen", "final", final, unseen)] + ([("unseen", "raw", model, unseen)] if average is not None else [])
    for objects, weights, net, ids in tests:
        rows = evaluate(net, shapes, ids, a, sigma)
        key = objects if weights == "final" else f"{objects}_{weights}"
        result[key] = {"summary": summary(rows, limit), "rows": rows}
        records += [{"step": step, "objects": objects, "weights": weights, "model": a.model,
                     "inside": row.get("inside", row["tilt"] <= limit),
                     **{k: v for k, v in row.items() if k != "by_class"}} for row in rows]
        log.info(f"{key} objects, tilt up to {limit:.0f} / beyond:  " + show(result[key]["summary"]))
    run.write_eval("val", pd.DataFrame(records))
    if a.model in ("latent", "vol"):
        # The standard look at a run: where the descent of its test leaves tilted views, by class.
        # A page that fails must not cost the run: its numbers above are already written.
        try:
            result["ends"] = poses.build(cfg.name, shapes, final, a, sigma, run.path)
            log.info("where the descent ends, held-out objects beyond the label limit:  "
                     + "  ".join(f"{k} {v['share']:.1f}% (read right {v['acc']})" for k, v in result["ends"]["all"].items() if isinstance(v, dict) and "share" in v))
            log.info(f"page of the poses: {run.path / 'poses.html'}")
        except Exception:
            log.exception("the page of the poses was not made")
    (run.path / "result.json").write_text(json.dumps(result, indent=1))
    log.info(f"done: {run.path}")
    return run
