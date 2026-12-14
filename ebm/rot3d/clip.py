"""CLIP on the test of the 3D runs: the same held-out objects, the same views.

CLIP is a pretrained pair of encoders, one for pictures and one for text, trained on pictures with
their captions so that the two land close together. It is never trained here.
Two readings of a class from its picture features:

    zero-shot (clip.probe: 0)   the class whose texts (clip.prompts) lie nearest to the picture
    linear probe (clip.probe)   a linear layer on the frozen features, fit on that many labelled views
                                of every training object, tilted by at most rot3d.label_tilt: the labels
                                a trained run has, and none at a larger tilt. How strongly its weights are
                                held small is chosen on a fifth of the training objects left out of a first fit.

The run folder holds what a vlm run holds: answers.jsonl (one line per view of the test), eval_val.csv,
result.json. Everything is computed in a few minutes, so a second start computes it again. With zoom or
shift spans in the `rot3d` section (the clip_*_sim3d_* configs) the test is the Sim(3) one of sim3_eval.py, and the
probe's views are drawn within those spans too.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import warnings

import pandas as pd
import torch
import torch.nn.functional as F

from ..config import ClipConfig, Config, resumable
from ..results.runs import Run
from .eval import show, summary, test_objects, test_views
from .sim3_eval import is_sim3_config, show_sim3, sim3_test_views, summary_sim3
from .sim3_losses import draw_sim3_pose
from .views import Shapes, draw, tilt, usual


class Clip:
    """The two encoders. Features have unit length."""

    def __init__(self, c: ClipConfig, device: torch.device, cache_dir: str | Path | None = None):
        import open_clip                                      # only this family needs it; the weights are downloaded once

        pretrained_src = c.pretrained
        if cache_dir is not None and c.pretrained == "openai":
            direct = Path(cache_dir) / f"{c.arch}_openai.safetensors"
            if direct.is_file():
                pretrained_src = str(direct)

        kwargs = {"cache_dir": str(cache_dir)} if (cache_dir is not None and pretrained_src == c.pretrained) else {}
        with warnings.catch_warnings():                       # weights of another activation than the model's load, and read worse
            warnings.filterwarnings("error", message="QuickGELU mismatch")
            try:
                self.model = open_clip.create_model_and_transforms(c.arch, pretrained=pretrained_src, device=device, **kwargs)[0].eval()
            except Exception:
                if cache_dir is None:
                    raise
                prev = os.environ.get("HF_HUB_OFFLINE")
                os.environ["HF_HUB_OFFLINE"] = "1"
                try:
                    self.model = open_clip.create_model_and_transforms(c.arch, pretrained=pretrained_src, device=device, **kwargs)[0].eval()
                finally:
                    if prev is None:
                        os.environ.pop("HF_HUB_OFFLINE", None)
                    else:
                        os.environ["HF_HUB_OFFLINE"] = prev
        self.tokenizer, self.device = open_clip.get_tokenizer(c.arch), device
        size, visual = self.model.visual.image_size, self.model.visual
        self.size = tuple(size) if isinstance(size, (tuple, list)) else (size, size)
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (visual.image_mean, visual.image_std))

    @torch.no_grad()
    def image(self, view: torch.Tensor) -> torch.Tensor:
        """[B, 1, H, W] in [0, 1] -> [B, D]: grey to three channels, to the encoder's size, its mean and spread."""
        x = F.interpolate(view.expand(-1, 3, -1, -1), size=self.size, mode="bicubic", align_corners=False).clamp(0, 1)
        return F.normalize(self.model.encode_image((x - self.mean) / self.std).float(), dim=-1)

    @torch.no_grad()
    def text(self, texts: list[str]) -> torch.Tensor:
        return F.normalize(self.model.encode_text(self.tokenizer(texts).to(self.device)).float(), dim=-1)


def features(
    model,
    shapes: Shapes,
    objects: torch.Tensor,
    R: torch.Tensor,
    batch: int,
    zoom: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    base_scale: float = 1.0,
) -> torch.Tensor:
    """The picture features of the views of `objects` under the rotations R (and optional Sim(3) zoom/shift), on the CPU."""
    chunks = []
    for i in range(0, len(objects), batch):
        z_i = zoom[i:i + batch] if zoom is not None else None
        s_i = shift[i:i + batch] if shift is not None else None
        chunks.append(model.image(shapes.view(objects[i:i + batch], R[i:i + batch], zoom=z_i, shift=s_i, base_scale=base_scale)).cpu())
    return torch.cat(chunks)


def fit_probe(x: torch.Tensor, y: torch.Tensor, classes: int, steps: int, decay: float) -> torch.nn.Linear:
    """A linear layer from features to classes: cross-entropy on all of x at once plus `decay` times its squared weights."""
    head = torch.nn.Linear(x.shape[1], classes)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optim = torch.optim.LBFGS(head.parameters(), max_iter=steps, line_search_fn="strong_wolfe")

    def loss():
        optim.zero_grad()
        out = F.cross_entropy(head(x), y) + decay * head.weight.pow(2).sum()
        out.backward()
        return out

    optim.step(loss)
    return head


def run(cfg: Config, device: torch.device, log: logging.Logger, model=None) -> Run:
    """Read the class of every view of the test from CLIP's features and write the records of a trained run's test."""
    a, c, out = cfg.rot3d, cfg.clip, Run(cfg.run_dir)
    if out.config_path.exists() and resumable(out.read_config()) != resumable(cfg.to_dict()):
        raise ValueError(f"{out.path} holds a run with a different config; use another name or seed")
    shapes = Shapes.load(cfg, device)
    _, objects = test_objects(shapes, a)
    names = [n.replace("_", " ") for n in shapes.classes]
    labels = shapes.y[objects].cpu()
    N = len(objects)
    out.write_config(cfg.to_dict())
    clip_cache = Path(cfg.data.root) / "clip"
    model = model or Clip(c, device, cache_dir=clip_cache if clip_cache.exists() else None)
    use_sim3 = is_sim3_config(a)
    log.info(f"{c.arch} ({c.pretrained}) on {N} held-out objects, views of {a.canvas} pixels ({'Sim(3)' if use_sim3 else 'SO(3)'}): "
             + (f"a linear layer on {c.probe} labelled views of every training object" if c.probe else "zero-shot"))

    if c.probe:                                               # labelled views of the training objects, as a trained run draws them
        g = torch.Generator().manual_seed(cfg.seed)
        fit = shapes.fit.repeat(c.probe)
        if use_sim3:
            heading, T_fit, zeta_fit, shift_fit = draw_sim3_pose(len(fit), g, math.radians(a.label_tilt), a.zoom_span, a.shift_span, device)
            x = features(model, shapes, fit, T_fit @ usual(heading), c.batch, zoom=zeta_fit, shift=shift_fit, base_scale=a.base_scale)
        else:
            heading, angle, direction = draw(len(fit), g, math.radians(a.label_tilt), device)
            x = features(model, shapes, fit, tilt(angle, direction) @ usual(heading), c.batch)
        y = shapes.y[fit].cpu()
        share = lambda head, x, y: 100 * (head(x).argmax(1) == y).float().mean().item()
        decay = c.probe_decay[0]
        if len(c.probe_decay) > 1:                            # chosen on training objects left out of a first fit
            left = torch.randperm(len(shapes.fit), generator=g)[:len(shapes.fit) // 5]
            out_of_fit = torch.zeros(len(shapes.fit), dtype=torch.bool).index_fill(0, left, True).repeat(c.probe)
            scores = {d: share(fit_probe(x[~out_of_fit], y[~out_of_fit], len(names), c.probe_steps, d), x[out_of_fit], y[out_of_fit]) for d in c.probe_decay}
            decay = max(scores, key=scores.get)
            log.info("weight on the squared weights, % right on training objects left out: " + ", ".join(f"{d:g}: {s:.1f}" for d, s in scores.items()))
        head = fit_probe(x, y, len(names), c.probe_steps, decay)
        log.info(f"linear layer fit on {len(x)} views with {decay:g}: {share(head, x, y):.1f}% of them right")
        read = lambda f: head(f).argmax(1)
    else:                                                     # a class is where its texts are
        place = F.normalize(torch.stack([model.text([p.format(name=n) for p in c.prompts]).mean(0) for n in names]), dim=-1).cpu()
        read = lambda f: (f @ place.T).argmax(1)

    rows, answers = [], []
    with torch.no_grad():
        if use_sim3:
            for r, (op, value, inside, T, heading, zeta, shift) in enumerate(sim3_test_views(shapes, objects, a, seed=0)):
                said = read(features(model, shapes, objects, T @ usual(heading), c.batch, zoom=zeta, shift=shift, base_scale=a.base_scale))
                right = said == labels
                per_class = [right[labels == k].float().mean().item() if (labels == k).any() else None for k in range(len(names))]
                rows.append({"op": op, "value": value, "inside": inside, "tilt": value if op == "tilt" else 0.0,
                             "n": N, "accuracy": right.float().mean().item(), "by_class": {"accuracy": per_class}})
                answers += [{"id": f"r{r:02d}_o{i:04d}", "op": op, "value": value, "inside": inside, "object": int(objects[i]),
                             "label": int(labels[i]), "answer": int(said[i])} for i in range(N)]
        else:
            for r, (degrees, direction, T, heading) in enumerate(test_views(shapes, objects)):
                said = read(features(model, shapes, objects, T @ usual(heading), c.batch))
                right = said == labels
                per_class = [right[labels == k].float().mean().item() if (labels == k).any() else None for k in range(len(names))]
                rows.append({"tilt": degrees, "direction": direction, "n": N, "accuracy": right.float().mean().item(), "by_class": {"accuracy": per_class}})
                answers += [{"id": f"r{r:02d}_o{i:04d}", "tilt": degrees, "direction": direction, "object": int(objects[i]), "label": int(labels[i]),
                             "answer": int(said[i])} for i in range(N)]
    (out.path / "answers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in answers))

    limit = a.label_tilt if a.split_tilt is None else a.split_tilt
    out.write_eval("val", pd.DataFrame([{"step": 0, "objects": "unseen", "weights": "final", "model": "clip",
                                         "inside": row["inside"] if use_sim3 else (row["tilt"] <= limit),
                                         **{k: x for k, x in row.items() if k != "by_class"}} for row in rows]))
    table = pd.DataFrame(answers)
    beyond = table[~table["inside"]] if use_sim3 else table[table.tilt > limit]
    sum_dict = summary_sim3(rows) if use_sim3 else summary(rows, limit)
    result = {"name": cfg.name, "seed": cfg.seed, "model": f"{c.arch} {c.pretrained}", "views": len(table),
              "unseen": {"summary": sum_dict, "rows": rows},
              # rows: the class shown, columns: what was read; views beyond the label limit
              "confusion_beyond": pd.crosstab(beyond.label.map(lambda k: names[k]), beyond.answer.map(lambda k: names[k])).to_dict("index")}
    (out.path / "result.json").write_text(json.dumps(result, indent=1))
    log.info((f"unseen objects, Sim(3) inside / outside:  {show_sim3(sum_dict)}" if use_sim3
              else f"unseen objects, tilt up to {limit:.0f} / beyond:  {show(sum_dict)}"))
    log.info(f"done: {out.path}")
    return out
