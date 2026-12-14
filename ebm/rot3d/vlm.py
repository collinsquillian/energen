"""A vision-language model on the test of the 3D runs: the same held-out objects, the same views.

Nothing is trained. Every view of the test (eval.test_views: one of every held-out object per tilt
and direction) is sent as a picture with one question, and the answer is held to one of the class
names. With `vlm.examples` the same labelled upright views of a few training objects of every class
come before it in every request: the labels a trained run has near upright, and none at a tilt. Requests go through Anthropic's batch interface, at most `vlm.batch` views a batch and fewer
when they would pass the size a batch may have. The run folder:

    answers.jsonl    one line per answered view, written as the batches come back
    batches.json     batches sent and not yet read; a second start reads them instead of asking again
    eval_val.csv     one record per tilt and direction, as a trained run writes for held-out objects
    result.json      the same with the shares by class, what was answered for what, and the tokens used

With `vlm.views` only that many views are asked, drawn at random over all views of the test; the
records then hold those. A view whose request failed has no line in answers.jsonl and is asked again by the next start. An
answer the model did not give (cut off, declined) is kept and counts as wrong.

With zoom or shift spans in the `rot3d` section (the *_sim3d_* configs) the views and records are those of the
Sim(3) test instead (sim3_eval.sim3_test_views: one record per operator and value, not per tilt and direction).
"""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import time

import pandas as pd
import torch
from PIL import Image

from ..config import Config, resumable
from ..results.runs import Run
from .eval import show, summary, test_objects, test_views
from .sim3_eval import SIM3_JOINT_OOD, SIM3_SHIFTS, SIM3_TILTS, SIM3_ZOOMS, is_sim3_config, show_sim3, sim3_test_views, summary_sim3
from .views import DIRECTIONS, TILTS, Shapes, usual


BATCH_BYTES = 200 * 2 ** 20       # the service takes 256 MB a batch; a batch is sent before it holds this much


def png(view: torch.Tensor, upscale: int = 1) -> str:
    """[H, W] in [0, 1] -> a grey PNG in base64, every pixel repeated `upscale` times a side."""
    if upscale > 1:
        view = view.repeat_interleave(upscale, 0).repeat_interleave(upscale, 1)
    buf = io.BytesIO()
    Image.fromarray((view.clamp(0, 1) * 255).round().byte().cpu().numpy(), "L").save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def shown(picture: str) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": picture}}


def examples(shapes: Shapes, names: list[str], cfg: Config) -> list[dict]:
    """The labelled examples every request starts with: `vlm.examples` training objects of every class, standing
    upright at a random heading, the name before the picture; one of every class, then the next of every class."""
    v = cfg.vlm
    if not v.examples:
        return []
    g = torch.Generator().manual_seed(cfg.seed)
    fit = shapes.fit.cpu()
    labels = shapes.y.cpu()[fit]
    picks = []                                                # [classes, examples] objects
    for c in range(len(names)):
        mine = fit[labels == c]
        if len(mine) < v.examples:
            raise ValueError(f"{v.examples} examples of a class asked for, {len(mine)} training objects of {names[c]}")
        picks.append(mine[torch.randperm(len(mine), generator=g)[:v.examples]])
    objects = torch.stack(picks, 1).flatten().to(shapes.device)          # class 0, 1, ..., then the second of each
    heading = 2 * math.pi * torch.rand(len(objects), generator=g).to(shapes.device)
    pictures = shapes.view(objects, usual(heading), base_scale=cfg.rot3d.base_scale)
    content = [{"type": "text", "text": v.examples_prompt.format(n=len(objects))}]
    for i, o in enumerate(objects.tolist()):
        content += [{"type": "text", "text": f"{names[int(shapes.y[o])]}:"}, shown(png(pictures[i, 0], v.upscale))]
    return content


def request(key: str, picture: str, names: list[str], cfg: Config, before: list[dict] = ()) -> dict:
    """One view as a request of a batch: the examples if any, the picture, the question, and the answer held to a class name."""
    v = cfg.vlm
    schema = {"type": "object", "properties": {"object": {"type": "string", "enum": names}}, "required": ["object"], "additionalProperties": False}
    content = [*before, shown(picture), {"type": "text", "text": v.prompt.format(classes=", ".join(names))}]
    return {"custom_id": key, "params": {"model": v.model, "max_tokens": v.max_tokens, "messages": [{"role": "user", "content": content}],
                                         "output_config": {"effort": v.effort, "format": {"type": "json_schema", "schema": schema}}}}


def answer(message, names: list[str]) -> int | None:
    """The class a reply names, or None if it names none (cut off, declined, not one of the names)."""
    if message.stop_reason != "end_turn":
        return None
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        return names.index(json.loads(text)["object"])
    except (ValueError, KeyError, TypeError):
        return None


def ask(cfg: Config, device: torch.device, log: logging.Logger, client=None) -> Run | None:
    """Ask for every view not answered yet, wait for the batches, write the records. None if views are left."""
    a, v, run = cfg.rot3d, cfg.vlm, Run(cfg.run_dir)
    if run.config_path.exists() and resumable(run.read_config()) != resumable(cfg.to_dict()):
        raise ValueError(f"{run.path} holds a run with a different config; use another name or seed")
    shapes = Shapes.load(cfg, device)
    _, objects = test_objects(shapes, a)
    names = [c.replace("_", " ") for c in shapes.classes]
    labels = shapes.y[objects].tolist()
    N = len(objects)
    run.write_config(cfg.to_dict())
    answers_path, waiting_path = run.path / "answers.jsonl", run.path / "batches.json"
    answers = {}
    if answers_path.exists():
        answers = {r["id"]: r for r in map(json.loads, answers_path.read_text().splitlines())}
    waiting = json.loads(waiting_path.read_text()) if waiting_path.exists() else []        # [{"batch": id, "ids": [...]}]
    sent = {key for w in waiting for key in w["ids"]}
    before = examples(shapes, names, cfg)
    use_sim3 = is_sim3_config(a)
    # The views asked: all of the test, or the first `views` of a random order of them (view r * N + i: record r, object i).
    n_conds = (len(SIM3_TILTS) + len(SIM3_ZOOMS) + len(SIM3_SHIFTS) + len(SIM3_JOINT_OOD)) if use_sim3 else (len(TILTS) * len(DIRECTIONS))
    total = n_conds * N
    picked = None if not v.views or v.views >= total else set(torch.randperm(total, generator=torch.Generator().manual_seed(cfg.seed))[:v.views].tolist())
    log.info(f"{v.model} on {N} held-out objects, views of {a.canvas * v.upscale} pixels ({'Sim(3)' if use_sim3 else 'SO(3)'}), {v.examples} labelled upright examples of every class, "
             f"{total if picked is None else len(picked)} of {total} views: {len(answers)} views answered, {len(sent)} waiting in batches")

    if client is None:
        import anthropic                                      # only this command talks to the outside
        client = anthropic.Anthropic()

    def send(requests: list[dict]) -> None:
        batch = client.messages.batches.create(requests=requests)
        waiting.append({"batch": batch.id, "ids": [r["custom_id"] for r in requests]})
        waiting_path.write_text(json.dumps(waiting))
        log.info(f"batch {batch.id}: {len(requests)} views sent")

    # 1. What has no answer and waits in no batch is asked. A view is known by its record and its place in the test.
    place, views, chunk, size = {}, [], [], 0                 # key -> metadata + object index; the keys asked
    if use_sim3:
        for r, (op, value, inside, T, heading, zeta, shift) in enumerate(sim3_test_views(shapes, objects, a, seed=0)):
            keys = [f"r{r:02d}_o{i:04d}" for i in range(N)]
            place.update({key: (op, value, inside, i) for i, key in enumerate(keys)})
            mine = [i for i in range(N) if picked is None or r * N + i in picked]
            views += [keys[i] for i in mine]
            todo = [i for i in mine if keys[i] not in answers and keys[i] not in sent]
            if not todo:
                continue
            pictures = shapes.view(objects, T @ usual(heading), zoom=zeta, shift=shift, base_scale=a.base_scale)
            for i in todo:
                one = request(keys[i], png(pictures[i, 0], v.upscale), names, cfg, before)
                weight = len(json.dumps(one))
                if chunk and (len(chunk) == v.batch or size + weight > BATCH_BYTES):
                    send(chunk)
                    chunk, size = [], 0
                chunk.append(one)
                size += weight
    else:
        for r, (degrees, direction, T, heading) in enumerate(test_views(shapes, objects)):
            keys = [f"r{r:02d}_o{i:04d}" for i in range(N)]
            place.update({key: (degrees, direction, i) for i, key in enumerate(keys)})
            mine = [i for i in range(N) if picked is None or r * N + i in picked]
            views += [keys[i] for i in mine]
            todo = [i for i in mine if keys[i] not in answers and keys[i] not in sent]
            if not todo:
                continue
            pictures = shapes.view(objects, T @ usual(heading))
            for i in todo:
                one = request(keys[i], png(pictures[i, 0], v.upscale), names, cfg, before)
                weight = len(json.dumps(one))
                if chunk and (len(chunk) == v.batch or size + weight > BATCH_BYTES):
                    send(chunk)
                    chunk, size = [], 0
                chunk.append(one)
                size += weight
    if chunk:
        send(chunk)

    # 2. Wait for the batches and keep what comes back.
    while waiting:
        for w in list(waiting):
            if client.messages.batches.retrieve(w["batch"]).processing_status != "ended":
                continue
            got, failed = [], 0
            for result in client.messages.batches.results(w["batch"]):
                if result.result.type != "succeeded":         # errored, canceled or expired: asked again by the next start
                    failed += 1
                    continue
                message = result.result.message
                if use_sim3:
                    op, value, inside, i = place[result.custom_id]
                    got.append({"id": result.custom_id, "op": op, "value": value, "inside": inside, "tilt": value if op == "tilt" else 0.0,
                                "object": int(objects[i]), "label": labels[i], "answer": answer(message, names), "stop": message.stop_reason,
                                "input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens})
                else:
                    degrees, direction, i = place[result.custom_id]
                    got.append({"id": result.custom_id, "tilt": degrees, "direction": direction, "object": int(objects[i]), "label": labels[i],
                                "answer": answer(message, names), "stop": message.stop_reason,
                                "input_tokens": message.usage.input_tokens, "output_tokens": message.usage.output_tokens})
            with open(answers_path, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in got)
            answers.update({r["id"]: r for r in got})
            waiting.remove(w)
            waiting_path.write_text(json.dumps(waiting))
            log.info(f"batch {w['batch']}: {len(got)} answers" + (f", {failed} requests failed" if failed else "") + f"; {sum(key in answers for key in views)} of {len(views)} views answered")
        if waiting:
            time.sleep(v.poll)

    missing = len(views) - sum(key in answers for key in views)
    if missing:
        log.info(f"{missing} views have no answer (their requests failed): start the command again to ask for them")
        return None

    # 3. The records of a trained run's test, for held-out objects.
    limit = a.label_tilt if a.split_tilt is None else a.split_tilt
    table = pd.DataFrame([answers[key] for key in views])
    table["right"] = table.answer == table.label              # no answer is a wrong answer
    rows = []
    if use_sim3:
        for (op, value, inside), mine in table.groupby(["op", "value", "inside"], sort=False):
            per_class = [None if pd.isna(x) else x for x in mine.groupby("label").right.mean().reindex(range(len(names)))]
            rows.append({"op": op, "value": float(value), "inside": bool(inside), "tilt": float(value) if op == "tilt" else 0.0,
                         "n": len(mine), "accuracy": mine.right.mean(), "answered": mine.answer.notna().mean(),
                         "by_class": {"accuracy": per_class}})
        records = pd.DataFrame([{"step": 0, "objects": "unseen", "weights": "final", "model": "vlm",
                                 **{k: x for k, x in row.items() if k != "by_class"}} for row in rows])
        beyond = table[~table.inside]
        sum_dict = summary_sim3(rows)
    else:
        for (degrees, direction), mine in table.groupby(["tilt", "direction"], sort=False):
            per_class = [None if pd.isna(x) else x for x in mine.groupby("label").right.mean().reindex(range(len(names)))]   # None: no view of the class
            rows.append({"tilt": degrees, "direction": direction, "n": len(mine), "accuracy": mine.right.mean(),
                         "answered": mine.answer.notna().mean(), "by_class": {"accuracy": per_class}})
        records = pd.DataFrame([{"step": 0, "objects": "unseen", "weights": "final", "model": "vlm", "inside": row["tilt"] <= limit,
                                 **{k: x for k, x in row.items() if k != "by_class"}} for row in rows])
        beyond = table[table.tilt > limit]
        sum_dict = summary(rows, limit)
    run.write_eval("val", records)
    said = beyond.answer.map(lambda x: "none" if pd.isna(x) else names[int(x)])
    result = {"name": cfg.name, "seed": cfg.seed, "model": v.model, "views": len(table),
              "unseen": {"summary": sum_dict, "rows": rows},
              "answered": table.answer.notna().mean(), "stops": table.stop.value_counts().to_dict(),
              # rows: the class shown, columns: what was answered; views beyond the label limit
              "confusion_beyond": pd.crosstab(beyond.label.map(lambda x: names[x]), said).to_dict("index"),
              "input_tokens": int(table.input_tokens.sum()), "output_tokens": int(table.output_tokens.sum())}
    (run.path / "result.json").write_text(json.dumps(result, indent=1))
    log.info((f"unseen objects, Sim(3) inside / outside:  {show_sim3(sum_dict)}" if use_sim3
              else f"unseen objects, tilt up to {limit:.0f} / beyond:  {show(sum_dict)}")
             + f"  answered {100 * result['answered']:.1f}%")
    log.info(f"tokens: {result['input_tokens']} in, {result['output_tokens']} out")
    log.info(f"done: {run.path}")
    return run
