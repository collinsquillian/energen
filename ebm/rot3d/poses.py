"""The standard look at a run on this dataset: the usual poses as defined, and where the descent of its test ends.

Held-out objects, views beyond the label limit, the descent of the run's test (one blind start through every
level unless the config says otherwise: `starts`, `descend_from`; of several ends the one of lowest energy). For every view: which direction
of the object ends up where the top of a usual view points (in the object's own frame: y is its
top, z its front), and whether the class is read right there. A sample of the descents is kept
step by step, to draw their paths. Written at the end of every latent and vol run into its folder:

    poses.html           the page, to open in a browser
    poses_fragment.html  the same without the outer tags, to embed in another page (with clips/ beside it)
    clips/*.png          single descents to watch, every step side by side; both pages play them
    clips/*.gif          the same as animated pictures, to use elsewhere
    result.json, "ends"  shares and accuracy by end pose
"""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from ..config import Rot3dConfig
from ..annealed.energy import any_class
from .model import Latent, slope, starts
from .views import DIRECTIONS, TILTS, TOP, Shapes, rot, tilt, usual

KINDS = {"stand": (0, 10), "near": (10, 30), "side": (60, 120), "down": (150, 181)}     # degrees of tilt left over
HEADINGS = [0, 60, 120, 180, 240, 300]


def png(view):
    buf = io.BytesIO()
    Image.fromarray((view.clamp(0, 1) * 255).round().byte().cpu().numpy(), "L").save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def gif(frames, lines, size=128, strip=20):
    """[S, H, W] pictures of one descent and a (left, right) caption for each -> the bytes of an animated GIF, which holds on the first
    and the last, and of a PNG with the same pictures side by side, which the page plays when the pointer is on it."""
    try:
        font = ImageFont.load_default(size=11)
    except TypeError:
        font = ImageFont.load_default()
    out = []
    for i, (view, (a, b)) in enumerate(zip(frames, lines)):
        picture = Image.fromarray((view.clamp(0, 1) * 255).round().byte().cpu().numpy(), "L").resize((size, size), Image.BICUBIC)
        frame = Image.new("L", (size, size + strip), 0)
        frame.paste(picture, (0, 0))
        draw = ImageDraw.Draw(frame)
        draw.text((4, size + 3), a, fill=215, font=font)
        draw.text((size - 4 - draw.textlength(b, font=font), size + 3), b, fill=215, font=font)
        draw.rectangle((0, size + strip - 2, round(size * i / (len(frames) - 1)), size + strip), fill=150)       # how far the schedule is
        out.append(frame)
    buf = io.BytesIO()
    out[0].save(buf, "GIF", save_all=True, append_images=out[1:], loop=0, optimize=True,
                duration=[1200] + [260] * (len(out) - 2) + [2200])
    strip_of_all = Image.new("L", (size * len(out), size + strip), 0)
    for i, frame in enumerate(out):
        strip_of_all.paste(frame, (i * size, 0))
    side = io.BytesIO()
    strip_of_all.save(side, "PNG", optimize=True)
    return buf.getvalue(), side.getvalue()


def angles(pole):
    """[.., 3] directions in the object's frame -> degrees from its top, and round its vertical (0: front, 180: back)."""
    return torch.rad2deg(torch.acos(pole[..., 1].clamp(-1, 1))), torch.rad2deg(torch.atan2(pole[..., 0], pole[..., 2]))


def path(poles):
    """[S, 3] the direction on top after every step -> [[from top, round], ..], with long steps cut into arcs of 10 degrees."""
    out, last = [], None
    for p in poles:
        if last is not None:
            w = math.acos(max(-1.0, min(1.0, float(last @ p))))
            if w < math.radians(0.7):
                continue
            n = math.ceil(math.degrees(w) / 10)
            for i in range(1, n):
                q = (math.sin((1 - i / n) * w) * last + math.sin(i / n * w) * p) / math.sin(w)
                out.append(q)
        out.append(p)
        last = p
    t, f = angles(torch.stack(out))
    return [[round(a.item(), 1), round(b.item(), 1)] for a, b in zip(t, f)]


@torch.no_grad()
def build(name: str, sh: Shapes, model: Latent, a: Rot3dConfig, sigma: torch.Tensor, out_dir: str | Path,
          seed: int = 0, drawn: int = 260, traced: int = 110) -> dict:
    d, steps, out_dir = sh.device, a.descent_steps, Path(out_dir)
    fine = sh if sh.canvas >= 64 else sh.at(64, 5)      # small views are drawn finer here, for reading only
    g = torch.Generator().manual_seed(seed)
    val = sh.val
    if a.eval_objects < len(val):                       # smoke checks (--images): stratified subset keeping every class present
        per = max(1, a.eval_objects // len(sh.classes))
        val = torch.cat([val[sh.y[val] == c][:per] for c in range(len(sh.classes))])
    M, top = len(val), torch.tensor(TOP, device=d)
    Z, Y, OBJ, GIVEN, DEG = [], [], [], [], []
    for degrees in [t for t in TILTS if t > a.label_tilt]:
        for direction in DIRECTIONS.values():
            heading = 2 * math.pi * torch.rand(M, generator=g).to(d)
            T = tilt(torch.full((M,), math.radians(degrees), device=d), torch.full((M,), direction, device=d))
            R = T @ usual(heading)
            Z.append(model.prepare(sh.view(val, R))), Y.append(sh.y[val]), OBJ.append(val), GIVEN.append(R)
            DEG.append(torch.full((M,), degrees))
    Z, Y, OBJ, GIVEN, DEG = (torch.cat(x) for x in (Z, Y, OBJ, GIVEN, DEG))
    N = len(Z)

    def descend(ids, keep=False):
        """The descent of the run's test for the views `ids`: from every fixed start, the one that ends with the lowest
        energy. Its end [n, 3, 3] and, with `keep`, its hypothesis after every step as well [n, S, 3, 3] (else only the first)."""
        z, n, best = Z[ids], len(ids), None
        for start in starts(a.starts, d):
            u = start.expand(n, 3, 3)
            turns = [u]
            for j in range(a.descend_from, len(sigma)):
                k = torch.full((n,), j, device=d)
                for _ in range(steps):
                    u = rot(-sigma[j] * slope(model, z, u, k)[0]) @ u
                    if keep:
                        turns.append(u)
            energy, turns = any_class(model.energies(z, u, torch.full((n,), len(sigma) - 1, device=d))), torch.stack(turns, 1)
            if best is None:
                best = (energy, u, turns)
            else:
                lower = energy < best[0]
                best = (torch.where(lower, energy, best[0]), torch.where(lower[:, None, None], u, best[1]),
                        torch.where(lower[:, None, None, None], turns, best[2]))
        return best[1], best[2]

    on_top = lambda turns, ids: ((turns @ GIVEN[ids][:, None]).transpose(2, 3) @ top).cpu()      # the direction on top after every step

    every = torch.arange(N, device=d)
    u = torch.cat([descend(every[i:i + 8192])[0] for i in range(0, N, 8192)])
    answer = model.energies(Z, u, torch.full((N,), len(sigma) - 1, device=d)).argmin(1)
    END = u @ GIVEN                                     # the pose the model leaves the object in
    left, around = angles((END.transpose(1, 2) @ top).cpu())            # `left` equals the tilt left over
    hit, answer, Yc = (answer == Y).cpu(), answer.cpu(), Y.cpu()

    kind = lambda k: (left >= KINDS[k][0]) & (left < KINDS[k][1])
    elsewhere = ~(kind("stand") | kind("near") | kind("side") | kind("down"))
    pct = lambda m, of: round(100 * m.sum().item() / max(of.sum().item(), 1), 1)

    def stats(m):
        s = {"n": int(m.sum()), "accuracy": pct(m & hit, m)}
        for k in KINDS:
            s[k] = {"share": pct(m & kind(k), m), "acc": pct(m & kind(k) & hit, m & kind(k)) if (m & kind(k)).any() else None}
        s["else"] = {"share": pct(m & elsewhere, m), "acc": pct(m & elsewhere & hit, m & elsewhere) if (m & elsewhere).any() else None}
        side = m & kind("side")
        s["lying"] = {"back": pct(side & (around.abs() < 45), side), "face": pct(side & (around.abs() > 135), side),
                      "flank": pct(side & (around.abs() >= 45) & (around.abs() <= 135), side)}
        return s

    def sample(m, count, lines):
        """A random `count` of the views in m as dots, and the paths of the first `lines` of them."""
        ids = torch.nonzero(m).flatten()
        ids = ids[torch.randperm(len(ids), generator=g)[:count]]
        pts = [[round(left[i].item(), 1), round(around[i].item(), 1), int(hit[i]), int(answer[i])] for i in ids]
        some = ids[:lines].to(d)
        trace = on_top(descend(some, keep=True)[1], some)
        return {"pts": pts, "paths": [path(t) for t in trace]}

    def examples(m, count=3):
        ids = torch.nonzero(m).flatten()
        ids = ids[torch.randperm(len(ids), generator=g)[:count]].to(d)
        if not len(ids):
            return []
        given, ended, stood = (fine.view(OBJ[ids], R) for R in (GIVEN[ids], END[ids], usual(torch.full((len(ids),), 0.6, device=d))))
        return [{"given": png(given[j, 0]), "ended": png(ended[j, 0]), "usual": png(stood[j, 0]), "left": round(left[i].item()),
                 "answer": sh.classes[answer[i]], "hit": int(hit[i])} for j, i in enumerate(ids.cpu())]

    classes, full = [], lambda v: torch.full((3,), v, device=d)
    for c, cname in enumerate(sh.classes):
        m = Yc == c
        obj = val[sh.y[val] == c][0].expand(9)
        R = torch.cat([usual(torch.tensor(HEADINGS, device=d) * math.pi / 180),
                       tilt(full(math.radians(30)), torch.tensor(list(DIRECTIONS.values()), device=d)) @ usual(full(0.6))])
        classes.append({"name": cname.replace("_", " "), "objects": int((sh.y[val] == c).sum()), **stats(m), **sample(m, drawn, traced),
                        "defined": [png(v[0]) for v in fine.view(obj, R)], "ex": {k: examples(m & kind(k)) for k in ("stand", "side", "down")}})
    everything = torch.ones(N, dtype=torch.bool)
    data = {"run": name, "objects": M, "views": N, "label_tilt": a.label_tilt, "steps": steps, "headings": HEADINGS, "leans": list(DIRECTIONS),
            "levels": [round(math.degrees(s)) for s in sigma.tolist()[a.descend_from:]], "starts": a.starts, "canvas": sh.canvas,
            "all": {**stats(everything), **sample(everything, 900, 220)}, "classes": classes, "names": [n.replace("_", " ") for n in sh.classes]}
    # A few descents to watch: per end pose one view of each of `watched` classes, given at 90 degrees of tilt or more.
    def clips(k, watched=4):
        out = []
        for c in torch.randperm(len(sh.classes), generator=g).tolist():
            ids = torch.nonzero((Yc == c) & kind(k) & (DEG >= 90)).flatten()
            if len(ids) and len(out) < watched:
                out.append(ids[torch.randint(len(ids), (1,), generator=g)].item())
        if not out:
            return []
        ids = torch.tensor(out, device=d)
        turns = descend(ids, keep=True)[1]              # [n, S, 3, 3]
        labels = ["given view" if a.starts == 1 else "start"] + [f"level {math.degrees(sigma[j]):.0f}°" for j in range(a.descend_from, len(sigma)) for _ in range(steps)]
        stood = fine.view(OBJ[ids], usual(torch.full((len(ids),), 0.6, device=d)))
        made = []
        for j, i in enumerate(out):
            poses = turns[j] @ GIVEN[i]
            off = angles((poses.transpose(1, 2) @ top).cpu())[0]
            frames = fine.view(OBJ[i].expand(len(poses)), poses)[:, 0]
            file = f"clips/{k}_{sh.classes[Yc[i]]}.gif"       # beside the page, not inside it: the clips are large
            (out_dir / "clips").mkdir(exist_ok=True)
            moving, side_by_side = gif(frames, [(a, f"{b:.0f}° off") for a, b in zip(labels, off)])
            (out_dir / file).write_bytes(moving)
            (out_dir / file).with_suffix(".png").write_bytes(side_by_side)
            made.append({"file": file, "frames": file[:-4] + ".png", "count": len(frames), "usual": png(stood[j, 0]), "class": sh.classes[Yc[i]].replace("_", " "), "given": round(DEG[i].item()),
                         "left": round(left[i].item()), "answer": sh.classes[answer[i]].replace("_", " "), "hit": int(hit[i])})
        return made

    data["clips"] = {k: clips(k) for k in ("stand", "side", "down")}
    page = (Path(__file__).parent / "poses_template.html").read_text().replace("__RUN__", name).replace("__DRAWN__", str(fine.canvas)).replace("__CANVAS__", str(sh.canvas)).replace("__DATA__", json.dumps(data))
    (out_dir / "poses_fragment.html").write_text(page)
    (out_dir / "poses.html").write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                                        '</head><body style="margin:0">' + page + "</body></html>")
    brief = lambda s: {k: v for k, v in s.items() if k not in ("pts", "paths", "defined", "ex", "objects", "name")}
    return {"all": brief(data["all"]), "classes": {c["name"]: brief(c) for c in classes}}
