"""Helpers of the live slides: the trained runs of the report, driven from a code block of the deck.

The deck's Python blocks run with energen's own interpreter (demo/python.sh,
set in ../config.yaml), so `ebm` is the package of the report and the weights
are the ones its tables were written from (energen/experiments/cluster).
Nothing here is trained or tuned: `load` restores a saved run, `view` draws a
test image at a pose, `descend` is ebm.annealed.inference with the path kept,
and `watch` replays the descent on the slide, step by step: in Kitty as
pictures at full resolution (page.py), in another terminal with character
cells (term.py).

    ebm = load("annealed_supervised")      # the annealed model of Section 3.2, MNIST, seed 0
    cnn = load("cnn_annealed_views")       # the same network as a feed-forward classifier
    xs = views(digits=[4, 7, 2, 9, 5, 3], rotation=[150, -120, 105, -165, 135, 180])
    watch(xs, ebm.descend(xs), also=cnn)   # six test digits, each turned beyond the training span

Try it outside the deck:  demo/python.sh demo/live.py
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ENERGEN = Path(os.environ.get("ENERGEN_DIR", Path(__file__).resolve().parents[2] / "energen"))
RUNS = ENERGEN / "experiments" / "cluster"

import page  # noqa: E402

# The slide as a terminal session (page.Console): what the block prints, in the order it is printed.
COUNT = 6                                                   # pictures a row of the slide holds
LAYOUT = [("gap",), ("pictures", "given", "input"), ("under", "poses"), ("gap",), ("under", "cnn", "CNN"), ("gap",),
          ("pictures", "now", "descent"), ("under", "reads", "EBM"), ("gap",), ("progress",), ("summary",), ("prompt",)]
if Path(sys.argv[0]).name in ("snippet.py", "live.py"):     # a live block, or by hand
    page.console("live2", "live", LAYOUT, COUNT)            # the slide at once; torch and the runs take seconds

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from ebm import annealed, utils  # noqa: E402
from ebm.cnn import Classifier  # noqa: E402
from ebm.config import Config  # noqa: E402
from ebm.annealed.warp import resample  # noqa: E402
from ebm.data.transforms import disc_crop, disc_mask  # noqa: E402

torch.set_num_threads(4)
DEVICE = torch.device("cpu")          # one image: the CPU answers in well under a second
DEG = math.pi / 180

from term import GREY, INK, Tiles  # noqa: E402


def _echo() -> None:
    page.echo("live")


def run_dir(name: str, seed: int = 0) -> Path:
    found = sorted(RUNS.glob(f"*/*/{name}/seed{seed}")) + sorted(RUNS.glob(f"*/{name}/seed{seed}"))
    if not found:
        raise SystemExit(f"no run {name!r} (seed {seed}) under {RUNS}")
    return found[0]


def _config(run: Path) -> Config:
    cfg = Config.from_yaml(run / "config.yaml")
    cfg.data.root = str(ENERGEN / "data")          # the run was trained on the cluster, with paths of its own
    return cfg


@dataclass
class View:
    """A test image at a pose: x [1, C, S, S], its class, its pose q [1, 5] and the upright image."""
    x: torch.Tensor
    y: int
    q: torch.Tensor
    upright: torch.Tensor
    text: str


@dataclass
class Path_:
    """One descent: the un-warp after every step [K x steps, 5], the turn it leaves, and the class read at the end."""
    after: torch.Tensor
    start: torch.Tensor
    left_deg: list[float]
    label: int
    seconds: float
    starts: int
    reads: list[int]          # the class read after every step, on the level of that step


class Model:
    """A saved run of the annealed family (the energy-based model) or of its feed-forward baseline."""

    def __init__(self, name: str, seed: int = 0):
        run = run_dir(name, seed)
        self.name, self.cfg = name, _config(run)
        if self.cfg.family == "annealed":
            self.net, self.warp, self.sigma = annealed.build(self.cfg, DEVICE)
        elif self.cfg.family == "cnn":
            self.net = Classifier(self.cfg).to(DEVICE)
            self.warp = annealed.Warp(self.cfg.annealed, self.cfg.data, DEVICE)
        else:
            raise SystemExit(f"{name}: the live slides drive the annealed model and its CNN baselines, not {self.cfg.family}")
        self.step = utils.load_checkpoint(run / "checkpoints" / "last.pt", self.net)["step"]
        self.net.eval()

    @property
    def parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    @torch.no_grad()
    def __call__(self, view: View) -> int:
        """The class read in one pass, without any descent (for the model: on its widest level, at u = 0)."""
        if self.cfg.family == "cnn":
            return self.net(view.x).argmax(1).item()
        return annealed.read(self.net, self.warp, view.x, torch.zeros(1, 5), 0).item()

    def descend(self, view, starts: int = 1):
        """One view, or a list of them (each descends on its own): see `descend_one`."""
        _echo()
        return [self.descend_one(v, starts) for v in view] if isinstance(view, (list, tuple)) else self.descend_one(view, starts)

    @torch.no_grad()
    def descend_one(self, view: View, starts: int = 1) -> Path_:
        """Descend on the un-warp, widest landscape first; from `starts` turns round the circle the lowest end is kept.

        The loop is ebm.annealed.inference.descend_once with every step kept (checked against it below)."""
        a = self.cfg.annealed
        began, best = time.perf_counter(), None
        for j in range(starts):
            start = torch.zeros(1, 5)
            start[:, 0] = self.warp.turn * j / starts
            u, steps, reads = start.clone(), [], []
            for k in range(len(self.sigma)):
                level = torch.full((1,), k)
                for _ in range(a.descent_steps):
                    u = u - a.rate * self.sigma[k] * annealed.slope(self.net, self.warp, view.x, u, level)[0]
                    steps.append(u[0])
                    reads.append(annealed.read(self.net, self.warp, view.x, u, k).item())
            e = annealed.end_energy(self.net, self.warp, view.x, u, self.sigma, "sum" if starts > 1 else "last").item()
            if best is None or e < best[0]:
                best = (e, u, torch.stack(steps), start, reads)
        _, u, steps, start, reads = best
        label = annealed.read(self.net, self.warp, view.x, u, len(self.sigma) - 1).item()
        seconds = time.perf_counter() - began
        same, _ = annealed.descend_once(self.net, self.warp, view.x, self.sigma, a.descent_steps, a.rate, start)
        assert torch.allclose(same, u, atol=1e-5), "the descent of the slide left the package's"
        left = [annealed.left_over(view.q, p[None] * self.warp.unit)[0, 0].abs().item() / DEG for p in [start[0], *steps]]
        return Path_(steps, start[0], left, label, seconds, starts, reads)

    def unwarp(self, view: View, u: torch.Tensor) -> torch.Tensor:
        return self.warp.unwarp(view.x, u[None])


_models: dict[str, Model] = {}
_images: dict[str, annealed.Uprights] = {}


def load(name: str, seed: int = 0) -> Model:
    """A trained run by its name, e.g. annealed_supervised, annealed_less_supervised, cnn_annealed_views."""
    _echo()
    if (name, seed) not in _models:
        _models[name, seed] = Model(name, seed)
    return _models[name, seed]


def view(digit: int = 4, rotation: float = 0.0, zoom: float = 1.0, shift: tuple[float, float] = (0.0, 0.0),
         index: int = 1, run: str = "annealed_supervised", crop: bool = False) -> View:
    """The `index`-th test image of a class, turned by `rotation` degrees, zoomed and shifted by pixels.

    `crop` cuts the upright image to the disc first (energen's `data.crop: disc`, which the runs shown here were
    trained without): a photograph zoomed out or shifted then shows a disc and not the edge of its square."""
    model = load(run)
    cfg = model.cfg
    if cfg.data.dataset not in _images:
        _images[cfg.data.dataset] = annealed.probe_images(cfg, "test", DEVICE)
    images = _images[cfg.data.dataset]
    which = (images.y == digit).nonzero()[:, 0]
    if not len(which):
        raise SystemExit(f"class {digit} is not one of the classes 0 to 9")
    upright = images.x[which[index % len(which)]][None]
    if crop:
        upright = upright * disc_crop(cfg.data.canvas, upright.device)
    half = cfg.data.canvas / 2
    q = torch.tensor([[rotation * DEG, math.log(zoom), shift[0] / half, shift[1] / half, 0.0]])
    text = f"{rotation:+.0f}°, ×{zoom:.2f}, ({shift[0]:+.0f}, {shift[1]:+.0f}) px"
    return View(model.warp.view(upright, q), digit, q, upright, text)


def views(digits=(4, 7, 2, 9, 5, 3), rotation=(150, -120, 105, -165, 135, 180), zoom=1.0, shift=(0.0, 0.0), index: int = 1) -> list[View]:
    """One view a digit; `rotation`, `zoom` and `shift` are one value for all or a list with one a digit."""
    _echo()

    def each(v, i, pair=False):
        many = isinstance(v, (list, tuple)) and (not pair or isinstance(v[0], (list, tuple)))
        return v[i] if many else v
    return [view(digit=d, rotation=each(rotation, i), zoom=each(zoom, i), shift=each(shift, i, pair=True), index=index)
            for i, d in enumerate(digits)]


# --- drawing in the terminal ------------------------------------------------------------

def _pixels(tiles: Tiles, image: torch.Tensor) -> list[list[float]]:
    """A grey image [1, 1, S, S], 1 where the ink is, at the pixels of a tile (fewer than the image has: its area mean)."""
    return F.interpolate(image.clamp(0, 1), size=tiles.size, mode="area")[0, 0].tolist()


FINE = 256                 # pixels of the pictures drawn in Kitty (the networks are given 32)


def _fine(view: View) -> tuple[torch.Tensor, torch.Tensor]:
    """The view drawn finely: the upright image enlarged, then put at the same pose. With its mask."""
    upright = F.interpolate(view.upright, size=FINE, mode="bicubic", align_corners=False).clamp(0, 1)
    mask = disc_mask(FINE)
    return resample(upright, view.q, mask), mask


def watch(view_, path, also: Model | None = None, model: str = "annealed_supervised", pace: float = 0.16) -> None:
    """Replay the descents on the slide, all at once, printed as a terminal would: the views as given on one line,
    what the one-pass network reads of them on the next, then the model un-turning every view after each step,
    with what it reads, under a bar of the landscapes.

    In Kitty (page.Console) the pictures are the digits themselves at those poses, drawn 256 pixels wide (the
    networks are given 32); elsewhere they are character cells (term.py)."""
    vs = list(view_) if isinstance(view_, (list, tuple)) else [view_]
    paths = list(path) if isinstance(path, (list, tuple)) else [path]
    ebm = load(model)
    per, levels, unit = ebm.cfg.annealed.descent_steps, len(ebm.sigma), ebm.warp.unit
    first = [(str(also(v)), also(v) == v.y) for v in vs] if also is not None else None
    steps = len(paths[0].after)
    left = lambda u_all: sum(abs(annealed.left_over(v.q, u[None] * unit)[0, 0].item()) for v, u in zip(vs, u_all)) / len(vs) / DEG

    out = page.open()
    con = page.console("live2", "live", LAYOUT, COUNT) if out is not None else None
    if con is None:
        tiles = Tiles(len(vs))
        given = [_pixels(tiles, v.x) for v in vs]
        poses = [f"turned {v.q[0, 0].item() / DEG:+.0f}°" for v in vs]
        labels = ("given", "turned", "CNN", "EBM")
    else:
        fine = [_fine(v) for v in vs]
        given = [con.picture(x[0].mean(0)) for x, _ in fine]
        poses = [(f"{v.q[0, 0].item() / DEG:+.0f}° ×{round(math.exp(v.q[0, 1].item()), 2):g}", None) for v in vs]
        shown = page.running(con)

    # A long step is shown as a glide: the un-warps at a few points between its two ends.
    most, each = (6, 6.0) if con is None else (12, 3.0)
    frames, before = [([p.start for p in paths], 0, 1.0)], [p.start for p in paths]
    for s in range(1, steps + 1):
        after = [p.after[s - 1] for p in paths]
        far = max(abs((a - b)[0].item() * unit[0].item()) / DEG for a, b in zip(after, before))
        glide = min(int(far // each), most)
        frames += [([b + (a - b) * (i + 1) / (glide + 1) for a, b in zip(after, before)], s, 2.4 / most) for i in range(glide)]
        frames.append((after, s, 1.0 if far >= 1 else 0.5))
        before = after

    if con is None:                                         # character cells: the replay of term.py
        for i, (us, s, wait) in enumerate(frames):
            last, k = i == len(frames) - 1, max(s - 1, 0) // per
            if last:
                second = [(str(p.label), p.label == v.y) for v, p in zip(vs, paths)]
                right = lambda reads: sum(r for _, r in reads)
                status = ([(f"CNN, one pass: {right(first)} of {len(vs)} right", GREY, True)] if first else []) + [
                    (f"energy descent: {right(second)} of {len(vs)} right", INK, True),
                    (f"mean rotation left {left(us):.1f}°", GREY, False), (f"{steps} steps", GREY, False)]
            else:
                second = [(str(p.reads[s - 1]) if s else "–", None) for p in paths]
                status = [(f"landscape {k + 1:2d} of {levels}", INK, True), (f"step {s:2d} of {steps}", GREY, False),
                          (f"{left(us):5.1f}° of rotation left on average", GREY, False)]
            wait = pace * (6 if s == 0 else wait)
            tiles.draw(given, poses, [_pixels(tiles, ebm.unwarp(v, u)) for v, u in zip(vs, us)], labels, first, second, status, wait, last)
        return

    # In the console: the input line, the CNN's line, then the descent, and a prompt when it is done.
    def progress(s: int, us) -> tuple:
        k = max(s - 1, 0) // per
        sigma = ebm.sigma[k].item() * unit[0].item() / DEG
        return (k + 1, levels, s / steps, f"step {s:2d}/{steps}  σ {sigma:4.1f}°")

    def turned(us):
        return [con.picture(resample(x, (u * unit)[None], mask)[0].mean(0)) for (x, mask), u in zip(fine, us)]

    shows = [(lambda: con.frame(shown, given=given, poses=poses), pace * 6)]
    if first is not None:
        shows.append((lambda: con.frame(shown, given=given, poses=poses, cnn=first), pace * 9))
    for us, s, wait in frames:
        reads = None if s == 0 else [(str(p.reads[s - 1]), None) for p in paths]
        shows.append((lambda us=us, s=s, reads=reads: con.frame(shown, given=given, poses=poses, cnn=first, now=turned(us),
                                                                reads=reads, progress=progress(s, us)),
                      pace * (6 if s == 0 else wait)))
    us = frames[-1][0]
    second = [(str(p.label), p.label == v.y) for v, p in zip(vs, paths)]
    right = lambda reads: sum(r for _, r in reads)
    took = sum(p.seconds for p in paths)
    summary = ([(f"CNN {right(first)}/{len(vs)} right", True)] if first else []) + [
        (f"EBM {right(second)}/{len(vs)} right", True), (f"descent took {took:.2f} s", False)]
    end = (levels, levels, 1.0, f"step {steps}/{steps}")
    shows.append((lambda: con.frame(len(con.code), done=True, given=given, poses=poses, cnn=first, now=turned(us),
                                    reads=second, progress=end, summary=summary), 0.0))

    if out.last_only:
        shows = shows[-1:]
    for i, (make, wait) in enumerate(shows):
        if out.skipped and i < len(shows) - 1:
            continue
        out.show(make(), wait)
    out.close()


if __name__ == "__main__":
    ebm, cnn = load("annealed_supervised"), load("cnn_annealed_views")
    xs = views(rotation=[float(a) for a in sys.argv[1:7]]) if len(sys.argv) >= 7 else views()
    watch(xs, ebm.descend(xs), also=cnn)
