"""The 3D live slide: the volumetric model of the report rights tilted objects it never saw.

As live.py, on the 3D runs (energen/experiments/cluster/sim3d): `load` restores a saved run,
`views` draws held-out objects at a tilt, `descend` is ebm.rot3d.sim3 with every step of
every start kept (checked against the package's own descent), and `watch` replays it:

    ebm = load("sim3d_vol_extrap_128_long")     # the volumetric model of Section 3.3, seed 0
    cnn = load("sim3d_cnn_usual_128")           # the feed-forward baseline on the same labels
    xs = views(["chair", "desk", "sofa", "toilet", "monitor", "table"], tilt=150)
    watch(xs, ebm.descend(xs), also=cnn)

Three rows of pictures in Kitty, in a terminal session (page.Console): the views as given; what the model's own decoder
draws of its latent as the chosen descent turns it (32 pixels wide, as the model has it); and
each object itself, rendered by the renderer of the data at that same pose (192 pixels wide
while it turns, 384 at rest).
In another terminal the objects are drawn with character cells (term.py).

Try it outside the deck:  demo/python.sh demo/live3d.py 150
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import page  # noqa: E402

# The slide as a terminal session (page.Console): what the block prints, in the order it is printed. The rows of
# the descent: what the model's decoder draws of its latent (EBM), and the object itself at that pose.
COUNT = 6
LAYOUT = [("gap",), ("pictures", "given", "input"), ("under", "poses"), ("gap",), ("under", "cnn", "CNN"),
          ("pictures", "decoded", "decoded"), ("pictures", "object", "object"), ("under", "reads", "EBM"),
          ("progress",), ("summary",), ("prompt",)]
if Path(sys.argv[0]).name in ("snippet.py", "live3d.py"):     # run as a live block, or by hand
    page.console("live3", "live3d", LAYOUT, COUNT)           # the slide at once; torch and the runs take seconds

import torch
import torch.nn.functional as F

from live import ENERGEN, _config, run_dir
import page
from term import GREY, INK, Tiles

from ebm.rot3d import model as rot3d, sim3  # noqa: E402
from ebm.rot3d import views as views_  # noqa: E402
from ebm.rot3d.eval import test_objects  # noqa: E402

DEG = math.pi / 180
TOP = torch.tensor(views_.TOP)


class Objects:
    """ModelNet10 as the runs read it, one object at a time: the clouds stay on disk until an object is drawn."""

    def __init__(self, cfg):
        a, folder = cfg.rot3d, ENERGEN / "data" / "ModelNet10"
        meta = json.loads((folder / "cloud.json").read_text())
        self.classes, self.labels = meta["classes"], meta["labels"]
        self.points = np.load(folder / "cloud_points.npy", mmap_mode="r")
        self.normals = np.load(folder / "cloud_normals.npy", mmap_mode="r")
        none = torch.zeros(len(self.labels), 1, 3)
        self.shapes = views_.Shapes(none, none, self.labels, self.classes, meta["split"], a.canvas, a.fill,
                                   split_seed=cfg.data.split_seed)
        self.unseen = test_objects(self.shapes, a)[1].tolist()        # the held-out objects of the report's test

    def one(self, kind: str, index: int, points: int) -> tuple[int, views_.Shapes]:
        if kind not in self.classes:
            raise SystemExit(f"{kind!r} is not one of {', '.join(self.classes)}")
        of_kind = [i for i in self.unseen if self.labels[i] == self.classes.index(kind)]
        obj = of_kind[index % len(of_kind)]
        alone = self.shapes.at(self.shapes.canvas, self.shapes.fill)
        alone.points = torch.from_numpy(np.array(self.points[obj:obj + 1, :points]))
        alone.normals = torch.from_numpy(np.array(self.normals[obj:obj + 1, :points]))
        return obj, alone


@dataclass
class View:
    """An object at a pose: the picture x [1, 1, S, S], its class, the tilt T [1, 3, 3], heading, log zoom and shift."""
    x: torch.Tensor
    y: int
    kind: str
    shape: views_.Shapes
    T: torch.Tensor
    heading: torch.Tensor
    zeta: torch.Tensor
    shift: torch.Tensor
    tilt: float


@dataclass
class Paths:
    """The descents from every start: the hypothesis after every step, [starts, steps + 1, ..]."""
    R: torch.Tensor
    uz: torch.Tensor
    ut: torch.Tensor
    energy: torch.Tensor      # [starts] on the narrowest landscape, at the end
    best: int
    label: int
    levels: list[int]         # the landscape of every step
    seconds: float


class Model:
    def __init__(self, name: str, seed: int = 0):
        run = run_dir(name, seed)
        self.name, self.cfg = name, _config(run)
        self.a = self.cfg.rot3d
        self.net = rot3d.build(10, self.a)
        state = torch.load(run / "checkpoints" / "last.pt", map_location="cpu", weights_only=False)
        self.net.load_state_dict(state["average"] if state.get("average") else state["model"])     # the averaged weights are the model
        self.net.eval()
        self.sigma = rot3d.levels(self.a, "cpu")

    @torch.no_grad()
    def __call__(self, view_: View) -> int:
        """The class read in one pass (the feed-forward baseline)."""
        return self.net(view_.x).argmin(1).item()

    def descend(self, view_):
        """One view, or a list of them (each descends on its own): see `descend_one`."""
        page.echo("live3d")
        return [self.descend_one(v) for v in view_] if isinstance(view_, (list, tuple)) else self.descend_one(view_)

    def descend_one(self, view_: View) -> Paths:
        """The run's own test: from each fixed start, three steps on every landscape from `descend_from` on; the lowest end is kept."""
        a, net = self.a, self.net
        began = time.perf_counter()
        with torch.no_grad():
            z = net.prepare(view_.x)
        n = a.starts
        zz, R = z.repeat(n, 1), rot3d.starts(n, "cpu")
        uz, ut, w = torch.zeros(n), torch.zeros(n, 2), self.sigma / net.unit_rot
        keep, levels = [(R, uz, ut)], []
        for j in range(a.descend_from, len(self.sigma)):
            k = torch.full((n,), j)
            for _ in range(a.descent_steps):
                g_rot, g_z, g_t, _ = sim3.slope_sim3(net, zz, R, uz, ut, k)
                R, uz, ut = views_.rot(-w[j] * net.unit_rot * g_rot) @ R, uz - w[j] * g_z, ut - w[j] * g_t
                keep.append((R, uz, ut))
                levels.append(j)
        last = torch.full((n,), len(self.sigma) - 1)
        with torch.no_grad():
            energy = net.pose_energies(zz, R, uz, ut, last)
            best = energy.argmin().item()
            label = net.energies(z, R[best:best + 1], uz[best:best + 1], ut[best:best + 1], last[:1]).argmin(1).item()
        seconds = time.perf_counter() - began
        ends = sim3.descents_sim3(net, z, self.sigma, a.descent_steps, n, a.descend_from)
        assert torch.allclose(ends[0][:, 0], R, atol=1e-3), "the descent of the slide left the package's"
        stack = lambda i: torch.stack([step[i] for step in keep], 1)
        return Paths(stack(0), stack(1), stack(2), energy, best, label, levels, seconds)


_models: dict[str, Model] = {}
_objects: list[Objects] = []


def load(name: str, seed: int = 0) -> Model:
    """A trained 3D run by its name, e.g. sim3d_vol_extrap_128_long, sim3d_cnn_usual_128, sim3d_cnn_every_pose_128."""
    page.echo("live3d")
    if (name, seed) not in _models:
        _models[name, seed] = Model(name, seed)
    return _models[name, seed]


def view(kind: str = "chair", tilt: float = 150.0, zoom: float = 1.0, shift: tuple[float, float] = (0.0, 0.0),
         index: int = 0, heading: float = 40.0, lean: float = 60.0, run: str = "sim3d_vol_extrap_128_long") -> View:
    """The `index`-th held-out object of a class, tilted by `tilt` degrees (its top leaning `lean` degrees round), zoomed, shifted by pixels of a 32-pixel view."""
    a = load(run).a
    if not _objects:
        _objects.append(Objects(load(run).cfg))
    obj, shape = _objects[0].one(kind, index, a.points)
    T = views_.tilt(torch.tensor([tilt * DEG]), torch.tensor([lean * DEG]))
    head, zeta = torch.tensor([heading * DEG]), torch.tensor([math.log(zoom)])
    move = torch.tensor([shift], dtype=torch.float) / 16.0
    x = shape.view(torch.zeros(1, dtype=torch.long), T @ views_.usual(head), zoom=zeta, shift=move, base_scale=a.base_scale)
    return View(x, _objects[0].labels[obj], kind, shape, T, head, zeta, move, tilt)


def views(kinds=("chair", "desk", "sofa", "toilet", "monitor", "table"), tilt=150.0, index=0, zoom=1.0, shift=(0.0, 0.0)) -> list[View]:
    """One held-out object a class; `tilt`, `index`, `zoom` and `shift` (pixels of a 32-pixel view) are one value
    for all or a list with one each."""
    page.echo("live3d")

    def each(v, i, pair=False):
        many = isinstance(v, (list, tuple)) and (not pair or isinstance(v[0], (list, tuple)))
        return v[i] if many else v
    return [view(kind, tilt=each(tilt, i), index=each(index, i), zoom=each(zoom, i), shift=tuple(each(shift, i, pair=True)))
            for i, kind in enumerate(kinds)]


# --- drawing in the terminal ------------------------------------------------------------

DARK, LIGHT = (18, 20, 24), (236, 238, 240)


def _pixels(tiles: Tiles, image: torch.Tensor, keep: float = 0.72) -> list[list[float]]:
    """A view [1, 1, S, S] at the pixels of a tile. Only its middle is drawn (`keep` of each side): the networks
    are given the whole view, whose rim is empty at zoom 1, and a tile has few pixels to spend."""
    cut = round(image.shape[-1] * (1 - keep) / 2)
    return F.interpolate(image[..., cut:image.shape[-2] - cut, cut:image.shape[-1] - cut].clamp(0, 1), size=tiles.size, mode="area")[0, 0].tolist()


def _turned(model: Model, view_: View, R: torch.Tensor, uz: torch.Tensor, ut: torch.Tensor) -> torch.Tensor:
    """The object of the view drawn at the pose a hypothesis (R, uz, ut) leaves it in: upright and centred when it is right."""
    net = model.net
    grow = torch.exp(uz * net.unit_zoom)
    move = grow[:, None] * (R @ F.pad(view_.shift + ut * net.unit_shift, (0, 1))[..., None])[..., 0]
    return view_.shape.view(torch.zeros(1, dtype=torch.long), R @ view_.T @ views_.usual(view_.heading),
                            zoom=view_.zeta + uz * net.unit_zoom, shift=move[:, :2], base_scale=model.a.base_scale)


def _between(paths: Paths, s: int, part: float):
    """The chosen hypothesis a share `part` of the way through step s: its turn, zoom and shift."""
    b = paths.best
    if s == 0 or part == 1.0:
        return paths.R[b, s], paths.uz[b, s], paths.ut[b, s]
    turn = paths.R[b, s] @ paths.R[b, s - 1].T
    axis = torch.stack([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
    angle = math.acos(max(-1.0, min(1.0, (turn.trace().item() - 1) / 2)))
    R = views_.rot((part * angle * axis / axis.norm().clamp_min(1e-8))[None])[0] @ paths.R[b, s - 1]
    return (R, paths.uz[b, s - 1] + part * (paths.uz[b, s] - paths.uz[b, s - 1]),
            paths.ut[b, s - 1] + part * (paths.ut[b, s] - paths.ut[b, s - 1]))


MOVING, FINE = 192, 384    # pixels of the pictures drawn in Kitty, while they turn and at rest (the networks are given 128)


def _crop(image: torch.Tensor, keep: float = 0.8) -> torch.Tensor:
    """The middle of pictures [..., S, S]: the rim of a view is empty at zoom 1."""
    cut = round(image.shape[-1] * (1 - keep) / 2)
    return image[..., cut:image.shape[-2] - cut, cut:image.shape[-1] - cut]


def _together(vs: list[View], pixels: int) -> views_.Shapes:
    """The objects of the views as one set of shapes, drawn `pixels` wide."""
    shape = vs[0].shape
    fine = shape.at(pixels, max(3, round(shape.fill * pixels / shape.canvas) | 1))
    fine.points, fine.normals = torch.cat([v.shape.points for v in vs]), torch.cat([v.shape.normals for v in vs])
    return fine


def _themselves(model: Model, fine: views_.Shapes, vs: list[View], R: torch.Tensor, uz: torch.Tensor, ut: torch.Tensor) -> torch.Tensor:
    """`_turned` for every view at once, at the size of `fine`: the objects at the poses the hypotheses leave them in."""
    net, cat = model.net, lambda name: torch.cat([getattr(v, name) for v in vs])
    grow = torch.exp(uz * net.unit_zoom)
    move = grow[:, None] * (R @ F.pad(cat("shift") + ut * net.unit_shift, (0, 1))[..., None])[..., 0]
    return fine.view(torch.arange(len(vs)), R @ cat("T") @ views_.usual(cat("heading")), zoom=cat("zeta") + uz * net.unit_zoom,
                     shift=move[:, :2], base_scale=model.a.base_scale)[:, 0]


@torch.no_grad()
def _decoded(model: Model, z: torch.Tensor, R: torch.Tensor, uz: torch.Tensor, ut: torch.Tensor) -> torch.Tensor:
    """What the model's decoder draws of its latent warped by the hypotheses, [n, 32, 32]: g(p) = e^a R (p + t)."""
    net = model.net
    grow, move = uz * net.unit_zoom, F.pad(ut * net.unit_shift, (0, 1))
    return net.decode(net.warp_vol(z, R, grow, torch.exp(grow)[:, None] * (R @ move[..., None])[..., 0]))[:, 0]


def watch(view_, paths, also: Model | None = None, model: str = "sim3d_vol_extrap_128_long", pace: float = 0.22) -> None:
    """Replay the descents on the slide, all at once, printed as a terminal would: the views as given on one line,
    what the one-pass network reads of them on the next, then the chosen descent of every view: what the model's
    decoder draws of its latent as the descent turns it (32 pixels, as the model has it), the object itself rendered
    at the same pose, and what the model reads, under a bar of the landscapes.

    In Kitty (page.Console) these are pictures; elsewhere two rows of character cells: the views, and the objects
    at the poses of the descent (term.py)."""
    vs = list(view_) if isinstance(view_, (list, tuple)) else [view_]
    ps = list(paths) if isinstance(paths, (list, tuple)) else [paths]
    ebm = load(model)
    names = _objects[0].classes
    steps = ps[0].R.shape[1] - 1
    # degrees between upright and where the object's top points on the chosen descent, after every step
    left = torch.stack([torch.rad2deg(torch.acos(((p.R[p.best] @ v.T[0] @ TOP) * TOP).sum(-1).clamp(-1, 1))) for v, p in zip(vs, ps)])
    first = [(names[also(v)], also(v) == v.y) for v in vs] if also is not None else None

    out = page.open()
    con = page.console("live3", "live3d", LAYOUT, COUNT) if out is not None else None
    if con is None:
        tiles = Tiles(len(vs), LIGHT, DARK)
        given = [_pixels(tiles, v.x) for v in vs]
        poses = [f"tilted {v.tilt:.0f}°" for v in vs]
        labels = ("given", "turned", "CNN", "EBM")
    else:
        moving, fine, none = _together(vs, MOVING), _together(vs, FINE), torch.zeros(len(vs))
        # the views whole, as the networks get them: zoomed in and shifted, an object may reach the edge of its view
        given = [con.picture(x.numpy()) for x in _themselves(ebm, fine, vs, torch.eye(3).repeat(len(vs), 1, 1), none, none[:, None].repeat(1, 2))]
        poses = [(f"{v.tilt:.0f}° ×{round(math.exp(v.zeta.item()), 2):g}", None) for v in vs]
        with torch.no_grad():
            z = ebm.net.prepare(torch.cat([v.x for v in vs]))
        shown = page.running(con)

    # between two steps the pictures glide: a few points along the turn, more the further an object turns
    def turn(s: int) -> float:
        between = torch.stack([p.R[p.best, s] @ p.R[p.best, s - 1].T for p in ps])
        return torch.rad2deg(torch.acos(((between.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1))).max().item()

    frames = [(0, 0.0, 5.0)]                              # (step, share of it, wait in paces)
    for s in range(1, steps + 1):
        far = turn(s)
        if con is None:
            parts = (0.34, 0.67, 1.0) if far > 12 else (1.0,)
        else:
            parts = (0.25, 0.5, 0.75, 1.0) if far > 10 else (0.5, 1.0) if far > 3 else (1.0,)
        frames += [(s, f, 0.45 if f < 1 or far < 1 else 0.7 if len(parts) > 1 else 1.0) for f in parts]

    right = lambda reads: sum(r for _, r in reads)
    second = [(names[p.label], p.label == v.y) for v, p in zip(vs, ps)]
    if con is None:                                       # character cells: the replay of term.py
        for i, (s, part, paces) in enumerate(frames):
            last = i == len(frames) - 1
            R, uz, ut = (torch.stack(each) for each in zip(*[_between(p, s, part) for p in ps]))
            k = ps[0].levels[max(s - 1, 0)]
            if last:
                status = ([(f"CNN, one pass: {right(first)} of {len(vs)} right", GREY, True)] if first else []) + [
                    (f"energy descent: {right(second)} of {len(vs)} right", INK, True),
                    (f"mean tilt left {left[:, -1].mean():.1f}°", GREY, False), (f"{steps} steps", GREY, False)]
            else:
                status = [(f"landscape {k + 1:2d} of {len(ebm.sigma)}", INK, True), (f"step {s:2d} of {steps}", GREY, False),
                          (f"{left[:, s].mean():5.1f}° of tilt left on average", GREY, False)]
            now = [_pixels(tiles, _turned(ebm, v, R[n:n + 1], uz[n:n + 1], ut[n:n + 1])) for n, v in enumerate(vs)]
            tiles.draw(given, poses, now, labels, first, [("–", None)] * len(vs) if not last else second, status, pace * paces, last)
        return

    # In the console: the input line, the CNN's line, then the descent, and a prompt when it is done.
    def pictures(s: int, part: float, sharp: bool) -> dict:
        R, uz, ut = (torch.stack(each) for each in zip(*[_between(p, s, part) for p in ps]))
        return {"decoded": [con.picture(x) for x in _crop(_decoded(ebm, z, R, uz, ut)).numpy()],
                "object": [con.picture(x) for x in _crop(_themselves(ebm, fine if sharp else moving, vs, R, uz, ut)).numpy()]}

    def progress(s: int) -> tuple:
        k = ps[0].levels[max(s - 1, 0)]
        return (k + 1, len(ebm.sigma), s / steps,
                f"step {s:2d}/{steps}  σ {ebm.sigma[k].item() / DEG:4.1f}°")

    shows = [(lambda: con.frame(shown, given=given, poses=poses), pace * 4)]
    if first is not None:
        shows.append((lambda: con.frame(shown, given=given, poses=poses, cnn=first), pace * 7))
    for s, part, paces in frames:
        shows.append((lambda s=s, part=part: con.frame(shown, given=given, poses=poses, cnn=first, **pictures(s, part, False),
                                                       progress=progress(s)), pace * paces))
    took = sum(p.seconds for p in ps)
    summary = ([(f"CNN {right(first)}/{len(vs)} right", True)] if first else []) + [
        (f"EBM {right(second)}/{len(vs)} right", True), (f"descent took {took:.1f} s", False)]
    end = (len(ebm.sigma), len(ebm.sigma), 1.0, f"step {steps}/{steps}")
    shows.append((lambda: con.frame(len(con.code), done=True, given=given, poses=poses, cnn=first, **pictures(steps, 1.0, True),
                                    reads=second, progress=end, summary=summary), 0.0))

    if out.last_only:
        shows = shows[-1:]
    for i, (make, wait) in enumerate(shows):
        if out.skipped and i < len(shows) - 1:
            continue
        out.show(make(), wait)
    out.close()


if __name__ == "__main__":
    tilt = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
    ebm, cnn = load("sim3d_vol_extrap_128_long"), load("sim3d_cnn_usual_128")
    xs = views(tilt=tilt)
    watch(xs, ebm.descend(xs), also=cnn)
