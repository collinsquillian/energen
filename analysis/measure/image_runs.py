"""Measurements on the runs on images that their evaluation records do not hold.

    uv run python -m analysis.measure.image_runs

Reads the runs under experiments/cluster and their datasets; writes into analysis/inputs/measurements/image_runs/,
nothing into the runs:
    plain_descent/linear_less_supervised_s<seed>_blur0.csv
                                            test records of the linear model's descent without smoothing levels
                                            (blur_levels 0), on 500 test images per angle (its 1,000 references make the
                                            evaluation slow); the records read by descent only
    landscape/linear_less_supervised_s<seed>.npz
                                            test views rotated by TURN degrees, each against the reference of its
                                            own class that fits it best: the energy along the candidate rotation at
                                            every smoothing level (of the first SHOWN views one by one, with their
                                            images), and where the descent stops at each level
    cnn_search/cnn_linear_views_s<seed>.csv the CNN baseline given a search over rotations at test time: the test view
                                            itself is turned by each of CANDIDATES angles (resampled, as a warp of the
                                            view would do) and the answer the CNN is most sure of counts; 500 test
                                            images per angle
    cnn_exemplars/<run>_s<seed>.csv         the CNN baseline read from the linear model's references instead of its
                                            classification layer: the class of the nearest (Euclidean) of the same
                                            EXEMPLARS labelled upright training images, in the features that layer
                                            reads (encoder, then ReLU); the network is as trained, with every label.
                                            On the run's own test probe, for the CNN of every dataset (CNN_RUNS); the
                                            trained layer on the same probe is checked against the run's own record
    examples/annealed_views.npz             test views of the annealed model's evaluation (MNIST), as it draws them: for
                                            the conditions of EXAMPLES (one kind of change set to a value, the others
                                            drawn within their training spans) the first test image of every class
                                            (labels); key <kind>_<value>, and under pose_<kind>_<value> the pose of
                                            each view: rotation (degrees), zoom (factor), shift sideways and upwards
                                            (pixels)
    examples/linear_views.npz               test views of the linear model (less supervised, MNIST, first seed) at the
                                            rotations of LINEAR_EXAMPLES, for the first test image of every class
                                            (labels): the view (key view_<rotation>), the rotation the descent of the
                                            test undoes for the class it answers (undone_<rotation>, degrees), that
                                            class (answer_<rotation>) and the view turned back by the undone rotation
                                            (back_<rotation>, drawn from the upright image at what is left)
The build stage reads them in fig_landscape, fig_annealed, fig_pose_tracking, tab_linear and the two number files;
only what it reads is kept. The examples are drawn for the first SHOWN test images as before, so that the pictures
kept are the same to the bit, and the first of every class among them is written: a figure finds its picture by
the class.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ebm import utils
from ebm.cnn import Classifier
from ebm.config import Config
from ebm.data import TAGS, build_data
from ebm.data.transforms import render
from ebm.eval import evaluate
from ebm.model import build_model
from ebm.model.inference import References, blur_schedule, descend
from ebm.results import find_runs
from ebm.train import references

from .. import paths

RUNS = paths.CLUSTER
OUT = paths.MEASUREMENTS / "image_runs"
TURN = 120.0                                            # rotation of the views of the landscape, degrees
SHOWN = 60                                              # views whose own curves are kept; the examples are drawn for as many
IMAGES = 500                                            # test images per angle
CANDIDATES = 36                                         # rotations the CNN's search tries, evenly round the circle
EXAMPLES = {"rotation": [-150, 150], "zoom": [0.55, 1.5], "shift": [-6.0, 6.0]}   # test values whose views are kept: the
                                                        # outermost of the test, which fig_annealed shows
EXEMPLARS = 1000                                        # labelled upright references, as model.readout.exemplars of the linear model
CNN_RUNS = ["cnn_linear_views" + s for s in ("", "_fashion", "_kmnist", "_cifar")]
LINEAR_EXAMPLES = [-150.0, 120.0, 180.0]                # rotations of the linear model's example views, all outside
                                                        # its training range (fig_pose_tracking shows one view of each)


def load(run, images: int):
    cfg = Config.from_yaml(run.config_path)
    cfg.data.eval_images = images
    device = utils.pick_device("auto")
    built = build_data(cfg, device)
    model = build_model(cfg, int(built.train.images.y.max()) + 1).to(device)
    step = utils.load_checkpoint(run.checkpoint("best"), model)["step"]
    model.eval()
    return cfg, built, model, step


def plain(run) -> None:
    path = OUT / "plain_descent" / f"{run.name}_s{run.seed}_blur0.csv"
    cfg, built, model, step = load(run, IMAGES)
    cfg.model.descent.blur_levels = 0
    records = evaluate(model, built.probes["test"], cfg.model.descent, "test", step, refs=references(cfg, model, built))
    path.parent.mkdir(parents=True, exist_ok=True)
    records = records[records.readout == "descent"]                       # the other read-out does not descend
    records.assign(run=run.name, seed=run.seed, blur_levels=0).to_csv(path, index=False)
    print(f"wrote {path}", flush=True)


@torch.enable_grad()
def level_ends(model, z: torch.Tensor, r: torch.Tensor, cfg) -> torch.Tensor:
    """`ebm.model.inference.descend` for one reference per view, z [N, D] against r [N, D], keeping where
    every level stops: [levels, N, n]. The same steps; `landscape` checks the end against `descend`."""
    def energy_and_slope(t, blur):
        t = t.detach().requires_grad_(True)
        energy = model.energy(z, t, r, blur)
        (slope,) = torch.autograd.grad(energy.sum(), t)
        return energy.detach(), slope

    t, ends = torch.zeros(len(z), len(model.kinds), device=z.device), []
    for blur, bound in blur_schedule(model, cfg):
        energy, slope = energy_and_slope(t, blur)
        floor, scale, active = cfg.tol * energy, torch.ones_like(energy), torch.ones_like(energy, dtype=torch.bool)
        for _ in range(cfg.max_steps):
            downhill = -slope * bound
            downhill = downhill / downhill.norm(dim=-1, keepdim=True).clamp(min=1e-30)
            moved = t + downhill * bound * scale[..., None]
            lower, slope_there = energy_and_slope(moved, blur)
            taken = active & (energy - lower > floor)
            t = torch.where(taken[..., None], moved, t)
            energy = torch.where(taken, lower, energy)
            slope = torch.where(taken[..., None], slope_there, slope)
            scale = torch.where(active & ~taken, scale / 2, scale)
            active = active & (scale > 0.5 ** (cfg.halvings + 0.5))
            if not active.any():
                break
        ends.append(t.detach())
    return torch.stack(ends)


def landscape(run) -> None:
    path = OUT / "landscape" / f"{run.name}_s{run.seed}.npz"
    cfg, built, model, _ = load(run, IMAGES)
    probe, d = built.probes["test"], cfg.model.descent
    unit = float(model.units[0])                                          # parameter units per degree
    with torch.no_grad():
        refs = references(cfg, model, built)
        x = probe.renderer(probe.images.x[probe.idx], torch.full((len(probe.idx), 1), TURN * unit, device=probe.idx.device))
        y = probe.images.y[probe.idx]
        z = model.encode(x)
        fit = model.grid_energy(z, refs.r).min(1).values                  # [N, R] lowest candidate of every reference
        own = torch.where(refs.names[None] == y[:, None], fit, torch.inf).argmin(1)
        r = refs.r[own]
        deg = torch.arange(-180.0, 180.5, 1.0, device=z.device)
        t = (deg * unit)[None, :, None]                                   # [1, T, 1]
        schedule = blur_schedule(model, d)
        curves = torch.stack([model.energy(z[:, None], t, r[:, None], blur) for blur, _ in schedule])   # [levels, N, T]
    ends = level_ends(model, z, r, d)[..., 0] / unit                      # [levels, N] degrees
    check = descend(model, z[:64], d, refs=References(r[:64], torch.arange(64, device=z.device))).t_all
    assert torch.allclose(check[torch.arange(64), torch.arange(64), 0] / unit, ends[-1, :64], atol=1e-3)
    d.blur_levels = 0
    plain_end = level_ends(model, z, r, d)[-1, :, 0] / unit
    mirrored = int(pd.read_csv(run.path / "eval_test.csv").mirrored.max())   # this run counts rotations the other way round
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, deg=deg.cpu().numpy(), views=curves[:, :SHOWN].cpu().numpy(), images=x[:SHOWN].cpu().numpy(),
             lowest=deg[curves[-1].argmin(1)].cpu().numpy(),             # where the energy itself is lowest, per view
             sigma=np.array([float(b[0]) / unit if b is not None else 0.0 for b, _ in schedule]),
             ends=ends.cpu().numpy(), plain_end=plain_end.cpu().numpy(), turn=TURN, mirrored=mirrored)
    print(f"wrote {path}", flush=True)


@torch.no_grad()
def cnn_search(run) -> None:
    path = OUT / "cnn_search" / f"{run.name}_s{run.seed}.csv"
    cfg = Config.from_yaml(run.config_path)
    cfg.data.eval_images = IMAGES
    device = utils.pick_device("auto")
    built = build_data(cfg, device)
    model = Classifier(cfg).to(device)
    utils.load_checkpoint(run.checkpoint("best"), model)
    model.eval()
    probe = built.probes["test"]
    r = probe.renderer
    unit = float(probe.states.abs().max().cpu()) / float(probe.grid.abs().max())     # parameter units per degree
    turns = torch.arange(1, CANDIDATES, device=device) * (360 / CANDIDATES) * unit
    sure = lambda scores: scores.softmax(-1).max(0).values.argmax(1)                  # [candidates, B, C] -> [B]
    G = len(probe.states)
    n, hit = torch.zeros(G), torch.zeros(G)
    for v in probe:
        as_given = model(v.x)
        ones = torch.ones(len(v.x), 1, device=device)
        turned = [model(render(v.x * 255, ones * c, r.kinds, r.mask, r.samples, 0.0)) for c in turns]
        state = v.state.cpu()
        n.index_add_(0, state, torch.ones(len(state)))
        hit.index_add_(0, state, (sure(torch.stack([as_given] + turned)) == v.y).float().cpu())
    found = pd.DataFrame({"run": run.name, "seed": run.seed, "pick": "search", "rotation": probe.grid[:, 0].numpy(),
                          "tag": [TAGS[t] for t in probe.tags.cpu().tolist()], "n": n.numpy(), "correct": hit.numpy()})
    path.parent.mkdir(parents=True, exist_ok=True)
    found.to_csv(path, index=False)
    print(f"wrote {path}", flush=True)


@torch.no_grad()
def cnn_exemplars(run) -> None:
    path = OUT / "cnn_exemplars" / f"{run.name}_s{run.seed}.csv"
    from ebm.data.sources import stratified_sample
    cfg = Config.from_yaml(run.config_path)
    device = utils.pick_device("auto")
    built = build_data(cfg, device)
    model = Classifier(cfg).to(device)
    utils.load_checkpoint(run.checkpoint("best"), model)
    model.eval()
    features = model.net[:2]                                              # encoder and ReLU: what the last layer reads
    images, probe = built.train.images, built.probes["test"]
    idx = stratified_sample(images.y.cpu(), EXEMPLARS, utils.generator(cfg.data.split_seed, 21)).to(device)   # the images of
    ref = features(built.train.renderer(images.x[idx], torch.zeros(len(idx), 1, device=device)))           # ebm.model.inference.exemplars
    ref_y = images.y[idx]
    G = len(probe.states)
    n, hit = torch.zeros(G), {k: torch.zeros(G) for k in ("head", "exemplars")}
    for v in probe:
        z = features(v.x)
        state = v.state.cpu()
        n.index_add_(0, state, torch.ones(len(state)))
        for readout, pred in (("head", model.net[2](z).argmax(1)), ("exemplars", ref_y[torch.cdist(z, ref).argmin(1)])):
            hit[readout].index_add_(0, state, (pred == v.y).float().cpu())
    own = pd.read_csv(run.path / "eval_test.csv")
    assert abs(float(hit["head"].sum() / n.sum()) - own.correct.sum() / own.n.sum()) < 0.005, f"{run.name}: not the probe of the run's record"
    found = pd.DataFrame({"run": run.name, "seed": run.seed, "readout": "exemplars", "rotation": probe.grid[:, 0].numpy(),
                          "tag": [TAGS[t] for t in probe.tags.cpu().tolist()], "n": n.numpy(), "correct": hit["exemplars"].numpy()})
    path.parent.mkdir(parents=True, exist_ok=True)
    found.to_csv(path, index=False)
    print(f"wrote {path}", flush=True)


def first_of_every_class(labels: torch.Tensor) -> np.ndarray:
    """Where the first image of every class stands among `labels`, in the order of the images."""
    labels = labels.cpu().numpy()
    return np.sort([int(np.argmax(labels == c)) for c in np.unique(labels)])


@torch.no_grad()
def annealed_examples(run) -> None:
    path = OUT / "examples" / "annealed_views.npz"
    from ebm.annealed.eval import conditions
    from ebm.annealed.train import probe_images
    from ebm.annealed.warp import OWNS, Warp
    cfg = Config.from_yaml(run.config_path)
    device = utils.pick_device("auto")
    images, warp = probe_images(cfg, "test", device), Warp(cfg.annealed, cfg.data, device)
    labels = images.y[:SHOWN].cpu().numpy()
    kept, out = first_of_every_class(images.y[:SHOWN]), {}
    for i, (kind, value, _) in enumerate(conditions(cfg.annealed)):       # the poses as ebm.annealed.eval.evaluate draws them
        if not any(abs(value - v) < 1e-9 for v in EXAMPLES[kind]):
            continue
        q = warp.poses(len(images), utils.generator(0, 5, i))
        q[:, OWNS[kind][0]] = warp.value(kind, value)
        out[f"{kind}_{value:g}"] = warp.view(images.x[:SHOWN], q[:SHOWN]).cpu().numpy()[kept]
        pose = q[:SHOWN].cpu()
        out[f"pose_{kind}_{value:g}"] = torch.stack([pose[:, 0] * 180 / torch.pi, pose[:, 1].exp(), pose[:, 2] * warp.half,
                                                     pose[:, 3] * warp.half], 1).numpy()[kept]
    assert len(out) == 2 * sum(map(len, EXAMPLES.values())), sorted(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, labels=labels[kept], **out)
    print(f"wrote {path}", flush=True)


@torch.no_grad()
def linear_examples(run) -> None:
    path = OUT / "examples" / "linear_views.npz"
    cfg, built, model, _ = load(run, IMAGES)
    probe, unit = built.probes["test"], float(model.units[0])            # parameter units per degree
    refs = references(cfg, model, built)
    upright = probe.images.x[probe.idx[:SHOWN]]
    draw = lambda deg: probe.renderer(upright, (torch.as_tensor(deg, device=upright.device, dtype=torch.float32)
                                                * unit).expand(len(upright)).reshape(-1, 1))
    # a model that infers the change itself may count rotations the other way round; the evaluation says which
    sign = -1.0 if int(pd.read_csv(run.path / "eval_test.csv").mirrored.max()) else 1.0
    labels = probe.images.y[probe.idx[:SHOWN]].cpu().numpy()
    kept = first_of_every_class(probe.images.y[probe.idx[:SHOWN]])
    rows, out = torch.arange(len(upright), device=upright.device), {}
    for turn in LINEAR_EXAMPLES:
        x = draw(turn)
        found = descend(model, model.encode(x), cfg.model.descent, refs=refs)
        undone = -sign * found.t_all[rows, found.pred, 0] / unit         # degrees; the view's rotation if it is exact
        left = (turn - undone + 180) % 360 - 180
        out[f"view_{turn:g}"] = x[:, 0].cpu().numpy()[kept]
        out[f"undone_{turn:g}"] = ((undone - turn + 180) % 360 - 180 + turn).cpu().numpy()[kept]   # on the turn's own branch
        out[f"answer_{turn:g}"] = found.pred.cpu().numpy()[kept]
        out[f"back_{turn:g}"] = draw(left)[:, 0].cpu().numpy()[kept]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, labels=labels[kept], **out)
    print(f"wrote {path}", flush=True)


def main() -> None:
    annealed_examples(find_runs(RUNS, ["annealed_supervised"])[0])
    linear_examples(find_runs(RUNS, ["linear_less_supervised"])[0])
    for run in find_runs(RUNS, ["cnn_linear_views"]):
        cnn_search(run)
    for run in find_runs(RUNS, CNN_RUNS):
        cnn_exemplars(run)
    for run in find_runs(RUNS, ["linear_less_supervised"]):
        plain(run)
        landscape(run)


if __name__ == "__main__":
    main()
