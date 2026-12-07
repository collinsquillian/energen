"""Measurements on the saved linear runs that their records do not hold, for the interim report.

    uv run python writing/interim/measure.py        # from inside energen/; files that exist are kept

Writes into results/interim/ (read by results.py), nothing into the runs:
    plain_descent/<run>_s<seed>_blur0.csv   test records of the descent without smoothing levels (blur_levels 0);
                                            the less supervised runs on 500 test images per angle (their 1,000
                                            references make the evaluation slow), the supervised on their 2,000
    landscape/<run>_s<seed>.npz             test views rotated by TURN degrees, each against the reference of its
                                            own class that fits it best: the energy along the candidate rotation at
                                            every smoothing level (mean of the views, and the first SHOWN views
                                            one by one, with their images), and where the descent stops at each level
    cnn_search/<run>_s<seed>.csv            the CNN baseline given a search over rotations at test time: the test view
                                            itself is turned by each of CANDIDATES angles (resampled, as a warp of the
                                            view would do) and the answer the CNN is most sure of counts; 500 test
                                            images per angle. pick: direct = the view as given, search = the search,
                                            search_upright = the same with every candidate rendered from the upright
                                            original (one resampling; not available at test time, a check)
    examples/annealed_views.npz             test views of the annealed model's evaluation, as it draws them: for the
                                            conditions of EXAMPLES (one kind of change set to a value, the others drawn
                                            within their training spans) the first SHOWN test images; key <kind>_<value>,
                                            and under pose_<kind>_<value> the pose of each view: rotation (degrees),
                                            zoom (factor), shift sideways and upwards (pixels)
"""
from __future__ import annotations

import os
from pathlib import Path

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

# The interim report measured the base runs of an earlier cluster pass; the final report measures experiments/cluster
# (writing/report/rebuild.sh sets MEASURE_RUNS=experiments/cluster and MEASURE_OUT=results/report_2d).
RUNS = Path(os.environ.get("MEASURE_RUNS", Path.home() / "Downloads/linear"))
OUT = Path(os.environ.get("MEASURE_OUT", "results/interim"))
TURN = 120.0                                            # rotation of the views of the landscape, degrees
SHOWN = 60                                              # views whose own curves are kept
IMAGES = {"linear_supervised": 2000, "linear_less_supervised": 500}
CANDIDATES = 36                                         # rotations the CNN's search tries, evenly round the circle
ANNEALED = Path(os.environ.get("MEASURE_RUNS", Path.home() / "Downloads/annealed"))
EXAMPLES = {"rotation": [-150, -75, 0, 75, 150], "zoom": [0.55, 0.7692307692307692, 1.0, 1.3, 1.5],
            "shift": [-6.0, -3.0, 0.0, 3.0, 6.0]}       # test values whose views Fig. 3 shows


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
    if path.exists():
        return
    cfg, built, model, step = load(run, IMAGES[run.name])
    cfg.model.descent.blur_levels = 0
    records = evaluate(model, built.probes["test"], cfg.model.descent, "test", step, refs=references(cfg, model, built))
    path.parent.mkdir(parents=True, exist_ok=True)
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
    if path.exists():
        return
    cfg, built, model, _ = load(run, 500)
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
    np.savez(path, deg=deg.cpu().numpy(), curves=curves.mean(1).cpu().numpy(),
             views=curves[:, :SHOWN].cpu().numpy(), images=x[:SHOWN].cpu().numpy(), labels=y[:SHOWN].cpu().numpy(),
             lowest=deg[curves[-1].argmin(1)].cpu().numpy(),             # where the energy itself is lowest, per view
             sigma=np.array([float(b[0]) / unit if b is not None else 0.0 for b, _ in schedule]),
             ends=ends.cpu().numpy(), plain_end=plain_end.cpu().numpy(), turn=TURN, mirrored=mirrored)
    print(f"wrote {path}", flush=True)


@torch.no_grad()
def cnn_search(run) -> None:
    path = OUT / "cnn_search" / f"{run.name}_s{run.seed}.csv"
    if path.exists():
        return
    cfg = Config.from_yaml(run.config_path)
    cfg.data.eval_images = 500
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
    n, hit = torch.zeros(G), {k: torch.zeros(G) for k in ("direct", "search", "search_upright")}
    for v in probe:
        as_given = model(v.x)
        ones = torch.ones(len(v.x), 1, device=device)
        turned = [model(render(v.x * 255, ones * c, r.kinds, r.mask, r.samples, 0.0)) for c in turns]
        upright = [model(r(probe.images.x[v.idx], v.phi + c)) for c in turns]
        state = v.state.cpu()
        n.index_add_(0, state, torch.ones(len(state)))
        for pick, pred in (("direct", as_given.argmax(1)), ("search", sure(torch.stack([as_given] + turned))),
                           ("search_upright", sure(torch.stack([as_given] + upright)))):
            hit[pick].index_add_(0, state, (pred == v.y).float().cpu())
    frames = [pd.DataFrame({"run": run.name, "seed": run.seed, "pick": pick, "rotation": probe.grid[:, 0].numpy(),
                            "tag": [TAGS[t] for t in probe.tags.cpu().tolist()], "n": n.numpy(), "correct": h.numpy()})
              for pick, h in hit.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(path, index=False)
    print(f"wrote {path}", flush=True)


@torch.no_grad()
def annealed_examples(run) -> None:
    path = OUT / "examples" / "annealed_views.npz"
    if path.exists():
        return
    from ebm.annealed.eval import conditions
    from ebm.annealed.train import probe_images
    from ebm.annealed.warp import OWNS, Warp
    cfg = Config.from_yaml(run.config_path)
    device = utils.pick_device("auto")
    images, warp = probe_images(cfg, "test", device), Warp(cfg.annealed, cfg.data, device)
    out = {}
    for i, (kind, value, _) in enumerate(conditions(cfg.annealed)):       # the poses as ebm.annealed.eval.evaluate draws them
        if not any(abs(value - v) < 1e-9 for v in EXAMPLES[kind]):
            continue
        q = warp.poses(len(images), utils.generator(0, 5, i))
        q[:, OWNS[kind][0]] = warp.value(kind, value)
        out[f"{kind}_{value:g}"] = warp.view(images.x[:SHOWN], q[:SHOWN]).cpu().numpy()
        pose = q[:SHOWN].cpu()
        out[f"pose_{kind}_{value:g}"] = torch.stack([pose[:, 0] * 180 / torch.pi, pose[:, 1].exp(), pose[:, 2] * warp.half,
                                                     pose[:, 3] * warp.half], 1).numpy()
    assert len(out) == 2 * sum(map(len, EXAMPLES.values())), sorted(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, labels=images.y[:SHOWN].cpu().numpy(), **out)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    annealed_examples(find_runs(ANNEALED, ["annealed_supervised"])[0])
    for run in find_runs(RUNS, ["cnn_linear_views"]):
        cnn_search(run)
    for run in find_runs(RUNS, list(IMAGES)):
        plain(run)
        if run.name == "linear_less_supervised":
            landscape(run)
