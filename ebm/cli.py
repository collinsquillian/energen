"""The `energen` command. Run it from inside energen/, where configs/ and data/ live.

    uv run energen data --config configs/rung1_mnist.yaml    download + sanity figure
    uv run energen run  --config configs/rung1_mnist.yaml    set up a run

`run` only sets up the run so far (config, seed, device, run dir, data); the
model and the train/eval logic are not written yet.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from . import utils
from .config import Config
from .data import TAGS, Data, build_data, download, render

TAG_COLORS = ("tab:green", "tab:orange", "tab:red")


def figure(data: Data, path: Path, pairs: int = 8, strip: int = 24) -> None:
    """Top: training pairs with their three transformations. Bottom: one val image over the eval grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = data.train.batch(0)
    deg = lambda t: f"{round(math.degrees(t[0])) + 0:+d}°"    # + 0 turns -0 into 0
    probe = data.probes["val"]
    first = probe.images.x[probe.idx[:1]].expand(len(probe.states), -1, -1, -1)
    views = render(first, probe.states, data.kinds, data.train.mask)
    stride = max(1, len(probe.states) // strip)
    cols = max(pairs, len(range(0, len(probe.states), stride)))

    fig, axes = plt.subplots(3, cols, figsize=(1.2 * cols, 4.6))
    for ax in axes.flat:
        ax.axis("off")
    for j in range(pairs):
        axes[0, j].imshow(b.x_a[j, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(f"$\\varphi_a$={deg(b.phi_a[j])}  $t_a$={deg(b.t_a[j])}", fontsize=6)
        axes[1, j].imshow(b.x_b[j, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        axes[1, j].set_title(f"$\\varphi_b$={deg(b.phi_b[j])}  $t_b$={deg(b.t_b[j])}\n"
                             f"$t_{{ab}}$={deg(b.t_ab[j])}", fontsize=6)
    for j, s in enumerate(range(0, len(probe.states), stride)):
        tag = probe.tags[s].item()
        axes[2, j].imshow(views[s, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        axes[2, j].set_title(f"{probe.grid[s, 0]:+.0f}°\n{TAGS[tag]}", fontsize=6, color=TAG_COLORS[tag])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def data(args: argparse.Namespace) -> None:
    """Download the dataset a config names and draw a sanity figure of its views.

    Run once per dataset on a machine with internet (on the cluster: the login
    node; the data root is on the shared filesystem).
    """
    cfg = Config.from_yaml(args.config)
    download(cfg.data.dataset, cfg.data.root)
    built = build_data(cfg, "cpu")
    print(f"{cfg.data.dataset} under {cfg.data.root}: "
          + ", ".join(f"{s} {len(pr.images)}" for s, pr in built.probes.items()))
    for split, probe in built.probes.items():
        print(f"  {split} per class: {probe.images.y.bincount().tolist()}")
    if not args.no_figure:
        path = Path("results/figures") / f"data_{cfg.data.dataset}.pdf"
        figure(built, path)
        print(f"figure: {path}")


def run(args: argparse.Namespace) -> None:
    cfg = Config.from_yaml(args.config)
    for k in ("name", "seed", "device"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)

    utils.seed_everything(cfg.seed)
    device = utils.pick_device(cfg.device)
    log = utils.get_logger(cfg.run_dir)
    log.info(f"run='{cfg.name}' dataset={cfg.data.dataset} device={device}")

    built = build_data(cfg, device)
    log.info(f"train: {len(built.train.images)} images, {built.train.steps_per_epoch} steps/epoch")
    for split, probe in built.probes.items():
        counts = probe.tags.bincount(minlength=len(TAGS)).tolist()
        states = ", ".join(f"{n} {tag}" for tag, n in zip(TAGS, counts))
        log.info(f"probe {split}: {len(probe.idx)} images x {len(probe.states)} states ({states})")

    # TODO: build model, train, evaluate.
    log.info("setup complete; no model defined yet")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="energen", description="energen experiments; run from inside energen/")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data", help="download the dataset a config names and draw a sanity figure")
    d.add_argument("--config", required=True)
    d.add_argument("--no-figure", action="store_true")
    d.set_defaults(func=data)

    r = sub.add_parser("run", help="set up a run from a config (model and training not written yet)")
    r.add_argument("--config", required=True)
    r.add_argument("--name")
    r.add_argument("--seed", type=int)
    r.add_argument("--device")
    r.set_defaults(func=run)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
