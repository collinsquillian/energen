"""The 3D panels of the deck (model III and result III), drawn from the report's runs in the deck's colours,
without titles, panel letters or legends (the slides typeset those), each at the size it is shown.

    demo/python.sh demo/figures3d.py        (called by sync-figures.sh when this file is newer than its PNGs)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
ENERGEN = Path(os.environ.get("ENERGEN_DIR", HERE.parents[1] / "energen")).resolve()
os.chdir(ENERGEN)
sys.path.insert(0, str(ENERGEN / "writing/report/figures"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import make_report_assets as report  # noqa: E402

BLUE, RED, VIEWS, EVERY = "#1f6fd0", "#c8443c", "#444444", "#9aa5b1"
PAIRS, CLIP, CLAUDE, HAIKU = "#d95f02", "#756bb1", "#c51b8a", "#ef8fc4"
GREY, WASH = "#6c757d", "#f0efec"
PT = 1 / 72
LOOK = {**report.LOOK, "font.size": 11, "axes.labelsize": 11.5, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 4, "ytick.major.size": 4}


def tilt_curve(run: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Per tilt (0 to 180 degrees): the share in % over the seeds that have an evaluation, weighted by views."""
    sweeps = report.load_sim3d_sweeps(run, column)
    tilt = sweeps[sweeps["op"] == "tilt"].assign(hit=lambda d: d["val_pct"] * d["n"])
    by = tilt.groupby("value")[["hit", "n"]].sum()
    return by.index.to_numpy(), (by["hit"] / by["n"]).to_numpy()


def tilt_axes(ax, ylabel: str, low: float = 0) -> None:
    ax.axvspan(0, 30, color=WASH, lw=0, zorder=0)
    ax.set_xlim(0, 180)
    ax.set_xticks([0, 60, 120, 180])
    ax.set_ylim(low, 100)
    ax.set_xlabel("tilt (°)")
    ax.set_ylabel(ylabel)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=500)
    plt.close(fig)
    print(f"wrote figures/{name}.png")


def model3() -> None:
    """Accuracy along the tilt, and the share of views the descent returns to within 30 degrees of upright."""
    size = (228 * PT, 172 * PT)
    with plt.rc_context(LOOK):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        tilt_axes(ax, "correct (%)")
        # the curves of the report's Fig. 6a but the no-distill model (on the blue curve) and the CNN of view pairs,
        # and Claude Haiku 5.5 with the same 30 examples as Opus (a run of the report not in that figure)
        for run, column, style in [
            ("sim3d_cnn_every_pose_128", "accuracy", dict(color=EVERY, ls=(0, (1, 1.4)), lw=2.4)),
            ("clip_l14_sim3d_128_probe", "accuracy", dict(color=CLIP, lw=1.5)),
            ("vlm_opus_sim3d_128_examples", "accuracy", dict(color=CLAUDE, ls=(0, (4, 1.5)), lw=1.5)),
            ("vlm_haiku_sim3d_128_examples", "accuracy", dict(color=HAIKU, ls=(0, (1.5, 1.2)), lw=1.6)),
            ("sim3d_vol_extrap_128", "first_look", dict(color=RED, ls=(0, (3, 2)), lw=1.6)),
            ("sim3d_cnn_usual_128", "accuracy", dict(color=VIEWS, lw=1.6)),
            ("sim3d_vol_extrap_128", "accuracy", dict(color=BLUE, lw=2.4)),
        ]:
            ax.plot(*tilt_curve(run, column), **style)
        ax.set_yticks([0, 25, 50, 75, 100])
        save(fig, "model3_tilt")

        fig, ax = plt.subplots(figsize=size, layout="constrained")
        tilt_axes(ax, "pose undone (%)")
        # from the report's Fig. 6b: the tilt undone, and the whole pose (tilt, zoom, shift) undone
        ax.plot(*tilt_curve("sim3d_vol_extrap_128", "close"), color=BLUE, ls=(0, (2, 1.5)), lw=1.8)
        ax.plot(*tilt_curve("sim3d_vol_extrap_128", "close_tilt"), color=BLUE, lw=2.4)
        ax.set_yticks([0, 25, 50, 75, 100])
        save(fig, "model3_upright")


# The report's Table 3a (sim3d, 128 px): accuracy within the upright cap and beyond the spans, the strongest of each kind.
REGIMES = ["upright (≤30°)", "tilt (>30°)", "all beyond", "all at once"]
BEYOND = [
    ("CNN, same views", VIEWS, (92.9, 40.0, 55.8, 28.7)),
    ("Claude Opus 5.5", CLAUDE, (79.5, 53.2, 60.7, 45.5)),
    ("CLIP ViT-L/14", CLIP, (86.3, 57.4, 65.7, 51.1)),
    ("CNN, oracle", EVERY, (84.1, 83.3, 81.9, 79.3)),
    ("CNN, pairs + distillation", PAIRS, (91.4, 88.1, 86.6, 79.4)),
    ("energy descent", BLUE, (93.1, 88.7, 86.6, 75.1)),
]


def cost() -> list[tuple[str, float, float]]:
    """Accuracy within the spans of the CNN shown every pose and of energy descent, less that of the CNN shown
    the training views (points): the report's Fig. 9d."""
    pick = lambda run, file="eval_test.csv": report.summarize_annealed(run, file)["in"][0]
    sim = lambda run: report.summarize_sim3d_config(run)["in"][0]
    rows = [
        ("MNIST", pick("cnn_annealed_views"), pick("cnn_annealed_views_every_pose"),
         pick("annealed_supervised", "eval_test.csv")),
        ("CIFAR-10", pick("cnn_annealed_views_resnet_cifar"), pick("cnn_annealed_views_every_pose_resnet_cifar"),
         pick("annealed_supervised_resnet_cifar", "eval_test_starts4sum.csv")),
        ("STL-10", pick("cnn_annealed_views_resnet96_stl10"), pick("cnn_annealed_views_every_pose_resnet96_stl10"),
         pick("annealed_supervised_resnet96_stl10", "eval_test_starts4sum.csv")),
        ("3D objects", sim("sim3d_cnn_usual_128"), sim("sim3d_cnn_every_pose_128"), sim("sim3d_vol_extrap_128_long")),
    ]
    return [(name, every - views, ebm - views) for name, views, every, ebm in rows]


def result3() -> None:
    with plt.rc_context(LOOK):
        fig, ax = plt.subplots(figsize=(540 * PT, 260 * PT), layout="constrained")
        x, wide = np.arange(len(REGIMES)), 0.13
        ax.axvline(0.5, color="#d5dbe1", lw=0.9, ls=(0, (3, 2.5)), zorder=1)
        for i, (_, colour, values) in enumerate(BEYOND):
            ax.bar(x + (i - (len(BEYOND) - 1) / 2) * wide, values, width=wide * 0.9, color=colour, zorder=3)
        ax.set_xticks(x, REGIMES)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("correct (%)")
        save(fig, "result3_beyond")

        rows = cost()
        fig, ax = plt.subplots(figsize=(340 * PT, 260 * PT), layout="constrained")
        x = np.arange(len(rows))
        ax.axhline(0, color="#1a1a1a", lw=0.9)
        for shift, colour, values in [(-0.19, EVERY, [r[1] for r in rows]), (0.19, BLUE, [r[2] for r in rows])]:
            ax.bar(x + shift, values, width=0.34, color=colour)
            for at, value in zip(x + shift, values):
                ax.text(at, value + (0.35 if value >= 0 else -0.35), f"{value:+.1f}".replace("-", "−"), ha="center",
                        va="bottom" if value >= 0 else "top", fontsize=10.5, color=GREY)
        ax.set_xticks(x, [r[0] for r in rows])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(-11, 8)
        ax.set_yticks([-10, -5, 0, 5])
        ax.set_ylabel("points")
        save(fig, "result3_cost")
        for name, every, ebm in rows:
            print(f"  {name}: CNN every pose {every:+.2f}, energy descent {ebm:+.2f}")


if __name__ == "__main__":
    model3()
    result3()
