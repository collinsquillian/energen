"""The 3D panels of the deck (model III), drawn from the report's runs in the deck's colours,
without titles, panel letters or legends (the slides typeset those), each at the size it is shown.

    demo/python.sh demo/figures3d.py        (called by sync-figures.sh when this file is newer than its PNGs)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
ENERGEN = Path(os.environ.get("ENERGEN_DIR", HERE.parents[3])).resolve()
os.chdir(ENERGEN)
sys.path.insert(0, str(ENERGEN))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcache")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.build import records, style  # noqa: E402

BLUE, RED, VIEWS, EVERY = "#1f6fd0", "#c8443c", "#444444", "#9aa5b1"
CLIP, CLAUDE, HAIKU = "#756bb1", "#c51b8a", "#ef8fc4"
WASH = "#f0efec"
PT = 1 / 72
LOOK = {**style.LOOK, "font.size": 11, "axes.labelsize": 11.5, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 4, "ytick.major.size": 4}


def tilt_curve(run: str, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Per tilt (0 to 180 degrees): the share in % over the seeds that have an evaluation, weighted by views."""
    sweeps = records.load_sim3d_sweeps(run, column)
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
        # the curves of panel a of the report's fig_sim3d_and_tax but the no-distill model (on the blue curve) and the CNN of view pairs,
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
        # from panel b of the report's fig_sim3d_and_tax: the tilt undone, and the whole pose (tilt, zoom, shift) undone
        ax.plot(*tilt_curve("sim3d_vol_extrap_128", "close"), color=BLUE, ls=(0, (2, 1.5)), lw=1.8)
        ax.plot(*tilt_curve("sim3d_vol_extrap_128", "close_tilt"), color=BLUE, lw=2.4)
        ax.set_yticks([0, 25, 50, 75, 100])
        save(fig, "model3_upright")


if __name__ == "__main__":
    model3()
