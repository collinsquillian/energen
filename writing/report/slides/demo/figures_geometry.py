"""The right half of the geometry slide, from the report's geometry measurements (results/geometry/measurements.npz),
drawn at the size the slide shows them, without titles (the slide typesets those):

    geom_before.png, geom_after.png   the latent of 480 held-out tilted objects, coloured by class, as the model sees
                                      them (u = 0) and after descent (û): the report's 2D embedding of each
    geom_toilet.png, geom_table.png   the latent of one object spun once about the vertical, coloured by heading:
                                      a toilet goes round once, a table (the same after half a turn) twice

    demo/python.sh demo/figures_geometry.py        (sync-figures.sh calls it when this file is newer than its PNGs)
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
ENERGEN = Path(os.environ.get("ENERGEN_DIR", HERE.parents[1] / "energen")).resolve()
PT = 1 / 72
CLASSES = ["#1f6fd0", "#eb6834", "#1b9e77", "#c51b8a", "#756bb1", "#d4a017", "#444444", "#8fbcf0", "#9aa5b1", "#c8443c"]


def bare(size: tuple[float, float]):
    fig = plt.figure(figsize=(size[0] * PT, size[1] * PT))
    ax = fig.add_axes((0.02, 0.02, 0.96, 0.96))
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set(color="#d5dbe1", linewidth=0.8)
    return fig, ax


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=500)
    plt.close(fig)
    print(f"wrote figures/{name}.png")


def main() -> None:
    g = np.load(ENERGEN / "results/geometry/measurements.npz", allow_pickle=True)
    y = g["cloud3d_y"]
    for name, key in [("geom_before", "cloud3d_emb_raw_2d"), ("geom_after", "cloud3d_emb_can_2d")]:
        fig, ax = bare((150, 150))
        points = g[key]
        ax.scatter(points[:, 0], points[:, 1], s=4.5, c=[CLASSES[c % 10] for c in y], linewidths=0, alpha=0.9)
        ax.margins(0.06)
        save(fig, name)
    for name, key in [("geom_toilet", "loop3d_toilet"), ("geom_table", "loop3d_table")]:
        fig, ax = bare((110, 110))
        loop = np.concatenate([g[key], g[key][:1]])
        heading = np.linspace(0, 1, len(loop))
        segments = np.stack([loop[:-1], loop[1:]], axis=1)
        ax.add_collection(LineCollection(segments, colors=plt.cm.hsv(heading[:-1]), linewidths=2.6, capstyle="round"))
        ax.scatter(*loop[0], s=22, color="white", edgecolors="#1a1a1a", linewidths=1.0, zorder=3)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.margins(0.14)
        save(fig, name)


if __name__ == "__main__":
    main()
