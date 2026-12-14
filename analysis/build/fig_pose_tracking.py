"""fig_pose_tracking.{pdf,png} (Fig. 6 of the report): how well the linear model undoes rotations it was not trained on.

    uv run python -m analysis.build.fig_pose_tracking

a, error of the rotation the descent undoes against the rotation of the view, on MNIST, Fashion-MNIST and KMNIST (for
MNIST also the raw error, which counts each image's own tilt against its class as well). b, that error outside the
training range against the accuracy there, read from one prototype per class and from 1,000 exemplars. Below the
legend, three MNIST test views outside the range, each next to the same view turned back by the rotation the descent
undoes. The figure has the size, the fonts and the three bands (panels, legend, example views) of fig_annealed.py,
because the two stand next to each other at the foot of a page.
Reads the records of linear_{less_,}supervised{,_fashion,_kmnist} and the measurement
image_runs/examples/linear_views.npz.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import paths
from .records import seed_records, summarize_linear
from .style import INK_2, LOOK_COLUMN, MODEL, MODEL_LESS, MUTED, WASH, band, over_seeds

EXAMPLE_VIEWS = ((-150.0, 4), (120.0, 2), (180.0, 7))   # rotation and class of the views shown: the first test image
                                                        # of each class, the three images of fig_annealed.py


def build(report: Path = paths.REPORT) -> None:
    datasets = [
        ("linear_less_supervised", "linear_supervised", "MNIST", MODEL, "-"),
        ("linear_less_supervised_fashion", "linear_supervised_fashion", "Fashion-MNIST", MODEL_LESS, "--"),
        ("linear_less_supervised_kmnist", "linear_supervised_kmnist", "KMNIST", INK_2, "-."),
    ]
    minus = lambda text: text.replace("-", "\u2212")
    with plt.rc_context(LOOK_COLUMN):
        fig = plt.figure(figsize=(3.35, 2.40), layout="constrained")
        grid = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.27, 0.62])
        panels = grid[0].subgridspec(1, 2, width_ratios=[1.18, 1.0])
        ax1, ax2 = fig.add_subplot(panels[0]), fig.add_subplot(panels[1])
        ax1.axvspan(-60, 60, color=WASH, lw=0, zorder=0)
        ax1.set_xticks([-180, -90, 0, 90, 180])
        ax1.set_xlim(-180, 180)

        for r_less, r_sup, label, col, ls in datasets:
            per_seed = []
            for df in seed_records(r_less):
                sub = df[df["readout"] == "descent"]
                g = sub.groupby(["rotation", "seed"], as_index=False)[["err_rotation", "rel_rotation", "n", "n_rel"]].sum()
                g["mean_err"] = g["err_rotation"] / g["n"]
                g["mean_rel"] = np.where(g["n_rel"] > 0, g["rel_rotation"] / g["n_rel"], 0.0)
                per_seed.append(g)
            cat = pd.concat(per_seed, ignore_index=True)
            band(ax1, over_seeds(cat, "rotation", "mean_rel"), "rotation", True, color=col, lw=1.35, ls=ls, label=label)
            if r_less == "linear_less_supervised":
                band(ax1, over_seeds(cat, "rotation", "mean_err"), "rotation", True, color=MUTED, lw=1.0, ls=":", label="MNIST (raw)")

            st_ex = summarize_linear(r_less, "descent")
            st_pr = summarize_linear(r_sup, "descent")
            e_ex, a_ex = st_ex["rel_out"][0], st_ex["out"][0]
            e_pr, a_pr = st_pr["rel_out"][0], st_pr["out"][0]
            ax2.annotate("", xy=(e_ex, a_ex), xytext=(e_pr, a_pr),
                         arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=3, shrinkB=3))
            ax2.scatter([e_pr], [a_pr], color="white", edgecolor=col, s=24, lw=1.2, zorder=3)
            ax2.scatter([e_ex], [a_ex], color=col, s=26, zorder=4)

        ax1.set_title("a  OOD pose-undoing error", loc="left", fontweight="bold")
        ax1.set_xlabel("view rotation (°)")
        ax1.set_ylabel("undoing error (°)")
        ax1.set_ylim(0, 42)
        ax1.text(0, 34, "seen\n±60°", ha="center", va="bottom", fontsize=6.6, color=MUTED)

        ax2.set_title("b  Undoing vs. OOD acc.", loc="left", fontweight="bold")
        ax2.set_xlabel("OOD undoing error (°)")
        ax2.set_ylabel("OOD accuracy (%)")
        ax2.set_xlim(90, -4)
        ax2.set_ylim(18, 97)

        # one legend for both panels, in the band between the panels and the views: the lines of the datasets (their
        # colours also mark the points of b), then the two readouts of b
        handles, labels = ax1.get_legend_handles_labels()
        dot = dict(marker="o", ls="", markersize=4.6, markeredgewidth=1.1, markeredgecolor=INK_2)
        handles += [plt.Line2D([], [], markerfacecolor="white", **dot), plt.Line2D([], [], markerfacecolor=INK_2, **dot)]
        labels += ["1 prototype per class", "1,000 exemplars"]
        key = fig.add_subplot(grid[1])
        key.axis("off")
        key.legend(handles, labels, loc="center", ncols=3, handlelength=2.0, columnspacing=1.2, handletextpad=0.5, borderaxespad=0)

        # three MNIST test views outside the training range, each next to the same view turned back by the rotation
        # that the descent of the test undoes for it
        shown = np.load(paths.measurement("image_runs/examples/linear_views.npz"))
        strip = fig.add_subplot(grid[2])
        strip.axis("off")
        size, gap, apart = 0.10, 0.045, 0.11                     # width of a picture, of the arrow, room between two pairs
        pitch = 2 * size + gap + apart
        for k, (turn, digit) in enumerate(EXAMPLE_VIEWS):
            image = int(np.argmax(shown["labels"] == digit))
            assert shown[f"answer_{turn:g}"][image] == digit, f"the view of digit {digit} is misread; the caption says otherwise"
            centre = 0.5 + (k - (len(EXAMPLE_VIEWS) - 1) / 2) * pitch            # the pairs are centred over the width
            undone = shown[f"undone_{turn:g}"][image]
            for side, name, word, angle in ((-1, "view", "rotated", turn), (1, "back", "undone", undone)):
                x = centre + side * (size + gap) / 2
                box = strip.inset_axes([x - size / 2, 0.45, size, 0.55])
                box.imshow(shown[f"{name}_{turn:g}"][image], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                box.set_anchor("S")
                box.set_xticks([])
                box.set_yticks([])
                for edge in box.spines.values():
                    edge.set(visible=True, linewidth=0.4, color=MUTED)
                strip.text(x, 0.33, word, ha="center", va="center", fontsize=6.5, color=MUTED, transform=strip.transAxes)
                strip.text(x, 0.19, minus(f"{angle:.0f}°"), ha="center", va="center", fontsize=6.5, transform=strip.transAxes)
            strip.annotate("", xy=(centre + gap / 2 - 0.004, 0.62), xytext=(centre - gap / 2 + 0.004, 0.62), xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->", color=INK_2, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=5))
        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_pose_tracking.pdf")
        fig.savefig(report / "figures" / "fig_pose_tracking.png", dpi=220)
        plt.close(fig)
    print("wrote fig_pose_tracking.pdf")


if __name__ == "__main__":
    build()
