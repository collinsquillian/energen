"""fig_annealed.{pdf,png} (Fig. 7 of the report): accuracy of the annealed model along each kind of change, on MNIST.

    uv run python -m analysis.build.fig_annealed

One panel for rotation, zoom and shift: the model with one descent and without it, the CNN trained on the same views
and the CNN trained on every tested pose. Below the legend, six test views as the evaluation draws them, each with its
whole pose: one kind of change set beyond its span (bold, the panel above it), the other two drawn within theirs.
Reads the records of annealed_supervised, cnn_annealed_views and cnn_annealed_views_every_pose and the measurement
image_runs/examples/annealed_views.npz.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from .records import accuracy, records
from .style import EVERY, LOOK_COLUMN, MUTED, OFF, ON, SAME, WASH, band

LABELS = {"rotation": "rotation", "zoom": "scaling", "shift": "translation"}
KINDS = {"rotation": "rotation (°)", "zoom": "scaling (factor)", "shift": "translation (pixels)"}
DIGIT = {"rotation": 4, "zoom": 2, "shift": 7}                    # the class of the test image shown under each panel
SHOWN = {"rotation": ["rotation_-150", "rotation_150"], "zoom": ["zoom_0.55", "zoom_1.5"], "shift": ["shift_-6", "shift_6"]}


def build(report: Path = paths.REPORT) -> None:
    a, views, pose = (records(r) for r in ("annealed_supervised", "cnn_annealed_views", "cnn_annealed_views_every_pose"))
    shown = np.load(paths.measurement("image_runs/examples/annealed_views.npz"))
    minus = lambda text: text.replace("-", "−")
    with plt.rc_context(LOOK_COLUMN):
        fig = plt.figure(figsize=(3.35, 2.40), layout="constrained")
        grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.27, 0.62])
        axes = []
        for j, (kind, tag) in enumerate(zip(KINDS, "abc")):
            ax = fig.add_subplot(grid[0, j], sharey=axes[0] if axes else None)
            axes.append(ax)
            of = lambda r, c="correct": accuracy(r[r.kind == kind], ["value"], c)
            inside = a[(a.kind == kind) & a.inside].value
            wrap = kind == "rotation"
            ax.axvspan(inside.min(), inside.max(), color=WASH, lw=0, zorder=0)
            band(ax, of(pose), "value", wrap, **EVERY)
            band(ax, of(a, "first_look"), "value", wrap, **OFF)
            band(ax, of(views), "value", wrap, **SAME)
            band(ax, of(a), "value", wrap, **ON)
            ax.set_title(f"{tag}  {LABELS[kind].capitalize()}", loc="left", fontweight="bold")
            ax.set_xlabel(KINDS[kind])
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.tick_params(labelleft=j == 0)
            if wrap:
                ax.set_xticks([-180, 0, 180])
            # two test views under the panel (below the legend), with the three changes each of them combines
            top = fig.add_subplot(grid[2, j])
            top.axis("off")
            for centre, key in zip((0.26, 0.76), SHOWN[kind]):
                image = int(np.argmax(shown["labels"] == DIGIT[kind]))
                box = top.inset_axes([centre - 0.22, 0.52, 0.44, 0.48])
                box.imshow(shown[key][image, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                box.set_anchor("S")
                box.set_xticks([])
                box.set_yticks([])
                for side in box.spines.values():
                    side.set(visible=True, linewidth=0.4, color=MUTED)
                turn, zoom, x, y = shown[f"pose_{key}"][image]
                lines = {"rotation": f"{turn:.0f}°", "zoom": f"×{zoom:.2f}", "shift": f"{x:.0f}, {y:.0f} px"}
                for row, (name, text) in enumerate(lines.items()):
                    top.text(centre, 0.39 - 0.18 * row, minus(text), ha="center", va="center", fontsize=6.5,
                             fontweight="bold" if name == kind else "normal", transform=top.transAxes)
                    if j == 0 and centre < 0.5:
                        top.text(-0.08, 0.39 - 0.18 * row, LABELS[name], ha="right", va="center", fontsize=6.5, color=MUTED,
                                 transform=top.transAxes)
        axes[0].set_ylabel("correct (%)")
        handles = [plt.Line2D([], [], **ON, label="energy descent"), plt.Line2D([], [], **SAME, label="CNN (same views)"),
                   plt.Line2D([], [], **OFF, label="without descent"), plt.Line2D([], [], **EVERY, label="CNN (oracle)")]
        key = fig.add_subplot(grid[1, :])
        key.axis("off")
        key.legend(handles=handles, loc="center", ncols=2, handlelength=2.4, columnspacing=1.8, borderaxespad=0)
        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_annealed.pdf")
        fig.savefig(report / "figures" / "fig_annealed.png", dpi=200)
        plt.close(fig)
    print("wrote fig_annealed.pdf")


if __name__ == "__main__":
    build()
