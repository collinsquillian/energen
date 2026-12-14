"""fig_landscape.{pdf,png} (Fig. 5 of the report): what the smoothing levels do for the linear model's descent.

    uv run python -m analysis.build.fig_landscape

a, accuracy against the rotation of the view: descent on the energy itself and through the smoothing levels, the CNN
trained on the same views, and that CNN with a grid search over rotations at test time. b, the energy of one view
rotated by 120 degrees along the candidate rotation, with the descent on it, and below where the descents of all views
stop. c, the same through the smoothed energies, one level below the other.
Reads the records of linear_less_supervised and cnn_linear_views (MNIST) and the measurements
image_runs/{plain_descent,landscape,cnn_search}.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from .records import accuracy, descent, landscapes, plain, records, search
from .style import INK_2, LOOK_COLUMN, MODEL, MUTED, OFF, ON, SAME, SEARCHED, WASH, WITHOUT, band

WIDTH = 7.0                                             # width of the text block, inches


def build(report: Path = paths.REPORT) -> None:
    L = landscapes()
    deg, answer, k = L["deg"], -L["turn"], L["example"]
    view, n = L["views"][:, k], len(L["sigma"])
    own_end, own_plain = L["ends"][:, L["shown"][k]], L["plain_end"][L["shown"][k]]
    at = lambda land, t: float(np.interp(t, deg, land))
    bins = np.arange(-180, 181, 10)
    share = lambda t: np.histogram(t, bins)[0] / len(t) * 100
    with plt.rc_context(LOOK_COLUMN):
        fig = plt.figure(figsize=(WIDTH, 2.0), layout="constrained")
        grid = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.6, 1.6], height_ratios=[2.1, 1])   # b and c equally wide

        def marks(ax, top: float) -> None:
            for t, label in ((0, "start"), (answer, "answer")):
                ax.axvline(t, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
                ax.text(t, top, label, ha="center", va="bottom", fontsize=7, color=MUTED)
            ax.set_yticks([])
            ax.grid(False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(labelbottom=False)

        def stops(cell, ax, t, color: str):
            """Where the descents of all views stop."""
            below = fig.add_subplot(cell, sharex=ax)
            below.stairs(share(t), bins, fill=True, color=color, lw=0, zorder=2)
            for line in (0, answer):
                below.axvline(line, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
            below.set_xlim(-180, 180)
            below.set_xticks([-180, -90, 0, 90, 180])
            below.set_xlabel("candidate rotation $t$ (°)")
            below.set_yticks([0, 15, 30])
            below.set_ylim(0, 32)
            return below

        # a: accuracy of the two descents and of a CNN
        ax = fig.add_subplot(grid[:, 0])
        ax.axvspan(-60, 60, color=WASH, lw=0, zorder=0)
        band(ax, accuracy(plain("linear_less_supervised"), ["rotation"]), "rotation", **OFF)
        band(ax, accuracy(records("cnn_linear_views"), ["rotation"]), "rotation", **SAME)
        band(ax, accuracy(descent(records("linear_less_supervised")), ["rotation"]), "rotation", **ON)
        band(ax, accuracy(search(), ["rotation"]), "rotation", True, **SEARCHED)
        ax.set_title("a  Classification accuracy", loc="left", fontweight="bold")
        ax.set_xlabel("rotation of the view (°)")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_ylabel("correct (%)")
        ax.set_ylim(0, 100)
        ax.text(0, 4, "training\nrange", ha="center", va="bottom", fontsize=7, color=MUTED)

        # b: descent on the energy itself
        ax = fig.add_subplot(grid[0, 1])
        land = view[-1]
        ax.plot(deg, land, color=INK_2, lw=1.0, zorder=2)
        walk = (deg >= min(0, own_plain)) & (deg <= max(0, own_plain))
        ax.plot(deg[walk], land[walk], color=WITHOUT, lw=1.8, zorder=3)
        ax.plot([0], [at(land, 0)], "o", color=INK_2, ms=3, zorder=4)
        ax.plot([own_plain], [at(land, own_plain)], "o", color=WITHOUT, ms=3.6, mec="white", mew=0.5, zorder=4)
        low, top = float(land.min()), float(land.max())
        ax.set_ylim(low - 0.08 * (top - low), top + 0.2 * (top - low))
        marks(ax, top + 0.06 * (top - low))
        ax.set_title("b  Descent on the original energy", loc="left", fontweight="bold")
        ax.set_ylabel("energy")
        stops(grid[1, 1], ax, L["plain_end"], WITHOUT).set_ylabel("stops (% of views)")

        # c: descent through the smoothed energies, one level below the other
        ax = fig.add_subplot(grid[0, 2])
        path = [(0.0, None)]
        for i, (land, sigma) in enumerate(zip(view, L["sigma"])):
            land = (land - land.min()) / (land.max() - land.min()) * 0.8 + (n - 1 - i)
            ax.plot(deg, land, color=INK_2, lw=1.0 if not sigma else 0.7)
            ax.text(186, n - 1 - i + 0.35, f"$\\sigma$ = {int(float(sigma) + 0.5)}°" if sigma else "energy", fontsize=7,
                    va="center", color=INK_2)
            a, b = path[-1][0], float(own_end[i])
            walk = (deg >= min(a, b)) & (deg <= max(a, b))
            ax.plot(deg[walk], land[walk], color=MODEL, lw=1.8, zorder=3)
            if i:                                                # the next level starts where the last one stopped
                ax.plot([a, a], [path[-1][1], at(land, a)], color=MODEL, lw=0.8, zorder=3)
            else:
                ax.plot([0], [at(land, 0)], "o", color=INK_2, ms=3, zorder=5)
            ax.plot([b], [at(land, b)], "o", color=MODEL, ms=3.6, mec="white", mew=0.5, zorder=4)
            path.append((b, at(land, b)))
        ax.set_ylim(-0.1, n + 0.5)
        marks(ax, n + 0.06)
        ax.set_title("c  Descent on the smoothed energy", loc="left", fontweight="bold")
        stops(grid[1, 2], ax, L["ends"][-1], MODEL).tick_params(labelleft=False)

        handles = [plt.Line2D([], [], **OFF, label="descent on the original energy"),
                   plt.Line2D([], [], **ON, label="descent on the smoothed energy"),
                   plt.Line2D([], [], **SAME, label="CNN"),
                   plt.Line2D([], [], **SEARCHED, label="CNN + grid search")]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, handlelength=2.4, columnspacing=1.6)
        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_landscape.pdf")
        fig.savefig(report / "figures" / "fig_landscape.png", dpi=200)
        plt.close(fig)
    print("wrote fig_landscape.pdf")


if __name__ == "__main__":
    build()
