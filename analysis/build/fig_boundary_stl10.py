"""fig_boundary_stl10.{pdf,png} (Fig. 8 of the report): two questions about the annealed model.

    uv run python -m analysis.build.fig_boundary_stl10

a, where its slopes far from upright come from: accuracy outside the training range against the limit set on the
training noise (annealed.reach, in units of the training range), on MNIST. b, whether it carries over to photographs:
STL-10 at three resolutions. One legend for both panels: a line style means the same in both.
Reads the records of annealed_supervised_reach{1,1_25,1_5,2}x and of the STL-10 runs at 32, 64 and 96 pixels.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from .records import FOUR_STARTS, summarize_annealed
from .style import LOOK, MODEL, MODEL_LESS, ORACLE_COL, VIEWS_COL, WITHOUT


def build(report: Path = paths.REPORT) -> None:
    PLAIN_COL = "#d9861a"                                            # the annealed model with the plain network
    style = {                                                        # label -> colour, dashes, marker, open marker
        "EBM, four starts": (MODEL, "-", "o", False),
        "EBM, one descent": (MODEL, (0, (4, 1.6)), "o", True),
        "EBM, without descent": (WITHOUT, (0, (3, 2)), "^", False),
        "EBM, trained without the pose": (MODEL_LESS, "--", "s", False),
        "EBM, plain network": (PLAIN_COL, (0, (5, 1.5, 1, 1.5)), "P", False),
        "CNN (oracle)": (ORACLE_COL, (0, (1, 1.5)), "D", False),
        "CNN (same views)": (VIEWS_COL, "-", "v", False),
    }
    with plt.rc_context(LOOK):
        fig, (ax_reach, ax_stl) = plt.subplots(1, 2, figsize=(3.42, 2.6), layout="constrained")

        def draw(ax, xs, stats, label):
            col, ls, mk, hollow = style[label]
            ym, ys = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
            ax.fill_between(xs, ym - ys, ym + ys, color=col, alpha=0.15, lw=0)
            ax.plot(xs, ym, color=col, lw=1.4, ls=ls, marker=mk, ms=3.2, mfc="white" if hollow else col, mew=0.9, label=label)

        reaches = [(1.0, "annealed_supervised_reach1x"), (1.25, "annealed_supervised_reach1_25x"),
                   (1.5, "annealed_supervised_reach1_5x"), (2.0, "annealed_supervised_reach2x")]
        xs = [r[0] for r in reaches]
        for fname, col_name, label in [
            (FOUR_STARTS, "correct", "EBM, four starts"),
            ("eval_test.csv", "correct", "EBM, one descent"),
            ("eval_test.csv", "first_look", "EBM, without descent"),
        ]:
            draw(ax_reach, xs, [summarize_annealed(r, fname, col_name)["out"] for _, r in reaches], label)
        ax_reach.set_title("a  Limit of the noise", loc="left", fontweight="bold")
        ax_reach.set_xlabel("noised poses reach up to\n(× training range)")
        ax_reach.set_ylabel("accuracy outside the range (%)")
        ax_reach.set_xticks(xs, ["1×", "1.25×", "1.5×", "2×"])
        ax_reach.set_ylim(55, 100)

        res_px = [32, 64, 96]
        for pat, fname, label in [
            ("annealed_supervised_resnet{}_stl10", FOUR_STARTS, "EBM, four starts"),
            ("annealed_less_supervised_resnet{}_stl10", FOUR_STARTS, "EBM, trained without the pose"),
            ("annealed_supervised_plain{}_stl10", FOUR_STARTS, "EBM, plain network"),
            ("cnn_annealed_views_every_pose_resnet{}_stl10", "eval_test.csv", "CNN (oracle)"),
            ("cnn_annealed_views_resnet{}_stl10", "eval_test.csv", "CNN (same views)"),
        ]:
            draw(ax_stl, res_px, [summarize_annealed(pat.format(px), fname)["out"] for px in res_px], label)
        ax_stl.set_title("b  STL-10 photographs", loc="left", fontweight="bold")
        ax_stl.set_xlabel("resolution\n(pixels)")
        ax_stl.set_xticks(res_px)
        ax_stl.set_ylim(25, 67)

        handles = {}
        for ax in (ax_reach, ax_stl):
            handles.update(dict(zip(ax.get_legend_handles_labels()[1], ax.get_legend_handles_labels()[0])))
        fig.legend([handles[k] for k in style], list(style), loc="outside lower center", ncols=2, handlelength=2.6,
                   frameon=False, fontsize=6.9, labelspacing=0.3, columnspacing=1.4)
        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_boundary_stl10.pdf")
        fig.savefig(report / "figures" / "fig_boundary_stl10.png", dpi=220)
        plt.close(fig)
    print("wrote fig_boundary_stl10.pdf")


if __name__ == "__main__":
    build()
