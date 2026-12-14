"""fig_sim3d_and_tax.{pdf,png} (Fig. 9 of the report): the volumetric model on unseen 3D objects.

    uv run python -m analysis.build.fig_sim3d_and_tax

a, accuracy against the tilt of the object, with the CNN baselines, CLIP and Claude. b, share of views whose pose the
descent undoes, against the tilt: less than 10 degrees of tilt left (`close_tilt` of the records, `rot3d.close`), and
zoom and shift undone as well (`close`). c, what training on every pose costs inside the training range, in every domain of
the report: accuracy of the CNN trained on every pose and of the energy-based model, each minus that of the CNN
trained on the same views.
Reads the records of the sim3d runs (final weights, unseen objects) and, for c, of the annealed model and its two
CNNs on every image set.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from .records import inside_cost, load_sim3d_sweeps
from .style import CLIP_COL, INK, LOOK, MODEL, MUTED, ORACLE_COL, PAIRS_COL, VIEWS_COL, WASH, WITHOUT, band, over_seeds


def build(report: Path = paths.REPORT) -> None:
    EBM = "sim3d_vol_extrap_128_long"
    with plt.rc_context(LOOK):
        fig = plt.figure(figsize=(7.0, 2.72), layout="constrained")
        gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.32], height_ratios=[1.0, 0.30])
        ax_tilt, ax_pose, ax_tax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
        leg_a, leg_b, leg_c = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])
        for ax in (leg_a, leg_b, leg_c):
            ax.axis("off")

        def tilt_curve(ax, rname, col, lbl, c, ls, lw):
            sw = load_sim3d_sweeps(rname, col)
            band(ax, over_seeds(sw[sw["op"] == "tilt"], "value", "val_pct"), "value", color=c, ls=ls, lw=lw, label=lbl)

        ax_pose.axvspan(0, 30, color=WASH, lw=0, zorder=0)
        tilt_curve(ax_pose, EBM, "close_tilt", "within 10° of upright", MODEL, "-", 1.5)
        tilt_curve(ax_pose, EBM, "close", "scaling and translation undone as well", MODEL, (0, (2, 1.5)), 1.2)
        tilt_curve(ax_pose, "sim3d_vol_nce_only_128", "close_tilt", "within 10°, without the ranking loss", ORACLE_COL, "-.", 1.1)
        ax_pose.set_title("b  Pose after the descent", loc="left", fontweight="bold")
        ax_pose.set_xlabel("tilt of the object (°)")
        ax_pose.set_ylabel("views returned to upright (%)")
        ax_pose.set_ylim(40, 102)

        ax_tilt.axvspan(0, 30, color=WASH, lw=0, zorder=0)
        for rname, col, lbl, c, ls, lw in [
            (EBM, "accuracy", "EBM", MODEL, "-", 1.55),
            (EBM, "first_look", "EBM, without descent", WITHOUT, (0, (3, 2)), 1.1),
            ("sim3d_cnn_usual_128", "accuracy", "CNN (same views)", VIEWS_COL, "-", 1.1),
            ("sim3d_cnn_every_pose_128", "accuracy", "CNN (oracle)", ORACLE_COL, (0, (1, 1.5)), 1.2),
            ("sim3d_cnn_spans_128", "accuracy", "CNN (pairs)", PAIRS_COL, "-.", 1.15),
            ("clip_l14_sim3d_128_probe", "accuracy", "CLIP ViT-L/14", CLIP_COL, "-", 1.05),
            ("vlm_opus_sim3d_128_examples", "accuracy", "Claude Opus 5.5", "#c51b8a", (0, (4, 1.5)), 1.1),
        ]:
            tilt_curve(ax_tilt, rname, col, lbl, c, ls, lw)
        ax_tilt.set_title("a  Accuracy on unseen objects", loc="left", fontweight="bold")
        ax_tilt.set_xlabel("tilt of the object (°)")
        ax_tilt.set_ylabel("accuracy (%)")
        ax_tilt.set_ylim(10, 100)
        for ax in (ax_pose, ax_tilt):
            ax.set_xlim(0, 180)
            ax.set_xticks([0, 60, 120, 180])
            ax.text(15, ax.get_ylim()[0] + 2, "labels", ha="center", va="bottom", fontsize=6.4, color=MUTED)

        rows = inside_cost()
        xr = np.arange(len(rows))
        ax_tax.axhline(0, color=INK, lw=0.7)
        for off, key, col, lbl in [(-0.19, "every", WITHOUT, "CNN (oracle)"), (0.19, "ebm", MODEL, "EBM")]:
            vals = np.array([r[f"d_{key}"] for r in rows])
            errs = np.array([r[f"s_{key}"] for r in rows])
            ax_tax.bar(xr + off, vals, width=0.34, color=col, alpha=0.9, yerr=errs, label=lbl,
                       error_kw={"lw": 0.6, "capsize": 1.2, "ecolor": INK})
        ax_tax.set_title("c  Cost inside the training range", loc="left", fontweight="bold")
        ax_tax.set_xticks(xr, [r["name"] for r in rows], fontsize=6.7, rotation=35, ha="right", rotation_mode="anchor")
        ax_tax.set_ylabel("accuracy against CNN (same views)")
        ax_tax.set_ylim(-11.5, 11.5)
        ax_tax.set_yticks([-10, -5, 0, 5, 10])

        leg_b.legend(*ax_pose.get_legend_handles_labels(), loc="upper center", ncols=1, frameon=False, fontsize=6.8, handlelength=2.0, labelspacing=0.25)
        leg_a.legend(*ax_tilt.get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False, fontsize=6.8, handlelength=2.0, labelspacing=0.25, columnspacing=1.0)
        leg_c.legend(*ax_tax.get_legend_handles_labels(), loc="upper center", ncols=2, frameon=False, fontsize=6.8, handlelength=1.2, columnspacing=1.4)
        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_sim3d_and_tax.pdf")
        fig.savefig(report / "figures" / "fig_sim3d_and_tax.png", dpi=220)
        plt.close(fig)
    print("wrote fig_sim3d_and_tax.pdf")


if __name__ == "__main__":
    build()
