"""fig_mental_rotation.{pdf,png} (Fig. 11 of the report): the two comparisons with human behaviour.

    uv run python -m analysis.build.fig_mental_rotation

a, steps of one descent until the view is within 15 degrees of upright, against the angle (Shepard and Metzler), for
rotation in the plane (annealed model, MNIST) and for tilt in 3D (volumetric model). b, how often a sheared digit is
read as the clean one, against the distance of the two in the model's features after the descent (Shepard's law).
Reads the measurement psychophysics.npz.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .. import paths
from .style import INK, INK_2, LOOK, MODEL, MODEL_LESS, MUTED


def build(report: Path = paths.REPORT) -> None:
    rb = np.load(paths.measurement("psychophysics.npz"))
    with plt.rc_context(LOOK):
        fig, (ax_rot, ax_shp) = plt.subplots(1, 2, figsize=(3.42, 1.95), layout="constrained")

        ang2d, t3 = rb["angles_2d"], rb["tilts_3d"]
        m2, s2 = rb["first_arr_2d"].mean(0), rb["first_arr_2d"].std(0, ddof=1)
        m3, s3 = rb["first_arr_3d"].mean(0), rb["first_arr_3d"].std(0, ddof=1)
        sel = ang2d >= 30
        slope, icpt = np.polyfit(ang2d[sel], m2[sel], 1)
        ax_rot.plot(ang2d[sel], slope * ang2d[sel] + icpt, color=INK_2, lw=0.8, ls=":", zorder=1)
        ax_rot.fill_between(ang2d, m2 - s2, m2 + s2, color=MODEL, alpha=0.16, lw=0)
        ax_rot.plot(ang2d, m2, color=MODEL, lw=1.4, marker="o", ms=2.8, label="2D rotation")
        ax_rot.fill_between(t3, m3 - s3, m3 + s3, color=MODEL_LESS, alpha=0.16, lw=0)
        ax_rot.plot(t3, m3, color=MODEL_LESS, lw=1.4, ls="--", marker="s", ms=2.7, label="3D tilt")
        ax_rot.set_title("a  Steps to upright", loc="left", fontweight="bold")
        ax_rot.set_xlabel("angle from upright (°)")
        ax_rot.set_ylabel("steps until within 15°")
        ax_rot.set_xticks([0, 60, 120, 180])
        ax_rot.set_xlim(-5, 185)
        ax_rot.set_ylim(-0.2, 6.6)
        ax_rot.set_yticks([0, 2, 4, 6])
        ax_rot.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.5, labelspacing=0.25)

        d_fine = np.linspace(0.0, 1.20, 80)
        ax_shp.plot(d_fine, np.exp(-float(rb["k_gauss"]) * d_fine ** 2), color=INK, lw=1.0, ls="-.", label="Gaussian fit")
        ax_shp.plot(d_fine, np.exp(-float(rb["k_exp"]) * d_fine), color=MUTED, lw=0.95, ls=":", label="exponential fit")
        for key, col, ls, mk, lab in [("0", MODEL, "-", "o", "upright"), ("120", MODEL_LESS, "--", "s", "rotated by 120°")]:
            dm = rb[f"bin_d_{key}"].mean(0)
            ym, ys = rb[f"bin_same_{key}"].mean(0), rb[f"bin_same_{key}"].std(0, ddof=1)
            ax_shp.fill_between(dm, ym - ys, ym + ys, color=col, alpha=0.15, lw=0)
            ax_shp.plot(dm, ym, color=col, lw=1.35, ls=ls, marker=mk, ms=2.6, label=lab)
        ax_shp.set_title("b  Sheared digits", loc="left", fontweight="bold")
        ax_shp.set_xlabel("distance in the model's features")
        ax_shp.set_ylabel("read as the clean digit")
        ax_shp.set_xlim(-0.03, 1.22)
        ax_shp.set_xticks([0.0, 0.4, 0.8, 1.2])
        ax_shp.set_ylim(0.62, 1.03)
        ax_shp.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax_shp.legend(loc="lower left", frameon=False, fontsize=6.5, handlelength=1.5, labelspacing=0.2)

        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_mental_rotation.pdf")
        fig.savefig(report / "figures" / "fig_mental_rotation.png", dpi=240)
        plt.close(fig)
    print("wrote fig_mental_rotation.pdf")


if __name__ == "__main__":
    build()
