"""The roadmap figure of slide 3, with the energy landscapes of panels 2 and 3 as matplotlib 3D plots.

The report's Figure 1 (energen/writing/report/figures/make_report_assets.py, `make_fig_roadmap`) draws
its landscapes as shaded, lit sheets. For the slide they are plotted instead: the three levels of each
panel stacked in one set of 3D axes (panes, grid, viridis on a continuous sheet), the descent plotted on
them as markers, and the arrows back to W(u) / W_g leaving from those plotted points. Everything else
(the diagrams on the left of each panel, panel 1) is the report's own code. The report is not touched:
the figure is written to figures/fig_roadmap_slide.png (sync-figures.sh runs this when it is older than
this file or the report's script).

    ../energen/.venv/bin/python roadmap_slide.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENERGEN = Path(os.environ.get("ENERGEN_DIR", HERE.parent / "energen")).resolve()
os.chdir(ENERGEN)                                   # the report's script makes its paths relative to energen/
sys.path.insert(0, str(ENERGEN / "writing" / "report" / "figures"))

import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402

import make_report_assets as report  # noqa: E402

OUT = HERE / "figures"
RED = report.WITHOUT


def _landscapes(mode: str):
    """The three levels of the report's figure, widest first: the same functions, on a fine grid (a continuous sheet)."""
    n = 121
    u = np.linspace(-1.0, 1.0, n)
    U, V = np.meshgrid(u, u)
    w_away = 1.0 - np.exp(-6.0 * (U ** 2 + V ** 2))
    ph = 0.0 if mode == "annealed" else 0.85
    bowl = 0.30 * U ** 2 + 0.40 * V ** 2 + 0.11 * U * V
    ridge = lambda x: 2.0 * (np.sqrt((x - np.floor(x + 0.5)) ** 2 + 0.008) - np.sqrt(0.008))
    r1 = ridge(1.35 * U + 0.72 * V + 0.21 + 0.25 * ph)
    r2 = ridge(0.68 * U - 1.62 * V - 0.34 - 0.20 * ph)
    r3 = ridge(1.85 * U + 1.48 * V - 0.17 + 0.15 * ph)
    terrain = (0.24 * np.exp(-6.5 * ((U - 0.38) ** 2 + (V - 0.28) ** 2))
               + 0.21 * np.exp(-5.5 * ((U + 0.54) ** 2 + (V - 0.42) ** 2))
               + 0.17 * np.exp(-7.5 * ((U - 0.52) ** 2 + (V + 0.48) ** 2))
               - 0.15 * np.exp(-9.0 * ((U + 0.44) ** 2 + (V + 0.34) ** 2))
               - 0.12 * np.exp(-10.0 * ((U - 0.58) ** 2 + (V - 0.46) ** 2))
               + 0.07 * U - 0.05 * V)
    z0 = 0.08 + 1.08 * bowl + 0.04 * w_away * (U - 0.6 * V)
    z1 = np.clip(0.08 + 0.76 * bowl + w_away * (0.11 * r1 + 0.09 * r2 + 0.55 * terrain), 0.08, None)
    z2 = np.clip(0.06 + 0.52 * bowl + w_away * (0.19 * r1 + 0.18 * r2 + 0.14 * r3 + terrain), 0.06, None)
    return U, V, [z0, z1, z2]


def plotted_cascade(ax, cx: float, cy: float, scale: float, mode: str = "annealed") -> list[tuple[float, float]]:
    """In place of report._draw_3d_landscape_cascade: three levels stacked in one set of 3D axes, the descent on
    them. Returns the three points the arrows back to the warp leave from, in the coordinates of `ax`."""
    U, V, levels = _landscapes(mode)
    lift = 0.95                                     # height between two levels
    top = len(levels) - 1
    ax3 = ax.inset_axes([cx - 1.40, 0.36, 2.90, 2.80], transform=ax.transData, projection="3d", computed_zorder=False)
    ax3.patch.set_alpha(0.0)
    ax3.view_init(elev=19, azim=-58)
    ax3.set_box_aspect((1.0, 1.0, 1.45), zoom=1.08)
    for k, Z in enumerate(levels):                  # the widest on top
        h = (top - k) * lift
        ax3.plot_surface(U, V, Z + h, cmap="viridis", vmin=h + 0.06, vmax=h + 0.66,
                         rstride=1, cstride=1, linewidth=0, antialiased=False, rasterized=True,
                         shade=False, zorder=2 * (top - k))
    ax3.set_xlim(-1, 1)
    ax3.set_ylim(-1, 1)
    ax3.set_zlim(0, top * lift + 0.75)
    for axis in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        axis.set_ticklabels([])
        axis.set_pane_color((0.95, 0.95, 0.95, 1.0))
        axis._axinfo["grid"].update(color=(0.80, 0.80, 0.80, 1.0), linewidth=0.35)
        axis._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.15)
        axis.line.set_linewidth(0.5)
    ax3.tick_params(length=0, pad=-2)
    ax3.set_xlabel("$u_1$", fontsize=6.0, labelpad=-17)
    ax3.set_ylabel("$u_2$", fontsize=6.0, labelpad=-17)

    # the descent of the report's figure: a chain of iterates on each level, handed down to the next
    chains = [[(-0.52, 0.86), (-0.72, 0.44), (-0.56, -0.02), (-0.20, 0.08)],
              [(-0.18, 0.54), (-0.54, 0.04), (-0.14, -0.04)],
              [(-0.12, 0.48), (-0.46, 0.02), (0.00, 0.00)]]
    n = U.shape[0]

    def at(Z, h, u, v):
        i, j = (int(round((c + 1) / 2 * (n - 1))) for c in (v, u))
        return u, v, float(Z[i, j]) + h + 0.03

    points = [[at(Z, (top - k) * lift, u, v) for u, v in chain] for k, (Z, chain) in enumerate(zip(levels, chains))]
    for k, pts in enumerate(points):
        xs, ys, zs = zip(*pts)
        z = 2 * (top - k) + 1
        ax3.plot(xs, ys, zs, color=RED, lw=1.0, zorder=z)
        ax3.scatter(xs, ys, zs, s=9, color=RED, edgecolor="white", linewidth=0.4, depthshade=False, zorder=z)
    ax3.scatter(*points[0][0], s=15, color="white", edgecolor=RED, linewidth=0.9, depthshade=False, zorder=2 * top + 1)
    ax3.scatter(*points[-1][-1], s=24, color=RED, edgecolor="white", linewidth=0.6, depthshade=False, zorder=2)
    for a, b in zip(points[:-1], points[1:]):       # the hand-over from one level to the next
        (x0, y0, z0), (x1, y1, z1) = a[-1], b[0]
        ax3.plot([x0, x1], [y0, y1], [z0, z1], color=RED, lw=0.75, ls=(0, (1.2, 1.3)), zorder=2 * top + 1)

    # where the plotted points are on the figure, for the arrows back to the warp
    ax.figure.canvas.draw()
    proj = ax3.get_proj()
    taps = []
    for x, y, z in (points[0][2], points[1][1], points[2][1]):
        x2, y2, _ = proj3d.proj_transform(x, y, z, proj)
        taps.append(tuple(ax.transData.inverted().transform(ax3.transData.transform((x2, y2)))))
    return taps


def main() -> None:
    report.FIG_DIR = OUT / ".roadmap"
    report.FIG_DIR.mkdir(parents=True, exist_ok=True)
    report._draw_3d_landscape_cascade = plotted_cascade
    report.make_fig_roadmap()
    (report.FIG_DIR / "fig_roadmap.png").unlink()
    pdf = report.FIG_DIR / "fig_roadmap.pdf"
    target = OUT / "fig_roadmap_slide.pdf"
    pdf.replace(target)
    report.FIG_DIR.rmdir()
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
