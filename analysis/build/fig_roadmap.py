"""fig_roadmap.{pdf,png} (Fig. 1 of the report): the three models as one schematic. No data is read.

    uv run python -m analysis.build.fig_roadmap

1, the linear latent model: encoder, rotation of the latent, decoder, and the energy along the rotation at three
smoothing levels. 2, the annealed model: a warp of the image and three learned landscapes. 3, the volumetric model:
the same with a voxel grid as latent. Each landscape carries a descent, whose iterates feed back into the
transformation. Colours follow the TikZ figures of the report (figures/fig1_styles.tex).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon

from .. import paths
from .style import INK, INK_2, LOOK, MODEL, WITHOUT

ENC_EDGE = "#1d3587"   # blue!55!black from fig1_styles.tex
ENC_FILL = "#e1e7fb"   # blue!12
DEC_EDGE = "#b35806"   # orange!70!black from fig1_styles.tex
DEC_FILL = "#fcebd7"   # orange!15
ACT_EDGE = "#6a2c91"   # violet!70!black from fig1_styles.tex
TEAL_EDGE = "#146356"  # teal!60!black from fig1_styles.tex


def _draw_3d_landscape_cascade(
    ax,
    cx: float,
    cy: float,
    scale: float,
    mode: str = "annealed",
) -> list[tuple[float, float]]:
    """Draw 3 overlaid 3D landscapes in (u1, u2, F) colored by energy height and return 3 tap points on the descent curve."""
    def proj(u, v, z, ox, oy):
        px = ox + scale * (0.62 * u + 0.50 * v)
        py = oy + scale * (-0.32 * u + 0.28 * v + 0.68 * z)
        return px, py

    offsets = [(-0.38 * scale, +0.86 * scale), (0.0, 0.0), (+0.38 * scale, -0.86 * scale)]
    N = 150
    u_lin = np.linspace(-1.0, 1.0, N)
    du = float(u_lin[1] - u_lin[0])
    U, V = np.meshgrid(u_lin, u_lin)
    R2 = U ** 2 + V ** 2
    w_away = 1.0 - np.exp(-6.0 * R2)  # zero at (0,0) so canonical minimum stays crisp and deepest

    # Smooth continuous asymmetric ridges, uneven peaks, and off-center local traps (distinct for 2D vs 3D)
    ph = 0.0 if mode == "annealed" else 0.85
    bowl = 0.30 * (U ** 2) + 0.40 * (V ** 2) + 0.11 * U * V
    smooth_ridge = lambda x: 2.0 * (np.sqrt((x - np.floor(x + 0.5)) ** 2 + 0.008) - np.sqrt(0.008))
    r1 = smooth_ridge(1.35 * U + 0.72 * V + 0.21 + 0.25 * ph)
    r2 = smooth_ridge(0.68 * U - 1.62 * V - 0.34 - 0.20 * ph)
    r3 = smooth_ridge(1.85 * U + 1.48 * V - 0.17 + 0.15 * ph)
    asym_terrain = (
        0.24 * np.exp(-6.5 * ((U - 0.38) ** 2 + (V - 0.28) ** 2))
        + 0.21 * np.exp(-5.5 * ((U + 0.54) ** 2 + (V - 0.42) ** 2))
        + 0.17 * np.exp(-7.5 * ((U - 0.52) ** 2 + (V + 0.48) ** 2))
        - 0.15 * np.exp(-9.0 * ((U + 0.44) ** 2 + (V + 0.34) ** 2))
        - 0.12 * np.exp(-10.0 * ((U - 0.58) ** 2 + (V - 0.46) ** 2))
        + 0.07 * U - 0.05 * V
    )

    Z0 = 0.08 + 1.08 * bowl + 0.04 * w_away * (U - 0.6 * V)
    Z1 = 0.08 + 0.76 * bowl + w_away * (0.11 * r1 + 0.09 * r2 + 0.55 * asym_terrain)
    Z2 = 0.06 + 0.52 * bowl + w_away * (0.19 * r1 + 0.18 * r2 + 0.14 * r3 + asym_terrain)
    Z1 = np.clip(Z1, 0.08, None)
    Z2 = np.clip(Z2, 0.06, None)

    surfaces = [Z0, Z1, Z2]

    def eval_z(Z_grid, uq, vq):
        iu = int(np.clip(round((uq + 1.0) * 0.5 * (N - 1)), 0, N - 1))
        iv = int(np.clip(round((vq + 1.0) * 0.5 * (N - 1)), 0, N - 1))
        return float(Z_grid[iv, iu])

    # Vectorized painter's-order depth sort over the (N-1)x(N-1) micro-grid
    Uc = 0.5 * (U[:-1, :-1] + U[1:, 1:])
    Vc = 0.5 * (V[:-1, :-1] + V[1:, 1:])
    perm = np.argsort((0.32 * Uc - 0.28 * Vc).ravel())

    # height colours: deep navy at the minimum, through blue, teal and sage to gold at the top
    stops_h = np.array([0.00, 0.28, 0.56, 0.80, 1.00])
    stops_r = np.array([0.11, 0.16, 0.18, 0.58, 0.95])
    stops_g = np.array([0.21, 0.47, 0.67, 0.80, 0.83])
    stops_b = np.array([0.53, 0.80, 0.63, 0.44, 0.34])

    z_lo, z_hi = 0.07, 0.66
    for idx, ((ox_d, oy_d), Z) in enumerate(zip(offsets, surfaces)):
        ox, oy = cx + ox_d, cy + oy_d
        z_base = 0.0
        z_base_zorder = 3 + idx * 5

        PX = ox + scale * (0.62 * U + 0.50 * V)
        PY = oy + scale * (-0.32 * U + 0.28 * V + 0.68 * Z)
        quads = np.stack(
            [
                np.stack([PX[:-1, :-1], PY[:-1, :-1]], axis=-1),
                np.stack([PX[:-1, 1:], PY[:-1, 1:]], axis=-1),
                np.stack([PX[1:, 1:], PY[1:, 1:]], axis=-1),
                np.stack([PX[1:, :-1], PY[1:, :-1]], axis=-1),
            ],
            axis=2,
        ).reshape(-1, 4, 2)

        Zm = 0.25 * (Z[:-1, :-1] + Z[:-1, 1:] + Z[1:, 1:] + Z[1:, :-1])
        h_norm = np.clip((Zm - z_lo) / (z_hi - z_lo), 0.0, 1.0)
        rc = np.interp(h_norm, stops_h, stops_r)
        gc = np.interp(h_norm, stops_h, stops_g)
        bc = np.interp(h_norm, stops_h, stops_b)

        # Smooth continuous surface-normal Lambertian shading (identical full opacity across all 3 landscapes)
        dZ_dv, dZ_du = np.gradient(Z, du, du)
        dzu = 0.5 * (dZ_du[:-1, :-1] + dZ_du[1:, 1:])
        dzv = 0.5 * (dZ_dv[:-1, :-1] + dZ_dv[1:, 1:])
        nx, ny, nz = -0.82 * dzu, -0.82 * dzv, np.ones_like(dzu)
        nrm = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        cos_l = (-0.52 * nx + 0.42 * ny + 0.74 * nz) / nrm
        light = np.clip(0.68 + 0.46 * cos_l, 0.72, 1.15)

        cr = np.clip(rc * light, 0.0, 1.0)
        cg = np.clip(gc * light, 0.0, 1.0)
        cb = np.clip(bc * light, 0.0, 1.0)
        fcols = np.stack([cr, cg, cb, np.ones_like(cr)], axis=-1).reshape(-1, 4)

        pc = PolyCollection(
            quads[perm],
            facecolors=fcols[perm],
            edgecolors=fcols[perm],
            linewidths=0.26,
            antialiased=True,
            zorder=z_base_zorder,
        )
        pc.set_rasterized(True)
        ax.add_collection(pc)

        # Crisp vector boundary rim along the 4 outer edges of the continuous sheet (same opacity on all 3)
        for rx, ry in [(PX[0, :], PY[0, :]), (PX[-1, :], PY[-1, :]), (PX[:, 0], PY[:, 0]), (PX[:, -1], PY[:, -1])]:
            ax.plot(rx, ry, color="#4a5a63", lw=0.42, zorder=z_base_zorder + 0.4)

        # Exterior 3D coordinate system lines (identical opacity and stroke width on all 3 landscapes)
        ax_col = INK_2
        ax_lw = 0.70
        xL, yL = proj(-1.05, -1.05, z_base, ox, oy)
        xF, yF = proj(+1.05, -1.05, z_base, ox, oy)
        xR, yR = proj(+1.05, +1.05, z_base, ox, oy)
        xE, yE = proj(-1.05, -1.05, 0.80, ox, oy)
        ax.plot([xL, xF], [yL, yF], color=ax_col, lw=ax_lw, zorder=z_base_zorder + 1)
        ax.plot([xF, xR], [yF, yR], color=ax_col, lw=ax_lw, zorder=z_base_zorder + 1)
        ax.annotate(
            "",
            xy=(xE, yE),
            xytext=(xL, yL),
            arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.16", color=ax_col, lw=ax_lw),
            zorder=z_base_zorder + 1,
        )

    # Coarse-to-fine optimization trajectory rolling down across the 3 landscapes into central well (0, 0)
    ox0, oy0 = cx + offsets[0][0], cy + offsets[0][1]
    ox1, oy1 = cx + offsets[1][0], cy + offsets[1][1]
    ox2, oy2 = cx + offsets[2][0], cy + offsets[2][1]

    # Explicit discrete chain of optimization iterates (many points chained together, not a continuum)
    chain0_uv = [(-0.52, +0.86), (-0.72, +0.44), (-0.56, -0.02), (-0.20, +0.08)]
    chain1_uv = [(-0.18, +0.54), (-0.54, +0.04), (-0.14, -0.04)]
    chain2_uv = [(-0.12, +0.48), (-0.46, +0.02), (0.00, 0.00)]

    pts0 = [proj(uu, vv, eval_z(Z0, uu, vv) + 0.042, ox0, oy0) for uu, vv in chain0_uv]
    pts1 = [proj(uu, vv, eval_z(Z1, uu, vv) + 0.042, ox1, oy1) for uu, vv in chain1_uv]
    pts2 = [proj(uu, vv, eval_z(Z2, uu, vv) + 0.046, ox2, oy2) for uu, vv in chain2_uv]

    # Draw straight step segments connecting consecutive discrete iterates on each landscape
    for pts, zo_line, zo_pts in [(pts0, 7, 8), (pts1, 12, 13), (pts2, 18, 19)]:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=WITHOUT, lw=1.15, zorder=zo_line)
        # Interior / step iterate nodes (all explicitly part of the discrete chain)
        chain_slice = pts[1:] if pts is pts0 else (pts[:-1] if pts is pts2 else pts)
        if chain_slice:
            ax.scatter(
                [p[0] for p in chain_slice],
                [p[1] for p in chain_slice],
                s=10.5,
                facecolor=WITHOUT,
                edgecolor="white",
                linewidth=0.48,
                zorder=zo_pts,
            )

    # Initial iterate (hollow circle) and final converged canonical minimum (larger target circle)
    ax.scatter([pts0[0][0]], [pts0[0][1]], s=16, facecolor="#ffffff", edgecolor=WITHOUT, linewidth=0.95, zorder=9)
    p_goal = pts2[-1]
    ax.scatter([p_goal[0]], [p_goal[1]], s=22, facecolor=WITHOUT, edgecolor="white", linewidth=0.70, zorder=21)

    # Annealing handoff between consecutive smoothed landscapes
    for p_from, p_to, zo in [(pts0[-1], pts1[0], 13), (pts1[-1], pts2[0], 19)]:
        ax.annotate(
            "",
            xy=p_to,
            xytext=p_from,
            arrowprops=dict(
                arrowstyle="->,head_width=0.11,head_length=0.14",
                color=WITHOUT,
                lw=0.82,
                ls=(0, (1.1, 1.3)),
            ),
            zorder=zo,
        )

    # Feedback arrows originate directly from discrete iterate vertices of the chained descent path
    return [pts0[2], pts1[1], pts2[1]]


def _draw_harmonic_damping(ax, x_left: float, x_right: float) -> list[tuple[float, float]]:
    """Draw 3 stacked 1D Fourier-damped curves over rotation angle t (no sigma/axis text labels)."""
    th = np.linspace(-np.pi, np.pi, 400)
    xs = x_left + (th + np.pi) / (2.0 * np.pi) * (x_right - x_left)
    t_star = -0.36 * np.pi  # true canonicalizing rotation angle

    # Fourier harmonic weights a_m for m = 1..8: sum_m a_m * exp(-sigma^2 m^2 / 2) * (1 - cos(m * (t - t_star)))
    modes = np.arange(1, 9, dtype=float)
    weights = np.array([0.36, 0.11, 0.14, 0.09, 0.10, 0.08, 0.06, 0.06])

    def eval_curve(t_arr: np.ndarray, sig_rad: float) -> np.ndarray:
        val = np.zeros_like(t_arr, dtype=float)
        for m, w in zip(modes, weights):
            damp = np.exp(-0.5 * (sig_rad ** 2) * (m ** 2))
            val = val + w * damp * (1.0 - np.cos(m * (t_arr - t_star)))
        return val / max(1e-6, float(np.max(val)))

    raw_curve = eval_curve(th, 0.0)
    stages = [
        (2.38, np.deg2rad(90.0), MODEL),
        (1.52, np.deg2rad(24.0), "#1f5fa8"),
        (0.66, 0.0,              ENC_EDGE),
    ]
    amp_h = 0.50

    # Discrete optimization iterates along the 3 coarse-to-fine 1D Fourier-damped curves
    iter_t = [
        [+0.64 * np.pi, +0.22 * np.pi, -0.10 * np.pi],
        [-0.10 * np.pi, -0.24 * np.pi],
        [-0.24 * np.pi, t_star],
    ]
    stage_pts = []
    taps = []

    for idx, ((y0, sig_r, col), t_seq) in enumerate(zip(stages, iter_t)):
        # Faint ghost of the unsmoothed rippled curve behind damped stages so ripple-smoothing is directly visible
        if idx < 2:
            ax.plot(xs, y0 + amp_h * raw_curve, color="#dad8d0", lw=0.72, zorder=2)

        yc = eval_curve(th, sig_r)
        ax.plot(xs, y0 + amp_h * yc, color=col, lw=1.28, zorder=4)

        # Unlabeled exterior L-axes (matching Panels 2 & 3's unlabeled coordinate axes)
        y_base = y0 - 0.05
        ax.plot([x_left - 0.04, x_right + 0.04], [y_base, y_base], color=INK_2, lw=0.62, zorder=3)
        ax.annotate(
            "",
            xy=(x_left - 0.04, y0 + amp_h + 0.06),
            xytext=(x_left - 0.04, y_base),
            arrowprops=dict(arrowstyle="->,head_width=0.09,head_length=0.13", color=INK_2, lw=0.62),
            zorder=3,
        )

        # Map iterate angles to (x, y) on this stage's curve
        pts = []
        for tq in t_seq:
            xq = x_left + (tq + np.pi) / (2.0 * np.pi) * (x_right - x_left)
            yq = y0 + amp_h * float(np.interp(tq, th, yc))
            pts.append((xq, yq))
        stage_pts.append(pts)

        # Chained step segments along the 1D curve
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=WITHOUT, lw=1.08, zorder=6)
        mid_pts = pts[1:] if idx == 0 else (pts[:-1] if idx == 2 else pts)
        if mid_pts:
            ax.scatter(
                [p[0] for p in mid_pts],
                [p[1] for p in mid_pts],
                s=10.0,
                facecolor=WITHOUT,
                edgecolor="white",
                linewidth=0.45,
                zorder=7,
            )
        taps.append(pts[1] if idx == 0 else pts[0])

    # Initial iterate (hollow circle) and final converged minimum (filled circle)
    p_start = stage_pts[0][0]
    p_end = stage_pts[2][-1]
    ax.scatter([p_start[0]], [p_start[1]], s=15.5, facecolor="white", edgecolor=WITHOUT, linewidth=0.92, zorder=8)
    ax.scatter([p_end[0]], [p_end[1]], s=20.5, facecolor=WITHOUT, edgecolor="white", linewidth=0.65, zorder=8)

    # Vertical annealing handoffs between consecutive smoothed 1D curves
    for p_from, p_to in [(stage_pts[0][-1], stage_pts[1][0]), (stage_pts[1][-1], stage_pts[2][0])]:
        ax.annotate(
            "",
            xy=p_to,
            xytext=p_from,
            arrowprops=dict(arrowstyle="->,head_width=0.10,head_length=0.13", color=WITHOUT, lw=0.78, ls=(0, (1.1, 1.3))),
            zorder=7,
        )
    return taps


def _draw_mug_icon(
    ax,
    cx: float,
    cy: float,
    sz: float,
    angle_deg: float = 0.0,
    col: str = "#00008c",
    box_edge: str = "#1a1a1a",
) -> None:
    """Draw the paper's sharp-framed square view box with the dark-blue mug (exact match to \\mugshape in fig1_styles.tex)."""
    sq = Polygon(
        [(cx - sz, cy - sz), (cx + sz, cy - sz), (cx + sz, cy + sz), (cx - sz, cy + sz)],
        closed=True,
        facecolor="white",
        edgecolor=box_edge,
        lw=0.65,
        zorder=4,
    )
    ax.add_patch(sq)
    th = np.deg2rad(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    # In fig1_styles.tex, the frame is [-0.33, 0.33]^2 and \mugshape uses scale=0.72.
    s = 0.72 / 0.33

    def rot_pts(pts):
        return (pts * (s * sz)) @ R.T + np.array([cx, cy])

    # Body with rounded bottom corners (radius 0.05)
    a_br = np.linspace(0.0, -0.5 * np.pi, 10)
    a_bl = np.linspace(-0.5 * np.pi, -np.pi, 10)
    body = np.vstack([
        np.array([[-0.25, 0.24], [0.09, 0.24]]),
        np.stack([0.04 + 0.05 * np.cos(a_br), -0.19 + 0.05 * np.sin(a_br)], axis=1),
        np.stack([-0.20 + 0.05 * np.cos(a_bl), -0.19 + 0.05 * np.sin(a_bl)], axis=1),
    ])
    ax.add_patch(Polygon(rot_pts(body), closed=True, facecolor=col, edgecolor="none", zorder=5))

    # Cubic Bezier handle: (0.07,0.13) .. controls (0.33,0.17) and (0.33,-0.17) .. (0.07,-0.11)
    u = np.linspace(0.0, 1.0, 24)[:, None]
    p0, p1, p2, p3 = np.array([0.07, 0.13]), np.array([0.33, 0.17]), np.array([0.33, -0.17]), np.array([0.07, -0.11])
    handle = ((1 - u) ** 3) * p0 + 3 * ((1 - u) ** 2) * u * p1 + 3 * (1 - u) * (u ** 2) * p2 + (u ** 3) * p3
    hp = rot_pts(handle)
    ax.plot(hp[:, 0], hp[:, 1], color=col, lw=1.1, solid_capstyle="butt", zorder=5)

    # White rim line
    rim = rot_pts(np.array([[-0.25, 0.17], [0.09, 0.17]]))
    ax.plot(rim[:, 0], rim[:, 1], color="white", lw=0.45, solid_capstyle="butt", zorder=6)


def _draw_trapezium(
    ax,
    cx: float,
    cy: float,
    w_top: float,
    w_bot: float,
    h: float,
    label: str,
    direction: str = "right",
    fc: str = ENC_FILL,
    ec: str = ENC_EDGE,
) -> None:
    """Draw a TikZ-matching blue encoder (`enc`) or orange decoder (`dec`) trapezium block, narrowing to the right.
    `direction` places the label: the decoder reads from right to left."""
    pts = [
        (cx - 0.5 * h, cy + 0.5 * w_top),
        (cx + 0.5 * h, cy + 0.5 * w_bot),
        (cx + 0.5 * h, cy - 0.5 * w_bot),
        (cx - 0.5 * h, cy - 0.5 * w_top),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=0.65, zorder=5))
    x_lbl = cx - 0.016 if direction == "left" else cx - 0.010
    y_lbl = cy + 0.006 if direction == "left" else cy - 0.010
    ax.text(x_lbl, y_lbl, label, fontsize=7, color=INK, ha="center", va="center", zorder=6)


def _mix_white(rgb: tuple[float, float, float], pct: float) -> tuple[float, float, float]:
    """Mix `pct` (0..1) of `rgb` with `1 - pct` white, matching TikZ `color!<pct*100>`."""
    return tuple(pct * c + (1.0 - pct) for c in rgb)


def _mix_black(rgb: tuple[float, float, float], pct: float) -> tuple[float, float, float]:
    """Mix `pct` (0..1) of `rgb` with `1 - pct` black, matching TikZ `color!<pct*100>!black`."""
    return tuple(pct * c for c in rgb)


TEAL_RGB = (0.0, 0.5, 0.5)     # xcolor teal
VIOLET_RGB = (0.5, 0.0, 0.5)   # xcolor violet


def _draw_zvec(ax, cx: float, cy: float, cell_w: float = 0.17, cell_h: float = 0.135, palette: str = "teal") -> None:
    """Draw a 5-cell latent vector column matching `zvec` in fig1_styles.tex (teal initial or violet transformed)."""
    base = TEAL_RGB if palette in ("teal", "green") else VIOLET_RGB
    shades = (0.55, 0.30, 0.70, 0.20, 0.45)
    ec = _mix_black(base, 0.60)
    y_top = cy + 2.5 * cell_h
    for i, s in enumerate(shades):
        y0 = y_top - (i + 1) * cell_h
        pts = [(cx - 0.5 * cell_w, y0), (cx + 0.5 * cell_w, y0),
               (cx + 0.5 * cell_w, y0 + cell_h), (cx - 0.5 * cell_w, y0 + cell_h)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=_mix_white(base, s), edgecolor=ec, lw=0.45, zorder=5))


def _draw_voxel_cube(
    ax,
    cx: float,
    cy: float,
    sz: float,
    base_rgb: tuple[float, float, float] = TEAL_RGB,
) -> None:
    """Draw the isometric 3D voxel cube matching `\\voxcube` in fig8_joint.tikz."""
    # In fig8_joint.tikz, front is [-1,1]^2, top extends to (-0.35, 1.55)-(1.65, 1.55),
    # right extends to (1.65, -0.45)-(1.65, 1.55). Center the full bounding box around (cx, cy).
    ox = cx - 0.325 * sz
    oy = cy - 0.275 * sz

    def pt(x: float, y: float) -> tuple[float, float]:
        return (ox + sz * x, oy + sz * y)

    edge_col = _mix_black(base_rgb, 0.75)
    grid_col = _mix_black(base_rgb, 0.55)

    front = [pt(-1, -1), pt(1, -1), pt(1, 1), pt(-1, 1)]
    top = [pt(-1, 1), pt(-0.35, 1.55), pt(1.65, 1.55), pt(1, 1)]
    right = [pt(1, -1), pt(1.65, -0.45), pt(1.65, 1.55), pt(1, 1)]

    ax.add_patch(Polygon(front, closed=True, facecolor=_mix_white(base_rgb, 0.20), edgecolor=edge_col, lw=0.48, zorder=5))
    ax.add_patch(Polygon(top, closed=True, facecolor=_mix_white(base_rgb, 0.32), edgecolor=edge_col, lw=0.48, zorder=5))
    ax.add_patch(Polygon(right, closed=True, facecolor=_mix_white(base_rgb, 0.12), edgecolor=edge_col, lw=0.48, zorder=5))

    # 3x3 internal grid lines on the front face only (matching \voxcube)
    for t in (-0.33, 0.33):
        p0, p1 = pt(t, -1), pt(t, 1)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=grid_col, lw=0.30, zorder=6)
        q0, q1 = pt(-1, t), pt(1, t)
        ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color=grid_col, lw=0.30, zorder=6)


def build(report: Path = paths.REPORT) -> None:
    with plt.rc_context({**LOOK, "mathtext.fontset": "cm"}):
        fig, ax = plt.subplots(figsize=(7.0, 2.04), facecolor="white")
        ax.set_facecolor("white")
        ax.set_xlim(0.0, 12.92)
        ax.set_ylim(0.22, 3.54)
        ax.set_aspect("equal")
        ax.axis("off")

        panel_x = [0.04, 4.54, 8.56]
        titles = [
            "1  Latent frequency damping",
            "2  Learned 2D warp landscapes",
            "3  Learned 3D latent landscapes",
        ]
        for x0, ttl in zip(panel_x, titles):
            ax.text(x0, 3.36, ttl, fontsize=7.8, fontweight="bold", color=INK, va="center", ha="left")

        # Crisp vertical dividers centered in generous inter-phase gutters
        for x_mid in [4.25, 8.28]:
            ax.plot([x_mid, x_mid], [0.30, 3.42], color="#d4d2ca", lw=0.72, zorder=1)

        flow_kw = dict(arrowstyle="->,head_width=0.12,head_length=0.15", color="#1a1a1a", lw=0.76)
        dec_flow_kw = dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=DEC_EDGE, lw=0.76)
        land_scale = 0.72

        def draw_descent_feedback(taps: list[tuple[float, float]], x_target: float) -> None:
            """Draw fine curved arrows from iterate points along the descent trajectory back to W(u) / W_g."""
            y_targets = [1.91, 1.84, 1.77]
            rads = [0.22, -0.06, -0.24]
            for p_src, yt, rad in zip(taps, y_targets, rads):
                # Subtle hairline halo for clean crossing over background mesh/axes
                ax.annotate(
                    "",
                    xy=(x_target, yt),
                    xytext=p_src,
                    arrowprops=dict(
                        arrowstyle="-",
                        color="white",
                        lw=1.05,
                        alpha=0.65,
                        shrinkA=2.0,
                        shrinkB=1.5,
                        connectionstyle=f"arc3,rad={rad}",
                    ),
                    zorder=22,
                )
                ax.annotate(
                    "",
                    xy=(x_target, yt),
                    xytext=p_src,
                    arrowprops=dict(
                        arrowstyle="->,head_width=0.085,head_length=0.11",
                        color=WITHOUT,
                        lw=0.48,
                        ls=(0, (2.5, 1.6)),
                        shrinkA=1.8,
                        shrinkB=0.5,
                        connectionstyle=f"arc3,rad={rad}",
                    ),
                    zorder=23,
                )

        # =========================================================================
        # STAGE 1: U-layout x -> f_theta -> z -> rho(t) -> rho(t)z -> g_psi -> \hat x
        # =========================================================================
        x_in1 = 0.25
        fx1 = 0.88
        cx1 = 1.38

        # Top leg: x -> f_theta -> green z
        _draw_mug_icon(ax, x_in1, 2.60, 0.21, angle_deg=118.0)
        ax.text(x_in1, 2.87, "$x$", fontsize=7, ha="center", va="bottom", color=INK)
        ax.annotate("", xy=(fx1 - 0.16, 2.60), xytext=(x_in1 + 0.23, 2.60), arrowprops=flow_kw)
        _draw_trapezium(ax, fx1, 2.60, w_top=0.31, w_bot=0.20, h=0.27, label="$f_\\theta$", direction="right")
        ax.annotate("", xy=(cx1 - 0.11, 2.60), xytext=(fx1 + 0.16, 2.60), arrowprops=flow_kw)

        _draw_zvec(ax, cx1, 2.60, cell_w=0.16, cell_h=0.11, palette="teal")
        ax.text(cx1, 2.93, "$z$", fontsize=7, ha="center", va="bottom", color=TEAL_EDGE)

        # Vertical inner leg: z -> rho(t) -> violet rho(t)z
        ax.annotate("", xy=(cx1, 1.98), xytext=(cx1, 2.28),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))
        ax.text(cx1, 1.828, "$\\rho(t)$", fontsize=7, color=ACT_EDGE, ha="center", va="center", zorder=6)
        ax.annotate("", xy=(cx1, 1.40), xytext=(cx1, 1.70),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))

        _draw_zvec(ax, cx1, 1.08, cell_w=0.16, cell_h=0.11, palette="violet")
        ax.text(cx1, 0.74, "$\\rho(t)z$", fontsize=7, ha="center", va="top", color=ACT_EDGE)

        # Bottom decode leg: pink rho(t)z -> orange g_psi -> upright \hat x
        ax.annotate("", xy=(fx1 + 0.16, 1.08), xytext=(cx1 - 0.11, 1.08), arrowprops=dec_flow_kw)
        _draw_trapezium(ax, fx1, 1.08, w_top=0.31, w_bot=0.20, h=0.27, label="$g_\\psi$",
                        direction="left", fc=DEC_FILL, ec=DEC_EDGE)
        ax.annotate("", xy=(x_in1 + 0.23, 1.08), xytext=(fx1 - 0.16, 1.08), arrowprops=dec_flow_kw)
        _draw_mug_icon(ax, x_in1, 1.08, 0.21, angle_deg=4.0, box_edge=DEC_EDGE)
        ax.text(x_in1, 0.74, "$\\hat{x}$", fontsize=7, ha="center", va="top", color=INK_2)

        taps1 = _draw_harmonic_damping(ax, x_left=2.24, x_right=3.86)
        draw_descent_feedback(taps1, x_target=cx1 + 0.21)

        # =========================================================================
        # STAGE 2: direct pixel warp image x -> W(u) -> W(u)x + 3D landscapes
        # =========================================================================
        cx2 = 4.82
        _draw_mug_icon(ax, cx2, 2.60, 0.24, angle_deg=118.0)
        ax.text(cx2, 2.90, "image $x$", fontsize=7, ha="center", va="bottom", color=INK)
        ax.annotate("", xy=(cx2, 1.98), xytext=(cx2, 2.31),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))
        ax.text(cx2, 1.828, "$W(u)$", fontsize=7, color=ACT_EDGE, ha="center", va="center", zorder=6)
        ax.annotate("", xy=(cx2, 1.38), xytext=(cx2, 1.70),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))

        _draw_mug_icon(ax, cx2, 1.08, 0.24, angle_deg=4.0, box_edge=ACT_EDGE)
        ax.text(cx2, 0.74, "$W(u)x$", fontsize=7, ha="center", va="top", color=INK_2)

        taps2 = _draw_3d_landscape_cascade(ax, 6.64, 1.58, scale=land_scale, mode="annealed")
        draw_descent_feedback(taps2, x_target=cx2 + 0.24)

        # =========================================================================
        # STAGE 3: U-layout x -> f_theta -> V -> W_g -> W_g V -> g_psi -> \hat x
        # =========================================================================
        x_in3 = 8.77
        fx3 = 9.38
        cx3 = 10.02

        # Top leg: x -> f_theta -> green V
        _draw_mug_icon(ax, x_in3, 2.60, 0.21, angle_deg=118.0)
        ax.text(x_in3, 2.87, "$x$", fontsize=7, ha="center", va="bottom", color=INK)
        ax.annotate("", xy=(fx3 - 0.16, 2.60), xytext=(x_in3 + 0.23, 2.60), arrowprops=flow_kw)
        _draw_trapezium(ax, fx3, 2.60, w_top=0.31, w_bot=0.20, h=0.27, label="$f_\\theta$", direction="right")
        ax.annotate("", xy=(cx3 - 0.26, 2.60), xytext=(fx3 + 0.16, 2.60), arrowprops=flow_kw)

        _draw_voxel_cube(ax, cx3, 2.58, sz=0.185, base_rgb=TEAL_RGB)
        ax.text(cx3, 2.91, "$V$", fontsize=7, ha="center", va="bottom", color=TEAL_EDGE)

        # Vertical inner leg: V -> W_g -> violet W_g V
        ax.annotate("", xy=(cx3, 1.98), xytext=(cx3, 2.30),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))
        ax.text(cx3, 1.828, "$W_g$", fontsize=7, color=ACT_EDGE, ha="center", va="center", zorder=6)
        ax.annotate("", xy=(cx3, 1.38), xytext=(cx3, 1.70),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))

        _draw_voxel_cube(ax, cx3, 1.08, sz=0.185, base_rgb=VIOLET_RGB)
        ax.text(cx3, 0.74, "$W_g V$", fontsize=7, ha="center", va="top", color=ACT_EDGE)

        # Bottom decode leg: pink W_g V -> orange g_psi -> upright \hat x
        ax.annotate("", xy=(fx3 + 0.16, 1.08), xytext=(cx3 - 0.26, 1.08), arrowprops=dec_flow_kw)
        _draw_trapezium(ax, fx3, 1.08, w_top=0.31, w_bot=0.20, h=0.27, label="$g_\\psi$",
                        direction="left", fc=DEC_FILL, ec=DEC_EDGE)
        ax.annotate("", xy=(x_in3 + 0.23, 1.08), xytext=(fx3 - 0.16, 1.08), arrowprops=dec_flow_kw)
        _draw_mug_icon(ax, x_in3, 1.08, 0.21, angle_deg=4.0, box_edge=DEC_EDGE)
        ax.text(x_in3, 0.74, "$\\hat{x}$", fontsize=7, ha="center", va="top", color=INK_2)

        taps3 = _draw_3d_landscape_cascade(ax, 11.68, 1.58, scale=land_scale, mode="vol")
        draw_descent_feedback(taps3, x_target=cx3 + 0.19)

        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_roadmap.pdf", dpi=600, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(report / "figures" / "fig_roadmap.png", dpi=300, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    print("wrote fig_roadmap.pdf")


if __name__ == "__main__":
    build()
