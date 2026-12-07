"""Generate all Final Report figures, Booktabs tables, and LaTeX macros from `experiments/cluster`.

    MPLCONFIGDIR=/tmp/mplcache .venv/bin/python writing/report/figures/make_report_assets.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle, Polygon
from ebm.results import find_runs
from ebm.results.plots import INK, INK_2, MUTED, STYLE, WASH
from ebm.results.runs import IN_RANGE, Run

ROOT = Path("experiments/cluster")
FIG_DIR = Path("writing/report/figures")
TAB_DIR = Path("writing/report/tables")
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "#2a78d6"       # primary EBM (supervised / extrap)
MODEL_LESS = "#1b9e77"  # pose-withheld / nodistill / secondary EBM
WITHOUT = "#c8443c"     # without descent / plain unpooled
CLIP_COL = "#756bb1"    # CLIP linear probe
ORACLE_COL = MUTED      # CNN all-pose oracle
VIEWS_COL = INK_2       # CNN same views / usual

LOOK = {
    **STYLE,
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.6,
}


def load_2d_seeds(run_name: str, file: str = "eval_test.csv") -> list[pd.DataFrame]:
    rs = sorted(find_runs(ROOT, [run_name]), key=lambda r: r.seed)
    return [pd.read_csv(r.path / file).assign(seed=r.seed) for r in rs if (r.path / file).exists()]


def mean_std(vals: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    ddof = 1 if len(arr) > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def fmt_ms(m: float, s: float, bold: bool = False, mark: str = "") -> str:
    txt = f"{m:.1f} $\\pm$ {s:.1f}{mark}"
    return f"\\textbf{{{txt}}}" if bold else txt


def fmt_single(m: float, bold: bool = False, mark: str = "") -> str:
    txt = f"{m:.1f}{mark}"
    return f"\\textbf{{{txt}}}" if bold else txt


def summarize_linear(run_name: str, readout: str = "descent", file: str = "eval_test.csv") -> dict[str, tuple[float, float]]:
    frames = load_2d_seeds(run_name, file)
    ins, outs, steps_in, steps_out, err_in, err_out = [], [], [], [], [], []
    for df in frames:
        sub = df[df["readout"] == readout]
        g_in = sub[sub["tag"].isin(IN_RANGE)]
        g_out = sub[sub["tag"] == "extrap"]
        ins.append(100 * g_in["correct"].sum() / g_in["n"].sum())
        outs.append(100 * g_out["correct"].sum() / g_out["n"].sum())
        if "steps" in sub.columns:
            steps_in.append(g_in["steps"].sum() / g_in["n"].sum())
            steps_out.append(g_out["steps"].sum() / g_out["n"].sum())
        if "err_rotation" in sub.columns:
            err_in.append(g_in["err_rotation"].sum() / g_in["n"].sum())
            err_out.append(g_out["err_rotation"].sum() / g_out["n"].sum())
    rel_in, rel_out = [], []
    for df in frames:
        sub = df[df["readout"] == readout]
        if "rel_rotation" in sub.columns and sub["n_rel"].sum() > 0:
            g_in = sub[sub["tag"].isin(IN_RANGE)]
            g_out = sub[sub["tag"] == "extrap"]
            rel_in.append(g_in["rel_rotation"].sum() / g_in["n_rel"].sum())
            rel_out.append(g_out["rel_rotation"].sum() / g_out["n_rel"].sum())
    out = {"in": mean_std(ins), "out": mean_std(outs)}
    if steps_in:
        out["steps_in"] = mean_std(steps_in)
        out["steps_out"] = mean_std(steps_out)
    if err_in:
        out["err_in"] = mean_std(err_in)
        out["err_out"] = mean_std(err_out)
    if rel_in:
        out["rel_in"] = mean_std(rel_in)
        out["rel_out"] = mean_std(rel_out)
    return out


def summarize_annealed(run_name: str, file: str = "eval_test.csv", col: str = "correct") -> dict[str, tuple[float, float]]:
    frames = load_2d_seeds(run_name, file)
    ins, outs = [], []
    deg_in, deg_out, lft_in, lft_out = [], [], [], []
    by_kind = {k: [] for k in ("rotation", "zoom", "shift")}
    for df in frames:
        g_in = df[df["inside"] == True]
        g_out = df[df["inside"] == False]
        ins.append(100 * g_in[col].sum() / g_in["n"].sum())
        outs.append(100 * g_out[col].sum() / g_out["n"].sum())
        if "left_deg" in df.columns and df["left_deg"].notna().any():
            deg_in.append(float(g_in["left_deg"].mean()))
            deg_out.append(float(g_out["left_deg"].mean()))
            lft_in.append(float(g_in["left"].mean()))
            lft_out.append(float(g_out["left"].mean()))
        for k in by_kind:
            gk = g_out[g_out["kind"] == k]
            by_kind[k].append(100 * gk[col].sum() / gk["n"].sum())
    res = {"in": mean_std(ins), "out": mean_std(outs)}
    if deg_out:
        res["deg_in"] = mean_std(deg_in)
        res["deg_out"] = mean_std(deg_out)
        res["left_in"] = mean_std(lft_in)
        res["left_out"] = mean_std(lft_out)
    for k, v in by_kind.items():
        res[k] = mean_std(v)
    return res


def curve_with_band(ax, df_seeds: pd.DataFrame, x_col: str, y_col: str, wrap_180: bool = False, **style) -> None:
    stats = df_seeds.groupby(x_col)[y_col].agg(["mean", "std"]).reset_index().sort_values(x_col)
    stats["std"] = stats["std"].fillna(0.0)
    if wrap_180:
        first = stats.iloc[:1].copy()
        first[x_col] = 180.0
        stats = pd.concat([stats, first], ignore_index=True)
    ax.fill_between(stats[x_col], stats["mean"] - stats["std"], stats["mean"] + stats["std"],
                    color=style["color"], alpha=0.15, lw=0)
    ax.plot(stats[x_col], stats["mean"], **style)


# ---------------------------------------------------------------------------
# Figure 1: Three-Stage Visual Roadmap (Paper-Unified Clean Schematic Style)
# ---------------------------------------------------------------------------
ENC_EDGE = "#1d3587"   # blue!55!black from fig1_styles.tex
ENC_FILL = "#e1e7fb"   # blue!12
DEC_EDGE = "#b35806"   # orange!70!black from fig1_styles.tex
DEC_FILL = "#fcebd7"   # orange!15
ACT_EDGE = "#6a2c91"   # violet!70!black from fig1_styles.tex
ACT_FILL = "#f3eaf9"   # violet!10
TEAL_EDGE = "#146356"  # teal!60!black from fig1_styles.tex


def _height_colormap(h: float) -> tuple[float, float, float]:
    """Paper-harmonized scientific height colormap (low energy = deep navy-blue -> teal -> warm gold high energy)."""
    stops = [
        (0.00, (0.11, 0.21, 0.53)),  # deep canonical-well navy (#1c3687, matches ENC_EDGE)
        (0.28, (0.16, 0.47, 0.80)),  # EBM blue (#2978cc)
        (0.56, (0.18, 0.67, 0.63)),  # seafoam teal (#2eab9f)
        (0.80, (0.58, 0.80, 0.44)),  # soft lime-sage
        (1.00, (0.95, 0.83, 0.34)),  # warm sunlit gold (#f2d457)
    ]
    h = float(np.clip(h, 0.0, 1.0))
    for (h0, c0), (h1, c1) in zip(stops[:-1], stops[1:]):
        if h <= h1:
            t = (h - h0) / max(1e-9, h1 - h0)
            return (
                c0[0] + t * (c1[0] - c0[0]),
                c0[1] + t * (c1[1] - c0[1]),
                c0[2] + t * (c1[2] - c0[2]),
            )
    return stops[-1][1]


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


def _draw_harmonic_damping(ax, x_left: float, x_right: float, y_bot: float, y_top: float) -> list[tuple[float, float]]:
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
    col: str = ENC_EDGE,
    box_edge: str = "#1a1a1a",
) -> None:
    """Draw the paper's sharp-framed square view box with the dark-blue mug (matching fig1_styles.tex)."""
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

    def rot_pts(pts):
        return (pts * sz) @ R.T + np.array([cx, cy])

    body = np.array([[-0.48, -0.44], [0.22, -0.44], [0.24, 0.38], [-0.50, 0.38]])
    ax.add_patch(Polygon(rot_pts(body), closed=True, facecolor=col, edgecolor="none", zorder=5))

    t_arc = np.linspace(-0.46 * np.pi, 0.46 * np.pi, 22)
    handle = np.stack([0.22 + 0.29 * np.cos(t_arc), -0.03 + 0.26 * np.sin(t_arc)], axis=1)
    hp = rot_pts(handle)
    ax.plot(hp[:, 0], hp[:, 1], color=col, lw=1.35, solid_capstyle="butt", zorder=5)

    rim = rot_pts(np.array([[-0.48, 0.27], [0.22, 0.27]]))
    ax.plot(rim[:, 0], rim[:, 1], color="white", lw=0.6, solid_capstyle="butt", zorder=6)


def _draw_trapezium(
    ax,
    cx: float,
    cy: float,
    w_top: float,
    w_bot: float,
    h: float,
    label: str,
    vertical: bool = True,
    direction: str = "right",
    fc: str = ENC_FILL,
    ec: str = ENC_EDGE,
) -> None:
    """Draw a TikZ-matching blue encoder (`enc`) or orange decoder (`dec`) trapezium block."""
    if vertical:
        pts = [
            (cx - 0.5 * w_top, cy + 0.5 * h),
            (cx + 0.5 * w_top, cy + 0.5 * h),
            (cx + 0.5 * w_bot, cy - 0.5 * h),
            (cx - 0.5 * w_bot, cy - 0.5 * h),
        ]
    elif direction == "left":
        # Decoder expanding leftward toward reconstructed image
        pts = [
            (cx - 0.5 * h, cy + 0.5 * w_top),
            (cx + 0.5 * h, cy + 0.5 * w_bot),
            (cx + 0.5 * h, cy - 0.5 * w_bot),
            (cx - 0.5 * h, cy - 0.5 * w_top),
        ]
    else:
        pts = [
            (cx - 0.5 * h, cy + 0.5 * w_top),
            (cx + 0.5 * h, cy + 0.5 * w_bot),
            (cx + 0.5 * h, cy - 0.5 * w_bot),
            (cx - 0.5 * h, cy - 0.5 * w_top),
        ]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=0.65, zorder=5))
    x_lbl = cx if vertical else (cx - 0.016 if direction == "left" else cx - 0.010)
    y_lbl = cy + 0.006 if direction == "left" else cy - 0.010
    ax.text(x_lbl, y_lbl, label, fontsize=6.4, color=INK, ha="center", va="center", zorder=6)


PINK_EDGE = "#8a2be2"  # overridden below with warm rose-magenta edge matching pink processed latent
PINK_EDGE = "#8e2c68"
PINK_FILL = "#f9ecf4"


def _draw_zvec(ax, cx: float, cy: float, cell_w: float = 0.17, cell_h: float = 0.135, palette: str = "green") -> None:
    """Draw a 5-cell latent vector column (green initial latent or pink processed latent)."""
    if palette == "green":
        fills = ["#5ab89e", "#a5dfd0", "#2f967b", "#caeoe5", "#76c8b2"]
        fills[3] = "#c8ece2"
        ec = TEAL_EDGE
    else:
        fills = ["#d97fb3", "#f0c2dd", "#bd5190", "#f7dfee", "#e49dc6"]
        ec = PINK_EDGE
    y_top = cy + 2.5 * cell_h
    for i, fc in enumerate(fills):
        y0 = y_top - (i + 1) * cell_h
        pts = [(cx - 0.5 * cell_w, y0), (cx + 0.5 * cell_w, y0),
               (cx + 0.5 * cell_w, y0 + cell_h), (cx - 0.5 * cell_w, y0 + cell_h)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, lw=0.52, zorder=5))


def _draw_voxel_cube(
    ax,
    cx: float,
    cy: float,
    sz: float,
    col_rgb=(0.42, 0.17, 0.57),
    edge_col: str = ACT_EDGE,
    pattern: str = "upright",
) -> None:
    """Draw an upright 3x3x3 voxel cube standing flat on its base (matching \\voxcube in fig8_joint.tikz)."""
    n = 3
    dx, dy = 0.56, 0.46
    ox, oy = cx - 0.28 * sz, cy - 0.23 * sz

    def p3(x, y, z):
        return ox + sz * (x + dx * y), oy + sz * (z + dy * y)

    if pattern == "tilted":
        active_front = {(0, 0), (1, 1), (2, 2), (2, 1)}
        active_top = {(2, 0), (1, 1)}
    else:
        active_front = {(1, 0), (1, 1), (1, 2), (2, 1)}
        active_top = {(1, 0), (1, 1)}

    r, g, b = col_rgb
    faces, fcols = [], []
    rng = np.linspace(-1, 1, n + 1)
    dep = np.linspace(0, 1, n + 1)

    for i in range(n):
        for j in range(n):
            x0, x1 = rng[i], rng[i + 1]
            z0, z1 = rng[j], rng[j + 1]
            faces.append([p3(x0, 0, z0), p3(x1, 0, z0), p3(x1, 0, z1), p3(x0, 0, z1)])
            act = (i, j) in active_front
            w_mix = 0.34 if act else 0.70
            c_scale = 0.66 if act else 0.28
            fcols.append((min(1, r * c_scale + w_mix), min(1, g * c_scale + w_mix), min(1, b * c_scale + w_mix), 0.98))

    for i in range(n):
        for j in range(n):
            x0, x1 = rng[i], rng[i + 1]
            y0, y1 = dep[j], dep[j + 1]
            faces.append([p3(x0, y0, 1), p3(x1, y0, 1), p3(x1, y1, 1), p3(x0, y1, 1)])
            act = (i, j) in active_top
            w_mix = 0.44 if act else 0.80
            c_scale = 0.56 if act else 0.20
            fcols.append((min(1, r * c_scale + w_mix), min(1, g * c_scale + w_mix), min(1, b * c_scale + w_mix), 0.98))

    for i in range(n):
        for j in range(n):
            y0, y1 = dep[i], dep[i + 1]
            z0, z1 = rng[j], rng[j + 1]
            faces.append([p3(1, y0, z0), p3(1, y1, z0), p3(1, y1, z1), p3(1, y0, z1)])
            fcols.append((min(1, r * 0.44 + 0.52), min(1, g * 0.44 + 0.52), min(1, b * 0.44 + 0.52), 0.98))

    pc = PolyCollection(faces, facecolors=fcols, edgecolors=edge_col, linewidths=0.42, zorder=5)
    ax.add_collection(pc)


def make_fig_roadmap() -> None:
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
        ax.text(x_in1, 2.87, "$x$", fontsize=6.8, ha="center", va="bottom", color=INK)
        ax.annotate("", xy=(fx1 - 0.16, 2.60), xytext=(x_in1 + 0.23, 2.60), arrowprops=flow_kw)
        _draw_trapezium(ax, fx1, 2.60, w_top=0.31, w_bot=0.20, h=0.27, label="$f_\\theta$", vertical=False, direction="right")
        ax.annotate("", xy=(cx1 - 0.11, 2.60), xytext=(fx1 + 0.16, 2.60), arrowprops=flow_kw)

        _draw_zvec(ax, cx1, 2.60, cell_w=0.16, cell_h=0.11, palette="green")
        ax.text(cx1, 2.93, "$z$", fontsize=6.8, ha="center", va="bottom", color=TEAL_EDGE)

        # Vertical inner leg: z -> rho(t) -> pink rho(t)z
        ax.annotate("", xy=(cx1, 1.98), xytext=(cx1, 2.28),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))
        ax.text(cx1, 1.828, "$\\rho(t)$", fontsize=6.8, color=ACT_EDGE, ha="center", va="center", zorder=6)
        ax.annotate("", xy=(cx1, 1.40), xytext=(cx1, 1.70),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=PINK_EDGE, lw=0.76))

        _draw_zvec(ax, cx1, 1.08, cell_w=0.16, cell_h=0.11, palette="pink")
        ax.text(cx1, 0.74, "$\\rho(t)z$", fontsize=6.4, ha="center", va="top", color=PINK_EDGE)

        # Bottom decode leg: pink rho(t)z -> orange g_psi -> upright \hat x
        ax.annotate("", xy=(fx1 + 0.16, 1.08), xytext=(cx1 - 0.11, 1.08), arrowprops=dec_flow_kw)
        _draw_trapezium(ax, fx1, 1.08, w_top=0.31, w_bot=0.20, h=0.27, label="$g_\\psi$",
                        vertical=False, direction="left", fc=DEC_FILL, ec=DEC_EDGE)
        ax.annotate("", xy=(x_in1 + 0.23, 1.08), xytext=(fx1 - 0.16, 1.08), arrowprops=dec_flow_kw)
        _draw_mug_icon(ax, x_in1, 1.08, 0.21, angle_deg=4.0, box_edge=DEC_EDGE)
        ax.text(x_in1, 0.74, "$\\hat{x}$", fontsize=6.5, ha="center", va="top", color=INK_2)

        taps1 = _draw_harmonic_damping(ax, x_left=2.24, x_right=3.86, y_bot=0.68, y_top=2.96)
        draw_descent_feedback(taps1, x_target=cx1 + 0.21)

        # =========================================================================
        # STAGE 2: direct pixel warp image x -> W(u) -> W(u)x + 3D landscapes
        # =========================================================================
        cx2 = 4.82
        _draw_mug_icon(ax, cx2, 2.60, 0.24, angle_deg=118.0)
        ax.text(cx2, 2.90, "image $x$", fontsize=6.3, ha="center", va="bottom", color=INK)
        ax.annotate("", xy=(cx2, 1.98), xytext=(cx2, 2.31),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))
        ax.text(cx2, 1.828, "$W(u)$", fontsize=6.8, color=ACT_EDGE, ha="center", va="center", zorder=6)
        ax.annotate("", xy=(cx2, 1.38), xytext=(cx2, 1.70),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))

        _draw_mug_icon(ax, cx2, 1.08, 0.24, angle_deg=4.0, box_edge=ACT_EDGE)
        ax.text(cx2, 0.74, "$W(u)x$", fontsize=6.4, ha="center", va="top", color=INK_2)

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
        ax.text(x_in3, 2.87, "$x$", fontsize=6.8, ha="center", va="bottom", color=INK)
        ax.annotate("", xy=(fx3 - 0.16, 2.60), xytext=(x_in3 + 0.23, 2.60), arrowprops=flow_kw)
        _draw_trapezium(ax, fx3, 2.60, w_top=0.31, w_bot=0.20, h=0.27, label="$f_\\theta$", vertical=False, direction="right")
        ax.annotate("", xy=(cx3 - 0.26, 2.60), xytext=(fx3 + 0.16, 2.60), arrowprops=flow_kw)

        _draw_voxel_cube(ax, cx3, 2.58, sz=0.185, col_rgb=(0.14, 0.58, 0.47), edge_col=TEAL_EDGE, pattern="tilted")
        ax.text(cx3, 2.91, "$V$", fontsize=6.8, ha="center", va="bottom", color=TEAL_EDGE)

        # Vertical inner leg: V -> W_g -> pink W_g V
        ax.annotate("", xy=(cx3, 1.98), xytext=(cx3, 2.30),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=ACT_EDGE, lw=0.76))
        ax.text(cx3, 1.828, "$W_g$", fontsize=6.8, color=ACT_EDGE, ha="center", va="center", zorder=6)
        ax.annotate("", xy=(cx3, 1.38), xytext=(cx3, 1.70),
                    arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.15", color=PINK_EDGE, lw=0.76))

        _draw_voxel_cube(ax, cx3, 1.08, sz=0.185, col_rgb=(0.76, 0.27, 0.56), edge_col=PINK_EDGE, pattern="upright")
        ax.text(cx3, 0.74, "$W_g V$", fontsize=6.4, ha="center", va="top", color=PINK_EDGE)

        # Bottom decode leg: pink W_g V -> orange g_psi -> upright \hat x
        ax.annotate("", xy=(fx3 + 0.16, 1.08), xytext=(cx3 - 0.26, 1.08), arrowprops=dec_flow_kw)
        _draw_trapezium(ax, fx3, 1.08, w_top=0.31, w_bot=0.20, h=0.27, label="$g_\\psi$",
                        vertical=False, direction="left", fc=DEC_FILL, ec=DEC_EDGE)
        ax.annotate("", xy=(x_in3 + 0.23, 1.08), xytext=(fx3 - 0.16, 1.08), arrowprops=dec_flow_kw)
        _draw_mug_icon(ax, x_in3, 1.08, 0.21, angle_deg=4.0, box_edge=DEC_EDGE)
        ax.text(x_in3, 0.74, "$\\hat{x}$", fontsize=6.5, ha="center", va="top", color=INK_2)

        taps3 = _draw_3d_landscape_cascade(ax, 11.68, 1.58, scale=land_scale, mode="vol")
        draw_descent_feedback(taps3, x_target=cx3 + 0.19)

        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        fig.savefig(FIG_DIR / "fig_roadmap.pdf", dpi=600, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(FIG_DIR / "fig_roadmap.png", dpi=300, facecolor="white", transparent=False, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    print("wrote fig_roadmap.pdf")
# ---------------------------------------------------------------------------
# Figure A1: Act I Rotation-Undoing Error & Exemplars vs Prototypes (3.42 in)
# ---------------------------------------------------------------------------
def make_fig_pose_tracking() -> None:
    datasets = [
        ("linear_less_supervised", "linear_supervised", "MNIST", MODEL, "-"),
        ("linear_less_supervised_fashion", "linear_supervised_fashion", "Fashion-MNIST", MODEL_LESS, "--"),
        ("linear_less_supervised_kmnist", "linear_supervised_kmnist", "KMNIST", INK_2, "-."),
    ]
    with plt.rc_context(LOOK):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.42, 1.85), layout="constrained", gridspec_kw={"width_ratios": [1.18, 1.0]})
        ax1.axvspan(-60, 60, color=WASH, lw=0, zorder=0)
        ax1.set_xticks([-180, -90, 0, 90, 180])
        ax1.set_xlim(-180, 180)

        for r_less, r_sup, label, col, ls in datasets:
            frames = load_2d_seeds(r_less, "eval_test.csv")
            per_seed = []
            for df in frames:
                sub = df[df["readout"] == "descent"]
                g = sub.groupby(["rotation", "seed"], as_index=False)[["err_rotation", "rel_rotation", "n", "n_rel"]].sum()
                g["mean_err"] = g["err_rotation"] / g["n"]
                g["mean_rel"] = np.where(g["n_rel"] > 0, g["rel_rotation"] / g["n_rel"], 0.0)
                per_seed.append(g)
            cat = pd.concat(per_seed, ignore_index=True)
            curve_with_band(ax1, cat, "rotation", "mean_rel", wrap_180=True, color=col, lw=1.35, ls=ls, label=label)
            if r_less == "linear_less_supervised":
                curve_with_band(ax1, cat, "rotation", "mean_err", wrap_180=True, color=MUTED, lw=1.0, ls=":", label="MNIST (raw)")

            st_ex = summarize_linear(r_less, "descent")
            st_pr = summarize_linear(r_sup, "descent")
            e_ex, a_ex = st_ex["rel_out"][0], st_ex["out"][0]
            e_pr, a_pr = st_pr["rel_out"][0], st_pr["out"][0]
            ax2.annotate("", xy=(e_ex, a_ex), xytext=(e_pr, a_pr),
                         arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=3, shrinkB=3))
            ax2.scatter([e_pr], [a_pr], color="white", edgecolor=col, s=24, lw=1.2, zorder=3,
                        label="1 prototype / class" if label == "MNIST" else None)
            ax2.scatter([e_ex], [a_ex], color=col, s=26, zorder=4,
                        label="1,000 exemplars" if label == "MNIST" else None)

        ax1.set_title("a  OOD pose-undoing error", loc="left", fontweight="bold")
        ax1.set_xlabel("view rotation (°)")
        ax1.set_ylabel("undoing error (°)")
        ax1.set_ylim(0, 42)
        ax1.text(0, 34, "seen\n±60°", ha="center", va="bottom", fontsize=5.6, color=MUTED)

        ax2.set_title("b  Undoing vs. OOD acc.", loc="left", fontweight="bold")
        ax2.set_xlabel("OOD undoing error (°)")
        ax2.set_ylabel("OOD accuracy (%)")
        ax2.set_xlim(90, -4)
        ax2.set_ylim(18, 97)
        ax2.legend(loc="upper left", frameon=False, fontsize=5.7, handletextpad=0.25)

        handles, labels = ax1.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2, handlelength=1.8, columnspacing=1.0, fontsize=6.0)
        fig.savefig(FIG_DIR / "fig_pose_tracking.pdf")
        fig.savefig(FIG_DIR / "fig_pose_tracking.png", dpi=220)
        plt.close(fig)
    print("wrote fig_pose_tracking.pdf")


# ---------------------------------------------------------------------------
# Figure A2: Flagship 2-Column Multi-Law Psychophysics & Decoded Paths (7.0 in)
# ---------------------------------------------------------------------------
def make_fig_mental_rotation() -> None:
    d = np.load("results/psychophysics/measurements.npz", allow_pickle=True)
    rb = np.load("results/psychophysics/rebuilt_chronometry_shepard.npz")
    with plt.rc_context(LOOK):
        fig = plt.figure(figsize=(7.0, 3.15), layout="constrained")
        outer = fig.add_gridspec(2, 1, height_ratios=[1.45, 0.62], hspace=0.08)
        top = outer[0].subgridspec(1, 4, wspace=0.04)
        bot = outer[1].subgridspec(1, 3, width_ratios=[1.22, 1.22, 0.80], wspace=0.045)

        ax_rot = fig.add_subplot(top[0, 0])
        b_cell = top[0, 1].subgridspec(2, 1, height_ratios=[2.6, 1.0], hspace=0.0)
        ax_ops = fig.add_subplot(b_cell[0])
        ax_never = fig.add_subplot(b_cell[1], sharex=ax_ops)
        ax_chi = fig.add_subplot(top[0, 2])
        ax_shp = fig.add_subplot(top[0, 3])

        # --- Panel a: Arrival steps into the upright basin (<= 15 deg, 3 seeds, no CAP artifact!) ---
        ang2d = rb["angles_2d"]
        m2, s2 = rb["first_arr_2d"].mean(0), rb["first_arr_2d"].std(0, ddof=1)
        t3 = rb["tilts_3d"]
        m3, s3 = rb["first_arr_3d"].mean(0), rb["first_arr_3d"].std(0, ddof=1)

        ax_rot.axvspan(0, 30, color=WASH, lw=0, zorder=0)
        ax_rot.axvspan(30, 60, color=WASH, alpha=0.45, lw=0, zorder=0)
        ax_rot.fill_between(ang2d, m2 - s2, m2 + s2, color=MODEL, alpha=0.16, lw=0)
        ax_rot.plot(ang2d, m2, color=MODEL, lw=1.45, marker="o", ms=3.0, label="2D rot. (±60° span)")

        ax_rot.fill_between(t3, m3 - s3, m3 + s3, color=MODEL_LESS, alpha=0.16, lw=0)
        ax_rot.plot(t3, m3, color=MODEL_LESS, lw=1.45, ls="--", marker="s", ms=2.9, label="3D tilt (0–180° pairs)")

        ax_rot.set_title("a  Upright arrival steps", loc="left", fontweight="bold")
        ax_rot.set_xlabel("angular disparity |θ| (°)")
        ax_rot.set_ylabel("steps to reach ≤15°")
        ax_rot.set_xticks([0, 60, 120, 180])
        ax_rot.set_xlim(-5, 185)
        ax_rot.set_ylim(-0.2, 6.6)
        ax_rot.set_yticks([0, 2, 4, 6])
        ax_rot.legend(loc="upper left", frameon=False, fontsize=5.5, handlelength=1.4, labelspacing=0.22)

        # --- Panel b: Mental size scaling (zoom) & mental scanning (shift) ---
        # Written by measure_halting.py (the script behind measurements.npz is lost): mean steps over the views that
        # halt, and the share that never halts within its 100-step cap, which would otherwise set the mean.
        h = np.load("results/psychophysics/halting_zoom_shift.npz")
        z_norm = np.log(h["zoom_vals"]) / np.log(1.3)  # normalized by training span [1/1.3, 1.3]
        s_norm = h["shift_vals"] / 3.0  # normalized by training span [-3, 3] px
        curves = [(z_norm, "zoom", MODEL, "-", "o", "Zoom (scaling)"),
                  (s_norm, "shift", CLIP_COL, "--", "d", "Shift (scanning)")]
        for ax in (ax_ops, ax_never):
            ax.axvspan(-1.0, 1.0, color=WASH, lw=0, zorder=0)
        for xs, kind, col, ls, mk, lab in curves:
            m, s = h[f"{kind}_steps_halted"].mean(0), h[f"{kind}_steps_halted"].std(0, ddof=1)
            ax_ops.fill_between(xs, m - s, m + s, color=col, alpha=0.16, lw=0)
            ax_ops.plot(xs, m, color=col, lw=1.35, ls=ls, marker=mk, ms=3.0, label=lab)
            nv = 100 * h[f"{kind}_never"]
            ax_never.fill_between(xs, nv.mean(0) - nv.std(0, ddof=1), nv.mean(0) + nv.std(0, ddof=1), color=col, alpha=0.16, lw=0)
            ax_never.plot(xs, nv.mean(0), color=col, lw=1.1, ls=ls, marker=mk, ms=2.4)
        ax_ops.set_title("b  Scaling and scanning", loc="left", fontweight="bold")
        ax_ops.set_ylabel("halting steps")
        ax_ops.set_ylim(0, 12)
        ax_ops.tick_params(labelbottom=False)
        ax_ops.text(0, 0.4, "seen", ha="center", va="bottom", fontsize=5.5, color=MUTED)
        ax_ops.legend(loc="upper right", frameon=False, fontsize=5.7, handlelength=1.4)
        ax_never.set_ylabel("never (%)")
        ax_never.set_ylim(0, 25)
        ax_never.set_yticks([0, 10, 20])
        ax_never.set_xlabel("offset (× training span)")
        ax_never.set_xticks([-2, -1, 0, 1, 2])
        ax_never.set_xlim(-2.45, 2.8)

        # --- Panel c: Zero-shot enantiomorphic mirror chirality ---
        ca = d["chiral_angles"]
        en_m, en_s = d["chiral_enorm_mnist"].mean(0), d["chiral_enorm_mnist"].std(0, ddof=1)
        em_m, em_s = d["chiral_emirr_mnist"].mean(0), d["chiral_emirr_mnist"].std(0, ddof=1)
        kn_m, kn_s = d["chiral_enorm_kmnist"].mean(0), d["chiral_enorm_kmnist"].std(0, ddof=1)
        km_m, km_s = d["chiral_emirr_kmnist"].mean(0), d["chiral_emirr_kmnist"].std(0, ddof=1)

        ax_chi.axvspan(-60, 60, color=WASH, lw=0, zorder=0)
        for ym, ys, col, ls, lbl in [
            (em_m, em_s, WITHOUT, "--", "MNIST mirror"),
            (en_m, en_s, MODEL, "-", "MNIST normal"),
            (km_m, km_s, "#d95f02", ":", "KMNIST mirror"),
            (kn_m, kn_s, MODEL_LESS, "-.", "KMNIST normal"),
        ]:
            ax_chi.fill_between(ca, ym - ys, ym + ys, color=col, alpha=0.14, lw=0)
            ax_chi.plot(ca, ym, color=col, lw=1.3, ls=ls, label=lbl)
        ax_chi.set_title("c  Mirror chirality gap", loc="left", fontweight="bold")
        ax_chi.set_xlabel("view rotation (°)")
        ax_chi.set_ylabel("min canonical energy")
        ax_chi.set_xticks([-180, -90, 0, 90, 180])
        ax_chi.set_xlim(-180, 180)
        ax_chi.set_ylim(0.55, 2.42)
        ax_chi.legend(loc="upper right", frameon=False, fontsize=5.3, ncol=1, handlelength=1.4, labelspacing=0.16)

        # --- Panel d: Non-circular behavioural generalization vs internal canonical distance ---
        d0_m = rb["bin_d_0"].mean(0)
        y0_m, y0_s = rb["bin_same_0"].mean(0), rb["bin_same_0"].std(0, ddof=1)
        d1_m = rb["bin_d_120"].mean(0)
        y1_m, y1_s = rb["bin_same_120"].mean(0), rb["bin_same_120"].std(0, ddof=1)
        k_exp, r2_exp = float(rb["k_exp"]), float(rb["r2_exp"])
        k_gau, r2_gau = float(rb["k_gauss"]), float(rb["r2_gauss"])

        d_fine = np.linspace(0.0, 1.20, 80)
        ax_shp.plot(d_fine, np.exp(-k_gau * (d_fine ** 2)), color=INK, lw=1.1, ls="-.",
                    label=f"Gaussian ($R^2{{=}}{r2_gau:.2f}$)")
        ax_shp.plot(d_fine, np.exp(-k_exp * d_fine), color=MUTED, lw=0.95, ls=":",
                    label=f"Exponential ($R^2{{=}}{r2_exp:.2f}$)")
        ax_shp.fill_between(d0_m, y0_m - y0_s, y0_m + y0_s, color=MODEL, alpha=0.15, lw=0)
        ax_shp.plot(d0_m, y0_m, color=MODEL, lw=1.4, marker="o", ms=2.7, label="0° upright + shear")
        ax_shp.fill_between(d1_m, y1_m - y1_s, y1_m + y1_s, color=MODEL_LESS, alpha=0.15, lw=0)
        ax_shp.plot(d1_m, y1_m, color=MODEL_LESS, lw=1.35, ls="--", marker="s", ms=2.6, label="120° OOD + shear")
        ax_shp.set_title("d  Generalization vs. distance", loc="left", fontweight="bold")
        ax_shp.set_xlabel("internal canonical distance d")
        ax_shp.set_ylabel("same read as clean")
        ax_shp.set_xlim(-0.03, 1.22)
        ax_shp.set_xticks([0.0, 0.4, 0.8, 1.2])
        ax_shp.set_ylim(0.62, 1.03)
        ax_shp.set_yticks([0.7, 0.8, 0.9, 1.0])
        ax_shp.legend(loc="lower left", frameon=False, fontsize=5.15, handlelength=1.35, labelspacing=0.18)

        # --- Bottom panels e, f & g: Decoded 2D/3D trajectories + sheared test examples ---
        def draw_strip(subspec, title_txt, imgs, caps, hi_range=None) -> None:
            ax_host = fig.add_subplot(subspec)
            ax_host.axis("off")
            ax_host.set_title(title_txt, loc="left", fontweight="bold", fontsize=7.1, pad=3.0)
            n_t = len(imgs)
            step_x = 1.0 / float(n_t)
            box_w = step_x * 0.88
            for idx_f, (im, cap) in enumerate(zip(imgs, caps)):
                x0 = idx_f * step_x + (step_x - box_w) * 0.5
                ax_f = ax_host.inset_axes([x0, 0.16, box_w, 0.82])
                disp = np.clip(im, 0.0, 1.0)
                ax_f.imshow(disp, cmap="gray_r", vmin=0.0, vmax=max(0.65, float(disp.max())), extent=(0, 1, 0, 1))
                ax_f.set_aspect("equal")
                ax_f.set_xticks([])
                ax_f.set_yticks([])
                in_hi = hi_range is not None and hi_range[0] <= idx_f <= hi_range[1]
                border_col = MODEL if in_hi else MUTED
                border_lw = 0.90 if (hi_range is not None and idx_f in (0, hi_range[1], n_t - 1)) else 0.55
                for sp in ax_f.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(border_col)
                    sp.set_linewidth(border_lw)
                ax_f.set_xlabel(cap, fontsize=5.8, labelpad=2.0,
                                color=(MODEL if in_hi else INK_2),
                                fontweight=("bold" if (hi_range is not None and idx_f == hi_range[1]) else "normal"))

        def shear_digit_tile(img2d: np.ndarray, gamma: float, deg: float = 0.0) -> np.ndarray:
            import torch
            import torch.nn.functional as F
            t_im = torch.from_numpy(np.float32(img2d))[None, None]
            s = t_im.shape[-1]
            c, sn = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            a = torch.tensor([[1.0, gamma], [0.0, 1.0]], dtype=torch.float32) @ torch.tensor([[c, -sn], [sn, c]], dtype=torch.float32)
            th = torch.cat([a, torch.zeros(2, 1)], dim=1)[None]
            grid = F.affine_grid(th, [1, 1, 2 * s, 2 * s], align_corners=False)
            out = F.avg_pool2d(F.grid_sample(t_im, grid, mode="bilinear", padding_mode="zeros", align_corners=False), 2)[0, 0].numpy()
            yy, xx = np.ogrid[:s, :s]
            rad = np.sqrt(((xx + 0.5) - s / 2) ** 2 + ((yy + 0.5) - s / 2) ** 2)
            mask = np.clip((s / 2) - rad + 0.5, 0.0, 1.0)
            return out * mask

        rem_2d = 150.0 + d["dec2d_degs"]
        imgs_e = [d["dec2d_input"]] + [d["dec2d_frames"][i] for i in range(6)] + [d["dec2d_upright_gt"]]
        caps_e = ["In"] + [f"{abs(rem_2d[i]):.0f}°" for i in range(6)] + ["Up"]
        draw_strip(bot[0, 0], r"e  Decoded 2D path $g_\psi(\rho(t^{(k)})z)$", imgs_e, caps_e, hi_range=(1, 6))

        imgs_f = [d["dec3d_alt1_input"]] + [d["dec3d_alt1_frames"][i] for i in range(6)] + [d["dec3d_alt1_upright_gt"]]
        caps_f = ["In"] + [f"{abs(d['dec3d_alt1_rem_tilts'][i]):.0f}°" for i in range(6)] + ["Up"]
        draw_strip(bot[0, 1], r"f  Decoded 3D path $g_\psi(W_{g^{(k)}}V)$", imgs_f, caps_f, hi_range=(1, 6))

        gammas_g = [0.0, 0.3, 0.6, 0.9, 1.2]
        imgs_g = [shear_digit_tile(d["dec2d_upright_gt"], g, 0.0) for g in gammas_g]
        caps_g = [f"γ={g:.1f}" if i == 0 else f"{g:.1f}" for i, g in enumerate(gammas_g)]
        draw_strip(bot[0, 2], r"g  Sheared test views ($\gamma$)", imgs_g, caps_g, hi_range=None)

        fig.savefig(FIG_DIR / "fig_mental_rotation.pdf")
        fig.savefig(FIG_DIR / "fig_mental_rotation.png", dpi=240)
        plt.close(fig)
    print("wrote fig_mental_rotation.pdf")


# ---------------------------------------------------------------------------
# Figure B: OOD Boundary Exposure (MNIST) + STL-10 Resolution Scaling (7.0 in)
# ---------------------------------------------------------------------------
def make_fig_boundary_stl10() -> None:
    with plt.rc_context(LOOK):
        fig = plt.figure(figsize=(7.0, 2.35), layout="constrained")
        gs = fig.add_gridspec(2, 4, width_ratios=[1.12, 1.12, 0.86, 1.38], height_ratios=[1.0, 0.24])
        ax_reach = fig.add_subplot(gs[0, 0])
        ax_beyond = fig.add_subplot(gs[0, 1])
        ax_params = fig.add_subplot(gs[0, 2])
        ax_stl = fig.add_subplot(gs[0, 3])
        leg_ab = fig.add_subplot(gs[1, 0:2])
        leg_cd = fig.add_subplot(gs[1, 2:4])
        leg_ab.axis("off")
        leg_cd.axis("off")

        # Panel a: Noise reach (1x, 1.25x, 1.5x, 2x) on MNIST
        reaches = [
            (1.0, "annealed_supervised_reach1x"),
            (1.25, "annealed_supervised_reach1_25x"),
            (1.5, "annealed_supervised_reach1_5x"),
            (2.0, "annealed_supervised_reach2x"),
        ]
        xs = [r[0] for r in reaches]
        s1_m, s1_s, s4_m, s4_s, nd_m, nd_s = [], [], [], [], [], []
        for _, rname in reaches:
            st1 = summarize_annealed(rname, "eval_test.csv", "correct")["out"]
            st4 = summarize_annealed(rname, "eval_test_starts4sum.csv", "correct")["out"]
            st0 = summarize_annealed(rname, "eval_test.csv", "first_look")["out"]
            s1_m.append(st1[0]); s1_s.append(st1[1])
            s4_m.append(st4[0]); s4_s.append(st4[1])
            nd_m.append(st0[0]); nd_s.append(st0[1])

        cnn_pose_1x = summarize_annealed("cnn_annealed_inputs_pose_reach1x")["out"][0]
        ax_reach.axhline(cnn_pose_1x, color=VIEWS_COL, lw=1.0, ls=":", label="CNN + pose")
        for xm, ym, ys, col, ls, mk, lbl in [
            (xs, s4_m, s4_s, MODEL, "-", "o", "EBM (4 starts)"),
            (xs, s1_m, s1_s, MODEL_LESS, "--", "s", "EBM (1 descent)"),
            (xs, nd_m, nd_s, WITHOUT, (0, (3, 2)), "^", "No descent"),
        ]:
            ym, ys = np.array(ym), np.array(ys)
            ax_reach.fill_between(xm, ym - ys, ym + ys, color=col, alpha=0.15, lw=0)
            ax_reach.plot(xm, ym, color=col, lw=1.4, ls=ls, marker=mk, ms=3.5, label=lbl)
        ax_reach.set_title("a  Noise reach (MNIST)", loc="left", fontweight="bold")
        ax_reach.set_xlabel("training noise reach (× span)")
        ax_reach.set_ylabel("OOD accuracy (%)")
        ax_reach.set_xticks([1.0, 1.25, 1.5, 2.0])
        ax_reach.set_ylim(55, 100)

        # Panel b: OOD pose-pair budget at reach 2x (0, 5, 15, 50, inf)
        beyonds = [
            (0, "annealed_supervised_reach2x_beyond0"),
            (5, "annealed_supervised_reach2x_beyond5"),
            (15, "annealed_supervised_reach2x_beyond15"),
            (50, "annealed_supervised_reach2x_beyond50"),
            (100, "annealed_supervised"),  # plotted at tick "all"
        ]
        xb = np.arange(len(beyonds))
        b1_m, b1_s, b4_m, b4_s, b0_m, b0_s = [], [], [], [], [], []
        for _, rname in beyonds:
            st1 = summarize_annealed(rname, "eval_test.csv", "correct")["out"]
            st4 = summarize_annealed(rname, "eval_test_starts4sum.csv", "correct")["out"]
            st0 = summarize_annealed(rname, "eval_test.csv", "first_look")["out"]
            b1_m.append(st1[0]); b1_s.append(st1[1])
            b4_m.append(st4[0]); b4_s.append(st4[1])
            b0_m.append(st0[0]); b0_s.append(st0[1])
        cnn_b50 = summarize_annealed("cnn_annealed_inputs_pose_reach2x_beyond50")["out"][0]
        ax_beyond.axhline(cnn_b50, color=VIEWS_COL, lw=1.0, ls=":")
        for ym, ys, col, ls, mk in [
            (b4_m, b4_s, MODEL, "-", "o"),
            (b1_m, b1_s, MODEL_LESS, "--", "s"),
            (b0_m, b0_s, WITHOUT, (0, (3, 2)), "^"),
        ]:
            ym, ys = np.array(ym), np.array(ys)
            ax_beyond.fill_between(xb, ym - ys, ym + ys, color=col, alpha=0.15, lw=0)
            ax_beyond.plot(xb, ym, color=col, lw=1.4, ls=ls, marker=mk, ms=3.5)
        ax_beyond.set_title("b  OOD pose budget (MNIST)", loc="left", fontweight="bold")
        ax_beyond.set_xlabel("OOD pose-labelled views")
        ax_beyond.set_xticks(xb, ["0", "5", "15", "50", "full"])
        ax_beyond.set_ylim(55, 100)

        # Panel c: STL-10 Parameter count (Millions)
        res_px = [32, 64, 96]
        plain_params = [2.77, 9.06, 19.55]
        resnet_params = [5.19, 5.19, 5.19]
        ax_params.plot(res_px, plain_params, color=WITHOUT, lw=1.5, ls="--", marker="^", ms=4, label="Unpooled plain")
        ax_params.plot(res_px, resnet_params, color=MODEL, lw=1.5, ls="-", marker="o", ms=4, label="Pooled ResNet")
        ax_params.set_title("c  Parameters", loc="left", fontweight="bold")
        ax_params.set_xlabel("resolution (px)")
        ax_params.set_ylabel("parameters (M)")
        ax_params.set_xticks(res_px)
        ax_params.set_ylim(0, 22)
        ax_params.legend(loc="upper left", frameon=False, fontsize=6.0, handlelength=1.6)

        # Panel d: STL-10 OOD accuracy vs resolution (32, 64, 96)
        stl_series = [
            ("annealed_supervised_resnet{}_stl10", "eval_test_starts4sum.csv", "EBM ResNet (sup.)", MODEL, "-", "o"),
            ("annealed_less_supervised_resnet{}_stl10", "eval_test_starts4sum.csv", "EBM ResNet (pose withheld)", MODEL_LESS, "--", "s"),
            ("cnn_annealed_views_every_pose_resnet{}_stl10", "eval_test.csv", "CNN all-pose oracle", ORACLE_COL, (0, (1, 1.5)), "D"),
            ("cnn_annealed_views_resnet{}_stl10", "eval_test.csv", "CNN same views", VIEWS_COL, "-", "v"),
            ("annealed_supervised_plain{}_stl10", "eval_test_starts4sum.csv", "EBM plain (unpooled)", WITHOUT, (0, (3, 2)), "^"),
        ]
        for pat, fname, lbl, col, ls, mk in stl_series:
            ms, ss = [], []
            for px in res_px:
                m, s = summarize_annealed(pat.format(px), fname)["out"]
                ms.append(m); ss.append(s)
            ms, ss = np.array(ms), np.array(ss)
            ax_stl.fill_between(res_px, ms - ss, ms + ss, color=col, alpha=0.15, lw=0)
            ax_stl.plot(res_px, ms, color=col, lw=1.45, ls=ls, marker=mk, ms=3.5, label=lbl)
        ax_stl.set_title("d  STL-10 OOD scaling", loc="left", fontweight="bold")
        ax_stl.set_xlabel("resolution (px)")
        ax_stl.set_ylabel("OOD accuracy (%)")
        ax_stl.set_xticks(res_px)
        ax_stl.set_ylim(25, 67)

        # Separate clean legends under (a-b) and (c-d)
        h1, l1 = ax_reach.get_legend_handles_labels()
        h2, l2 = ax_stl.get_legend_handles_labels()
        leg_ab.legend(h1, l1, loc="center", ncols=2, handlelength=1.9, columnspacing=1.2, frameon=False)
        leg_cd.legend(h2, l2, loc="center", ncols=3, handlelength=1.8, columnspacing=0.9, frameon=False, fontsize=6.2)
        fig.savefig(FIG_DIR / "fig_boundary_stl10.pdf")
        fig.savefig(FIG_DIR / "fig_boundary_stl10.png", dpi=220)
        plt.close(fig)
    print("wrote fig_boundary_stl10.pdf")


# ---------------------------------------------------------------------------
# Helper to gather 3D Sim(3) runs (both finished eval_val.csv & ckpt metrics)
# ---------------------------------------------------------------------------
VLM_ROOT = Path("experiments/rot3d/sim3d")   # the Claude runs: sent from the Mac, never in a cluster download


def sim3d_dir(run_name: str) -> Path:
    """Folder of a 3D Sim(3) run: the cluster's download, or for the Claude runs their own folder on the Mac."""
    return (VLM_ROOT if run_name.startswith("vlm_") else ROOT / "sim3d") / run_name


def load_sim3d_sweeps(run_name: str, col: str = "accuracy") -> pd.DataFrame:
    rs = sorted(sim3d_dir(run_name).glob("seed*"))
    frames = []
    for p in rs:
        r = Run(p)
        if not r.eval_path("val").exists():
            continue
        df = r.eval("val")
        s_max = df["step"].max()
        sub = df[(df["step"] == s_max) & (df["objects"] == "unseen")].copy()
        if "weights" in sub.columns:
            w = "final" if "final" in sub["weights"].values else ("ema" if "ema" in sub["weights"].values else sub["weights"].iloc[0])
            sub = sub[sub["weights"] == w]
        sub["val_pct"] = 100.0 * sub[col]
        sub["seed"] = r.seed
        frames.append(sub)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_sim3d_config(run_name: str, final_only: bool = False) -> dict:
    rs = sorted(sim3d_dir(run_name).glob("seed*"))
    rows = []
    for p in rs:
        r = Run(p)
        if r.eval_path("val").exists():
            df = r.eval("val")
            s_max = df["step"].max()
            sub = df[(df["step"] == s_max) & (df["objects"] == "unseen")].copy()
            if "weights" in sub.columns:
                w = "final" if "final" in sub["weights"].values else sub["weights"].iloc[0]
                sub = sub[sub["weights"] == w]
            in_g = sub[sub["inside"] == True]
            out_g = sub[sub["inside"] == False]
            wmean = lambda g, c: float((g[c] * g["n"]).sum() / g["n"].sum() * 100) if c in g and g[c].notna().any() else np.nan
            wraw = lambda g, c: float((g[c] * g["n"]).sum() / g["n"].sum()) if c in g and g[c].notna().any() else np.nan
            rows.append({
                "seed": r.seed, "step": int(s_max), "src": "final",
                "in": wmean(in_g, "accuracy"), "out": wmean(out_g, "accuracy"),
                "blind": wmean(out_g, "accuracy_blind"),
                "first": wmean(out_g, "first_look"), "exact": wmean(out_g, "exact"),
                "close": wmean(out_g, "close"), "close_tilt": wmean(out_g, "close_tilt"),
                "some": wmean(out_g, "some_close"),
                "left_deg": wraw(out_g, "left_deg"), "left_shift": wraw(out_g, "left_shift"),
                "tilt": wmean(out_g[out_g["op"] == "tilt"], "accuracy"),
                "zoom": wmean(out_g[out_g["op"] == "zoom"], "accuracy"),
                "shift": wmean(out_g[out_g["op"] == "shift"], "accuracy"),
                "joint": wmean(out_g[out_g["op"] == "joint_ood"], "accuracy"),
            })
        elif not final_only and r.metrics_path.exists():
            recs = [json.loads(l) for l in r.metrics_path.read_text().splitlines() if l.strip()]
            ev = [d for d in recs if "val_accuracy_in" in d][-1]
            rows.append({
                "seed": r.seed, "step": int(ev["step"]), "src": "ckpt",
                "in": ev["val_accuracy_in"] * 100, "out": ev["val_accuracy_out"] * 100,
                "blind": ev.get("val_accuracy_blind_out", np.nan) * 100,
                "first": ev.get("val_first_look_out", np.nan) * 100,
                "exact": ev.get("val_exact_out", np.nan) * 100,
                "close": ev.get("val_close_out", np.nan) * 100,
                "close_tilt": ev.get("val_close_tilt_out", np.nan) * 100,
                "some": ev.get("val_some_close_out", np.nan) * 100,
                "left_deg": ev.get("val_left_deg_out", np.nan),
                "left_shift": ev.get("val_left_shift_out", np.nan),
                "tilt": ev.get("val_tilt_out", np.nan) * 100,
                "zoom": ev.get("val_zoom_out", np.nan) * 100,
                "shift": ev.get("val_shift_out", np.nan) * 100,
                "joint": ev.get("val_joint_ood", np.nan) * 100,
            })
    df_r = pd.DataFrame(rows)
    res = {"n_seeds": len(df_r), "n_final": int((df_r["src"] == "final").sum()), "steps": list(df_r["step"])}
    for col in ("in", "out", "blind", "first", "exact", "close", "close_tilt", "some", "left_deg", "left_shift", "tilt", "zoom", "shift", "joint"):
        vals = df_r[col].dropna().values
        res[col] = mean_std(vals) if len(vals) else (np.nan, np.nan)
    return res


# ---------------------------------------------------------------------------
# Figure C: 3D Sim(3) Sweeps, Pose Undoing & Invariance Penalty (7.0 in)
# ---------------------------------------------------------------------------
def make_fig_sim3d_and_tax() -> None:
    with plt.rc_context(LOOK):
        fig, (ax_tilt, ax_pose, ax_ops, ax_tax) = plt.subplots(
            1, 4, figsize=(7.0, 2.02), layout="constrained",
            gridspec_kw={"width_ratios": [1.12, 1.02, 1.25, 1.08]}
        )

        # Panel a: Accuracy vs 3D Tilt Angle (0° to 180°)
        ax_tilt.axvspan(0, 30, color=WASH, lw=0, zorder=0)
        sweep_specs = [
            ("sim3d_vol_extrap_128", "accuracy", "Vol. Sim(3) EBM (extrap)", MODEL, "-", 1.55),
            ("sim3d_vol_nodistill_128", "accuracy", "Vol. Sim(3) EBM (no distill)", MODEL_LESS, "--", 1.25),
            ("sim3d_cnn_every_pose_128", "accuracy", "CNN all-pose oracle", ORACLE_COL, (0, (1, 1.5)), 1.15),
            ("sim3d_cnn_pairs_128", "accuracy", "CNN pairs (no distill)", "#d95f02", "-.", 1.15),
            ("clip_l14_sim3d_128_probe", "accuracy", "CLIP ViT-L/14 probe", CLIP_COL, "-", 1.1),
            ("vlm_opus_sim3d_128_examples", "accuracy", "Claude Opus 5.5 (30 ex.)", "#c51b8a", (0, (4, 1.5)), 1.15),
            ("sim3d_cnn_usual_128", "accuracy", "CNN usual (≤30°)", VIEWS_COL, "-", 1.1),
            ("sim3d_vol_extrap_128", "first_look", "Vol. EBM (no descent)", WITHOUT, (0, (3, 2)), 1.05),
        ]
        for rname, col, lbl, c, ls, lw in sweep_specs:
            sw = load_sim3d_sweeps(rname, col)
            sub = sw[sw["op"] == "tilt"]
            curve_with_band(ax_tilt, sub, "value", "val_pct", wrap_180=False, color=c, ls=ls, lw=lw, label=lbl)
        ax_tilt.set_title("a  3D tilt accuracy", loc="left", fontweight="bold")
        ax_tilt.set_xlabel("3D object tilt (°)")
        ax_tilt.set_ylabel("held-out accuracy (%)")
        ax_tilt.set_xlim(0, 180)
        ax_tilt.set_xticks([0, 60, 120, 180])
        ax_tilt.set_ylim(10, 100)
        ax_tilt.text(15, 13, "≤30°", ha="center", va="bottom", fontsize=5.6, color=MUTED)

        # Panel b: 3D Pose Canonicalization vs Tilt Angle (0° to 180°)
        ax_pose.axvspan(0, 30, color=WASH, lw=0, zorder=0)
        pose_specs = [
            ("sim3d_vol_extrap_128", "close_tilt", "Tilt ≤30° (extrap)", MODEL, "-", 1.5),
            ("sim3d_vol_extrap_128", "close", "Full 6-DOF (extrap)", MODEL, (0, (2, 1.5)), 1.25),
            ("sim3d_vol_nodistill_128", "close_tilt", "Tilt ≤30° (no distill)", MODEL_LESS, "--", 1.25),
            ("sim3d_vol_nce_only_128", "close", "Full 6-DOF (no rank)", ORACLE_COL, "-.", 1.1),
        ]
        for rname, col, lbl, c, ls, lw in pose_specs:
            sw = load_sim3d_sweeps(rname, col)
            sub = sw[sw["op"] == "tilt"]
            curve_with_band(ax_pose, sub, "value", "val_pct", wrap_180=False, color=c, ls=ls, lw=lw, label=lbl)
        ax_pose.set_title("b  3D pose undoing", loc="left", fontweight="bold")
        ax_pose.set_xlabel("3D object tilt (°)")
        ax_pose.set_ylabel("pose canonicalized (%)")
        ax_pose.set_xlim(0, 180)
        ax_pose.set_xticks([0, 60, 120, 180])
        ax_pose.set_ylim(40, 102)
        ax_pose.legend(loc="lower left", frameon=False, fontsize=5.6, handlelength=1.5)

        # Panel c: OOD Breakdown across Tilt, Zoom, Shift, and Joint OOD
        bar_models = [
            ("sim3d_cnn_usual_128", "CNN usual", VIEWS_COL),
            ("vlm_opus_sim3d_128_examples", "Opus 5.5 (30 ex.)", "#c51b8a"),
            ("clip_l14_sim3d_128_probe", "CLIP-L probe", CLIP_COL),
            ("sim3d_cnn_pairs_128", "CNN pairs", "#d95f02"),
            ("sim3d_cnn_every_pose_128", "CNN oracle", ORACLE_COL),
            ("sim3d_vol_nodistill_128", "EBM no-distill", MODEL_LESS),
            ("sim3d_vol_extrap_128_long", "EBM extrap (72k)", MODEL),
        ]
        ops = [("tilt", "Tilt"), ("zoom", "Zoom"), ("shift", "Shift"), ("joint", "Joint\nOOD")]
        x = np.arange(len(ops))
        w = 0.114
        for i, (rname, lbl, col) in enumerate(bar_models):
            st = summarize_sim3d_config(rname, final_only=False)
            means = [st[k][0] for k, _ in ops]
            stds = [st[k][1] for k, _ in ops]
            offset = (i - (len(bar_models) - 1) / 2) * w
            ax_ops.bar(x + offset, means, width=w * 0.92, yerr=stds, color=col, alpha=0.9,
                       error_kw={"lw": 0.6, "capsize": 1.1, "ecolor": INK}, label=lbl)
        ax_ops.set_title("c  OOD by regime", loc="left", fontweight="bold")
        ax_ops.set_xticks(x, [lbl for _, lbl in ops])
        ax_ops.set_ylabel("OOD accuracy (%)")
        ax_ops.set_ylim(20, 100)

        # Panel d: The Universal Feed-Forward Invariance Capacity Tax
        regimes = [
            ("MNIST",
             summarize_annealed("cnn_annealed_views")["in"][0],
             summarize_annealed("cnn_annealed_views_every_pose")["in"][0],
             summarize_annealed("annealed_supervised", "eval_test.csv")["in"][0]),
            ("CIFAR",
             summarize_annealed("cnn_annealed_views_resnet_cifar")["in"][0],
             summarize_annealed("cnn_annealed_views_every_pose_resnet_cifar")["in"][0],
             summarize_annealed("annealed_supervised_resnet_cifar", "eval_test_starts4sum.csv")["in"][0]),
            ("STL-10",
             summarize_annealed("cnn_annealed_views_resnet96_stl10")["in"][0],
             summarize_annealed("cnn_annealed_views_every_pose_resnet96_stl10")["in"][0],
             summarize_annealed("annealed_supervised_resnet96_stl10", "eval_test_starts4sum.csv")["in"][0]),
            ("3D\nSim(3)",
             summarize_sim3d_config("sim3d_cnn_usual_128")["in"][0],
             summarize_sim3d_config("sim3d_cnn_every_pose_128")["in"][0],
             summarize_sim3d_config("sim3d_vol_extrap_128_long", final_only=False)["in"][0]),
        ]
        xr = np.arange(len(regimes))
        oracle_delta = [ora - std for _, std, ora, _ in regimes]
        ebm_delta = [ebm - std for _, std, _, ebm in regimes]
        ax_tax.axhline(0, color=INK, lw=0.7)
        ax_tax.bar(xr - 0.17, oracle_delta, width=0.32, color=WITHOUT, alpha=0.88, label="CNN oracle")
        ax_tax.bar(xr + 0.17, ebm_delta, width=0.32, color=MODEL, alpha=0.92, label="EBM")
        for idx, (od, ed) in enumerate(zip(oracle_delta, ebm_delta)):
            ax_tax.text(idx - 0.19, od - 0.45 if od < 0 else od + 0.3, f"{od:+.1f}",
                        ha="center", va="top" if od < 0 else "bottom", fontsize=5.2, color=WITHOUT, fontweight="bold")
            ax_tax.text(idx + 0.19, ed - 0.45 if ed < 0 else ed + 0.3, f"{ed:+.1f}",
                        ha="center", va="top" if ed < 0 else "bottom", fontsize=5.2, color=MODEL, fontweight="bold")
        ax_tax.set_title("d  In-span shift", loc="left", fontweight="bold")
        ax_tax.set_xticks(xr, [r[0] for r in regimes], fontsize=6.0)
        ax_tax.set_ylabel("$\\Delta$ in-span vs ERM (pp)")
        ax_tax.set_ylim(-11.8, 8.2)
        ax_tax.legend(loc="lower left", frameon=False, fontsize=5.6, handlelength=1.2)

        h_tilt, l_tilt = ax_tilt.get_legend_handles_labels()
        fig.legend(h_tilt, l_tilt, loc="outside lower center", ncols=4, handlelength=2.0, columnspacing=1.1)
        fig.savefig(FIG_DIR / "fig_sim3d_and_tax.pdf")
        fig.savefig(FIG_DIR / "fig_sim3d_and_tax.png", dpi=220)
        plt.close(fig)
    print("wrote fig_sim3d_and_tax.pdf")


# ---------------------------------------------------------------------------
# Figure G: Latent Geometry, 3D Sphere Trajectories, Separability & Circularity
# ---------------------------------------------------------------------------
def make_fig_geometry() -> None:
    gpath = Path("results/geometry/measurements.npz")
    if not gpath.exists():
        print("skipping fig_geometry.pdf (results/geometry/measurements.npz not yet generated)")
        return
    gm = np.load(gpath, allow_pickle=True)

    with plt.rc_context(LOOK):
        fig = plt.figure(figsize=(7.0, 4.30), layout="constrained")
        gs = fig.add_gridspec(2, 3, height_ratios=[1.14, 1.0], width_ratios=[1.05, 1.22, 1.06])

        # --- Panel a: Clean Front-Hemisphere 3D Sphere S^2 + Exact Outcome Proportion Bar ---
        ax_sph = fig.add_subplot(gs[0, 0])
        ax_sph.set_aspect("equal")
        ax_sph.axis("off")
        ax_sph.set_xlim(-1.26, 1.56)
        ax_sph.set_ylim(-1.14, 1.18)
        ax_sph.set_title("a  $S^2$ pose flow & end shares", loc="left", fontweight="bold", pad=2)

        el, az = np.deg2rad(20.0), np.deg2rad(-28.0)
        ce, se, ca, sa = np.cos(el), np.sin(el), np.cos(az), np.sin(az)
        sc_r = 0.88
        sx_off = -0.26

        def proj_s2(p):
            x, y, z = p[..., 0], p[..., 1], p[..., 2]
            xr = ca * x + sa * z
            zr = -sa * x + ca * z
            sx = sx_off + sc_r * xr
            sy = sc_r * (ce * y + se * zr)
            depth = -se * y + ce * zr
            return sx, sy, depth

        ax_sph.add_patch(Circle((sx_off, 0), sc_r, facecolor="#f6f9fd", edgecolor="#9aa4b2", lw=0.9, zorder=1))

        phis = np.linspace(0, 2 * np.pi, 140)
        # Shaded upright cap (<=30 deg) and subtle inverted cap (>=150 deg)
        for cap_deg, cap_col, cap_al in [(28.0, MODEL, 0.18), (152.0, MODEL_LESS, 0.12)]:
            th_c0 = np.deg2rad(cap_deg)
            p_c0 = np.stack([np.sin(th_c0) * np.cos(phis), np.full_like(phis, np.cos(th_c0)), np.sin(th_c0) * np.sin(phis)], axis=-1)
            ccx, ccy, _ = proj_s2(p_c0)
            ax_sph.fill(ccx, ccy, color=cap_col, alpha=cap_al, zorder=2)

        for lat_deg, col_l, ls_l, lw_l in [(30, MODEL, ":", 0.70), (90, "#eb6834", "--", 0.80), (150, MODEL_LESS, ":", 0.65)]:
            th = np.deg2rad(lat_deg)
            pr = np.stack([np.sin(th) * np.cos(phis), np.full_like(phis, np.cos(th)), np.sin(th) * np.sin(phis)], axis=-1)
            rx, ry, rd = proj_s2(pr)
            ax_sph.plot(np.where(rd >= 0, rx, np.nan), np.where(rd >= 0, ry, np.nan), color=col_l, ls=ls_l, lw=lw_l, alpha=0.80, zorder=3)
        # Single clean central meridian for 3D cue without grid clutter
        ths_m = np.linspace(-np.pi / 2, np.pi / 2, 90)
        pm0 = np.stack([np.sin(ths_m) * np.sin(np.deg2rad(28.0)), np.cos(ths_m), np.sin(ths_m) * np.cos(np.deg2rad(28.0))], axis=-1)
        mx0, my0, md0 = proj_s2(pm0)
        ax_sph.plot(np.where(md0 >= 0, mx0, np.nan), np.where(md0 >= 0, my0, np.nan), color="#d6dde6", lw=0.5, zorder=2)

        # Select 15 strictly front-hemisphere, non-crossing paths in exact 80% / 12% / 8% outcome proportion!
        traj_all = gm["sph_strat_pole_traj"] if "sph_strat_pole_traj" in gm else gm["sph_blind_pole_traj"]
        end_tilts = np.rad2deg(np.arccos(np.clip(traj_all[:, -1, 1], -1.0, 1.0)))
        start_tilts = np.rad2deg(np.arccos(np.clip(traj_all[:, 0, 1], -1.0, 1.0)))
        _, _, d_start = proj_s2(traj_all[:, 0, :])
        _, _, d_end = proj_s2(traj_all[:, -1, :])

        def smooth_s2_path(tr):
            sm = tr.copy()
            for _ in range(6):
                sm[1:-1] = 0.25 * sm[:-2] + 0.50 * sm[1:-1] + 0.25 * sm[2:]
                sm /= np.linalg.norm(sm, axis=-1, keepdims=True) + 1e-8
            dense = [sm[0]]
            for s_i in range(1, len(sm)):
                p0, p1 = dense[-1], sm[s_i]
                ang = np.arccos(np.clip(float(np.dot(p0, p1)), -1.0, 1.0))
                if ang < np.deg2rad(1.0):
                    continue
                n_sub = max(1, int(np.ceil(np.rad2deg(ang) / 5.0)))
                for k_s in range(1, n_sub + 1):
                    f = k_s / n_sub
                    q = (np.sin((1 - f) * ang) * p0 + np.sin(f * ang) * p1) / max(np.sin(ang), 1e-6)
                    dense.append(q / max(np.linalg.norm(q), 1e-6))
            return np.stack(dense)

        #Note: at North Pole (0,1,0), depth = -sin(20 deg) = -0.34 (visible top cap!).
        # Rotate each sampled trajectory around the vertical y-axis (exact heading symmetry!) to spread 11 real
        # trajectories (9 upright = 82%, 1 side = 9%, 1 inverted = 9%) evenly across the visible front hemisphere!
        def yaw_align(tr: np.ndarray, target_az_deg: float) -> np.ndarray:
            # Align initial horizontal azimuth atan2(x, z) to camera front (-az = +28 deg) + spread offset
            p_init = tr[0] if np.hypot(tr[0, 0], tr[0, 2]) > 0.12 else tr[len(tr) // 2]
            cur_phi = np.arctan2(p_init[0], p_init[2])
            des_phi = np.deg2rad(28.0 + target_az_deg)
            dphi = des_phi - cur_phi
            cd, sd = np.cos(dphi), np.sin(dphi)
            out = tr.copy()
            out[:, 0] = cd * tr[:, 0] + sd * tr[:, 2]
            out[:, 2] = -sd * tr[:, 0] + cd * tr[:, 2]
            return out

        def is_direct_path(tr: np.ndarray) -> bool:
            sm = smooth_s2_path(tr)
            # Arc length on sphere vs geodesic distance between start and end
            dots = np.clip(np.sum(sm[:-1] * sm[1:], axis=-1), -1.0, 1.0)
            arc = float(np.sum(np.arccos(dots)))
            geo = float(np.arccos(np.clip(float(np.dot(sm[0], sm[-1])), -1.0, 1.0))) + 0.08
            return arc < 1.75 * geo and geo > 0.25

        # Pick 9 real upright trajectories spanning 60, 90, 120, 150 deg starts + 1 side + 1 inverted (= 9:1:1 ~ 79%:12%:8%!)
        cand_up_all = [i for i in range(len(traj_all)) if end_tilts[i] <= 18.0 and start_tilts[i] >= 58.0 and is_direct_path(traj_all[i])]
        # Stratified across start tilts (from deep 150 deg up to 60 deg)
        cand_up_all.sort(key=lambda i: start_tilts[i])
        if len(cand_up_all) >= 9:
            idxs_9 = np.linspace(0, len(cand_up_all) - 1, 9).round().astype(int)
            picked_up = [cand_up_all[k] for k in idxs_9]
        else:
            picked_up = cand_up_all[:9]

        az_spread = [-58, -42, -26, -11, 3, 17, 31, 45, 58]
        cand_side = [i for i in range(len(traj_all)) if 72.0 <= end_tilts[i] <= 108.0 and start_tilts[i] >= 115.0 and is_direct_path(traj_all[i])][:1]
        if not cand_side:
            cand_side = [i for i in range(len(traj_all)) if 70.0 <= end_tilts[i] <= 110.0][:1]
        cand_down = [i for i in range(len(traj_all)) if end_tilts[i] >= 152.0 and 90.0 <= start_tilts[i] <= 155.0][:1]
        if not cand_down:
            cand_down = [i for i in range(len(traj_all)) if end_tilts[i] >= 150.0][:1]

        draw_specs = (
            [(picked_up[k], az_spread[k % len(az_spread)], MODEL, 0.95, 0.78) for k in range(len(picked_up))]
            + [(i, -46.0, "#eb6834", 1.05, 0.88) for i in cand_side]
            + [(i, +34.0, MODEL_LESS, 1.05, 0.88) for i in cand_down]
        )
        for idx_t, az_t, c_tr, lw_t, al_t in draw_specs:
            aligned = yaw_align(traj_all[idx_t], az_t)
            dense_arr = smooth_s2_path(aligned)
            tx, ty, td = proj_s2(dense_arr)
            vis = td >= -0.38
            ax_sph.plot(np.where(vis, tx, np.nan), np.where(vis, ty, np.nan), color=c_tr, lw=lw_t, alpha=al_t, zorder=5)
            mid_i = len(tx) // 2
            if mid_i + 1 < len(tx) and td[mid_i] > -0.20 and len(tx) > 5:
                ax_sph.annotate(
                    "", xy=(tx[mid_i + 1], ty[mid_i + 1]), xytext=(tx[mid_i - 1], ty[mid_i - 1]),
                    arrowprops=dict(arrowstyle="->,head_width=0.11,head_length=0.14", color=c_tr, lw=0.85),
                    zorder=6,
                )
            ax_sph.scatter([tx[0]], [ty[0]], s=11, facecolor="white", edgecolor=c_tr, linewidth=0.85, zorder=7)
            ax_sph.scatter([tx[-1]], [ty[-1]], s=13, facecolor=c_tr, edgecolor="white", linewidth=0.4, zorder=8)

        nx, ny, _ = proj_s2(np.array([0.0, 1.0, 0.0]))
        ax_sph.scatter([nx], [ny], s=30, color="#143d73", marker="*", zorder=9)
        ax_sph.text(sx_off, sc_r + 0.07, "upright ($0^\\circ$)", fontsize=5.6, ha="center", va="bottom", color=MODEL, fontweight="bold")
        ax_sph.text(sx_off, -sc_r - 0.06, "inverted ($180^\\circ$)", fontsize=5.3, ha="center", va="top", color=MUTED)

        # Vertical stacked proportion bar right next to the sphere (6-start Volumetric EBM outcome shares!)
        left_rk = gm["sph_rank_left_deg"]
        sh_up = float(np.mean(left_rk <= 30.0) * 100.0)
        sh_side = float(np.mean((left_rk >= 60.0) & (left_rk < 120.0)) * 100.0)
        sh_down = float(np.mean(left_rk >= 150.0) * 100.0)
        sh_other = max(0.0, 100.0 - sh_up - sh_side - sh_down)

        bx0, bw = 0.78, 0.20
        by_bot, bh_tot = -0.84, 1.68
        # Stack from bottom (inverted -> side -> other -> upright at top, matching sphere latitude!)
        segs_bar = [
            (sh_down, MODEL_LESS, f"{sh_down:.0f}% inv.", -0.03),
            (sh_side, "#eb6834", f"{sh_side:.0f}% side", +0.02),
            (sh_other, "#cbd2dc", "", 0.0),
            (sh_up, MODEL, f"{sh_up:.0f}%\nupright", 0.0),
        ]
        cur_y = by_bot
        for pct_s, col_s, lbl_s, dy_lbl in segs_bar:
            h_s = bh_tot * (pct_s / 100.0)
            if h_s > 0.005:
                ax_sph.add_patch(
                    FancyBboxPatch(
                        (bx0, cur_y + 0.01), bw, max(h_s - 0.02, 0.01),
                        boxstyle="round,pad=0.0,rounding_size=0.02",
                        facecolor=col_s, edgecolor="none", alpha=0.88, zorder=5,
                    )
                )
                if lbl_s:
                    is_bold_s = "upright" in lbl_s
                    ax_sph.text(
                        bx0 + bw + 0.05, cur_y + 0.5 * h_s + dy_lbl, lbl_s,
                        fontsize=5.2 if not is_bold_s else 5.7,
                        fontweight="bold" if is_bold_s else "normal",
                        color=col_s if col_s != MODEL_LESS else "#147a5c",
                        ha="left", va="center", linespacing=0.95,
                    )
            cur_y += h_s
        ax_sph.text(bx0 + 0.5 * bw, by_bot + bh_tot + 0.06, "ends", fontsize=5.3, color=INK_2, ha="center", va="bottom", fontweight="bold")

        # --- Panel b: Azimuthal Pole Disc + Rendered 3D Chair Pose Thumbnails on Outskirts ---
        ax_disc = fig.add_subplot(gs[0, 1])
        ax_disc.set_aspect("equal")
        ax_disc.axis("off")
        ax_disc.set_xlim(-1.46, 1.46)
        ax_disc.set_ylim(-1.40, 1.34)
        ax_disc.set_title("b  Unrolled pole map & example poses", loc="left", fontweight="bold", pad=5)

        disc_R = 0.67
        rad_fn = lambda deg: disc_R * np.sin(np.deg2rad(deg) / 2.0)
        ax_disc.add_patch(Circle((0, 0), disc_R, facecolor="white", edgecolor="#b8c1cc", lw=0.85, zorder=1))
        r60, r120, r150 = rad_fn(60), rad_fn(120), rad_fn(150)
        th_c = np.linspace(0, 2 * np.pi, 160)
        ax_disc.fill(
            np.concatenate([r120 * np.cos(th_c), r60 * np.cos(th_c[::-1])]),
            np.concatenate([r120 * np.sin(th_c), r60 * np.sin(th_c[::-1])]),
            color="#eb6834", alpha=0.12, lw=0, zorder=2,
        )
        ax_disc.fill(
            np.concatenate([disc_R * np.cos(th_c), r150 * np.cos(th_c[::-1])]),
            np.concatenate([disc_R * np.sin(th_c), r150 * np.sin(th_c[::-1])]),
            color=MODEL_LESS, alpha=0.13, lw=0, zorder=2,
        )
        ax_disc.add_patch(Circle((0, 0), rad_fn(16), facecolor=MODEL, alpha=0.20, lw=0, zorder=2))
        ax_disc.add_patch(Circle((0, 0), rad_fn(90), facecolor="none", edgecolor="#9aa4b2", ls=(0, (2, 2)), lw=0.65, zorder=3))

        ar_rk = gm["sph_rank_around_deg"]
        hit_rk = gm["sph_rank_hit"]
        rr = rad_fn(left_rk)
        px_d = rr * np.sin(np.deg2rad(ar_rk))
        py_d = -rr * np.cos(np.deg2rad(ar_rk))

        # Smooth, light trajectories on disc (only 18 clean paths so clusters stand out)
        traj_rk = gm["sph_rank_pole_traj"]
        for i_t in range(0, min(54, len(traj_rk)), 3):
            tr_p = smooth_s2_path(traj_rk[i_t])
            lt_p = np.rad2deg(np.arccos(np.clip(tr_p[:, 1], -1.0, 1.0)))
            ar_p = np.rad2deg(np.arctan2(tr_p[:, 0], tr_p[:, 2]))
            rp_t = rad_fn(lt_p)
            xd, yd = rp_t * np.sin(np.deg2rad(ar_p)), -rp_t * np.cos(np.deg2rad(ar_p))
            jumps = np.hypot(np.diff(xd), np.diff(yd)) > 0.32
            xd_p, yd_p = xd.copy(), yd.copy()
            xd_p[1:][jumps] = np.nan
            yd_p[1:][jumps] = np.nan
            col_k = MODEL if lt_p[-1] < 30 else ("#eb6834" if lt_p[-1] < 120 else MODEL_LESS)
            ax_disc.plot(xd_p, yd_p, color=col_k, lw=0.50, alpha=0.28, zorder=4)

        m_hit = hit_rk == 1
        ax_disc.scatter(px_d[m_hit], py_d[m_hit], s=4.8, facecolor=INK, alpha=0.55, lw=0, zorder=6)
        ax_disc.scatter(px_d[~m_hit], py_d[~m_hit], s=7.0, facecolor="none", edgecolor=WITHOUT, lw=0.70, zorder=7)

        # Helper to place crisp white-background 3D chair pose thumbnails around the outskirts of the pole disc!
        def add_pose_thumb(key_name: str, cx_t: float, cy_t: float, target_xy: tuple[float, float], border_col: str, lbl: str, lbl_pos: str = "bottom"):
            if f"chair_pose_{key_name}" not in gm:
                return
            im = gm[f"chair_pose_{key_name}"].astype(float)
            # Crop tight bounding box around chair with small margin so chair fills thumbnail crisply
            nz = np.argwhere(im > 0.02)
            if len(nz) > 0:
                r0, c0 = nz.min(axis=0)
                r1, c1 = nz.max(axis=0)
                pad_p = 10
                s_len = max(r1 - r0, c1 - c0) + 2 * pad_p
                rm, cm_c = (r0 + r1) // 2, (c0 + c1) // 2
                y_a, y_b = max(0, rm - s_len // 2), min(im.shape[0], rm + s_len // 2)
                x_a, x_b = max(0, cm_c - s_len // 2), min(im.shape[1], cm_c + s_len // 2)
                im = im[y_a:y_b, x_a:x_b]
            # High-contrast white-paper render: white background, slate-shaded 3D surface
            rgb = np.ones((*im.shape, 3), dtype=float)
            mask_fg = im > 0.02
            shade_v = np.clip(0.88 - 0.72 * im, 0.12, 0.85)
            rgb[mask_fg, 0] = shade_v[mask_fg] * 0.88
            rgb[mask_fg, 1] = shade_v[mask_fg] * 0.93
            rgb[mask_fg, 2] = np.clip(shade_v[mask_fg] * 1.05, 0.0, 1.0)

            hw = 0.205
            # Leader line from thumbnail center to the corresponding ring/cluster on the pole map!
            ax_disc.plot([cx_t, target_xy[0]], [cy_t, target_xy[1]], color=border_col, lw=0.70, ls="-", alpha=0.75, zorder=8)
            ax_disc.scatter([target_xy[0]], [target_xy[1]], s=9, facecolor=border_col, edgecolor="white", lw=0.4, zorder=9)
            ax_disc.imshow(rgb, extent=[cx_t - hw, cx_t + hw, cy_t - hw, cy_t + hw], zorder=10, interpolation="bilinear")
            box_p = FancyBboxPatch(
                (cx_t - hw, cy_t - hw), 2 * hw, 2 * hw,
                boxstyle="round,pad=0.0,rounding_size=0.04",
                facecolor="none", edgecolor=border_col, lw=0.95, zorder=11,
            )
            ax_disc.add_patch(box_p)
            if lbl_pos == "bottom":
                ax_disc.text(cx_t, cy_t - hw - 0.03, lbl, fontsize=4.9, color=INK, ha="center", va="top", zorder=12)
            elif lbl_pos == "top":
                ax_disc.text(cx_t, cy_t + hw + 0.025, lbl, fontsize=4.9, color=INK, ha="center", va="bottom", zorder=12)

        r90 = rad_fn(90)
        add_pose_thumb("upright", -1.04, 0.90, (0.0, 0.0), MODEL, "upright ($0^\\circ$)", "top")
        add_pose_thumb("back_up", 0.0, 0.96, (0.0, r90), "#eb6834", "back up ($90^\\circ$)", "top")
        add_pose_thumb("front_up", 0.0, -0.98, (0.0, -r90), "#eb6834", "front up ($90^\\circ$)", "bottom")
        add_pose_thumb("left_flank", -1.10, -0.03, (-r90, 0.0), "#eb6834", "flank ($90^\\circ$)", "bottom")
        add_pose_thumb("right_flank", 1.10, -0.03, (r90, 0.0), "#eb6834", "flank ($90^\\circ$)", "bottom")
        add_pose_thumb("upside_down", 1.02, -0.90, (disc_R * 0.707, -disc_R * 0.707), MODEL_LESS, "inverted ($180^\\circ$)", "bottom")

        # --- Panel c: Embedding Point Clouds Before (u=0) vs After (u_hat) Canonicalization ---
        gs_cloud = gs[0, 2].subgridspec(1, 2, wspace=0.08)
        ax_c0 = fig.add_subplot(gs_cloud[0, 0])
        ax_c1 = fig.add_subplot(gs_cloud[0, 1])
        emb_r = gm["cloud3d_emb_raw_2d"]
        emb_c = gm["cloud3d_emb_can_2d"]
        yc = gm["cloud3d_y"]
        cmap10 = plt.get_cmap("tab10")
        for c_i in range(10):
            mc = yc == c_i
            ax_c0.scatter(emb_r[mc, 0], emb_r[mc, 1], s=5.5, color=cmap10(c_i), alpha=0.72, lw=0)
            ax_c1.scatter(emb_c[mc, 0], emb_c[mc, 1], s=5.5, color=cmap10(c_i), alpha=0.78, lw=0)
        for axx in (ax_c0, ax_c1):
            axx.set_xticks([])
            axx.set_yticks([])
            for sp in ("top", "right", "bottom", "left"):
                axx.spines[sp].set_visible(True)
                axx.spines[sp].set_color("#d5dbe3")
                axx.spines[sp].set_linewidth(0.6)
        sr3 = gm["sep3d_raw"]
        sc3 = gm["sep3d_can"]
        ax_c0.set_title("c  OOD cloud ($u{=}0$)", loc="left", fontweight="bold", fontsize=7.2)
        ax_c1.set_title("Canonical ($\\hat u$)", loc="left", fontweight="bold", fontsize=7.2, color=MODEL)
        ax_c0.set_xlabel(f"Sil {sr3[:,1].mean():.2f}, NCC {sr3[:,2].mean():.0f}%", fontsize=5.7, color=WITHOUT)
        ax_c1.set_xlabel(f"Sil +{sc3[:,1].mean():.2f}, NCC {sc3[:,2].mean():.0f}%", fontsize=5.7, color=MODEL, fontweight="bold")

        # --- Panel d: Concept Separability Across Domains (Nearest-Centroid & Fisher Ratio) ---
        ax_sep = fig.add_subplot(gs[1, 0])
        domains = ["2D MNIST\n(Annealed)", "2D STL-10\n(ResNet)", "3D Sim(3)\n(Vol. EBM)"]
        raw_ncc = [gm["sep2d_mnist_raw"][:, 2].mean(), gm["sep2d_stl10_raw"][:, 2].mean(), gm["sep3d_raw"][:, 2].mean()]
        can_ncc = [gm["sep2d_mnist_can"][:, 2].mean(), gm["sep2d_stl10_can"][:, 2].mean(), gm["sep3d_can"][:, 2].mean()]
        raw_sd = [gm["sep2d_mnist_raw"][:, 2].std(), gm["sep2d_stl10_raw"][:, 2].std(), gm["sep3d_raw"][:, 2].std()]
        can_sd = [gm["sep2d_mnist_can"][:, 2].std(), gm["sep2d_stl10_can"][:, 2].std(), gm["sep3d_can"][:, 2].std()]
        xd_b = np.arange(3)
        wb = 0.26
        ax_sep.bar(xd_b - wb / 2, raw_ncc, width=wb, yerr=raw_sd, color=WITHOUT, alpha=0.82, capsize=1.8, error_kw={"lw": 0.7}, label="Before ($u{=}0$)")
        ax_sep.bar(xd_b + wb / 2, can_ncc, width=wb, yerr=can_sd, color=MODEL, alpha=0.90, capsize=1.8, error_kw={"lw": 0.7}, label="Canonical ($\\hat u$)")
        # Mark 3D CNN oracle NCC as reference diamond on 3D bar
        ora_ncc = gm["sep3d_cnn_oracle"][:, 2].mean()
        usu_ncc = gm["sep3d_cnn_usual"][:, 2].mean()
        ax_sep.scatter([2 + wb / 2], [ora_ncc], marker="D", s=18, color="#222222", zorder=6, label="CNN oracle")
        ax_sep.scatter([2 - wb / 2], [usu_ncc], marker="v", s=18, color=INK_2, zorder=6, label="CNN usual")
        ax_sep.set_xticks(xd_b, domains, fontsize=5.9)
        ax_sep.set_ylabel("OOD nearest-centroid (%)")
        ax_sep.set_ylim(15, 116)
        ax_sep.set_yticks([20, 40, 60, 80, 100])
        ax_sep.set_title("d  Concept separability", loc="left", fontweight="bold")
        ax_sep.legend(loc="upper center", frameon=False, fontsize=5.2, ncol=2, handlelength=1.0, columnspacing=0.7)

        # --- Panel e: Circularity of Annealed Embeddings Around 360° Heading ---
        gs_loops = gs[1, 1].subgridspec(1, 2, wspace=0.10)
        ax_l1 = fig.add_subplot(gs_loops[0, 0])
        ax_l2 = fig.add_subplot(gs_loops[0, 1])

        cls_list = [str(s) for s in gm["cloud3d_classes"]]
        c3_cls = gm["circ3d_cls"]
        c3_c1 = gm["circ3d_emb_c1"]
        c3_c2 = gm["circ3d_emb_c2"]
        cls_mean_c1 = [(c_i, cls_list[c_i], float(c3_c1[c3_cls == c_i].mean())) for c_i in range(len(cls_list))]
        cls_sorted = sorted(cls_mean_c1, key=lambda x: x[2], reverse=True)
        hi_name = cls_sorted[0][1]
        lo_name = cls_sorted[-1][1]

        cmap_hsv = plt.get_cmap("hsv")
        for ax_l, nm_l, is_hi in [(ax_l1, hi_name, True), (ax_l2, lo_name, False)]:
            pts_l = gm[f"loop3d_{nm_l.replace(' ', '_')}"]
            pts_l = pts_l / (np.max(np.abs(pts_l)) + 1e-8)
            pts_closed = np.vstack([pts_l, pts_l[:1]])
            segs = np.stack([pts_closed[:-1], pts_closed[1:]], axis=1)
            cols_l = [cmap_hsv(i / len(pts_l)) for i in range(len(pts_l))]
            lc = LineCollection(segs, colors=cols_l, linewidths=1.8, zorder=4)
            ax_l.add_collection(lc)
            ax_l.scatter(pts_l[::6, 0], pts_l[::6, 1], s=8, c=[cmap_hsv(i / len(pts_l)) for i in range(0, len(pts_l), 6)],
                         edgecolors="black", linewidths=0.25, zorder=5)
            # Mark 0 deg and 180 deg headings explicitly!
            p0 = pts_l[0]
            p180 = pts_l[len(pts_l) // 2]
            ax_l.text(p0[0] * 1.18, p0[1] * 1.18, "$0^\\circ$", fontsize=4.9, ha="center", va="center", color="#b01818", fontweight="bold")
            if is_hi:
                ax_l.text(p180[0] * 1.20, p180[1] * 1.20, "$180^\\circ$", fontsize=4.9, ha="center", va="center", color="#0c6b6b", fontweight="bold")
            ax_l.set_xlim(-1.34, 1.34)
            ax_l.set_ylim(-1.34, 1.34)
            ax_l.set_aspect("equal")
            ax_l.set_xticks([])
            ax_l.set_yticks([])
            for sp in ("top", "right", "bottom", "left"):
                ax_l.spines[sp].set_visible(True)
                ax_l.spines[sp].set_color("#d5dbe3")
                ax_l.spines[sp].set_linewidth(0.6)
            c_idx = cls_list.index(nm_l)
            c1_val = float(c3_c1[c3_cls == c_idx].mean())
            c2_val = float(c3_c2[c3_cls == c_idx].mean())
            if is_hi:
                ax_l.set_xlabel(f"$C_1{{=}}{c1_val:.2f}$ ($1\\times$ loop)", fontsize=5.5, fontweight="bold", color=MODEL)
            else:
                ax_l.set_xlabel(f"$C_1{{=}}{c1_val:.2f},\\,C_2{{=}}{c2_val:.2f}$ ($2\\times$)", fontsize=5.4, color=INK_2)
        ax_l1.set_title(f"e  {hi_name} ($360^\\circ$)", loc="left", fontweight="bold", fontsize=6.9)
        ax_l2.set_title(f"{lo_name} ($180^\\circ$ sym.)", loc="left", fontweight="bold", fontsize=6.8, color=INK_2)

        # --- Panel f: Embedding Circularity C1 vs Object Heading Prominence ---
        ax_circ = fig.add_subplot(gs[1, 2])
        x_prom = gm["circ3d_prom_m1"]
        y_circ = gm["circ3d_emb_c1"]
        # Individual held-out objects (faint) + class centroids (bold annotated!)
        for c_i in range(len(cls_list)):
            mc = c3_cls == c_i
            ax_circ.scatter(x_prom[mc], y_circ[mc], s=11, color=cmap10(c_i), alpha=0.28, lw=0, zorder=2)
            xm, ym = float(x_prom[mc].mean()), float(y_circ[mc].mean())
            ax_circ.scatter([xm], [ym], s=32, color=cmap10(c_i), edgecolor="white", linewidth=0.6, zorder=5)

        # Linear fit across all held-out 3D objects + 2D Annealed MNIST class trend
        slope_f, inter_f = np.polyfit(x_prom, y_circ, 1)
        xx_f = np.linspace(float(x_prom.min()), float(x_prom.max()), 50)
        r_val = float(np.corrcoef(x_prom, y_circ)[0, 1])
        ax_circ.plot(xx_f, slope_f * xx_f + inter_f, color=MODEL, lw=1.25, ls="--", zorder=4,
                     label=f"3D Vol. EBM ($r={r_val:.2f}$)")

        # Also plot 2D Annealed EBM class means (hollow triangles) to show generality across 2D & 3D annealed models!
        p2d, c2d, cl2d = gm["circ2d_prom_m1"], gm["circ2d_emb_c1"], gm["circ2d_cls"]
        p2_m = [float(p2d[cl2d == d].mean()) for d in range(10)]
        c2_m = [float(c2d[cl2d == d].mean()) for d in range(10)]
        r2_val = float(np.corrcoef(p2d, c2d)[0, 1])
        ax_circ.scatter(p2_m, c2_m, s=18, marker="^", facecolor="none", edgecolor="#6a3d9a", lw=0.85, zorder=4,
                        label=f"2D Annealed ($r={r2_val:.2f}$)")

        # Annotate extreme classes cleanly (top-2 prominent and bottom-2 symmetric)
        for c_i, cname, _ in [cls_sorted[0], cls_sorted[1], cls_sorted[-2], cls_sorted[-1]]:
            mc = c3_cls == c_i
            xm, ym = float(x_prom[mc].mean()), float(y_circ[mc].mean())
            dx = -0.02 if xm > 0.55 else 0.02
            ha_c = "right" if xm > 0.55 else "left"
            ax_circ.text(xm + dx, ym, cname, fontsize=5.4, color=INK, ha=ha_c, va="center", zorder=7)

        ax_circ.set_title("f  Heading circularity law", loc="left", fontweight="bold")
        ax_circ.set_xlabel("Object heading prominence ($m{=}1$)")
        ax_circ.set_ylabel("Embedding circularity $C_1$")
        xmax_c = max(float(x_prom.max()), float(max(p2_m))) * 1.16
        ymax_c = max(float(y_circ.max()), float(max(c2_m))) * 1.16
        ax_circ.set_xlim(-0.02, xmax_c)
        ax_circ.set_ylim(-0.03, ymax_c)
        ax_circ.legend(loc="lower right", frameon=False, fontsize=5.4, handlelength=1.3)

        fig.savefig(FIG_DIR / "fig_geometry.pdf")
        fig.savefig(FIG_DIR / "fig_geometry.png", dpi=240)
        plt.close(fig)
    print("wrote fig_geometry.pdf")


# ---------------------------------------------------------------------------
# Booktabs LaTeX Tables
# ---------------------------------------------------------------------------
def make_tables() -> None:
    # 1. Table 1: Model progression overview (for Methods §3.3)
    tab_models = r"""% generated by make_report_assets.py
\begin{tabular}{llllll}
\toprule
Model family & State space & Action $T_g$ & Energy $E(x, g)$ & Smoothing $\sigma$ & Pose-free mode \\
\midrule
Linear latent (\S\ref{sec:inference}) & Vector $z \in \mathbb{R}^D$ & Matrix $\exp(t A) z$ & $\| \exp(tA) z - r_c \|^2$ & Closed-form Fourier & Pairwise $\Delta t$ + 1k upright \\
Annealed 2D (\S\ref{sec:annealed}) & Image $x \in \mathbb{R}^{C\times H\times W}$ & 2D warp $\mathrm{SE}(2)\!\times\!\mathbb{R}_+$ & Learned $h_\theta(\mathcal{T}_q x, k)$ & Multi-level noise $k$ & Denoising score on $q=0$ \\
Volumetric 3D (\S\ref{sec:joint}) & Voxel grid $V \in \mathbb{R}^{C\times 8^3}$ & 3D warp $\mathrm{Sim}(3)$ & $C_{12}$ head $h_\theta(W_g V, \tau)$ & Annealed $\mathrm{Sim}(3)$ DSM & Unlabelled OOD views \\
\bottomrule
\end{tabular}
"""
    (TAB_DIR / "tab_models.tex").write_text(tab_models)

    # 2. Table 2: Cross-dataset 2D benchmarks (Linear + Annealed, with OOD transformation-undoing error!)
    sets_lin = [("", "MNIST"), ("_fashion", "Fashion-MNIST"), ("_kmnist", "KMNIST"), ("_cifar", "CIFAR-10")]
    lines_2d = [
        "% generated by make_report_assets.py",
        r"\begin{tabular}{lcccccccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{MNIST} & \multicolumn{3}{c}{Fashion-MNIST} & \multicolumn{3}{c}{KMNIST} & \multicolumn{3}{c}{CIFAR-10} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10} \cmidrule(lr){11-13}",
        r"Method & In & Out & $\Delta\theta_{\text{out}}$ & In & Out & $\Delta\theta_{\text{out}}$ & In & Out & $\Delta\theta_{\text{out}}$ & In & Out & $\Delta\theta_{\text{out}}$ \\",
        r"\midrule",
        r"\multicolumn{13}{l}{\textit{Act I: 2D rotation ($\pm 60^\circ$ seen $\to \pm 180^\circ$ tested, $\Delta\theta_{\text{out}}$ = mean OOD rotation tracking error in degrees)}} \\",
    ]
    for label, prefix, rd in [
        ("CNN, same views", "cnn_linear_views", "direct"),
        ("Linear EBM (supervised, prototypes)", "linear_supervised", "descent"),
        ("\\quad evaluated against 1k exemplars", "linear_supervised_ex", "descent"),
        ("Linear EBM (self-supervised, pose withheld)", "linear_less_supervised", "descent"),
    ]:
        cells = []
        for sfx, _ in sets_lin:
            if prefix == "linear_supervised_ex":
                st = summarize_linear("linear_supervised" + sfx, "descent", "eval_test_exemplars.csv")
            else:
                st = summarize_linear(prefix + sfx, rd, "eval_test.csv")
            bold_out = prefix == "linear_less_supervised" and sfx != "_cifar"
            err_str = f"{st['rel_out'][0]:.1f}^\\circ" if "rel_out" in st else "--"
            if err_str != "--":
                err_str = f"${err_str}$"
            cells.append(f"{fmt_ms(*st['in'])} & {fmt_ms(*st['out'], bold=bold_out)} & {err_str}")
        lines_2d.append(f"{label} & " + " & ".join(cells) + r" \\")
    st_land = summarize_linear("linear_supervised_land100_cifar", "descent", "eval_test.csv")
    lines_2d.append(
        r"\quad CIFAR pixel-normalised loss ($\lambda_{\text{land}}{=}100$)"
        + " & -- & -- & -- & -- & -- & -- & -- & -- & -- & "
        + f"{fmt_ms(*st_land['in'])} & {fmt_ms(*st_land['out'], bold=True)} & ${st_land['rel_out'][0]:.1f}^\\circ$" + r" \\"
    )
    lines_2d.append(r"\midrule")
    lines_2d.append(r"\multicolumn{13}{l}{\textit{Act II: Joint 2D rotation + zoom + shift ($\Delta\theta_{\text{out}}$ = median residual rotation error after un-warping, ResNet-18 on CIFAR-10)}} \\")

    ann_rows = [
        ("CNN, same views", "cnn_annealed_views", "eval_test.csv", "correct", False, False),
        ("CNN, same views + pose head", "cnn_annealed_inputs_pose", "eval_test.csv", "correct", False, False),
        ("CNN, all-pose oracle (upper bound)", "cnn_annealed_views_every_pose", "eval_test.csv", "correct", False, False),
        ("Annealed EBM, no descent ($u{=}0$)", "annealed_supervised", "eval_test.csv", "first_look", False, False),
        ("Annealed EBM, 1 descent", "annealed_supervised", "eval_test.csv", "correct", False, True),
        ("Annealed EBM, 4 starts", "annealed_supervised", "eval_test_starts4sum.csv", "correct", True, True),
        ("\\quad pose withheld in training (4 starts)", "annealed_less_supervised", "eval_test_starts4sum.csv", "correct", False, True),
    ]
    for label, base, fname, col, bold_out, has_pose in ann_rows:
        cells = []
        for sfx, _ in sets_lin:
            rname = (base + "_resnet_cifar") if sfx == "_cifar" else (base + sfx)
            st = summarize_annealed(rname, fname, col)
            p_str = f"${st['deg_out'][0]:.1f}^\\circ$" if (has_pose and "deg_out" in st) else "--"
            cells.append(f"{fmt_ms(*st['in'])} & {fmt_ms(*st['out'], bold=bold_out)} & {p_str}")
        lines_2d.append(f"{label} & " + " & ".join(cells) + r" \\")

    lines_2d += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "tab_2d_benchmarks.tex").write_text("\n".join(lines_2d) + "\n")

    # 3. Table 3: STL-10 Resolution Scaling (32, 64, 96 px, including OOD residual rotation error!)
    lines_stl = [
        "% generated by make_report_assets.py",
        r"\begin{tabular}{llcccccccccc}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{$32\times 32$ px} & \multicolumn{3}{c}{$64\times 64$ px} & \multicolumn{3}{c}{$96\times 96$ px} & Params \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
        r"Method & Backbone & In & Out & $\Delta\theta_{\text{out}}$ & In & Out & $\Delta\theta_{\text{out}}$ & In & Out & $\Delta\theta_{\text{out}}$ & ($32\!\to\!96$) \\",
        r"\midrule",
    ]
    stl_rows = [
        ("CNN, same views", "Unpooled", "cnn_annealed_views_plain{}_stl10", "eval_test.csv", "2.8M $\\to$ 19.5M", False, False),
        ("Annealed EBM (4 starts)", "Unpooled", "annealed_supervised_plain{}_stl10", "eval_test_starts4sum.csv", "2.8M $\\to$ 19.5M", False, True),
        ("midrule", "", "", "", "", False, False),
        ("CNN, same views", "ResNet", "cnn_annealed_views_resnet{}_stl10", "eval_test.csv", "5.2M (fixed)", False, False),
        ("CNN, all-pose oracle", "ResNet", "cnn_annealed_views_every_pose_resnet{}_stl10", "eval_test.csv", "5.2M (fixed)", False, False),
        ("Annealed EBM (supervised, 4 starts)", "ResNet", "annealed_supervised_resnet{}_stl10", "eval_test_starts4sum.csv", "5.2M (fixed)", True, True),
        ("Annealed EBM (pose withheld, 4 starts)", "ResNet", "annealed_less_supervised_resnet{}_stl10", "eval_test_starts4sum.csv", "5.2M (fixed)", True, True),
    ]
    for label, bb, pat, fname, pstr, bold, has_pose in stl_rows:
        if label == "midrule":
            lines_stl.append(r"\midrule")
            continue
        cells = []
        for px in (32, 64, 96):
            st = summarize_annealed(pat.format(px), fname)
            b = bold and px == 96
            d_str = f"${st['deg_out'][0]:.1f}^\\circ$" if (has_pose and "deg_out" in st) else "--"
            cells.append(f"{fmt_ms(*st['in'], bold=b)} & {fmt_ms(*st['out'], bold=b)} & {d_str}")
        lines_stl.append(f"{label} & {bb} & " + " & ".join(cells) + f" & {pstr} \\\\")
    lines_stl += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "tab_stl10.tex").write_text("\n".join(lines_stl) + "\n")

    # 4. Table 3: Compact Side-by-Side 3D Sim(3) + Canonicalization Ablations + OOD Concept Separability (ZERO empty cells!)
    vlm_candidates = [
        ("Claude Haiku 5.5 (0-shot)", "VLM", "vlm_haiku_sim3d_128", True),
        ("Claude Haiku 5.5 (30 ex.)", "VLM", "vlm_haiku_sim3d_128_examples", True),
        ("Claude Opus 5.5 (0-shot)", "VLM", "vlm_opus_sim3d_128", True),
        ("Claude Opus 5.5 (30 ex.)", "VLM", "vlm_opus_sim3d_128_examples", True),
    ]
    present_vlms = [row for row in vlm_candidates if (sim3d_dir(row[2]) / "seed0" / "eval_val.csv").exists()]
    assert len(present_vlms) == len(vlm_candidates), f"Claude runs missing under {VLM_ROOT}"

    left_rows = [
        ("CLIP ViT-B/32 (0-shot)", "151M", "clip_b32_sim3d_128", True, False),
        ("CLIP ViT-B/32 (probe)", "151M", "clip_b32_sim3d_128_probe", True, False),
        ("CLIP ViT-L/14 (0-shot)", "428M", "clip_l14_sim3d_128", True, False),
        ("CLIP ViT-L/14 (probe)", "428M", "clip_l14_sim3d_128_probe", True, False),
        *[(r[0], r[1], r[2], r[3], False) for r in present_vlms],
        ("midrule_cnn", "", "", True, False),
        (r"CNN usual ($\le 30^\circ$)", "5.97M", "sim3d_cnn_usual_128", True, False),
        ("CNN all-pose oracle", "5.97M", "sim3d_cnn_every_pose_128", True, False),
        ("CNN pairs (no distill)", "5.97M", "sim3d_cnn_pairs_128", True, False),
        ("CNN spans (+ distill)", "5.97M", "sim3d_cnn_spans_128", True, False),
        ("CNN fullpose", "5.97M", "sim3d_cnn_fullpose_128", True, False),
        ("midrule_ebm", "", "", True, False),
        (r"Vol.\ EBM (extrap, 72k)", "3.17M", "sim3d_vol_extrap_128_long", True, True),
        (r"Vol.\ EBM (fullpose)", "3.17M", "sim3d_vol_fullpose_128", True, True),
    ]

    lines_left = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{a\ \ Cross-paradigm 3D $\mathrm{Sim}(3)$ accuracy ($128\text{ px}$, \%)}} \\",
        r"\midrule",
        r"Method & Par. & In & Bey. & Tilt & Zm. & Shf. & Joint \\",
        r"\midrule",
    ]
    for label, pstr, rname, final_only, is_bold in left_rows:
        if label.startswith("midrule"):
            lines_left.append(r"\midrule")
            continue
        st = summarize_sim3d_config(rname, final_only=final_only)
        single = st["n_seeds"] == 1
        c_in = fmt_single(st["in"][0], bold=is_bold) if single else fmt_ms(*st["in"], bold=is_bold)
        c_out = fmt_single(st["out"][0], bold=is_bold) if single else fmt_ms(*st["out"], bold=is_bold)
        c_t = fmt_single(st["tilt"][0], bold=(is_bold and "72k" in label))
        c_z = f"{st['zoom'][0]:.1f}"
        c_s = f"{st['shift'][0]:.1f}"
        c_j = fmt_single(st["joint"][0]) if single else f"{st['joint'][0]:.1f}"
        lines_left.append(f"{label} & {pstr} & {c_in} & {c_out} & {c_t} & {c_z} & {c_s} & {c_j} \\\\")
    lines_left += [r"\bottomrule", r"\end{tabular}"]

    ebm_rows = [
        ("InfoNCE only (no rank)", "sim3d_vol_nce_only_128", True),
        ("No upright distill", "sim3d_vol_nodistill_128", True),
        ("Extrap (24k)", "sim3d_vol_extrap_128", True),
        (r"Wide ($C{=}32$, 4.14M)", "sim3d_vol_wide_128", True),
        ("Extrap (72k long)", "sim3d_vol_extrap_128_long", True),
        ("Fullpose", "sim3d_vol_fullpose_128", True),
    ]
    lines_rb = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{b\ \ Volumetric $\mathrm{Sim}(3)$ EBM pose-undoing \& ablations}} \\",
        r"\midrule",
        r"EBM variant & Bey. & $u{=}0$ & Told & $\le\!30^\circ$ & 6-DOF & $\Delta\theta$ / $\Delta xy$ \\",
        r"\midrule",
    ]
    for label, rname, final_only in ebm_rows:
        st = summarize_sim3d_config(rname, final_only=final_only)
        lines_rb.append(
            f"{label} & {st['out'][0]:.1f} & {st['first'][0]:.1f} & {st['exact'][0]:.1f} & "
            f"{st['close_tilt'][0]:.1f}\\% & {st['close'][0]:.1f}\\% & "
            f"${st['left_deg'][0]:.1f}^\\circ$/{st['left_shift'][0]:.2f}px \\\\"
        )
    lines_rb += [r"\bottomrule", r"\end{tabular}"]

    gpath = Path("results/geometry/measurements.npz")
    lines_rc = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\multicolumn{4}{l}{\textbf{c\ \ Embedding OOD concept separability (3 seeds)}} \\",
        r"\midrule",
        r"Domain \& representation & Fisher $\mathcal{J}$ & Sil.\ $s$ & NCC (\%) \\",
        r"\midrule",
    ]
    if gpath.exists():
        gm = np.load(gpath, allow_pickle=True)
        sep_rows = [
            (r"2D MNIST: Annealed ($u{=}0$)", gm["sep2d_mnist_raw"], False),
            (r"2D MNIST: Canonical ($\hat u$)", gm["sep2d_mnist_can"], True),
            (r"2D STL-10: ResNet ($u{=}0$)", gm["sep2d_stl10_raw"], False),
            (r"2D STL-10: Canonical ($\hat u$)", gm["sep2d_stl10_can"], True),
            (r"3D $\mathrm{Sim}(3)$: CNN usual", gm["sep3d_cnn_usual"], False),
            (r"3D $\mathrm{Sim}(3)$: CNN all-pose oracle", gm["sep3d_cnn_oracle"], False),
            (r"3D $\mathrm{Sim}(3)$: Vol.\ EBM ($u{=}0$)", gm["sep3d_raw"], False),
            (r"3D $\mathrm{Sim}(3)$: Vol.\ EBM ($\hat u$)", gm["sep3d_can"], True),
        ]
        for s_lbl, arr, bld in sep_rows:
            fj = f"{arr[:,0].mean():.2f}"
            si = f"{arr[:,1].mean():+.2f}"
            nc = f"{arr[:,2].mean():.1f}"
            if bld:
                fj, si, nc = f"\\textbf{{{fj}}}", f"\\textbf{{{si}}}", f"\\textbf{{{nc}}}"
            lines_rc.append(f"{s_lbl} & {fj} & {si} & {nc} \\\\")
    lines_rc += [r"\bottomrule", r"\end{tabular}"]

    combined_3d = (
        "% generated by make_report_assets.py\n"
        "\\begin{minipage}[t]{0.535\\textwidth}\\vspace{0pt}\n"
        "\\resizebox{\\linewidth}{!}{%\n"
        + "\n".join(lines_left)
        + "\n}\n\\end{minipage}\\hfill\n"
        "\\begin{minipage}[t]{0.45\\textwidth}\\vspace{0pt}\n"
        "\\resizebox{\\linewidth}{!}{%\n"
        + "\n".join(lines_rb)
        + "\n}\\\\[4pt]\n"
        "\\resizebox{\\linewidth}{!}{%\n"
        + "\n".join(lines_rc)
        + "\n}\n\\end{minipage}\n"
    )
    (TAB_DIR / "tab_sim3d.tex").write_text(combined_3d)
    print("wrote tab_models.tex, tab_2d_benchmarks.tex, tab_stl10.tex, tab_sim3d.tex")


if __name__ == "__main__":
    make_fig_roadmap()
    make_fig_pose_tracking()
    make_fig_mental_rotation()
    make_fig_boundary_stl10()
    make_fig_sim3d_and_tax()
    make_fig_geometry()
    make_tables()
