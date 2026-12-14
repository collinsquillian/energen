"""fig_geometry.{pdf,png} (Fig. 10 of the report): geometry of the descent and of the embedding in the volumetric model.

    uv run python -m analysis.build.fig_geometry

a, example descents on the sphere of directions in which the top of the object points, coloured by where they end
(upright, on a side, upside down). b, the ends of all descents seen from above the upright pole. Below a and b, one
object in the six resting poses where the ends gather, and the share of descents that end in each zone. c, a view of a
sofa and of a table next to the paths of their embeddings over one upright spin (colour: heading, number: roundness).
d, median roundness of that loop over all held-out objects, for the model, its input views and three CNNs.
Reads the measurements geometry.npz (a, b), loops.npz (c, d) and cards.npz (the pictures of the objects).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from .. import paths
from .style import INK, INK_2, LOOK, MODEL, ORACLE_COL, PAIRS_COL, VIEWS_COL, WITHOUT

FRAME = "#9aa4b2"
# where a descent ends, in the sphere (a), the ring (b), the frames of the poses and the bar below them
UP_COL, SIDE_COL, INV_COL = MODEL, "#7b52ab", WITHOUT
UP_WASH, SIDE_WASH, INV_WASH = "#e7f0fc", "#f0ebf8", "#faeaea"
HEADING_CMAP = LinearSegmentedColormap.from_list(
    "heading_cyclic",
    ["#1f66c2", "#17967a", "#e07b18", "#9b3f7d", "#1f66c2"],
    N=256,
)


def build(report: Path = paths.REPORT) -> None:
    gm = np.load(paths.measurement("geometry.npz"))
    lp = np.load(paths.measurement("loops.npz"))
    cards = np.load(paths.measurement("cards.npz"))

    # Exact column geometry matching the report's two columns (3.36 in | 20 pt gutter | 3.36 in)
    L_W = 3.36 / 7.0
    R_X = (3.36 + 20.0 / 72.27) / 7.0

    with plt.rc_context(LOOK):
        fig = plt.figure(figsize=(7.0, 3.84), facecolor="white")
        fig.add_artist(plt.Line2D([0.500, 0.500], [0.040, 0.965], color="#e5e7eb", lw=0.65))

        # Four concise panel headers
        fig.text(0.005, 0.968, "a  Descents on the sphere", fontweight="bold", fontsize=7.8, color=INK, va="top")
        fig.text(0.246, 0.968, "b  Where the descents end", fontweight="bold", fontsize=7.8, color=INK, va="top")
        fig.text(R_X, 0.968, "c  Spinning-object embeddings", fontweight="bold", fontsize=7.8, color=INK, va="top")
        fig.text(R_X, 0.442, "d  Circularity of spinning-object embeddings", fontweight="bold", fontsize=7.8, color=INK, va="top")

        # --- Panel a: the sphere of directions with its three zones (upright, on a side, upside down) and example descents ---
        ax_sph = fig.add_axes([0.005, 0.486, 0.228, 0.452])
        ax_sph.set_aspect("equal")
        ax_sph.axis("off")
        sc_r = 0.81
        ax_sph.set_xlim(-1.06, 1.06)
        ax_sph.set_ylim(-1.18, 1.18)

        # Gentle 10 deg elevation so both the upright top cap and upside-down bottom cap are clearly visible
        el, az = np.deg2rad(10.0), np.deg2rad(-28.0)
        ce, se, ca, sa = np.cos(el), np.sin(el), np.cos(az), np.sin(az)

        def proj_s2(p):
            x, y, z = p[..., 0], p[..., 1], p[..., 2]
            xr, zr = ca * x + sa * z, -sa * x + ca * z
            return sc_r * xr, sc_r * (ce * y - se * zr), se * y + ce * zr

        def hex_rgba(h: str) -> list[float]:
            h = h.lstrip("#")
            return [int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, 1.0]

        N_PX = 420
        ug, vg = np.meshgrid(np.linspace(-1, 1, N_PX), np.linspace(1, -1, N_PX))
        ins_sph = ug ** 2 + vg ** 2 <= 1.0
        wg = np.sqrt(np.clip(1.0 - ug ** 2 - vg ** 2, 0.0, None))
        tilt_px = np.degrees(np.arccos(np.clip(ce * vg + se * wg, -1.0, 1.0)))
        sph_rgba = np.zeros((N_PX, N_PX, 4), dtype=float)
        sph_rgba[ins_sph] = [1.0, 1.0, 1.0, 1.0]
        sph_rgba[ins_sph & (tilt_px <= 22.0)] = hex_rgba(UP_WASH)
        sph_rgba[ins_sph & (tilt_px >= 75.0) & (tilt_px <= 105.0)] = hex_rgba(SIDE_WASH)
        sph_rgba[ins_sph & (tilt_px >= 150.0)] = hex_rgba(INV_WASH)
        sph_circle = Circle((0, 0), sc_r, facecolor="none", edgecolor=FRAME, lw=0.90, zorder=4)
        im_sph = ax_sph.imshow(sph_rgba, extent=[-sc_r, sc_r, -sc_r, sc_r], zorder=1, interpolation="bilinear")
        im_sph.set_clip_path(Circle((0, 0), sc_r, transform=ax_sph.transData))
        ax_sph.add_patch(sph_circle)

        # Dashed 90 deg equator matching Panel b
        phis = np.linspace(0, 2 * np.pi, 180)
        eq = np.stack([np.cos(phis), np.zeros_like(phis), np.sin(phis)], axis=-1)
        ex, ey, ed = proj_s2(eq)
        ax_sph.plot(np.where(ed >= 0, ex, np.nan), np.where(ed >= 0, ey, np.nan), color="#9e88c4", ls=(0, (2.2, 2.0)), lw=0.75, zorder=3)

        def smooth_s2(tr: np.ndarray) -> np.ndarray:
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
                n_sub = max(1, int(np.ceil(np.rad2deg(ang) / 4.0)))
                for k_s in range(1, n_sub + 1):
                    f = k_s / n_sub
                    q = (np.sin((1 - f) * ang) * p0 + np.sin(f * ang) * p1) / max(np.sin(ang), 1e-6)
                    dense.append(q / max(np.linalg.norm(q), 1e-6))
            return np.stack(dense)

        def yaw_align(tr: np.ndarray, target_az_deg: float, by_end: bool = False) -> np.ndarray:
            if by_end and np.hypot(tr[-1, 0], tr[-1, 2]) > 0.05:
                ref = tr[-1]
            elif np.hypot(tr[0, 0], tr[0, 2]) > 0.12:
                ref = tr[0]
            else:
                ref = tr[len(tr) // 2]
            dphi = np.deg2rad(28.0 + target_az_deg) - np.arctan2(ref[0], ref[2])
            cd, sd = np.cos(dphi), np.sin(dphi)
            out = tr.copy()
            out[:, 0], out[:, 2] = cd * tr[:, 0] + sd * tr[:, 2], -sd * tr[:, 0] + cd * tr[:, 2]
            return out

        def is_direct(tr: np.ndarray) -> bool:
            sm = smooth_s2(tr)
            dots = np.clip(np.sum(sm[:-1] * sm[1:], axis=-1), -1.0, 1.0)
            arc = float(np.sum(np.arccos(dots)))
            geo = float(np.arccos(np.clip(float(np.dot(sm[0], sm[-1])), -1.0, 1.0))) + 0.08
            return arc < 1.75 * geo and geo > 0.25

        traj_rk = gm["sph_rank_pole_traj"].astype(float)
        traj_rk /= np.linalg.norm(traj_rk, axis=-1, keepdims=True) + 1e-8
        hit_rk = gm["sph_rank_hit"]
        st_deg = np.rad2deg(np.arccos(np.clip(traj_rk[:, 0, 1], -1.0, 1.0)))
        en_deg = np.rad2deg(np.arccos(np.clip(traj_rk[:, -1, 1], -1.0, 1.0)))
        disp_deg = np.rad2deg(np.arccos(np.clip(np.sum(traj_rk[:, 0] * traj_rk[:, -1], axis=-1), -1.0, 1.0)))

        # 7 clean upright trajectories + 3 clear side-ending trajectories + 2 clear upside-down trajectories
        cand_up = sorted([i for i in range(len(traj_rk)) if en_deg[i] <= 18.0 and st_deg[i] >= 55.0 and is_direct(traj_rk[i])], key=lambda i: st_deg[i])
        picked_up = [cand_up[k] for k in np.linspace(0, len(cand_up) - 1, min(7, len(cand_up))).round().astype(int)]

        min_tilts = np.rad2deg(np.arccos(np.clip(traj_rk[..., 1].max(axis=1), -1.0, 1.0)))
        cand_side = sorted([i for i in range(len(traj_rk)) if 72.0 <= en_deg[i] <= 102.0 and min_tilts[i] >= 58.0 and disp_deg[i] >= 30.0], key=lambda i: disp_deg[i])
        side_miss = [i for i in cand_side if hit_rk[i] == 0][:2]
        side_hit = [i for i in cand_side if hit_rk[i] == 1][:1]
        picked_side = (side_miss + side_hit)[:3]

        cand_inv = [i for i in range(len(traj_rk)) if en_deg[i] >= 150.0 and disp_deg[i] >= 30.0]
        inv_miss = [i for i in cand_inv if hit_rk[i] == 0][:1]
        inv_hit = [i for i in cand_inv if hit_rk[i] == 1][:1]
        picked_inv = (inv_miss + inv_hit)[:2]

        az_up = [-54, -36, -18, 0, 18, 36, 54]
        az_side = [-44.0, +42.0, +10.0]
        az_inv = [-22.0, +26.0]
        chosen = (
            [(picked_up[k], az_up[k], False, UP_COL, 0.54, 0.76) for k in range(len(picked_up))]
            + [(picked_side[k], az_side[k], True, SIDE_COL, 0.64, 0.90) for k in range(len(picked_side))]
            + [(picked_inv[k], az_inv[k], False, INV_COL, 0.66, 0.92) for k in range(len(picked_inv))]
        )

        for idx_t, az_t, by_end, col_tr, lw_tr, al_tr in chosen:
            dense_arr = smooth_s2(yaw_align(traj_rk[idx_t], az_t, by_end=by_end))
            tx, ty, td = proj_s2(dense_arr)
            vis = td >= -0.20
            ax_sph.plot(np.where(vis, tx, np.nan), np.where(vis, ty, np.nan), color=col_tr, lw=lw_tr, alpha=al_tr, zorder=5)
            vis_idx = np.where(vis)[0]
            if len(vis_idx) >= 6:
                m_k = vis_idx[len(vis_idx) // 2]
                if 1 <= m_k < len(tx) - 1:
                    ax_sph.annotate(
                        "", xy=(tx[m_k + 1], ty[m_k + 1]), xytext=(tx[m_k - 1], ty[m_k - 1]),
                        arrowprops=dict(arrowstyle="->,head_width=0.068,head_length=0.095", color=col_tr, lw=lw_tr * 0.92),
                        zorder=6,
                    )
            if td[0] >= -0.05:
                ax_sph.scatter([tx[0]], [ty[0]], s=3.8, facecolor=col_tr, alpha=0.75, lw=0, zorder=6)
            if td[-1] >= -0.22:
                if bool(hit_rk[idx_t]):
                    ax_sph.scatter([tx[-1]], [ty[-1]], s=11.0, facecolor=col_tr, edgecolor="white", linewidth=0.45, zorder=8)
                else:
                    ax_sph.scatter([tx[-1]], [ty[-1]], s=10.0, facecolor="white", edgecolor=col_tr, linewidth=0.80, zorder=8)

        ax_sph.text(0.0, sc_r + 0.145, "upright", fontsize=6.6, ha="center", va="bottom", color=INK_2)
        ax_sph.text(0.0, -sc_r - 0.150, "upside down", fontsize=6.6, ha="center", va="top", color=INK_2)

        # --- Panel b: the same sphere seen from above the upright pole, at the same radius and in the same colours ---
        ax_disc = fig.add_axes([0.248, 0.486, 0.228, 0.452])
        ax_disc.set_aspect("equal")
        ax_disc.axis("off")
        disc_R = sc_r
        ax_disc.set_xlim(-1.06, 1.06)
        ax_disc.set_ylim(-1.18, 1.18)

        rad_fn = lambda deg: disc_R * np.sin(np.deg2rad(deg) / 2.0)
        ax_disc.add_patch(Circle((0, 0), disc_R, facecolor="white", edgecolor=FRAME, lw=0.90, zorder=1))
        th_c = np.linspace(0, 2 * np.pi, 220)
        band = lambda r_out, r_in: (
            np.concatenate([r_out * np.cos(th_c), r_in * np.cos(th_c[::-1])]),
            np.concatenate([r_out * np.sin(th_c), r_in * np.sin(th_c[::-1])]),
        )
        ax_disc.fill(*band(rad_fn(105), rad_fn(75)), color=SIDE_WASH, lw=0, zorder=2)
        ax_disc.fill(*band(disc_R, rad_fn(150)), color=INV_WASH, lw=0, zorder=2)
        ax_disc.add_patch(Circle((0, 0), rad_fn(22), facecolor=UP_WASH, lw=0, zorder=2))
        ax_disc.add_patch(Circle((0, 0), rad_fn(90), facecolor="none", edgecolor="#9e88c4", ls=(0, (2.2, 2.0)), lw=0.75, zorder=3))

        left_rk = gm["sph_rank_left_deg"]
        ar_rk = gm["sph_rank_around_deg"]
        rr = rad_fn(left_rk)
        px_d = rr * np.sin(np.deg2rad(ar_rk))
        py_d = -rr * np.cos(np.deg2rad(ar_rk))
        for i in np.random.default_rng(0).permutation(len(px_d)):
            c_pt = UP_COL if left_rk[i] <= 30.0 else (INV_COL if left_rk[i] >= 150.0 else SIDE_COL)
            if hit_rk[i] == 1:
                ax_disc.scatter(px_d[i], py_d[i], s=6.8, facecolor=c_pt, lw=0, zorder=6)
            else:
                ax_disc.scatter(px_d[i], py_d[i], s=6.8, facecolor="white", edgecolor=c_pt, lw=0.72, zorder=6)
        r90 = rad_fn(90)
        ax_disc.text(
            r90 * 0.707, r90 * 0.707, "$90^\\circ$", fontsize=6, color=INK_2, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.06", facecolor=SIDE_WASH, edgecolor="none"), zorder=7,
        )

        # Shared single-line classification legend placed snug beneath the sphere & ring diagram
        ax_leg = fig.add_axes([0.005, 0.448, L_W - 0.005, 0.036])
        ax_leg.axis("off")
        handles = [
            Line2D([0], [0], marker="o", linestyle="None", markersize=3.7, markerfacecolor=INK_2, markeredgecolor=INK_2, label="classified correctly"),
            Line2D([0], [0], marker="o", linestyle="None", markersize=3.7, markerfacecolor="white", markeredgecolor=INK_2, markeredgewidth=0.85, label="misclassified"),
        ]
        ax_leg.legend(handles=handles, loc="center", ncols=2, frameon=False, fontsize=6.6, handletextpad=0.3, columnspacing=1.4)

        # The object of cards.npz in its six resting poses, with generous vertical spacing from both the legend above and the bar below
        film_poses = [
            ("upright", "upright", UP_COL),
            ("back_up", "back", SIDE_COL),
            ("front_up", "front", SIDE_COL),
            ("left_flank", "left", SIDE_COL),
            ("right_flank", "right", SIDE_COL),
            ("upside_down", "upside down", INV_COL),
        ]
        fw = 0.068
        fgap = (L_W - 0.005 - 6 * fw) / 5.0
        for idx_p, (pkey, plbl, fcol) in enumerate(film_poses):
            fx = 0.005 + idx_p * (fw + fgap)
            ax_p = fig.add_axes([fx, 0.236, fw, 0.120])
            ax_p.set_facecolor("white")
            ax_p.set_xticks([])
            ax_p.set_yticks([])
            ax_p.imshow(cards[f"pose_{pkey}"], interpolation="lanczos")
            for sp in ax_p.spines.values():
                sp.set_visible(True)
                sp.set_color(fcol)
                sp.set_linewidth(0.95)
            ax_p.set_xlabel(plbl, fontsize=6.2, labelpad=2.2, color=INK_2)

        # Single horizontal stacked bar aligned flush beneath the six pose frames (no axis)
        up_m, inv_m = left_rk <= 30.0, left_rk >= 150.0
        sh_up = 100.0 * float(up_m.mean())
        sh_side = 100.0 * float((~up_m & ~inv_m).mean())
        sh_inv = 100.0 * float(inv_m.mean())

        ax_end = fig.add_axes([0.005, 0.042, L_W - 0.005, 0.098])
        ax_end.axis("off")
        ax_end.set_xlim(-0.3, 100.3)
        ax_end.set_ylim(0, 1.05)

        gap_bar = 0.42
        segs = [
            (0.0, sh_up - gap_bar, UP_COL),
            (sh_up + gap_bar, sh_side - 2 * gap_bar, SIDE_COL),
            (sh_up + sh_side + gap_bar, sh_inv - gap_bar, INV_COL),
        ]
        for x_s, w_s, c_s in segs:
            ax_end.barh(0.32, w_s, left=x_s, height=0.42, facecolor="white", edgecolor=c_s, linewidth=1.10, zorder=3)

        ax_end.text(0.5 * sh_up, 0.32, f"upright ({sh_up:.1f}%)", ha="center", va="center", fontsize=6.5, color=INK_2, zorder=4)
        ax_end.text(72.8, 0.80, f"on a side ({sh_side:.1f}%)", ha="right", va="center", fontsize=6.3, color=INK_2)
        ax_end.text(100.0, 0.80, f"upside down ({sh_inv:.1f}%)", ha="right", va="center", fontsize=6.3, color=INK_2)

        # --- Panel c: the loops of two spinning objects, next to their pictures ---
        cols = [("view", "view"), ("ebm", "EBM"), ("pairs", "CNN (pairs)"), ("every", "CNN (oracle)")]
        row_specs = [("once", "sofa"), ("twice", "table")]
        x0_r, y0_r, cw_r, ch_r, gx_r, gy_r = R_X + 0.045, 0.530, 0.098, 0.175, 0.012, 0.024
        for r_i, (tag, rlbl) in enumerate(row_specs):
            idx = int(lp[f"draw_{tag}_index"])
            cy_b = y0_r + (1 - r_i) * (ch_r + gy_r)
            fig.text(R_X, cy_b + 0.5 * ch_r, rlbl, fontsize=7, color=INK_2, va="center", ha="left")
            for c_i, (key, col_lbl) in enumerate(cols):
                cx_b = x0_r + c_i * (cw_r + gx_r)
                ax = fig.add_axes([cx_b, cy_b, cw_r, ch_r])
                ax.set_facecolor("white")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color("#cfd6e0")
                    sp.set_linewidth(0.60)
                if key == "view":
                    ax.imshow(cards[f"obj_{tag}"], interpolation="lanczos")
                    # 3D vertical rotation axis + elliptical spin arrow wrapping around the vertical pole
                    cx_a, cy_a, rx_a, ry_a = 0.50, 0.855, 0.175, 0.052
                    th_back = np.deg2rad(np.linspace(22.0, 158.0, 60))
                    xb, yb = cx_a + rx_a * np.cos(th_back), cy_a + ry_a * np.sin(th_back)
                    ax.plot(np.where(np.abs(xb - cx_a) > 0.032, xb, np.nan), yb, color=INK_2, lw=0.68, alpha=0.65, transform=ax.transAxes, zorder=5)
                    ax.plot([cx_a, cx_a], [0.69, 0.96], color=INK_2, lw=0.65, ls=(0, (1.8, 1.3)), transform=ax.transAxes, zorder=6)
                    ax.plot([cx_a, cx_a], [0.025, 0.085], color=INK_2, lw=0.60, ls=(0, (1.8, 1.3)), alpha=0.65, transform=ax.transAxes, zorder=6)
                    th_front = np.deg2rad(np.linspace(158.0, 336.0, 80))
                    xf, yf = cx_a + rx_a * np.cos(th_front), cy_a + ry_a * np.sin(th_front)
                    ax.plot(xf, yf, color="white", lw=1.70, transform=ax.transAxes, zorder=7)
                    ax.plot(xf, yf, color=INK_2, lw=0.72, transform=ax.transAxes, zorder=8)
                    th_tip, th_prev = np.deg2rad(346.0), np.deg2rad(328.0)
                    ax.annotate(
                        "",
                        xy=(cx_a + rx_a * np.cos(th_tip), cy_a + ry_a * np.sin(th_tip)),
                        xytext=(cx_a + rx_a * np.cos(th_prev), cy_a + ry_a * np.sin(th_prev)),
                        xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->,head_width=0.11,head_length=0.14", color=INK_2, lw=0.72),
                        zorder=9,
                    )
                else:
                    ax.axhline(0, color="#ecebe6", lw=0.5, zorder=1)
                    ax.axvline(0, color="#ecebe6", lw=0.5, zorder=1)
                    p = lp[f"draw_{tag}_{key}"]
                    q = np.vstack([p, p[:1]])
                    n_h = len(p)
                    for k in range(n_h):
                        ax.plot(q[k:k + 2, 0], q[k:k + 2, 1], color=HEADING_CMAP(k / n_h), lw=1.00, solid_capstyle="round", zorder=4)
                    lim = float(np.abs(p).max()) * 1.26
                    ax.set_xlim(-lim, lim)
                    ax.set_ylim(-lim, lim)
                    ax.set_aspect("equal")
                    r_val = float(lp[f"round_{key}"][0][idx])
                    ax.text(0.07, 0.92, f"{r_val:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=6.4, color=INK_2, zorder=7)
                if r_i == 1:
                    ax.set_xlabel(col_lbl, fontsize=6.9, labelpad=3, color=INK_2)

        # --- Panel d: roundness of the loops (bar: mean over seeds of the median over objects; whisker: its spread; points: the classes) ---
        ax_rd = fig.add_axes([R_X + 0.140, 0.095, 0.325, 0.305])
        ax_rd.set_facecolor("white")
        INPUT_COL = "#7b8794"
        bars = [
            ("EBM", lp["round_ebm"], MODEL, "-"),
            ("input views", lp["round_views"][None], INPUT_COL, (0, (2.6, 1.4))),
            ("CNN (pairs)", lp["round_pairs"], PAIRS_COL, "-"),
            ("CNN (same views)", lp["round_usual"], VIEWS_COL, "-"),
            ("CNN (oracle)", lp["round_every"], ORACLE_COL, "-"),
        ]
        ypos = np.arange(len(bars))[::-1]
        for yy, (lbl, arr, col, ls_bar) in zip(ypos, bars):
            med = np.median(arr, axis=1)
            m, s = float(med.mean()), (float(med.std(ddof=1)) if len(med) > 1 else 0.0)
            bar_patches = ax_rd.barh(
                yy, m, height=0.58, facecolor="white", edgecolor=col, linewidth=1.10,
                xerr=s if s else None, error_kw={"lw": 0.85, "capsize": 1.8, "ecolor": INK, "zorder": 5},
                zorder=2,
            )
            for bp in bar_patches:
                bp.set_linestyle(ls_bar)
            by_class = [float(np.median(arr[:, lp["y"] == c])) for c in range(len(lp["classes"]))]
            ax_rd.scatter(
                by_class, np.full(len(by_class), yy), s=10.0, facecolor="#646b75", edgecolor="white",
                linewidth=0.45, alpha=0.82, zorder=4,
            )
            ax_rd.text(max(m + s, max(by_class)) + 0.036, yy, f"{m:.2f}", va="center", ha="left", fontsize=6.9, color=INK_2)
        ax_rd.set_yticks(ypos, [b[0] for b in bars], fontsize=7)
        ax_rd.set_xlim(0, 1)
        ax_rd.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        ax_rd.set_xlabel("roundness", labelpad=2)
        ax_rd.grid(axis="y", visible=False)
        ax_rd.grid(axis="x", color="#e6eaf0", lw=0.6)
        ax_rd.set_axisbelow(True)

        (report / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(report / "figures" / "fig_geometry.pdf", dpi=450, facecolor="white")
        fig.savefig(report / "figures" / "fig_geometry.png", dpi=320, facecolor="white")
        plt.close(fig)
    print("wrote fig_geometry.pdf")


if __name__ == "__main__":
    build()
