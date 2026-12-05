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
# Figure A: Mental-Rotation Linear Scaling & Pose Error (1-column, 3.35 in)
# ---------------------------------------------------------------------------
def make_fig_mental_rotation() -> None:
    datasets = [
        ("linear_less_supervised", "MNIST", MODEL, "-"),
        ("linear_less_supervised_fashion", "Fashion-MNIST", MODEL_LESS, "--"),
        ("linear_less_supervised_kmnist", "KMNIST", INK_2, "-."),
    ]
    with plt.rc_context(LOOK):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.42, 1.95), layout="constrained")
        for ax in (ax1, ax2):
            ax.axvspan(-60, 60, color=WASH, lw=0, zorder=0)
            ax.set_xticks([-180, -90, 0, 90, 180])
            ax.set_xlim(-180, 180)

        for rname, label, col, ls in datasets:
            frames = load_2d_seeds(rname, "eval_test.csv")
            per_seed = []
            for df in frames:
                sub = df[df["readout"] == "descent"]
                g = sub.groupby(["rotation", "seed"], as_index=False)[["steps", "err_rotation", "rel_rotation", "n", "n_rel"]].sum()
                g["mean_steps"] = g["steps"] / g["n"]
                g["mean_err"] = g["err_rotation"] / g["n"]
                g["mean_rel"] = np.where(g["n_rel"] > 0, g["rel_rotation"] / g["n_rel"], 0.0)
                per_seed.append(g)
            cat = pd.concat(per_seed, ignore_index=True)
            curve_with_band(ax1, cat, "rotation", "mean_steps", wrap_180=True, color=col, lw=1.35, ls=ls, label=label)
            curve_with_band(ax2, cat, "rotation", "mean_rel", wrap_180=True, color=col, lw=1.35, ls=ls, label=label)
            if rname == "linear_less_supervised":
                curve_with_band(ax2, cat, "rotation", "mean_err", wrap_180=True, color=MUTED, lw=1.0, ls=":", label="MNIST (incl. slant)")

        ax1.set_title("a  Descent steps", loc="left", fontweight="bold")
        ax1.set_xlabel("view rotation (°)")
        ax1.set_ylabel("mean steps")
        ax1.set_ylim(0, 22)
        ax1.text(0, 1.0, "seen\n±60°", ha="center", va="bottom", fontsize=5.8, color=MUTED)

        ax2.set_title("b  Tracking error", loc="left", fontweight="bold")
        ax2.set_xlabel("view rotation (°)")
        ax2.set_ylabel("undoing error (°)")
        ax2.set_ylim(0, 42)

        handles, labels = ax2.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=2, handlelength=1.9, columnspacing=1.0, fontsize=6.2)
        fig.savefig(FIG_DIR / "fig_mental_rotation.pdf")
        fig.savefig(FIG_DIR / "fig_mental_rotation.png", dpi=220)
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
def load_sim3d_sweeps(run_name: str, col: str = "accuracy") -> pd.DataFrame:
    rs = sorted((ROOT / "sim3d" / run_name).glob("seed*"))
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
    rs = sorted((ROOT / "sim3d" / run_name).glob("seed*"))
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
            1, 4, figsize=(7.0, 2.25), layout="constrained",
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
            ("clip_l14_sim3d_128_probe", "CLIP-L probe", CLIP_COL),
            ("sim3d_cnn_pairs_128", "CNN pairs", "#d95f02"),
            ("sim3d_cnn_every_pose_128", "CNN oracle", ORACLE_COL),
            ("sim3d_vol_nodistill_128", "EBM no-distill", MODEL_LESS),
            ("sim3d_vol_extrap_128", "EBM extrap", MODEL),
        ]
        ops = [("tilt", "Tilt"), ("zoom", "Zoom"), ("shift", "Shift"), ("joint", "Joint\nOOD")]
        x = np.arange(len(ops))
        w = 0.13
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
             summarize_sim3d_config("sim3d_vol_extrap_128", final_only=True)["in"][0]),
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
        ("Linear EBM (less supervised, pose withheld)", "linear_less_supervised", "descent"),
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

    # 4. Table 4: 3D Sim(3) ModelNet10 (128x128 px, with full pose-undoing metrics!)
    lines_3d = [
        "% generated by make_report_assets.py",
        r"\begin{tabular}{lcccccccccccc}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Accuracy (\%)} & \multicolumn{2}{c}{Ablations} & \multicolumn{3}{c}{OOD pose undoing} & \multicolumn{4}{c}{OOD accuracy by regime (\%)} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-9} \cmidrule(lr){10-13}",
        r"Method ($128\times 128$ px) & Params & In ($\le 30^\circ$) & Beyond & No desc. & Told pose & Tilt $\le 30^\circ$ & 6-DOF & $\Delta\theta$ / $\Delta xy$ & Tilt & Zoom & Shift & Joint OOD \\",
        r"\midrule",
        r"\multicolumn{13}{l}{\textit{Pretrained vision-language backbones (OpenAI CLIP)}} \\",
    ]
    sim3d_rows = [
        ("CLIP ViT-B/32 (zero-shot)", "151M", "clip_b32_sim3d_128", True, ""),
        ("CLIP ViT-B/32 (in-span linear probe)", "151M", "clip_b32_sim3d_128_probe", True, ""),
        ("CLIP ViT-L/14 (zero-shot)", "428M", "clip_l14_sim3d_128", True, ""),
        ("CLIP ViT-L/14 (in-span linear probe)", "428M", "clip_l14_sim3d_128_probe", True, ""),
        ("midrule_cnn", "", "", True, ""),
        (r"CNN usual (labels $\le 30^\circ$)", "5.97M", "sim3d_cnn_usual_128", True, ""),
        (r"CNN all-pose oracle (labels $0$--$180^\circ$)", "5.97M", "sim3d_cnn_every_pose_128", True, ""),
        ("CNN pairs (6-D pose + SimCLR, no distill)", "5.97M", "sim3d_cnn_pairs_128", True, ""),
        ("CNN spans (+ upright teacher distill)", "5.97M", "sim3d_cnn_spans_128", True, ""),
        ("CNN fullpose (+ unlabelled OOD zoom/shift)", "5.97M", "sim3d_cnn_fullpose_128", True, ""),
        ("midrule_ebm", "", "", True, ""),
        ("Vol.\\ $\\mathrm{Sim}(3)$ EBM (InfoNCE only, no rank)", "3.17M", "sim3d_vol_nce_only_128", True, ""),
        ("Vol.\\ $\\mathrm{Sim}(3)$ EBM (no upright distill)$^{\\dagger}$", "3.17M", "sim3d_vol_nodistill_128", True, ""),
        ("Vol.\\ $\\mathrm{Sim}(3)$ EBM (extrap, 1 seed @ 24k)$^{\\ddagger}$", "3.17M", "sim3d_vol_extrap_128", True, ""),
        ("\\quad 3-seed cluster snapshot (s0@24k, s1--2@16k)", "3.17M", "sim3d_vol_extrap_128", False, ""),
        ("Vol.\\ $\\mathrm{Sim}(3)$ EBM (fullpose, 3 seeds @ 16k)$^{\\S}$", "3.17M", "sim3d_vol_fullpose_128", False, ""),
    ]
    for label, pstr, rname, final_only, _ in sim3d_rows:
        if label == "midrule_cnn":
            lines_3d.append(r"\midrule")
            lines_3d.append(r"\multicolumn{13}{l}{\textit{Matched 6-DOF ResNet-18 feed-forward baselines (24k steps, 3 seeds)}} \\")
            continue
        if label == "midrule_ebm":
            lines_3d.append(r"\midrule")
            lines_3d.append(r"\multicolumn{13}{l}{\textit{Annealed 3D volumetric $\mathrm{Sim}(3)$ latent EBM ($8^3$ voxels, $C_{12}$ head, 6 starts)}} \\")
            continue
        st = summarize_sim3d_config(rname, final_only=final_only)
        single = st["n_seeds"] == 1
        f = fmt_single if single else fmt_ms
        c_in = f(st["in"][0]) if single else f(*st["in"])
        c_out = f(st["out"][0]) if single else f(*st["out"])
        if np.isnan(st["first"][0]):
            c_nd, c_ex, c_ct, c_cl, c_res = "--", "--", "--", "--", "--"
        else:
            c_nd = f"{st['first'][0]:.1f}"
            c_ex = f"{st['exact'][0]:.1f}"
            c_ct = f"{st['close_tilt'][0]:.1f}\\%"
            c_cl = f"{st['close'][0]:.1f}\\%"
            c_res = f"${st['left_deg'][0]:.1f}^\\circ$ / ${st['left_shift'][0]:.2f}$px"
        c_t = f"{st['tilt'][0]:.1f}"
        c_z = f"{st['zoom'][0]:.1f}"
        c_s = f"{st['shift'][0]:.1f}"
        c_j = f(st["joint"][0]) if single else f(*st["joint"])
        lines_3d.append(f"{label} & {pstr} & {c_in} & {c_out} & {c_nd} & {c_ex} & {c_ct} & {c_cl} & {c_res} & {c_t} & {c_z} & {c_s} & {c_j} \\\\")

    lines_3d += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / "tab_sim3d.tex").write_text("\n".join(lines_3d) + "\n")
    print("wrote tab_models.tex, tab_2d_benchmarks.tex, tab_stl10.tex, tab_sim3d.tex")


if __name__ == "__main__":
    make_fig_mental_rotation()
    make_fig_boundary_stl10()
    make_fig_sim3d_and_tax()
    make_tables()
