"""Figures, made from the records a run wrote and never from a live model.

One look for all of them: thin lines, hairline solid gridlines, text in ink
rather than in a series colour. A readout keeps its colour in every figure.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import ticker

from ..data import TAGS, Data
from .runs import READOUTS, aggregate, over_seeds

INK, INK_2, MUTED, GRID, AXIS, WASH = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
SERIES = {"grid": "#2a78d6", "descent": "#eb6834",          # validated as a pair on a white surface
          "direct": INK_2}                                   # the plain CNN baseline: a reference, in ink
LABEL = {"grid": "grid readout", "descent": "descent", "direct": "plain CNN"}
LINE = {"grid": 3.0, "descent": 1.3, "direct": 1.3}          # where they coincide, descent is drawn inside the grid readout
WIDTH = 5.5                                                  # width of a figure, inches; the report scales it to \linewidth

STYLE = {
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK_2, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _panels(names: list[str], height: float = 2.0):
    fig, axes = plt.subplots(1, len(names), figsize=(WIDTH, height), sharey=True, squeeze=False,
                             layout="constrained")
    return fig, axes[0]


def _training_range(ax, records: pd.DataFrame, kind: str) -> None:
    """A wash over the range the training states span, and a tick at each state trained on."""
    seen = sorted(records.loc[records.tag == "seen", kind].unique())
    inside = records.loc[records.tag != "extrap", kind]
    ax.axvspan(inside.min(), inside.max(), color=WASH, lw=0, zorder=0)
    ax.plot(seen, [0] * len(seen), "|", color=MUTED, ms=3, mew=0.6, transform=ax.get_xaxis_transform(),
            clip_on=False, zorder=3)


def _angle_axis(ax, kind: str) -> None:
    ax.set_xlim(-180, 180)
    ax.set_xticks(range(-180, 181, 60))
    ax.set_xlabel(f"{kind} of the test view (degrees)")


def _by_angle(records: pd.DataFrame, value: str, kind: str, readouts, path: Path, ylabel: str,
              ylim=None, reference: tuple[float, str] | None = None) -> Path:
    """One panel per run: `value` against the eval angle, a line per readout, a band over seeds."""
    names = list(records.run.unique())
    stats = over_seeds(records, [kind, "readout"], value)
    with plt.rc_context(STYLE):
        fig, axes = _panels(names)
        for ax, name in zip(axes, names):
            _training_range(ax, records[records.run == name], kind)
            for readout in readouts:
                s = stats[(stats.run == name) & (stats.readout == readout)].sort_values(kind)
                if s.empty:
                    continue
                ax.plot(s[kind], s["mean"], color=SERIES[readout], lw=LINE[readout], label=LABEL[readout])
                if (s.seeds > 1).any():
                    ax.fill_between(s[kind], s["mean"] - s["std"], s["mean"] + s["std"],
                                    color=SERIES[readout], alpha=0.12, lw=0)
            if reference is not None:
                ax.axhline(reference[0], color=AXIS, lw=0.6, zorder=1)
                ax.annotate(reference[1], (180, reference[0]), xytext=(0, -2), textcoords="offset points",
                            ha="right", va="top", fontsize=6, color=MUTED)
            _angle_axis(ax, kind)
            ax.set_ylim(ylim)
            if len(names) > 1:
                ax.set_title(name)
        axes[0].set_ylabel(ylabel)
        axes[0].annotate("training range", (0, 1), xycoords=("data", "axes fraction"), xytext=(0, 2),
                         textcoords="offset points", ha="center", va="bottom", fontsize=6, color=MUTED)
        handles = {h.get_label(): h for ax in axes for h in ax.get_lines() if not h.get_label().startswith("_")}
        if len(handles) > 1:                                   # one series is named by the axis label
            axes[0].legend(handles.values(), handles.keys(), loc="lower left", bbox_to_anchor=(0, 1),
                           ncols=len(handles), handlelength=1.4, borderaxespad=0.2, columnspacing=1.2)
        return _save(fig, path)


def accuracy_by_angle(records: pd.DataFrame, path: Path, kind: str = "rotation") -> Path:
    classes = records.cls.nunique()
    readouts = [r for r in SERIES if r in set(records.readout)]
    return _by_angle(records, "accuracy", kind, readouts, path, "accuracy", (0, 1.02),
                     reference=(1 / classes, "chance"))


def steps_by_angle(records: pd.DataFrame, path: Path, kind: str = "rotation") -> Path:
    return _by_angle(records[records.readout == "descent"], "mean_steps", kind, ("descent",), path,
                     "descent steps to the decision", (0, None))


def error_by_angle(records: pd.DataFrame, path: Path, kind: str = "rotation") -> Path:
    return _by_angle(records, f"mean_err_{kind}", kind, READOUTS, path,
                     f"error of the inferred\n{kind} (degrees)", (0, 180))


def tracking_by_angle(records: pd.DataFrame, path: Path, kind: str = "rotation") -> Path:
    """Like the error against the label, but measured from what the model infers for the unrotated view."""
    return _by_angle(records, f"mean_rel_{kind}", kind, READOUTS, path,
                     f"error in following\nthe {kind} (degrees)", (0, 180))


def training(metrics: pd.DataFrame, val: pd.DataFrame, path: Path, per_epoch: float) -> Path:
    """Small multiples over training: each loss on its own axis, then scale and validation accuracy.

    `metrics` and `val` hold every seed of one run, with a `seed` column; a line per seed.
    """
    panels = [("pred", "prediction loss"), ("auto", "autoencoding loss"), ("trans", "transport loss"),
              ("land", "landscape loss"), ("beta", "inverse temperature β"), ("z_norm", "embedding length")]
    acc = aggregate(val, ["seed", "step", "readout", "tag"])
    acc["in_range"] = acc.tag != "extrap"
    acc = acc.groupby(["seed", "step", "readout", "in_range"], as_index=False)[["correct", "n"]].sum()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(WIDTH, 2.9), sharex=True, layout="constrained")
        for ax, (column, title) in zip(axes.flat, panels):
            for _, m in metrics.groupby("seed"):
                ax.plot(m.epoch, m[column], color=INK_2, lw=1.0)
            if column in ("pred", "auto", "trans", "land"):
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5), numticks=6))
                ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            ax.set_title(title)
        for ax, in_range, title in ((axes[1, 2], True, "validation accuracy,\nin range"),
                                    (axes[1, 3], False, "validation accuracy,\nout of range")):
            for readout in READOUTS:
                rows = acc[(acc.readout == readout) & (acc.in_range == in_range)]
                for i, (_, a) in enumerate(rows.groupby("seed")):
                    ax.plot(a.step / per_epoch, a.correct / a.n, color=SERIES[readout], lw=LINE[readout] * 0.7,
                            marker="o", ms=2.5, label=LABEL[readout] if i == 0 else None)
            ax.set_ylim(0, 1.02)
            ax.set_title(title)
        axes[1, 2].legend(loc="lower right", handlelength=1.4)
        for ax in axes[1]:
            ax.set_xlabel("epoch")
        return _save(fig, path)


def annealed_by_value(records: pd.DataFrame, path: Path) -> Path:
    """The annealed model: accuracy against the value of the kind of change that is swept.

    A row per run, a panel per kind. Two lines: read after the descent, and read
    without any descent on the widest level. A plain CNN baseline (pick "direct") has one
    line, its reading of the view as given. A band over seeds.
    """
    runs, kinds = list(records.run.unique()), list(records.kind.unique())
    axis = {"rotation": "rotation (degrees)", "zoom": "zoom (factor)", "shift": "shift (pixels)"}
    model = (("first_look", "no descent", INK_2, 1.0, (0, (3, 2))), ("correct", "descent", SERIES["descent"], 1.5, "-"))
    plain = (("correct", "plain CNN", INK, 1.2, "-"),)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(runs), len(kinds), figsize=(WIDTH, 0.4 + 1.5 * len(runs)), sharey=True,
                                 sharex="col", squeeze=False, layout="constrained")
        for i, (row, run) in enumerate(zip(axes, runs)):
            lines = plain if (records.loc[records.run == run, "pick"] == "direct").all() else model
            for ax, kind in zip(row, kinds):
                r = records[(records.run == run) & (records.kind == kind)]
                inside = r.loc[r.inside, "value"]
                ax.axvspan(inside.min(), inside.max(), color=WASH, lw=0, zorder=0)
                for column, label, colour, width, dash in lines:
                    per_seed = r.assign(rate=r[column] / r.n).pivot_table(index="value", columns="seed", values="rate")
                    mean, std = per_seed.mean(axis=1), per_seed.std(axis=1).fillna(0)
                    ax.plot(mean.index, mean, color=colour, lw=width, ls=dash, label=label)
                    ax.fill_between(mean.index, mean - std, mean + std, color=colour, alpha=0.12, lw=0)
                if kind == "zoom":
                    ax.set_xscale("log")
                    ax.set_xticks(sorted(r.value.unique())[::2])
                    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.2g}"))
                    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
                elif kind == "rotation":
                    ax.set_xticks(range(-180, 181, 90))
                ax.set_ylim(0.5, 1.005)
                if ax is row[0]:
                    ax.set_ylabel("accuracy")
                    ax.set_title(run, loc="left")
                if i == len(runs) - 1:
                    ax.set_xlabel(axis.get(kind, kind))
        handles = {h.get_label(): h for ax in axes.flat for h in ax.get_lines() if not h.get_label().startswith("_")}
        axes[0, -1].legend(handles.values(), handles.keys(), loc="lower right", bbox_to_anchor=(1, 1),
                           ncols=len(handles), handlelength=1.8, borderaxespad=0.2, columnspacing=1.2)
        axes[0, 1].annotate("training span", (0.5, 1), xycoords="axes fraction", xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=6, color=MUTED)
        return _save(fig, path)


def _show(ax, x) -> None:
    """One view [C, S, S] in [0, 1]: grey with one channel, colour with three."""
    x = x.detach().float().cpu()
    if x.shape[0] == 1:
        ax.imshow(x[0], cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(x.permute(1, 2, 0).clamp(0, 1))


def data_views(data: Data, path: Path, pairs: int = 8, strip: int = 24) -> Path:
    """Sanity figure of the data. Top: training pairs with their three transformations.
    Bottom: one validation image over the eval grid, each state with its tag."""
    b = data.train.batch(0)
    deg = lambda t: f"{round(math.degrees(t[0])) + 0:+d}°"    # + 0 turns -0 into 0
    probe = data.probes["val"]
    first = probe.images.x[probe.idx[:1]].expand(len(probe.states), -1, -1, -1)
    views = data.train.renderer(first, probe.states)
    shown = range(0, len(probe.states), max(1, len(probe.states) // strip))
    cols = max(pairs, len(shown))

    with plt.rc_context({"text.color": INK_2, "font.size": 6}):
        fig, axes = plt.subplots(3, cols, figsize=(1.2 * cols, 4.6))
        for ax in axes.flat:
            ax.axis("off")
        for j in range(pairs):
            _show(axes[0, j], b.x_a[j])
            axes[0, j].set_title(f"$\\varphi_a$={deg(b.phi_a[j])}  $t_a$={deg(b.t_a[j])}", fontsize=6)
            _show(axes[1, j], b.x_b[j])
            axes[1, j].set_title(f"$\\varphi_b$={deg(b.phi_b[j])}  $t_b$={deg(b.t_b[j])}\n"
                                 f"$t_{{ab}}$={deg(b.t_ab[j])}", fontsize=6)
        for j, s in enumerate(shown):
            _show(axes[2, j], views[s])
            axes[2, j].set_title(f"{probe.grid[s, 0]:+.0f}°\n{TAGS[probe.tags[s].item()]}", fontsize=6)
        fig.tight_layout()
        return _save(fig, path)
