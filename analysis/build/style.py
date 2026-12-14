"""The look shared by the report's data figures: colours of the models, fonts, and the curve with its band."""
from __future__ import annotations

import pandas as pd

from ebm.results.plots import INK, INK_2, MUTED, STYLE, WASH   # noqa: F401  (the figures take them from here)

MODEL = "#2a78d6"       # the energy-based model as it is tested
MODEL_LESS = "#1b9e77"  # the model with less supervision (pose withheld), or a second series of it
WITHOUT = "#c8443c"     # the model without its descent or without its smoothing
CLIP_COL = "#756bb1"    # CLIP, linear probe
PAIRS_COL = "#d95f02"   # CNN trained on the model's pairs of views
ORACLE_COL = MUTED      # CNN trained on every tested pose
VIEWS_COL = INK_2       # CNN trained on the same views

LOOK = {
    **STYLE,
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.2,
}
# The three figures that stand in one column next to each other (fig_landscape, fig_pose_tracking, fig_annealed).
LOOK_COLUMN = {**LOOK, "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
               "ytick.labelsize": 7, "legend.fontsize": 7}

# Lines of the accuracy panels of fig_landscape and fig_annealed.
ON = dict(color=MODEL, lw=1.6)                          # the model as it is tested
OFF = dict(color=WITHOUT, lw=1.1, ls=(0, (3, 2)))       # the model without its smoothing, or without its descent
SAME = dict(color=INK_2, lw=1.1)                        # CNN trained on the same views
EVERY = dict(color=MUTED, lw=1.1, ls=(0, (1, 1.5)))     # CNN trained on every tested pose
SEARCHED = dict(color=INK_2, lw=1.1, ls=(0, (1, 1.2)))  # CNN trained on the same views, with a search at test time


def band(ax, stats: pd.DataFrame, x: str, wrap: bool = False, **style) -> None:
    """A curve of `mean` against `x` with a band of one `std` either side. `wrap`: the view at -180 degrees is the
    view at 180, so the first point is drawn again there."""
    stats = stats.sort_values(x)
    if wrap:
        stats = pd.concat([stats, stats.iloc[:1].assign(**{x: 180.0})], ignore_index=True)
    ax.fill_between(stats[x], stats["mean"] - stats["std"], stats["mean"] + stats["std"], color=style["color"], alpha=0.15, lw=0)
    ax.plot(stats[x], stats["mean"], **style)


def over_seeds(rows: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Mean and spread of `y` at every `x` over the rows (one per seed); a single row has no spread."""
    stats = rows.groupby(x)[y].agg(["mean", "std"]).reset_index()
    stats["std"] = stats["std"].fillna(0.0)
    return stats
