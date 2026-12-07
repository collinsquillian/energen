"""The two results figures, the table and the numbers of the interim report, from the test records of the runs.

    uv run python writing/interim/results.py        # from inside energen/

Writes fig_landscape.pdf and fig_annealed.pdf (each with a .png preview), tab_datasets.tex, numbers.tex (the numbers quoted in the text, as macros) and
numbers.txt (a longer list to check them against) next to this file. Reads
    LINEAR, ANNEALED   the run folders of the latest cluster pass, experiments/cluster (three seeds each; on CIFAR-10
                       the annealed model and its CNNs are read with the residual network, *_resnet_cifar)
    PLAIN, LANDSCAPE   what measure.py wrote: the linear runs evaluated without the smoothing levels, and
                       the energy of rotated views along the candidate rotation at every smoothing level
    SEARCH             what measure.py wrote: the CNN baseline with a search over rotations of the test view
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ebm.results import find_runs
from ebm.results.plots import INK_2, MUTED, STYLE, WASH

HERE = Path(os.environ.get("RESULTS_OUT", Path(__file__).parent))   # the final report writes into its own folder
CLUSTER = Path("experiments/cluster")
LINEAR, ANNEALED = CLUSTER, CLUSTER
MEASURED = Path(os.environ.get("MEASURE_OUT", "results/interim"))   # what measure.py wrote
PLAIN, LANDSCAPE, SEARCH = (MEASURED / d for d in ("plain_descent", "landscape", "cnn_search"))
MODEL, WITHOUT = "#2a78d6", "#c8443c"                   # the energy model, and the model without its smoothing or
                                                        # its descent; the baselines are in ink (validated as a pair)
WIDTH = 7.0                                             # text width of the interim report, inches
LOOK = {**STYLE, "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 7,
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5}
SETS = {"": "MNIST", "_fashion": "Fashion-MNIST", "_kmnist": "KMNIST", "_cifar": "CIFAR-10"}
KINDS = {"rotation": "rotation (°)", "zoom": "zoom (factor)", "shift": "shift (pixels)"}
EXAMPLES = MEASURED / "examples/annealed_views.npz"    # test views of the evaluation, written by measure.py
DIGIT = {"rotation": 4, "zoom": 2, "shift": 7}                    # the class of the test image shown above each panel
SHOWN = {"rotation": ["rotation_-150", "rotation_150"], "zoom": ["zoom_0.55", "zoom_1.5"], "shift": ["shift_-6", "shift_6"]}


def _resolve_name(run: str) -> str:
    if "annealed" in run and run.endswith("_cifar") and "_resnet_cifar" not in run:
        return run.removesuffix("_cifar") + "_resnet_cifar"
    return run


def seeds(root: Path, run: str, file: str = "eval_test.csv") -> pd.DataFrame:
    resolved = _resolve_name(run)
    found = sorted(find_runs(root, [resolved]), key=lambda r: r.seed)
    frames = [pd.read_csv(r.path / file).assign(seed=f"seed{r.seed}") for r in found if (r.path / file).exists()]
    assert len(frames) == 3, f"{resolved}/{file}: {len(frames)} seeds"
    return pd.concat(frames, ignore_index=True)


def accuracy(records: pd.DataFrame, by: list[str], correct: str = "correct") -> pd.DataFrame:
    """Per cent correct per group: mean and standard deviation over seeds."""
    per_seed = records.groupby(by + ["seed"])[[correct, "n"]].sum()
    per_seed = (100 * per_seed[correct] / per_seed["n"]).rename("acc")
    return per_seed.groupby(by).agg(["mean", "std"]).reset_index()


def descent(records: pd.DataFrame) -> pd.DataFrame:
    return records[records.readout == "descent"].assign(outside=lambda d: d.tag == "extrap")


def plain(run: str) -> pd.DataFrame:
    """Descent on the energy itself, without the smoothing levels."""
    frames = [pd.read_csv(p) for p in sorted(PLAIN.glob(f"{run}_s*_blur0.csv"))]
    assert len(frames) == 3, f"{run}: {len(frames)} files in {PLAIN}"
    return descent(pd.concat(frames, ignore_index=True))


def search(pick: str = "search") -> pd.DataFrame:
    """The linear-views CNN given a search over rotations of the test view; `direct` is the same CNN without."""
    frames = [pd.read_csv(p) for p in sorted(SEARCH.glob("cnn_linear_views_s*.csv"))]
    assert len(frames) == 3, f"{len(frames)} files in {SEARCH}"
    records = pd.concat(frames, ignore_index=True)
    return records[records.pick == pick].assign(readout="direct")


def curve(ax, a: pd.DataFrame, x: str, wrap: bool = False, **style) -> None:
    a = a.sort_values(x)
    if wrap:                                            # the view at -180 degrees is the view at 180
        a = pd.concat([a, a.iloc[:1].assign(**{x: 180.0})])
    ax.fill_between(a[x], a["mean"] - a["std"], a["mean"] + a["std"], color=style["color"], alpha=0.15, lw=0)
    ax.plot(a[x], a["mean"], **style)


def landscapes() -> dict:
    """The landscape measurements of the three seeds as one: a run that counts rotations the other way round is
    mirrored first, so that the answer of every run lies at minus the rotation of the views.

    `views` [levels, V, T] are the energies of single views and `shown` their index among all views. `example` is
    the one drawn: of the single views whose energy is lowest within 5° of the answer and whose smoothed descent
    ends there, the one whose plain descent stops nearest to the median of all views.
    """
    wrap = lambda a: (a + 180) % 360 - 180
    files = sorted(LANDSCAPE.glob("linear_less_supervised_s*.npz"))
    assert len(files) == 3, f"{len(files)} files in {LANDSCAPE}"
    views, images, ends, plain_end, lowest, shown, n = [], [], [], [], [], [], 0
    for f in files:
        d = np.load(f)
        sign = -1 if d["mirrored"] else 1
        views.append(d["views"][..., ::sign])                    # deg is symmetric about 0
        images.append(d["images"][:, 0])
        ends.append(wrap(sign * d["ends"]))
        plain_end.append(wrap(sign * d["plain_end"]))
        lowest.append(sign * d["lowest"])
        shown.append(n + np.arange(d["views"].shape[1]))
        n += len(d["lowest"])
    ends, plain_end, lowest, shown = np.concatenate(ends, 1), np.concatenate(plain_end), np.concatenate(lowest), np.concatenate(shown)
    at_lowest = lambda t: np.abs(wrap(t - lowest)) < 10
    stuck = float(np.median(plain_end))
    typical = at_lowest(ends[-1])[shown] & (np.abs(lowest[shown] + float(d["turn"])) <= 5)
    miss = np.where(typical, np.abs(plain_end[shown] - stuck), np.inf)
    return dict(deg=d["deg"], sigma=d["sigma"], turn=float(d["turn"]), views=np.concatenate(views, 1),
                images=np.concatenate(images), shown=shown, example=int(miss.argmin()), ends=ends, plain_end=plain_end,
                found=100 * float(at_lowest(ends[-1]).mean()), plain_found=100 * float(at_lowest(plain_end).mean()))


ON = dict(color=MODEL, lw=1.6)                          # the model as it is tested
OFF = dict(color=WITHOUT, lw=1.1, ls=(0, (3, 2)))       # the model without its smoothing, or without its descent
SAME = dict(color=INK_2, lw=1.1)                        # CNN trained on the same views
EVERY = dict(color=MUTED, lw=1.1, ls=(0, (1, 1.5)))     # CNN trained on every tested pose
SEARCHED = dict(color=INK_2, lw=1.1, ls=(0, (1, 1.2)))  # CNN trained on the same views, with a search at test time


def figure_linear(lines: list[str]) -> None:
    """Fig. 1: the accuracy of the descent without and with the smoothing levels, then why: the energy of one
    rotated view along the candidate rotation with the two descents on it, and where the descents of all views stop."""
    L = landscapes()
    deg, answer, k = L["deg"], -L["turn"], L["example"]
    view, n = L["views"][:, k], len(L["sigma"])
    own_end, own_plain = L["ends"][:, L["shown"][k]], L["plain_end"][L["shown"][k]]
    at = lambda land, t: float(np.interp(t, deg, land))
    bins = np.arange(-180, 181, 10)
    share = lambda t: np.histogram(t, bins)[0] / len(t) * 100
    with plt.rc_context(LOOK):
        fig = plt.figure(figsize=(WIDTH, 2.0), layout="constrained")
        grid = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.6, 1.6], height_ratios=[2.1, 1])   # b and c equally wide

        def marks(ax, top: float) -> None:
            for t, label in ((0, "start"), (answer, "answer")):
                ax.axvline(t, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
                ax.text(t, top, label, ha="center", va="bottom", fontsize=6, color=MUTED)
            ax.set_yticks([])
            ax.grid(False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(labelbottom=False)

        def stops(cell, ax, t, color: str):
            """Where the descents of all views stop."""
            below = fig.add_subplot(cell, sharex=ax)
            below.stairs(share(t), bins, fill=True, color=color, lw=0, zorder=2)
            for line in (0, answer):
                below.axvline(line, color=MUTED, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
            below.set_xlim(-180, 180)
            below.set_xticks([-180, -90, 0, 90, 180])
            below.set_xlabel("candidate rotation $t$ (°)")
            below.set_yticks([0, 15, 30])
            below.set_ylim(0, 32)
            return below

        # a: accuracy of the two descents and of a CNN
        ax = fig.add_subplot(grid[:, 0])
        ax.axvspan(-60, 60, color=WASH, lw=0, zorder=0)
        curve(ax, accuracy(plain("linear_less_supervised"), ["rotation"]), "rotation", **OFF)
        curve(ax, accuracy(seeds(LINEAR, "cnn_linear_views"), ["rotation"]), "rotation", **SAME)
        curve(ax, accuracy(descent(seeds(LINEAR, "linear_less_supervised")), ["rotation"]), "rotation", **ON)
        curve(ax, accuracy(search(), ["rotation"]), "rotation", True, **SEARCHED)
        ax.set_title("a  Accuracy", loc="left", fontweight="bold")
        ax.set_xlabel("rotation of the view (°)")
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_ylabel("correct (%)")
        ax.set_ylim(0, 100)
        ax.text(0, 4, "training\nrange", ha="center", va="bottom", fontsize=6, color=MUTED)

        # b: descent on the energy itself
        ax = fig.add_subplot(grid[0, 1])
        land = view[-1]
        ax.plot(deg, land, color=INK_2, lw=1.0, zorder=2)
        walk = (deg >= min(0, own_plain)) & (deg <= max(0, own_plain))
        ax.plot(deg[walk], land[walk], color=WITHOUT, lw=1.8, zorder=3)
        ax.plot([0], [at(land, 0)], "o", color=INK_2, ms=3, zorder=4)
        ax.plot([own_plain], [at(land, own_plain)], "o", color=WITHOUT, ms=3.6, mec="white", mew=0.5, zorder=4)
        low, top = float(land.min()), float(land.max())
        ax.set_ylim(low - 0.08 * (top - low), top + 0.2 * (top - low))
        marks(ax, top + 0.06 * (top - low))
        ax.set_title("b  Descent on the original energy", loc="left", fontweight="bold")
        ax.set_ylabel("energy")
        stops(grid[1, 1], ax, L["plain_end"], WITHOUT).set_ylabel("stops (% of views)")

        # c: descent through the smoothed energies, one level below the other
        ax = fig.add_subplot(grid[0, 2])
        path = [(0.0, None)]
        for i, (land, sigma) in enumerate(zip(view, L["sigma"])):
            land = (land - land.min()) / (land.max() - land.min()) * 0.8 + (n - 1 - i)
            ax.plot(deg, land, color=INK_2, lw=1.0 if not sigma else 0.7)
            ax.text(186, n - 1 - i + 0.35, f"$\\sigma$ = {int(float(sigma) + 0.5)}°" if sigma else "energy", fontsize=6,
                    va="center", color=INK_2)
            a, b = path[-1][0], float(own_end[i])
            walk = (deg >= min(a, b)) & (deg <= max(a, b))
            ax.plot(deg[walk], land[walk], color=MODEL, lw=1.8, zorder=3)
            if i:                                                # the next level starts where the last one stopped
                ax.plot([a, a], [path[-1][1], at(land, a)], color=MODEL, lw=0.8, zorder=3)
            else:
                ax.plot([0], [at(land, 0)], "o", color=INK_2, ms=3, zorder=5)
            ax.plot([b], [at(land, b)], "o", color=MODEL, ms=3.6, mec="white", mew=0.5, zorder=4)
            path.append((b, at(land, b)))
        ax.set_ylim(-0.1, n + 0.5)
        marks(ax, n + 0.06)
        ax.set_title("c  Descent on the smoothed energy", loc="left", fontweight="bold")
        stops(grid[1, 2], ax, L["ends"][-1], MODEL).tick_params(labelleft=False)

        handles = [plt.Line2D([], [], **OFF, label="descent on the original energy"),
                   plt.Line2D([], [], **ON, label="descent on the smoothed energy"),
                   plt.Line2D([], [], **SAME, label="CNN"),
                   plt.Line2D([], [], **SEARCHED, label="CNN + grid search")]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, handlelength=2.4, columnspacing=1.6)
        fig.savefig(HERE / "fig_landscape.pdf")
        fig.savefig(HERE / "fig_landscape.png", dpi=200)     # a preview
        plt.close(fig)
    lines.append(f"views rotated by {L['turn']:.0f}°, descent ends within 10° of the lowest point of its energy: "
                 f"plain {L['plain_found']:.1f}%, smoothed {L['found']:.1f}%; median end plain {np.median(L['plain_end']):.0f}°, "
                 f"smoothed {np.median(L['ends'][-1]):.0f}°; view drawn: plain {own_plain:.0f}°, smoothed {own_end[-1]:.0f}°")


def figure_annealed() -> None:
    """Fig. 3: accuracy of the annealed model along each kind of change. Below the legend, six test views as the
    evaluation draws them, each with its whole pose: one kind of change set beyond its span (bold, the panel above
    it), the other two drawn within theirs."""
    a, views, pose = (seeds(ANNEALED, r) for r in ("annealed_supervised", "cnn_annealed_views", "cnn_annealed_views_every_pose"))
    shown = np.load(EXAMPLES)
    minus = lambda text: text.replace("-", "\u2212")
    with plt.rc_context(LOOK):
        fig = plt.figure(figsize=(3.35, 2.40), layout="constrained")
        grid = fig.add_gridspec(3, 3, height_ratios=[1.0, 0.27, 0.62])
        axes = []
        for j, (kind, tag) in enumerate(zip(KINDS, "abc")):
            ax = fig.add_subplot(grid[0, j], sharey=axes[0] if axes else None)
            axes.append(ax)
            of = lambda r, c="correct": accuracy(r[r.kind == kind], ["value"], c)
            inside = a[(a.kind == kind) & a.inside].value
            wrap = kind == "rotation"
            ax.axvspan(inside.min(), inside.max(), color=WASH, lw=0, zorder=0)
            curve(ax, of(pose), "value", wrap, **EVERY)
            curve(ax, of(a, "first_look"), "value", wrap, **OFF)
            curve(ax, of(views), "value", wrap, **SAME)
            curve(ax, of(a), "value", wrap, **ON)
            ax.set_title(f"{tag}  {kind.capitalize()}", loc="left", fontweight="bold")
            ax.set_xlabel(KINDS[kind])
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.tick_params(labelleft=j == 0)
            if wrap:
                ax.set_xticks([-180, 0, 180])
            # two test views under the panel (below the legend), with the three changes each of them combines
            top = fig.add_subplot(grid[2, j])
            top.axis("off")
            for centre, key in zip((0.26, 0.76), SHOWN[kind]):
                image = int(np.argmax(shown["labels"] == DIGIT[kind]))
                box = top.inset_axes([centre - 0.22, 0.45, 0.44, 0.55])
                box.imshow(shown[key][image, 0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
                box.set_anchor("S")
                box.set_xticks([])
                box.set_yticks([])
                for side in box.spines.values():
                    side.set(visible=True, linewidth=0.4, color=MUTED)
                turn, zoom, x, y = shown[f"pose_{key}"][image]
                lines = {"rotation": f"{turn:.0f}°", "zoom": f"×{zoom:.2f}", "shift": f"{x:.0f}, {y:.0f} px"}
                for row, (name, text) in enumerate(lines.items()):
                    top.text(centre, 0.33 - 0.14 * row, minus(text), ha="center", va="center", fontsize=5.5,
                             fontweight="bold" if name == kind else "normal", transform=top.transAxes)
                    if j == 0 and centre < 0.5:
                        top.text(-0.08, 0.33 - 0.14 * row, name, ha="right", va="center", fontsize=5.5, color=MUTED,
                                 transform=top.transAxes)
        axes[0].set_ylabel("correct (%)")
        handles = [plt.Line2D([], [], **ON, label="energy descent"), plt.Line2D([], [], **SAME, label="CNN, same views"),
                   plt.Line2D([], [], **OFF, label="without descent"), plt.Line2D([], [], **EVERY, label="CNN, every tested pose")]
        key = fig.add_subplot(grid[1, :])
        key.axis("off")
        key.legend(handles=handles, loc="center", ncols=2, handlelength=2.4, columnspacing=1.8, borderaxespad=0)
        fig.savefig(HERE / "fig_annealed.pdf")
        fig.savefig(HERE / "fig_annealed.png", dpi=200)      # a preview
        plt.close(fig)


def cell(records: pd.DataFrame, correct: str = "correct") -> str:
    t = accuracy(records, ["inside"], correct).set_index("inside")
    return f"{t.loc[True, 'mean']:.1f} & {t.loc[False, 'mean']:.1f}"


def table(lines: list[str]) -> None:
    rows = [("CNN, same views", "cnn_annealed_views", "eval_test.csv", "correct"),
            ("CNN, every tested pose", "cnn_annealed_views_every_pose", "eval_test.csv", "correct"),
            (None, None, None, None),
            ("Annealed model, one descent", "annealed_supervised", "eval_test.csv", "correct"),
            ("Annealed model, four starts", "annealed_supervised", "eval_test_starts4sum.csv", "correct"),
            ("\\quad pose withheld in training", "annealed_less_supervised", "eval_test_starts4sum.csv", "correct")]
    out = ["% written by results.py; regenerate rather than edit",
           "\\begin{tabular}{l" + "cc" * len(SETS) + "}", "\\toprule",
           " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s}}}" for s in SETS.values()) + " \\\\",
           " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SETS))),
           " & " + " & ".join(["in", "out"] * len(SETS)) + " \\\\", "\\midrule"]
    for label, run, file, correct in rows:
        if label is None:
            out.append("\\midrule")
            continue
        cells = [cell(seeds(ANNEALED, run + s, file), correct) for s in SETS]
        out.append(f"{label} & " + " & ".join(cells) + " \\\\")
        lines.append(f"{label} ({run}, {file}): " + " | ".join(c.replace(" & ", " / ") for c in cells))
    out += ["\\bottomrule", "\\end{tabular}"]
    (HERE / "tab_datasets.tex").write_text("\n".join(out) + "\n")

    for s, name in SETS.items():                        # the linear latent model on the other sets (text only)
        for run in ("linear_supervised", "linear_less_supervised", "cnn_linear_views"):
            r = seeds(LINEAR, run + s)
            r = r[r.readout.isin(["descent", "direct"])].assign(outside=lambda d: d.tag == "extrap")
            t = accuracy(r, ["outside"]).set_index("outside")
            lines.append(f"{run}{s} ({name}): inside {t.loc[False, 'mean']:.1f}, outside {t.loc[True, 'mean']:.1f}")
    a = seeds(ANNEALED, "annealed_supervised")
    for kind in KINDS:
        k = a[(a.kind == kind) & ~a.inside]
        lines.append(f"annealed_supervised, {kind} outside: no descent {accuracy(k, ['split'], 'first_look')['mean'].iloc[0]:.1f}, "
                     f"one descent {accuracy(k, ['split'])['mean'].iloc[0]:.1f}")


def macros() -> dict[str, float]:
    """The numbers the text quotes."""
    def linear(records: pd.DataFrame, readout: str) -> tuple[float, float]:
        r = records[records.readout == readout].assign(outside=lambda d: d.tag == "extrap")
        t = accuracy(r, ["outside"]).set_index("outside")["mean"]
        return t[False], t[True]

    def annealed(run: str, file: str = "eval_test.csv", correct: str = "correct", kind: str | None = None) -> tuple[float, float]:
        r = seeds(ANNEALED, run, file)
        t = accuracy(r if kind is None else r[r.kind == kind], ["inside"], correct).set_index("inside")["mean"]
        return t[True], t[False]

    m: dict[str, float] = {}
    p = plain("linear_less_supervised")
    m["PLAININ"], m["PLAINOUT"] = linear(p, "descent")
    L = landscapes()
    m["PLAINFOUND"], m["SMOOTHFOUND"] = L["plain_found"], L["found"]
    m["SMOOTHIN"], m["SMOOTHOUT"] = linear(seeds(LINEAR, "linear_less_supervised"), "descent")
    m["GRIDOUT"] = linear(seeds(LINEAR, "linear_less_supervised"), "grid")[1]
    m["CNNIN"], m["CNNOUT"] = linear(seeds(LINEAR, "cnn_linear_views"), "direct")
    m["SEARCHIN"], m["SEARCHOUT"] = linear(search(), "direct")
    for name, s in (("LINFASHION", "_fashion"), ("LINCIFAR", "_cifar")):
        m[name] = linear(seeds(LINEAR, "linear_less_supervised" + s), "descent")[0]
    m["ANNIN"], m["ANNOUT"] = annealed("annealed_supervised")
    m["NODOUT"] = annealed("annealed_supervised", correct="first_look")[1]
    m["VIEWSOUT"] = annealed("cnn_annealed_views")[1]
    m["WITHHELD"] = (annealed("annealed_supervised", "eval_test_starts4sum.csv")[1]
                     - annealed("annealed_less_supervised", "eval_test_starts4sum.csv")[1])
    m["POSECNN"] = annealed("cnn_annealed_inputs_pose")[1]
    for name, sfx in (("MNIST", ""), ("FASHION", "_fashion"), ("KMNIST", "_kmnist"), ("CIFAR", "_cifar")):   # outside the spans
        m["FOUR" + name] = annealed("annealed_supervised" + sfx, "eval_test_starts4sum.csv")[1]
        m["EVERY" + name] = annealed("cnn_annealed_views_every_pose" + sfx)[1]
    return m


if __name__ == "__main__":
    lines: list[str] = []
    figure_linear(lines)
    figure_annealed()
    table(lines)
    m = macros()
    (HERE / "numbers.tex").write_text("% written by results.py; regenerate rather than edit\n"
                                      + "".join(f"\\newcommand{{\\{k}}}{{{v:.1f}}}\n" for k, v in m.items()))
    lines += [f"\\{k} = {v:.1f}" for k, v in m.items()]
    (HERE / "numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
