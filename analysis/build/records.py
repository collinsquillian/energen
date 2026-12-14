"""The records and measurements under analysis/inputs/, and the statistics over seeds that the report states.

Two kinds of statistics, kept apart because both are in print: `accuracy` gives a table of mean and spread per group
(the curves of fig_landscape and fig_annealed, the macros of numbers.tex); the `summarize_*` functions give single
numbers per run (every other figure, the tables, numbers_results.tex).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ebm.results import find_runs
from ebm.results.runs import IN_RANGE

from .. import paths

SETS = {"": "MNIST", "_fashion": "Fashion-MNIST", "_kmnist": "KMNIST", "_cifar": "CIFAR-10"}   # run suffix -> name
FOUR_STARTS = "eval_test_starts4sum.csv"                     # the annealed model's test with four starts (`energen eval --starts 4 --pick sum`)
SEEDS = 3
COLLECT = "list the run in analysis/collect.py and run `uv run python -m analysis.collect` (needs experiments/)"


def on_set(run: str, suffix: str) -> str:
    """Name of a run on another dataset. On CIFAR-10 the annealed model and its CNNs are the runs with the residual network."""
    return run + ("_resnet_cifar" if suffix == "_cifar" and "annealed" in run else suffix)


# --- runs on images (linear and annealed model, their CNNs) ---

def seed_records(run: str, file: str = "eval_test.csv") -> list[pd.DataFrame]:
    """The test records `file` of the three seeds of a run, in the order of the seeds, each with its seed as a column."""
    root = paths.RECORDS / "cluster"
    try:
        found = sorted(find_runs(root, [run]), key=lambda r: r.seed)
    except FileNotFoundError:
        raise FileNotFoundError(f"no records of {run} under {root}: {COLLECT}") from None
    missing = [str(r.path / file) for r in found if not (r.path / file).exists()]
    if missing or len(found) != SEEDS:
        raise FileNotFoundError(f"{run}/{file}: {len(found) - len(missing)} of {SEEDS} seeds under {root}: {COLLECT}")
    return [pd.read_csv(r.path / file).assign(seed=r.seed) for r in found]


def records(run: str, file: str = "eval_test.csv") -> pd.DataFrame:
    """`seed_records` as one table."""
    return pd.concat(seed_records(run, file), ignore_index=True)


def accuracy(records: pd.DataFrame, by: list[str], correct: str = "correct") -> pd.DataFrame:
    """Per cent correct per group: mean and standard deviation over seeds."""
    per_seed = records.groupby(by + ["seed"])[[correct, "n"]].sum()
    per_seed = (100 * per_seed[correct] / per_seed["n"]).rename("acc")
    return per_seed.groupby(by).agg(["mean", "std"]).reset_index()


def descent(records: pd.DataFrame) -> pd.DataFrame:
    """The linear model's records read by descent, with `outside` = beyond the training range."""
    return records[records.readout == "descent"].assign(outside=lambda d: d.tag == "extrap")


def mean_std(vals: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    ddof = 1 if len(arr) > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


def summarize_linear(run: str, readout: str = "descent") -> dict[str, tuple[float, float]]:
    """A run of the linear model or of its CNN (readout `direct`): accuracy inside and outside the training range
    (`in`, `out`, per cent) and, where the run infers the rotation, the error of the rotation it undoes outside the
    range (`rel_out`, degrees). Each as (mean, spread) over the seeds."""
    ins, outs, rel_out = [], [], []
    for df in seed_records(run):
        sub = df[df["readout"] == readout]
        g_in = sub[sub["tag"].isin(IN_RANGE)]
        g_out = sub[sub["tag"] == "extrap"]
        ins.append(100 * g_in["correct"].sum() / g_in["n"].sum())
        outs.append(100 * g_out["correct"].sum() / g_out["n"].sum())
        if "rel_rotation" in sub.columns and sub["n_rel"].sum() > 0:
            rel_out.append(g_out["rel_rotation"].sum() / g_out["n_rel"].sum())
    out = {"in": mean_std(ins), "out": mean_std(outs)}
    if rel_out:
        out["rel_out"] = mean_std(rel_out)
    return out


def summarize_annealed(run: str, file: str = "eval_test.csv", col: str = "correct") -> dict[str, tuple[float, float]]:
    """A run of the annealed model or of one of its CNNs: accuracy inside and outside the training ranges (`in`, `out`,
    per cent; `col` = first_look reads the model without its descent) and, for the model, the rotation left after the
    descent outside the ranges (`deg_out`, degrees). Each as (mean, spread) over the seeds."""
    ins, outs, deg_out = [], [], []
    for df in seed_records(run, file):
        g_in = df[df["inside"] == True]
        g_out = df[df["inside"] == False]
        ins.append(100 * g_in[col].sum() / g_in["n"].sum())
        outs.append(100 * g_out[col].sum() / g_out["n"].sum())
        if "left_deg" in df.columns and df["left_deg"].notna().any():
            deg_out.append(float(g_out["left_deg"].mean()))
    res = {"in": mean_std(ins), "out": mean_std(outs)}
    if deg_out:
        res["deg_out"] = mean_std(deg_out)
    return res


# --- measurements on the image runs (analysis/measure/image_runs.py) ---

def plain(run: str) -> pd.DataFrame:
    """The linear model's descent on the energy itself, without the smoothing levels."""
    files = paths.measurements("image_runs/plain_descent", f"{run}_s*_blur0.csv", SEEDS)
    return descent(pd.concat([pd.read_csv(p) for p in files], ignore_index=True))


def search(pick: str = "search") -> pd.DataFrame:
    """The linear model's CNN given a search over rotations of the test view (the only `pick` the measurement holds)."""
    files = paths.measurements("image_runs/cnn_search", "cnn_linear_views_s*.csv", SEEDS)
    found = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    return found[found.pick == pick].assign(readout="direct")


def summarize_cnn_exemplars(run: str) -> dict[str, tuple[float, float]]:
    """The linear model's CNN read from the nearest of its 1,000 upright exemplars: accuracy inside and outside."""
    ins, outs = [], []
    for f in paths.measurements("image_runs/cnn_exemplars", f"{run}_s[0-9].csv", SEEDS):
        sub = pd.read_csv(f)
        sub = sub[sub["readout"] == "exemplars"]
        g_in, g_out = sub[sub["tag"].isin(IN_RANGE)], sub[sub["tag"] == "extrap"]
        ins.append(100 * g_in["correct"].sum() / g_in["n"].sum())
        outs.append(100 * g_out["correct"].sum() / g_out["n"].sum())
    return {"in": mean_std(ins), "out": mean_std(outs)}


def landscapes() -> dict:
    """The landscape measurements of the three seeds as one: a run that counts rotations the other way round is
    mirrored first, so that the answer of every run lies at minus the rotation of the views.

    `views` [levels, V, T] are the energies of single views and `shown` their index among all views. `example` is
    the one drawn: of the single views whose energy is lowest within 5° of the answer and whose smoothed descent
    ends there, the one whose plain descent stops nearest to the median of all views.
    """
    wrap = lambda a: (a + 180) % 360 - 180
    views, images, ends, plain_end, lowest, shown, n = [], [], [], [], [], [], 0
    for f in paths.measurements("image_runs/landscape", "linear_less_supervised_s*.npz", SEEDS):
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


# --- runs on 3D objects (volumetric model, its CNNs, CLIP, Claude) ---

def sim3d_seeds(run: str) -> list[Path]:
    """Seed folders of a run on the 3D test: among the cluster's runs, or for the Claude runs in their own folder."""
    home = paths.RECORDS / ("rot3d/sim3d" if run.startswith("vlm_") else "cluster/sim3d") / run
    found = sorted(home.glob("seed*"))
    if not found:
        raise FileNotFoundError(f"no records of {run} under {home}: {COLLECT}")
    return found


def final_unseen(seed_dir: Path) -> pd.DataFrame:
    """Records of a 3D run on the held-out objects at the end of its training, with the weights it reports (`final`)."""
    path = seed_dir / "eval_val.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: {COLLECT}")
    df = pd.read_csv(path)
    sub = df[(df["step"] == df["step"].max()) & (df["objects"] == "unseen") & (df["weights"] == "final")].copy()
    if sub.empty:
        raise ValueError(f"{path} holds no record of the final weights on unseen objects at its last step")
    return sub


def load_sim3d_sweeps(run: str, col: str = "accuracy") -> pd.DataFrame:
    """Every test condition of every seed of a 3D run, with `col` in per cent as `val_pct`."""
    frames = []
    for p in sim3d_seeds(run):
        sub = final_unseen(p)
        sub["val_pct"] = 100.0 * sub[col]
        sub["seed"] = int(p.name.removeprefix("seed"))
        frames.append(sub)
    return pd.concat(frames, ignore_index=True)


def summarize_sim3d_config(run: str) -> dict:
    """A run on the 3D test, each entry as (mean, spread) over its `n_seeds` seeds, weighted by the views per condition.
    Per cent: accuracy inside and beyond the labelled range (`in`, `out`), on tilt alone and on tilt, zoom and shift
    together (`tilt`, `joint`), without the descent (`first_in`, `first`), given the pose (`exact_in`, `exact`); share
    of views beyond the range whose tilt, and whose whole pose, the descent undoes (`close_tilt`, `close`).
    `left_deg`: tilt left after the descent, degrees."""
    wmean = lambda g, c: float((g[c] * g["n"]).sum() / g["n"].sum() * 100) if c in g and g[c].notna().any() else np.nan
    wraw = lambda g, c: float((g[c] * g["n"]).sum() / g["n"].sum()) if c in g and g[c].notna().any() else np.nan
    rows = []
    for p in sim3d_seeds(run):
        sub = final_unseen(p)
        in_g = sub[sub["inside"] == True]
        out_g = sub[sub["inside"] == False]
        rows.append({
            "in": wmean(in_g, "accuracy"), "out": wmean(out_g, "accuracy"),
            "first": wmean(out_g, "first_look"), "exact": wmean(out_g, "exact"),
            "first_in": wmean(in_g, "first_look"), "exact_in": wmean(in_g, "exact"),
            "close": wmean(out_g, "close"), "close_tilt": wmean(out_g, "close_tilt"),
            "left_deg": wraw(out_g, "left_deg"),
            "tilt": wmean(out_g[out_g["op"] == "tilt"], "accuracy"),
            "joint": wmean(out_g[out_g["op"] == "joint_ood"], "accuracy"),
        })
    df_r = pd.DataFrame(rows)
    res = {"n_seeds": len(df_r)}
    for col in df_r.columns:
        vals = df_r[col].dropna().values
        res[col] = mean_std(vals) if len(vals) else (np.nan, np.nan)
    return res


def inside_cost() -> list[dict]:
    """Accuracy inside the training range of the CNN trained on every pose and of the EBM, each against the CNN trained on
    the same views: per comparison the three accuracies, the two differences and their spread over the seeds."""
    def ins(run: str, file: str = "eval_test.csv") -> tuple[float, float]:
        return summarize_annealed(run, file)["in"]
    rows = []
    sets = [("MNIST", "cnn_annealed_views", "cnn_annealed_views_every_pose", "annealed_supervised"),
            ("Fashion", "cnn_annealed_views_fashion", "cnn_annealed_views_every_pose_fashion", "annealed_supervised_fashion"),
            ("KMNIST", "cnn_annealed_views_kmnist", "cnn_annealed_views_every_pose_kmnist", "annealed_supervised_kmnist"),
            ("CIFAR", "cnn_annealed_views_resnet_cifar", "cnn_annealed_views_every_pose_resnet_cifar", "annealed_supervised_resnet_cifar")]
    sets += [(f"STL {px}", f"cnn_annealed_views_resnet{px}_stl10", f"cnn_annealed_views_every_pose_resnet{px}_stl10",
              f"annealed_supervised_resnet{px}_stl10") for px in (32, 64, 96)]
    for name, same, every, ebm in sets:
        rows.append({"name": name, "same": ins(same), "every": ins(every), "ebm": ins(ebm, FOUR_STARTS)})
    rows.append({"name": "3D", "same": summarize_sim3d_config("sim3d_cnn_usual_128")["in"],
                 "every": summarize_sim3d_config("sim3d_cnn_every_pose_128")["in"],
                 "ebm": summarize_sim3d_config("sim3d_vol_extrap_128_long")["in"]})
    for r in rows:
        for k in ("every", "ebm"):
            r[f"d_{k}"] = r[k][0] - r["same"][0]
            r[f"s_{k}"] = float(np.hypot(r[k][1], r["same"][1]))
    return rows
