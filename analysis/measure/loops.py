"""The heading loops of fig_geometry (panels c and d): how the embedding of an upright object moves while it spins.

    uv run python -m analysis.measure.loops

Every held-out object of the 3D test stands upright and spins once about its vertical in 36 views (10 degrees apart).
Each view is encoded by the volumetric model (`sim3d_vol_extrap_128_long`, its voxel grid) and by three CNNs trained for
the same test (`sim3d_cnn_spans_128`, the CNN trained on the model's pairs, `sim3d_cnn_every_pose_128`, `sim3d_cnn_usual_128`, their latent before the head),
three seeds each. The 36 latents of an object form a closed path. It is split into the parts that go round m times per
spin (a Fourier series over the heading); each part is an ellipse in the embedding. Written to
analysis/inputs/measurements/loops.npz:

  round_<key>   [seeds, objects]  roundness: axis ratio of the ellipses (1 circle, 0 back and forth), weighted by
                                  their share of the movement
  twice_<key>   [seeds, objects]  axis ratio of the part that goes round twice
  fold_<key>    [seeds, objects]  distance between the latents of a turn to the left and of the same turn to the right,
                                  over the mean distance between two headings (smallest over the axis of the mirror)
  round_views   [objects]         the roundness of the views themselves at 32 pixels
  half_turn     [objects]         the views repeat after half a turn (under 5% of their change at odd m)
  draw_<tag>_index, draw_<tag>_<key>   the drawn objects (tag once: a sofa; twice: a table that repeats after half a
                                  turn), each the one nearest the median roundness of the volumetric model in its
                                  group: its place among the objects and its loops (two largest dimensions, seed 0) of
                                  the volumetric model and of the CNNs trained on the pairs and on every pose
  y, classes, ids                 class of every object, the class names, and the objects' indices in the dataset
                                  (ids is read by analysis.measure.cards, which draws the two objects)
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from ebm import utils
from ebm.config import Config
from ebm.rot3d.eval import test_objects
from ebm.rot3d.model import Flat, build
from ebm.rot3d.views import Shapes, usual

from .. import paths

OUT = paths.MEASUREMENTS / "loops.npz"
ROOT = paths.CLUSTER / "sim3d"
RUNS = {"ebm": "sim3d_vol_extrap_128_long", "pairs": "sim3d_cnn_spans_128", "every": "sim3d_cnn_every_pose_128", "usual": "sim3d_cnn_usual_128"}
SEEDS, H = (0, 1, 2), 36
DRAW = {"once": ("sofa", False), "twice": ("table", True)}       # class, repeats after half a turn
E = np.exp(-1j * np.outer(np.arange(H // 2 + 1), 2 * np.pi * np.arange(H) / H)) / H


def loop_stats(X) -> dict[str, np.ndarray]:
    """X [objects, H, D] -> roundness, twice-round axis ratio, mirror fold and share of the movement at odd m, each [objects]."""
    N = len(X)
    out = {k: np.zeros(N) for k in ("round", "twice", "fold")}
    odd = np.zeros(N)
    for n in range(N):
        x = np.asarray(X[n], dtype=np.float64)
        r = x - x.mean(0)
        F = E @ r                                                   # [m, D], the part that goes round m times
        P = (np.abs(F) ** 2).sum(1)
        P[1:H // 2] *= 2
        ratio = np.zeros(H // 2)
        for m in range(1, H // 2):
            s = np.linalg.svd(np.stack([F[m].real, F[m].imag]), compute_uv=False)
            ratio[m] = s[1] / max(s[0], 1e-30)
        w = P[1:H // 2]
        out["round"][n] = (w * ratio[1:]).sum() / w.sum()
        out["twice"][n] = ratio[2]
        odd[n] = P[1::2].sum() / P[1:].sum()
        G = r @ r.T
        d = np.sqrt(np.maximum(np.add.outer(np.diag(G), np.diag(G)) - 2 * G, 0))
        mirror = min(np.mean([d[(a + h) % H, (a - h) % H] for h in range(1, H // 2)]) for a in range(H))
        out["fold"][n] = mirror / d[np.triu_indices(H, 1)].mean()
    out["odd"] = odd
    return out


def pca2(x: np.ndarray) -> np.ndarray:
    r = x - x.mean(0)
    return r @ np.linalg.svd(r, full_matrices=False)[2][:2].T


def main() -> None:
    t0 = time.time()
    cfg = Config.from_yaml(ROOT / RUNS["ebm"] / "seed0" / "config.yaml")
    a, device = cfg.rot3d, utils.pick_device()
    shapes = Shapes.load(cfg, device)
    objects = test_objects(shapes, a)[1]
    N, y = len(objects), shapes.y[objects].cpu().numpy()
    classes = [c.replace("_", " ") for c in shapes.classes]

    def spin(h: int, ids: torch.Tensor) -> torch.Tensor:
        B = len(ids)
        return shapes.view(ids, usual(torch.full((B,), 2 * math.pi * h / H, device=device)), zoom=torch.zeros(B, device=device),
                           shift=torch.zeros(B, 2, device=device), base_scale=a.base_scale)

    saved: dict[str, np.ndarray] = {"y": y, "classes": np.array(classes), "ids": objects.cpu().numpy()}
    stats: dict[str, list] = {f"{q}_{k}": [] for k in RUNS for q in ("round", "twice", "fold")}
    latents0: dict[str, np.ndarray] = {}
    for seed in SEEDS:
        models = {}
        for key, run in RUNS.items():
            c = Config.from_yaml(ROOT / run / f"seed{seed}" / "config.yaml")
            m = build(len(shapes.classes), c.rot3d).to(device)
            st = torch.load(ROOT / run / f"seed{seed}" / "checkpoints" / "last.pt", map_location="cpu")
            m.load_state_dict(st["average"] if st.get("average") is not None else st["model"])
            models[key] = m.eval()
        zs: dict[str, list] = {k: [] for k in RUNS}
        pix = []
        with torch.no_grad():
            for h in range(H):
                zh: dict[str, list] = {k: [] for k in RUNS}
                for i in range(0, N, 100):
                    view = spin(h, objects[i:i + 100])
                    if seed == SEEDS[0]:
                        pix.append(torch.nn.functional.avg_pool2d(view, a.canvas // 32)[:, 0].flatten(1).cpu())
                    for key, m in models.items():
                        zh[key].append((m.encode(view)[0] if isinstance(m, Flat) else m.prepare(view)).float().cpu())
                for key in RUNS:
                    zs[key].append(torch.cat(zh[key]))
        if seed == SEEDS[0]:
            views = torch.cat(pix).reshape(H, N, -1).transpose(0, 1).numpy()
            sv = loop_stats(views)
            saved["round_views"] = sv["round"]
            saved["half_turn"] = sv["odd"] < 0.05
        for key in RUNS:
            Z = torch.stack(zs[key], 1).numpy()
            s = loop_stats(Z)
            for q in ("round", "twice", "fold"):
                stats[f"{q}_{key}"].append(s[q])
            if seed == SEEDS[0]:
                latents0[key] = Z
            print(f"seed {seed} {key:6s} roundness {np.median(s['round']):.2f}  twice (half-turn objects) {np.median(s['twice'][saved['half_turn']]):.2f}  "
                  f"fold {np.median(s['fold']):.2f}  ({time.time() - t0:.0f}s)", flush=True)
        del models, zs
    saved.update({k: np.stack(v) for k, v in stats.items()})

    # the drawn objects: typical ones, nearest the volumetric model's median roundness (seed 0) within their group
    r0 = saved["round_ebm"][0]
    for tag, (cname, half) in DRAW.items():
        idx = np.nonzero((y == classes.index(cname)) & (saved["half_turn"] == half))[0]
        i = int(idx[np.argmin(np.abs(r0[idx] - np.median(r0[idx])))])
        saved[f"draw_{tag}_index"] = np.array(i)
        for key in ("ebm", "pairs", "every"):
            saved[f"draw_{tag}_{key}"] = pca2(latents0[key][i].astype(np.float64))
        print(f"drawn ({tag}): {cname} #{i}, roundness " + ", ".join(f"{k} {saved[f'round_{k}'][0][i]:.2f}" for k in ("ebm", "pairs", "every")), flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **saved)
    print(f"wrote {OUT}: {N} objects, {len(SEEDS)} seeds, {int(saved['half_turn'].sum())} repeat after half a turn ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
