"""Pictures of three held-out objects for fig_geometry, drawn from their meshes: no model is involved.

    uv run python -m analysis.measure.cards        # after analysis.measure.loops

Writes analysis/inputs/measurements/cards.npz, each picture [480, 480, 3] uint8 on white:

  pose_<name>   one bed (object 185 of the dataset, bed_0030) in the six resting poses of the figure's panels a and b:
                upright, back_up, front_up, left_flank, right_flank, upside_down
  obj_once, obj_twice   the sofa and the table whose loops the figure draws (the objects loops.npz names), upright at
                a heading of 40 degrees

Reads data/ModelNet10 (cloud.json for the names of the objects, their .off meshes) and loops.npz. The pictures are
kept so that the build stage needs no mesh.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
from PIL import Image, ImageFilter

from ebm.rot3d.prep import read_off
from ebm.rot3d.views import tilt as tilted, usual

from .. import paths

MODELNET = paths.DATASETS / "ModelNet10"
POSED = (185, "bed_0030")                       # the object shown in the six poses: index in the dataset, name
POSES = {"upright": (0.0, 0.0), "back_up": (90.0, 0.0), "front_up": (90.0, 180.0),      # tilt and its direction, degrees
         "left_flank": (90.0, 270.0), "right_flank": (90.0, 90.0), "upside_down": (180.0, 0.0)}


def load_mesh(names: list[str], index: int) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of an object of the dataset, centred, scaled into the unit sphere, with its vertical upwards."""
    nm = names[index]
    folder = nm.rsplit("_", 1)[0]
    off = next((MODELNET / "ModelNet10" / folder).glob(f"*/{nm}.off"))
    v, f = read_off(off)
    v = v - (v.min(0) + v.max(0)) / 2
    v = v / np.linalg.norm(v, axis=1).max()
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1), f


def rot_mat(t_deg: float, l_deg: float, h_deg: float) -> np.ndarray:
    """Rotation of an object at a heading, tilted by `t_deg` towards `l_deg`, as the 3D views are drawn (ebm.rot3d.views)."""
    one = lambda d: torch.tensor([math.radians(d)], dtype=torch.float32)
    return (tilted(one(t_deg), one(l_deg)) @ usual(one(h_deg)))[0].double().numpy()


def raster(v: np.ndarray, f: np.ndarray, R: np.ndarray, size: int = 480, fine: int = 3, top_room: float = 0.0) -> np.ndarray:
    """The mesh under rotation R as a shaded picture on white, [size, size, 3] uint8: drawn `fine` times larger with a
    depth buffer, outlined, cropped to the object (with `top_room` of its extent left free above it) and reduced."""
    S = size * fine
    p = v @ R.T
    a, b, c = (p[f[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    l1 = np.array([-0.38, 0.55, 1.0])
    l1 /= np.linalg.norm(l1)
    l2 = np.array([0.45, -0.20, 0.85])
    l2 /= np.linalg.norm(l2)
    shade = np.clip(0.68 * np.abs(n @ l1) + 0.32 * np.abs(n @ l2), 0.0, 1.0)
    xy = np.stack([(p[:, 0] + 1) / 2 * S, (1 - p[:, 1]) / 2 * S], 1)
    depth = np.full((S, S), -np.inf)
    col = np.full((S, S), np.nan)
    for t, (i, j, k) in enumerate(f):
        P = xy[[i, j, k]]
        x0, y0 = np.floor(P.min(0)).astype(int)
        x1, y1 = np.ceil(P.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, S - 1), min(y1, S - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax0, ay0), (bx0, by0), (cx0, cy0) = P
        area = (bx0 - ax0) * (cy0 - ay0) - (cx0 - ax0) * (by0 - ay0)
        if abs(area) < 1e-9:
            continue
        w1 = ((X - ax0) * (cy0 - ay0) - (cx0 - ax0) * (Y - ay0)) / area
        w2 = ((bx0 - ax0) * (Y - ay0) - (X - ax0) * (by0 - ay0)) / area
        w0 = 1 - w1 - w2
        ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not ins.any():
            continue
        z = w0 * p[i, 2] + w1 * p[j, 2] + w2 * p[k, 2]
        wd, wc = depth[y0:y1 + 1, x0:x1 + 1], col[y0:y1 + 1, x0:x1 + 1]
        fr = ins & (z > wd)
        wd[fr], wc[fr] = z[fr], shade[t]
    hit = ~np.isnan(col)
    bg = np.array([255.0, 255.0, 255.0])
    lo, hi = np.array([54.0, 64.0, 80.0]), np.array([204.0, 212.0, 224.0])
    rgb = np.broadcast_to(bg, (S, S, 3)).copy()
    rgb[hit] = lo + (hi - lo) * (0.12 + 0.88 * col[hit, None])
    dil = np.asarray(Image.fromarray(hit.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
    rgb[dil & (~hit)] = np.array([96.0, 108.0, 124.0])
    rows, cols_i = np.nonzero(hit)
    span = max(rows.max() - rows.min(), cols_i.max() - cols_i.min())
    pad = int((0.11 + 0.5 * top_room) * span) + 8
    side = span + 2 * pad
    rm = (rows.min() + rows.max()) // 2 - int(0.5 * top_room * span)
    cm = (cols_i.min() + cols_i.max()) // 2
    sq = np.broadcast_to(bg, (side, side, 3)).copy()
    r0, c0 = rm - side // 2, cm - side // 2
    sr, sc = slice(max(r0, 0), min(r0 + side, S)), slice(max(c0, 0), min(c0 + side, S))
    sq[sr.start - r0:sr.stop - r0, sc.start - c0:sc.stop - c0] = rgb[sr, sc]
    return np.asarray(Image.fromarray(np.clip(sq, 0, 255).astype(np.uint8)).resize((size, size), Image.LANCZOS))


def main() -> None:
    names = json.loads((MODELNET / "cloud.json").read_text())["names"]
    assert names[POSED[0]] == POSED[1], f"object {POSED[0]} of {MODELNET} is {names[POSED[0]]}, not {POSED[1]}"
    lp = np.load(paths.measurement("loops.npz"))
    cards: dict[str, np.ndarray] = {}
    v_bed, f_bed = load_mesh(names, POSED[0])
    for k, (td, ld) in POSES.items():
        cards[f"pose_{k}"] = raster(v_bed, f_bed, rot_mat(td, ld, 22.0))
    for tag in ("once", "twice"):
        v_o, f_o = load_mesh(names, int(lp["ids"][int(lp[f"draw_{tag}_index"])]))
        cards[f"obj_{tag}"] = raster(v_o, f_o, rot_mat(0.0, 0.0, 40.0), top_room=0.22)
    path = paths.MEASUREMENTS / "cards.npz"
    np.savez_compressed(path, **cards)
    print(f"wrote {path}: {', '.join(cards)}")


if __name__ == "__main__":
    main()
