"""The ring diagram of the geometry slide: where the descents end, unrolled around the upright pole, with the chair of
the report drawn sharp in the poses where they rest.

The diagram is the report's (analysis/build/fig_geometry.py, panel b: the same disc, bands and ends, from
analysis/inputs/measurements/geometry.npz), at the slide's size, without its title, its paths and the labels of its pictures. Its chair pictures were the 128-pixel
views of the cloud of points the models see; here the same chair (ModelNet10 chair_0601, object 1371, found by
matching those pictures) is drawn from its mesh at a few hundred pixels, in the same six turns: heading 20 degrees,
then tilted by 90 degrees towards the viewer, away from it, to either side, and by 180 degrees.

    demo/python.sh demo/ring.py        # figures/geom_ring.png, figures/chair/<pose>.png (sync-figures.sh calls it)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
ENERGEN = Path(os.environ.get("ENERGEN_DIR", HERE.parents[3])).resolve()
CHAIR = 1371                                         # among the objects of cloud.json: chair_0601
HEADING = 20.0
POSES = {                                            # tilt and the way the top leans (views.lean), degrees
    "upright": (0, 0), "back_up": (90, 0), "front_up": (90, 180),
    "left_flank": (90, 270), "right_flank": (90, 90), "upside_down": (180, 0),
}
PIXELS = 520                                         # a chair picture, before it is cut to the chair
UP, SIDE, DOWN, WITHOUT = "#2a78d6", "#eb6834", "#1b9e77", "#c8443c"
INK, GREY = "#1a1a1a", "#6c757d"
ZONE, FRAME = "#eceff2", "#9aa4b2"
BLUE = "#1f6fd0"                                     # energy descent, as on the slide (theme.typ)                   # the zones of the disc, the pictures and their pointers
LIGHT, DARK = np.array([242, 244, 247]), np.array([96, 102, 114])    # the model, lit, on black
SIZE_PT = (300, 282)                                 # the panel on the slide


def turn(tilt: float, lean: float) -> np.ndarray:
    """The rotation of views.py: tilt(tilt, lean) @ usual(HEADING), as numbers."""
    import torch
    from ebm.rot3d.views import tilt as tilted, usual
    one = lambda deg: torch.tensor([math.radians(deg)], dtype=torch.float32)
    return (tilted(one(tilt), one(lean)) @ usual(one(HEADING)))[0].double().numpy()


def mesh(index: int = CHAIR) -> tuple[np.ndarray, np.ndarray]:
    """An object's corners in the frame of the clouds (centred, radius 1, y up) and its triangles (index: among the
    objects of cloud.json)."""
    from ebm.rot3d.prep import read_off
    names = json.loads((ENERGEN / "data/ModelNet10/cloud.json").read_text())["names"]
    name = names[index]
    folder = name.rsplit("_", 1)[0]
    path = next((ENERGEN / "data/ModelNet10/ModelNet10" / folder).glob(f"*/{name}.off"))
    v, f = read_off(path)
    v = v - (v.min(0) + v.max(0)) / 2
    v = v / np.linalg.norm(v, axis=1).max()
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1), f


def render(v: np.ndarray, f: np.ndarray, R: np.ndarray, size: int = PIXELS, fine: int = 3, crop: bool = True) -> Image.Image:
    """The mesh turned by R, seen along -z (x right, y up), each triangle shaded by how it faces the light,
    the nearest triangle of a pixel in front; drawn `fine` times larger, then reduced. A light model on black, as the
    clouds the models see; cut to the object, or (crop=False) the whole of [-1, 1] at one scale for every turn."""
    S = size * fine
    p = v @ R.T
    a, b, c = (p[f[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.35, 0.5, 1.0])
    light /= np.linalg.norm(light)
    shade = 0.18 + 0.82 * np.abs(n @ light)
    xy = np.stack([(p[:, 0] + 1) / 2 * S, (1 - p[:, 1]) / 2 * S], 1)
    depth = np.full((S, S), -np.inf)
    colour = np.full((S, S), np.nan)
    for t, (i, j, k) in enumerate(f):
        P = xy[[i, j, k]]
        x0, y0 = np.floor(P.min(0)).astype(int)
        x1, y1 = np.ceil(P.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, S - 1), min(y1, S - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax, ay), (bx, by), (cx, cy) = P
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-9:
            continue
        w1 = ((X - ax) * (cy - ay) - (cx - ax) * (Y - ay)) / area
        w2 = ((bx - ax) * (Y - ay) - (X - ax) * (by - ay)) / area
        w0 = 1 - w1 - w2
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * p[i, 2] + w1 * p[j, 2] + w2 * p[k, 2]
        win_d, win_c = depth[y0:y1 + 1, x0:x1 + 1], colour[y0:y1 + 1, x0:x1 + 1]
        front = inside & (z > win_d)
        win_d[front], win_c[front] = z[front], shade[t]
    rgb = np.zeros((S, S, 3))
    hit = ~np.isnan(colour)
    rgb[hit] = DARK + (LIGHT - DARK) * colour[hit, None]
    if not crop:
        return Image.fromarray(rgb.astype(np.uint8)).resize((size, size), Image.LANCZOS)
    rows, cols = np.nonzero(hit)
    pad = int(0.06 * S)
    side = max(rows.max() - rows.min(), cols.max() - cols.min()) + 2 * pad
    rm, cm = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
    square = np.zeros((side, side, 3))
    r0, c0 = rm - side // 2, cm - side // 2
    sr, sc = slice(max(r0, 0), min(r0 + side, S)), slice(max(c0, 0), min(c0 + side, S))
    square[sr.start - r0:sr.stop - r0, sc.start - c0:sc.stop - c0] = rgb[sr, sc]
    return Image.fromarray(square.astype(np.uint8)).resize((size, size), Image.LANCZOS)


def panel(chairs: dict[str, Image.Image]) -> None:
    gm = np.load(ENERGEN / "analysis/inputs/measurements/geometry.npz")
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"]})
    fig = plt.figure(figsize=(SIZE_PT[0] / 72, SIZE_PT[1] / 72))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.50, 1.50)
    ax.set_ylim(-1.46, 1.46)
    R = 0.92
    rad = lambda deg: R * np.sin(np.deg2rad(deg) / 2.0)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.add_patch(Circle((0, 0), R, facecolor="white", edgecolor="#b8c1cc", lw=1.0, zorder=1))
    ring = lambda r_out, r_in: (np.concatenate([r_out * np.cos(th), r_in * np.cos(th[::-1])]),
                                np.concatenate([r_out * np.sin(th), r_in * np.sin(th[::-1])]))
    # the zones in one light grey, no colour (the dots carry the colour)
    ax.fill(*ring(rad(105), rad(75)), color=ZONE, lw=0, zorder=2)     # a narrow band about the equator
    ax.fill(*ring(R, rad(150)), color=ZONE, lw=0, zorder=2)
    ax.add_patch(Circle((0, 0), rad(16), facecolor=ZONE, lw=0, zorder=2))
    ax.add_patch(Circle((0, 0), rad(90), facecolor="none", edgecolor="#9aa4b2", ls=(0, (2, 2)), lw=0.8, zorder=3))
    left, around, hit = gm["sph_rank_left_deg"], gm["sph_rank_around_deg"], gm["sph_rank_hit"]
    px, py = rad(left) * np.sin(np.deg2rad(around)), -rad(left) * np.cos(np.deg2rad(around))
    # Every end is the energy descent's, in its blue (the slide's bars): filled where the object was then classified
    # correctly, hollow where it was not (the slide's legend, and the sphere beside it). Drawn in a random order, so
    # that where they pile up neither kind is always on top.
    ok = hit == 1
    for i in np.random.default_rng(0).permutation(len(px)):
        if ok[i]:
            ax.scatter(px[i], py[i], s=18, facecolor=BLUE, lw=0, zorder=6)
        else:
            ax.scatter(px[i], py[i], s=18, facecolor="white", edgecolor=BLUE, lw=1.1, zorder=6)
    hw, r90 = 0.19, rad(90)
    places = [  # pose, centre of the picture, the point of the disc it belongs to, colour
        ("upright", (-1.12, 1.12), (0.0, 0.0), FRAME),
        ("back_up", (0.0, 1.24), (0.0, r90), FRAME),
        ("front_up", (0.0, -1.24), (0.0, -r90), FRAME),
        ("left_flank", (-1.28, 0.0), (-r90, 0.0), FRAME),
        ("right_flank", (1.28, 0.0), (r90, 0.0), FRAME),
        ("upside_down", (1.12, -1.12), (R * 0.707, -R * 0.707), FRAME),
    ]
    for key, (cx, cy), target, col in places:
        ax.plot([cx, target[0]], [cy, target[1]], color=col, lw=0.8, alpha=0.75, zorder=8)
        ax.scatter([target[0]], [target[1]], s=12, facecolor=col, edgecolor="white", lw=0.5, zorder=9)
        ax.imshow(np.asarray(chairs[key]), extent=[cx - hw, cx + hw, cy - hw, cy + hw], zorder=10, interpolation="lanczos")
    fig.savefig(OUT / "geom_ring.png", dpi=600)
    plt.close(fig)
    print("wrote figures/geom_ring.png")


def main() -> None:
    os.chdir(ENERGEN)
    v, f = mesh()
    (OUT / "chair").mkdir(parents=True, exist_ok=True)
    chairs = {}
    for key, (t, lean) in POSES.items():
        chairs[key] = render(v, f, turn(t, lean))
        chairs[key].save(OUT / "chair" / f"{key}.png")
    print(f"wrote figures/chair/ ({len(chairs)} poses)")
    panel(chairs)


if __name__ == "__main__":
    main()
