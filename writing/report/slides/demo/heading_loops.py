"""The heading loops of slide 10: a round table, a chair and a bed, each standing upright and spun once about
its vertical (36 views, 10 degrees apart), in the 3D latent model and in two CNNs.

    demo/python.sh demo/heading_loops.py        (called by build.sh when figures/heading_loops is missing)

Reads the latents collected for the review page (energen/experiments/heading_loops: collect_heading.py on
rot3d_latent_distill_rank_128_long, rot3d_cnn_pairs_128_long and rot3d_cnn_every_pose_128_long, seed 0) and writes
figures/heading_loops/:

    views/<object>_<h>.png          the object at heading h (h = 0..35, 10 degrees apart), from its mesh, 256 pixels
    loops/<model>_<object>_<h>.png  its loop at heading h: the whole loop faint, the part up to h in colour, h marked
    loops/<model>_<object>.png      the whole loop in colour, heading 0 marked (the still slide of the PDF)
    reads.json                      what each loop does (the slide's ticks and numbers), the colours of the headings

A loop is drawn in its own two main directions, at one scale for the three loops of a model, so that sizes compare
down a column. Points are coloured by heading round the colour wheel: a loop that winds twice passes every colour twice.
"""
from __future__ import annotations

import colorsys
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures" / "heading_loops"
ENERGEN = Path(os.environ.get("ENERGEN_DIR", HERE.parents[1] / "energen")).resolve()
DATA = ENERGEN / "experiments" / "heading_loops"
os.chdir(ENERGEN)

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

OBJECTS = {"table": 721, "chair": 495, "bed": 553}           # indices among the 798 held-out objects
EXPECT = {"table": 0, "chair": 1, "bed": 2}                  # turns per spin by the look of the object
MODELS = {"ebm": "latent", "pairs": "cnn_pairs", "oracle": "cnn_every_pose"}
H = 36
SIDE = 345                                                   # pixels of a loop tile (112 pt at the deck's 222 ppi)
FINE = 3                                                     # drawn this many times larger, then reduced
GHOST, AXIS, INK = (214, 219, 225), (232, 234, 237), (26, 26, 26)


def colour(h: float) -> tuple[int, int, int]:
    """The colour of heading h (0 to 1 of a turn): the colour wheel, a little darker than pure hues."""
    return tuple(round(255 * c) for c in colorsys.hsv_to_rgb(h % 1.0, 0.78, 0.86))


def measure(z: np.ndarray):
    """Loop size over the spread of the 798 centres, and the share of each loop's spread at each frequency."""
    c = z.mean(1)
    between = np.sqrt(((c - c.mean(0)) ** 2).sum(1).mean())
    r = z - c[:, None]
    var = (r ** 2).sum((1, 2)) / H
    th = 2 * np.pi * np.arange(H) / H
    F = np.einsum("nhd,mh->nmd", r, np.exp(-1j * np.outer(np.arange(H // 2 + 1), th))) / H
    P = (np.abs(F) ** 2).sum(2)
    P[:, 1:H // 2] *= 2
    return np.sqrt(var) / between, P / var[:, None], between


def tile(q: np.ndarray, reach: float, upto: int | None) -> Image.Image:
    """A loop [H, 2]. upto = None: the whole loop in colour, heading 0 marked. Else the whole loop faint, headings
    0..upto in colour, upto marked."""
    s = SIDE * FINE
    img = Image.new("RGBA", (s, s), (255, 255, 255, 0))
    g = ImageDraw.Draw(img)
    g.line([(0.04 * s, s / 2), (0.96 * s, s / 2)], fill=AXIS, width=FINE)
    g.line([(s / 2, 0.04 * s), (s / 2, 0.96 * s)], fill=AXIS, width=FINE)
    k = 0.42 * s / max(reach, 1e-12)
    p = [(s / 2 + k * a, s / 2 - k * b) for a, b in q]
    last = H if upto is None else upto
    if upto is not None:
        g.line(p + [p[0]], fill=GHOST, width=2 * FINE, joint="curve")
    for i in range(last):
        g.line([p[i], p[(i + 1) % H]], fill=colour((i + 0.5) / H), width=3 * FINE)
    for i in range(min(last + 1, H)):
        r = 2.4 * FINE
        g.ellipse([p[i][0] - r, p[i][1] - r, p[i][0] + r, p[i][1] + r], fill=colour(i / H))
    m = 0 if upto is None else upto
    r = 7 * FINE
    g.ellipse([p[m][0] - r, p[m][1] - r, p[m][0] + r, p[m][1] + r], fill=colour(m / H), outline=INK, width=2 * FINE)
    return img.resize((SIDE, SIDE), Image.LANCZOS)


def views() -> None:
    """Each object at every heading, drawn from its mesh (as the chairs of the geometry slide, demo/ring.py): a light
    model on black, at one scale for every heading, 256 pixels. The same turn as the views the models see
    (views.usual), and the same framing."""
    import sys
    import torch
    from ebm.rot3d.views import usual
    sys.path.insert(0, str(HERE))
    import ring
    ids = np.load(DATA / "latent.npz")["ids"]
    for key, o in OBJECTS.items():
        v, f = ring.mesh(int(ids[o]))
        for h in range(H):
            R = usual(torch.tensor([2 * math.pi * h / H], dtype=torch.float32))[0].double().numpy()
            ring.render(v, f, R, size=256, fine=3, crop=False).save(OUT / "views" / f"{key}_{h}.png")


def main() -> None:
    for sub in ("views", "loops"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    reads = {"frames": H, "colours": ["#%02x%02x%02x" % colour(h / H) for h in range(H)], "loops": {}}
    for name, file in MODELS.items():
        z = np.load(DATA / f"{file}.npz")["z"].astype(float)
        size, share, between = measure(z)
        median = float(np.median(size))
        loops = []
        for key, o in OBJECTS.items():
            r = z[o] - z[o].mean(0)
            _, _, V = np.linalg.svd(r, full_matrices=False)
            q = r @ V[:2].T / between
            if q[0, 0] < 0:
                q[:, 0] *= -1
            loops.append(q)
            read = 0 if size[o] < 0.1 * median else [1, 2, 3][int(np.argmax([share[o, 1], share[o, 2], share[o, 3:].sum()]))]
            reads["loops"][f"{name}_{key}"] = {"read": read, "right": read == EXPECT[key], "relative": round(float(size[o] / median), 4),
                                              "one": round(float(share[o, 1]), 4), "two": round(float(share[o, 2]), 4)}
        reach = max(float(np.abs(q).max()) for q in loops)
        for key, q in zip(OBJECTS, loops):
            tile(q, reach, None).save(OUT / "loops" / f"{name}_{key}.png")
            for h in range(H):
                tile(q, reach, h).save(OUT / "loops" / f"{name}_{key}_{h}.png")
        print(name, {k: v for k, v in reads["loops"].items() if k.startswith(name)})
    views()
    (OUT / "reads.json").write_text(json.dumps(reads, indent=1))
    print("wrote figures/heading_loops/")


if __name__ == "__main__":
    import sys
    views() if sys.argv[1:] == ["views"] else main()      # `views`: only the pictures of the objects
