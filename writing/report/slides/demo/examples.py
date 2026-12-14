"""The examples of the second slide: two in 2D (a test digit of MNIST, a test photograph of STL-10) and one in 3D
(a held-out object of ModelNet10), each at seven poses: three inside the poses the networks were trained on and
four they never saw. Run by build.sh when the files are missing:

    demo/python.sh demo/examples.py        # writes figures/examples/*.png and reads.json

Every pose is a rotation (in 3D: a tilt), a zoom and a shift together. The trained spans, from the runs' configs:
2D within ±60°, zoom between 1/1.3 and 1.3, shift up to 3 of 32 pixels (9 of 96 for the photograph); 3D labels up
to 30° of tilt, the same zoom and shift. The poses beyond leave the spans in all three.

Beyond the spans the poses are picked to be hard for a person too: tiny or cut off by the edge of the view, upside
down, seen from below. They stay inside what the report tests (2D: zoom 0.55 to 1.5, shift up to twice its span;
3D: zoom 0.6 to 1.45, shift up to 5), and were chosen among poses of this kind that the descent reads right while
the feed-forward network does not; the descent does not read every such pose right (the rates are the report's).

reads.json keeps what both networks read on every view, at the size they are given (32, 96 and 128 pixels); the
pictures are the same views drawn finer. The slide shows the pictures and takes its layout from reads.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

import live
import live3d
from live3d import views_

OUT = Path(__file__).resolve().parents[1] / "figures" / "examples"
TRAINED = 3
# 2D: the energy model, its feed-forward baseline, the class, which test image of it, and the poses:
#     rotation (degrees), zoom, shift (pixels of the run's canvas)
FLAT = {
    "digit": ("annealed_supervised", "cnn_annealed_views", 4, 1,
              [(-35, 1.2, (2, -2)), (20, 0.85, (-3, 1)), (55, 1.25, (2, 3)),
               (150, 0.55, (-6, -6)), (-135, 1.5, (-6, 5)), (-105, 1.5, (6, 6)), (-170, 1.5, (5, 6))]),
    # The photograph (STL-10 at 96 pixels, class 8: ship, its fifth test image, which fills its frame (some STL-10 files carry dark bars along an edge, which would turn with the photograph and give the rotation away)) is cut to the disc before it is turned, zoomed and
    # shifted (crop=True below, energen's `data.crop: disc`). The two runs were trained without that cut: they warped
    # the square photograph, so a view zoomed out or shifted showed the straight edge of the square, and its slant
    # the rotation. Cut first, such a view shows a smaller or a moved disc and no edge. What the runs read on these
    # views is in reads.json.
    "photo": ("annealed_supervised_resnet96_stl10", "cnn_annealed_views_resnet96_stl10", 8, 4,
              [(-35, 1.2, (6, -6)), (20, 0.85, (-9, 3)), (55, 1.25, (6, 9)),
               (150, 0.55, (-18, -18)), (120, 0.6, (12, 15)), (-120, 1.45, (14, 14)), (180, 1.45, (-14, 14))]),
}
STL10 = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
# 3D: the class, which held-out object of it, and the poses:
#     tilt (degrees), zoom, shift (pixels of a 32-pixel view), the side the top leans to (degrees)
SOLID = {
    "monitor": ("monitor", 0,
                [(10, 1.2, (2, -1), 60), (20, 0.8, (-3, 2), 60), (30, 1.25, (2, 3), 60),
                 (165, 1.45, (0, -5), 120), (90, 1.45, (5, -5), 0), (135, 1.45, (5, -5), 150), (150, 0.6, (-5, -5), 200)]),
}
FINE = 384                # pixels of the 3D pictures


def save(image: torch.Tensor, name: str, invert: bool = False) -> None:
    """A picture [C, S, S] or [S, S] in [0, 1]; `invert` for ink on white."""
    image = image.clamp(0, 1)
    image = 1 - image if invert else image
    array = (image * 255).round().byte()
    Image.fromarray(array.permute(1, 2, 0).numpy() if array.ndim == 3 and array.shape[0] == 3 else array.reshape(array.shape[-2:]).numpy()).save(OUT / name)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.png"):
        old.unlink()
    reads = {"trained": TRAINED, "rows": []}

    for key, (run, baseline, label, index, poses) in FLAT.items():
        ebm, cnn = live.load(run), live.load(baseline)
        name = (lambda c: STL10[c]) if "stl10" in run else str
        row = {"key": key, "group": "2D", "reads": []}
        for k, (turn, zoom, shift) in enumerate(poses):
            x = live.view(digit=label, rotation=turn, zoom=zoom, shift=shift, index=index, run=run, crop=key == "photo")
            picture = live._fine(x)[0][0]
            save(picture if picture.shape[0] == 3 else picture[0], f"{key}_{k}.png", invert=picture.shape[0] == 1)
            row["reads"].append({"cnn": name(cnn(x)), "ebm": name(ebm.descend(x).label), "truth": name(x.y), "pose": [turn, zoom, *shift]})
        reads["rows"].append(row)

    ebm3, cnn3 = live3d.load("sim3d_vol_extrap_128_long"), live3d.load("sim3d_cnn_usual_128")
    for key, (kind, index, poses) in SOLID.items():
        row = {"key": key, "group": "3D", "reads": []}
        for k, (tilt, zoom, shift, lean) in enumerate(poses):
            x = live3d.view(kind, tilt=tilt, zoom=zoom, shift=shift, index=index, lean=lean)
            names = live3d._objects[0].classes
            fine = x.shape.at(FINE, max(3, round(x.shape.fill * FINE / x.shape.canvas) | 1))
            picture = fine.view(torch.zeros(1, dtype=torch.long), x.T @ views_.usual(x.heading), zoom=x.zeta, shift=x.shift,
                                base_scale=ebm3.a.base_scale)
            save(picture[0, 0], f"{key}_{k}.png")
            row["reads"].append({"cnn": names[cnn3(x)], "ebm": names[ebm3.descend(x).label], "truth": x.kind, "pose": [tilt, zoom, *shift, lean]})
        reads["rows"].append(row)

    (OUT / "reads.json").write_text(json.dumps(reads, indent=1))
    for row in reads["rows"]:
        print(row["key"], [(r["cnn"], r["ebm"]) for r in row["reads"]])


if __name__ == "__main__":
    main()
