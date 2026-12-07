"""The un-turning strips of the title, mental-rotation and conclusion slides, in two rows.

The report's Figure on mental rotation ends with two decoded paths (panels e and f): what the
model's decoder draws of its latent while the descent turns it upright, a digit (linear model)
and a monitor (volumetric model). Those pictures are the decoder's, 32 pixels wide and soft.
This script keeps them and adds, under each, the thing itself at the same pose:

    row 1   the decoded frames, exactly those of the report (results/psychophysics/measurements.npz)
    row 2   the digit itself turned to the same angle; the monitor itself rendered at the same pose

The measurements keep the decoded frames and how far each still is from upright, not the pose.
For the digit the angle is the pose. For the monitor the pose is recovered: the object is found
among the held-out monitors by its upright picture, the checkpoint by its decoding of the input
(sim3d_vol_extrap_128, seed 0, to rounding), and each frame's rotation by fitting that decoder
to the frame. The fit is exact (error of rounding) and its tilt agrees with the saved one; both
are checked below. The recovered poses are kept in figures/unturning/poses.json.

    demo/python.sh demo/unturning.py          # writes figures/unturning/*.png and strips.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import live3d
from live3d import DEG, ENERGEN, TOP, views_

OUT = Path(__file__).resolve().parent.parent / "figures" / "unturning"
RUN, KIND, PATH = "sim3d_vol_extrap_128", "monitor", "dec3d_alt1"     # the path panel f of the report shows
FINE = 256                                                            # pixels of the pictures of row 2


def save(name: str, picture: np.ndarray, size: int = FINE) -> None:
    """A picture in [0, 1], 1 where the ink is, as the report draws it: dark on white."""
    shade = np.clip(picture, 0.0, 1.0) / max(0.65, float(picture.max()))
    image = Image.fromarray(np.uint8(255 * (1 - np.clip(shade, 0, 1))))
    if image.size[0] != size:
        image = image.resize((size, size), Image.BICUBIC)
    image.save(OUT / f"{name}.png")


# --- the digit -------------------------------------------------------------------------

def digit(d) -> list[str]:
    upright, given = d["dec2d_upright_gt"], d["dec2d_input"]
    large = Image.fromarray(np.float32(upright), mode="F").resize((FINE, FINE), Image.BICUBIC)
    turned = lambda angle: np.asarray(large.rotate(angle, Image.BICUBIC), dtype=np.float32)
    small = lambda picture: np.asarray(Image.fromarray(picture, mode="F").resize((32, 32), Image.BOX))
    # which way round the view was turned: the way that gives the view
    sign = min((1, -1), key=lambda s: float(((small(turned(s * 150.0)) - given) ** 2).mean()))
    left = 150.0 + d["dec2d_degs"]                       # degrees still to turn at each frame
    save("digit_input", turned(sign * 150.0))
    save("digit_upright", np.asarray(large, dtype=np.float32))
    for k, angle in enumerate(left):
        save(f"digit_decoded_{k}", d["dec2d_frames"][k])
        save(f"digit_actual_{k}", turned(sign * float(angle)))
        # the decoded frame is a picture of the digit at this angle and not of its mirror turn
        here, there = (float(((small(turned(s * float(angle))) - d["dec2d_frames"][k]) ** 2).mean()) for s in (sign, -sign))
        assert here <= there + 1e-4, f"digit frame {k}: the decoded picture is nearer the opposite turn"
    return [f"{abs(a):.0f}°" for a in left]


# --- the monitor -----------------------------------------------------------------------

def _render(shape, R: torch.Tensor, scale: float) -> torch.Tensor:
    n = len(R)
    return shape.view(torch.zeros(n, dtype=torch.long), R, zoom=torch.zeros(n), shift=torch.zeros(n, 2), base_scale=scale)[:, 0]


def _random_rotations(n: int) -> torch.Tensor:
    q = torch.randn(n, 4, generator=torch.Generator().manual_seed(0))
    a, b, c, d = (q / q.norm(dim=1, keepdim=True)).T
    return torch.stack([1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c),
                        2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b),
                        2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)], 1).reshape(n, 3, 3)


def recover(d, model) -> dict:
    """Which object, at which pose, and the rotation of every decoded frame."""
    a, net = model.a, model.net
    given, upright = torch.from_numpy(d[f"{PATH}_input"]), torch.from_numpy(d[f"{PATH}_upright_gt"])
    frames = torch.from_numpy(d[f"{PATH}_frames"])
    objects = live3d._objects[0]
    grid = lambda low, high, step: torch.arange(low, high + 1e-4, step)

    # the object and its heading: the upright picture
    best = (9.0, 0, 0.0)
    for index in range(sum(objects.labels[i] == objects.classes.index(KIND) for i in objects.unseen)):
        _, shape = objects.one(KIND, index, 8192)
        heads = grid(0, 350, 10)
        err = ((_render(shape, views_.usual(heads * DEG), a.base_scale) - upright) ** 2).mean((1, 2))
        if err.min() < best[0]:
            best = (err.min().item(), index, heads[err.argmin()].item())
    _, index, head = best
    _, shape = objects.one(KIND, index, a.points)

    # the view: tilt, the side it leans to, heading
    pose = (9.0, 120.0, 0.0, head)
    for span, step, tilts in ((180.0, 10.0, [120.0]), (10.0, 1.0, [120.0]), (0.6, 0.1, None)):
        _, t0, l0, h0 = pose
        for tilt in (tilts or grid(t0 - span, t0 + span, step).tolist()):
            for lean in grid(l0 - span, l0 + span, step).tolist():
                heads = grid(h0 - min(span, 10.0), h0 + min(span, 10.0), min(step, 1.0) if span > 1 else step)
                T = views_.tilt(torch.full((len(heads),), tilt * DEG), torch.full((len(heads),), lean * DEG))
                err = ((_render(shape, T @ views_.usual(heads * DEG), a.base_scale) - given) ** 2).mean((1, 2))
                if err.min() < pose[0]:
                    pose = (err.min().item(), tilt, lean, heads[err.argmin()].item())
    _, tilt, lean, head = pose
    T = views_.tilt(torch.tensor([tilt * DEG]), torch.tensor([lean * DEG]))

    # the rotation of every frame: the one whose decoding is the frame
    for p in net.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        z = net.prepare(given[None, None])
    assert ((net.decode(z)[0, 0] - frames[0]) ** 2).mean() < 1e-9, f"{RUN} did not draw the first frame"

    def decoded(R):
        none = torch.zeros(len(R))
        return net.decode(net.warp_vol(z.repeat(len(R), 1), R, none, none[:, None].repeat(1, 3)))[:, 0]

    tries = torch.cat([torch.eye(3)[None], _random_rotations(6000)])
    with torch.no_grad():
        pictures = torch.cat([decoded(part) for part in tries.split(500)])
    rotations = []
    for k in range(len(frames)):
        start = tries[((pictures - frames[k]) ** 2).mean((1, 2)).argsort()[:8]]
        w = torch.zeros(len(start), 3, requires_grad=True)
        opt = torch.optim.Adam([w], lr=0.02)
        for step in range(700):
            if step == 400:
                opt.param_groups[0]["lr"] = 0.004
            loss = ((decoded(views_.rot(w) @ start) - frames[k]) ** 2).mean((1, 2))
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        with torch.no_grad():
            R = views_.rot(w) @ start
            loss = ((decoded(R) - frames[k]) ** 2).mean((1, 2))
        R, miss = R[loss.argmin()], loss.min().item()
        left = torch.rad2deg(torch.acos(((R @ T[0] @ TOP) * TOP).sum().clamp(-1, 1))).item()
        saved = float(d[f"{PATH}_rem_tilts"][k])
        assert miss < 1e-9 and abs(left - saved) < 0.5, f"frame {k}: fit {miss:.1e}, tilt {left:.1f} against {saved:.1f}"
        rotations.append(R.tolist())
    return {"run": RUN, "kind": KIND, "index": index, "tilt": tilt, "lean": lean, "heading": head, "rotations": rotations}


def monitor(d) -> list[str]:
    model = live3d.load(RUN)
    live3d.view(KIND, run=RUN)                            # opens the objects
    kept = OUT / "poses.json"
    if not kept.exists():
        print("recovering the poses of the decoded frames (a minute) ...", flush=True)
        kept.write_text(json.dumps(recover(d, model), indent=1))
    pose = json.loads(kept.read_text())
    _, shape = live3d._objects[0].one(KIND, pose["index"], model.a.points)
    fine = shape.at(FINE, shape.fill * FINE // shape.canvas)
    T = views_.tilt(torch.tensor([pose["tilt"] * DEG]), torch.tensor([pose["lean"] * DEG]))
    H = views_.usual(torch.tensor([pose["heading"] * DEG]))
    draw = lambda R: _render(fine, R, model.a.base_scale)[0].numpy()
    # the pictures of the measurements are these renders at the run's own size
    again = _render(shape, torch.cat([T @ H, H]), model.a.base_scale)
    assert ((again[0] - torch.from_numpy(d[f"{PATH}_input"])) ** 2).mean() < 5e-4
    assert ((again[1] - torch.from_numpy(d[f"{PATH}_upright_gt"])) ** 2).mean() < 5e-4
    save("object_input", draw(T @ H))
    save("object_upright", draw(H))
    for k, R in enumerate(pose["rotations"]):
        save(f"object_decoded_{k}", d[f"{PATH}_frames"][k])
        save(f"object_actual_{k}", draw(torch.tensor(R)[None] @ T @ H))
    return [f"{t:.0f}°" for t in d[f"{PATH}_rem_tilts"]]


if __name__ == "__main__":
    d = np.load(ENERGEN / "results" / "psychophysics" / "measurements.npz", allow_pickle=True)
    OUT.mkdir(parents=True, exist_ok=True)
    left = {"digit": digit(d), "object": monitor(d)}
    (OUT / "strips.json").write_text(json.dumps(left, ensure_ascii=False))
    print(f"wrote {len(list(OUT.glob('*.png')))} pictures to {OUT}", file=sys.stderr)
