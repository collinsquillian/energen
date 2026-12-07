"""The descent on the sphere of orientations, as an animation for the geometry slide.

Each path is where the top of a held-out object points while the volumetric model descends from one start: 30 steps,
three in each of the ten landscapes (the report's geometry measurements, `sph_rank_pole_traj`, the run with the ranking
loss). The energy is pooled over headings, so a path may be turned about the vertical without changing it: the paths
are spread over the half of the sphere that faces the viewer. Every path is the energy descent's, so all are blue (the
blue of its bar on the slide); the end is a filled dot where the object was then classified correctly
(`sph_rank_hit`, whose first 120 objects are the 120 paths), a hollow one where it was not, as in the ring diagram.

    demo/python.sh demo/sphere.py        # figures/sphere/NN.png (the frames), sphere_flow.gif, sphere_flow.png (the last)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
ENERGEN = Path(os.environ.get("ENERGEN_DIR", HERE.parents[1] / "energen")).resolve()

SIZE = 900                                  # pixels of a frame (square)
UP = (31, 111, 208)                         # energy descent, the blue of the slide
ZONE, LINE = (236, 239, 242), (154, 164, 178)  # the zones and the dashed equator, as in the ring diagram
INK, GREY, RIM, FACE = (26, 26, 26), (108, 117, 125), (154, 164, 178), (246, 249, 253)
EL, AZ = np.deg2rad(20.0), np.deg2rad(-28.0)
SUB = 3                                     # frames between two steps of the descent
SHOWN = 22                                  # paths drawn
RADIUS, MIDDLE = 0.37 * SIZE, 0.45 * SIZE   # the sphere in the frame: room under it for both labels and the caption


def project(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points on the sphere (y up) to pixels of the frame, and their depth (>= 0: the near side)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    xr, zr = np.cos(AZ) * x + np.sin(AZ) * z, -np.sin(AZ) * x + np.cos(AZ) * z
    return SIZE / 2 + RADIUS * xr, MIDDLE - RADIUS * (np.cos(EL) * y - np.sin(EL) * zr), np.sin(EL) * y + np.cos(EL) * zr


def dense(path: np.ndarray, per: int) -> np.ndarray:
    """A path of steps made smooth: `per` points along the great circle between two steps."""
    out = []
    for a, b in zip(path[:-1], path[1:]):
        angle = np.arccos(np.clip(np.dot(a, b), -1, 1))
        for f in np.arange(per) / per:
            q = a if angle < 1e-6 else (np.sin((1 - f) * angle) * a + np.sin(f * angle) * b) / np.sin(angle)
            out.append(q / np.linalg.norm(q))
    out.append(path[-1])
    return np.stack(out)


def smooth(path: np.ndarray) -> np.ndarray:
    """The report's smoothing of a path (six passes of a 1-2-1 average, back onto the sphere), step for step."""
    out = path.copy()
    for _ in range(6):
        out[1:-1] = 0.25 * out[:-2] + 0.5 * out[1:-1] + 0.25 * out[2:]
        out /= np.linalg.norm(out, axis=-1, keepdims=True)
    return out


def direct(path: np.ndarray) -> bool:
    """A path that goes where it goes without wandering: not much longer than the arc from its start to its end."""
    arc = np.arccos(np.clip(np.sum(path[:-1] * path[1:], -1), -1, 1)).sum()
    return arc < 1.6 * (np.arccos(np.clip(np.dot(path[0], path[-1]), -1, 1)) + 0.08)


def turn(path: np.ndarray, heading: float) -> np.ndarray:
    """The path turned about the vertical so that it starts at `heading` degrees from the side facing the viewer."""
    start = path[0] if np.hypot(path[0, 0], path[0, 2]) > 0.12 else path[len(path) // 2]
    d = np.deg2rad(28.0 + heading) - np.arctan2(start[0], start[2])
    c, s = np.cos(d), np.sin(d)
    out = path.copy()
    out[:, 0], out[:, 2] = c * path[:, 0] + s * path[:, 2], -s * path[:, 0] + c * path[:, 2]
    return out


def paths() -> list[tuple[np.ndarray, tuple]]:
    g = np.load(ENERGEN / "results/geometry/measurements.npz")
    every = g["sph_rank_pole_traj"].astype(np.float64)
    every /= np.linalg.norm(every, axis=-1, keepdims=True)
    every = np.stack([smooth(p) for p in every])
    tilt = lambda p: np.degrees(np.arccos(np.clip(p[..., 1], -1, 1)))
    start, end = tilt(every[:, 0]), tilt(every[:, -1])
    moving = [i for i in range(len(every)) if start[i] >= 40 and direct(every[i])]   # somewhere to go, and direct
    rng = np.random.default_rng(3)
    picked = sorted(rng.choice(moving, size=min(SHOWN, len(moving)), replace=False), key=lambda i: start[i])
    headings = np.linspace(-60, 60, len(picked))
    rng.shuffle(headings)
    hit = g["sph_rank_hit"][: len(every)] == 1          # the paths are the first objects of the 480
    return [(dense(turn(every[i], h), SUB), bool(hit[i])) for i, h in zip(picked, headings)]


def font(px: int, bold: bool = False):
    for name in (("Helvetica.ttc", 1 if bold else 0),):
        try:
            return ImageFont.truetype(f"/System/Library/Fonts/{name[0]}", px, index=name[1])
        except OSError:
            pass
    return ImageFont.load_default(px)


def backdrop() -> Image.Image:
    """White sphere with the zones of the ring diagram beside it, in its grey: the upright cap (tilt up to 16 degrees),
    the band about the equator (75 to 105) and the upside-down cap (from 150), and the equator dashed."""
    cx, cy, r = SIZE / 2, MIDDLE, RADIUS
    # each pixel of the disc: the near point of the sphere under it, and its tilt (inverse of `project`)
    px, py = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    u, v = (px - cx) / r, (cy - py) / r
    inside = u ** 2 + v ** 2 <= 1
    w = np.sqrt(np.clip(1 - u ** 2 - v ** 2, 0, None))
    tilt = np.degrees(np.arccos(np.clip(np.cos(EL) * v + np.sin(EL) * w, -1, 1)))
    zone = inside & ((tilt <= 16) | ((tilt >= 75) & (tilt <= 105)) | (tilt >= 150))
    rgb = np.full((SIZE, SIZE, 3), 255, np.uint8)
    rgb[zone] = ZONE
    image = Image.fromarray(rgb)
    d = ImageDraw.Draw(image)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RIM, width=3)
    ring = np.linspace(0, 2 * np.pi, 240)
    p = np.stack([np.cos(ring), np.zeros_like(ring), np.sin(ring)], -1)
    x, y, depth = project(p)
    for k in range(0, len(ring) - 1, 2):
        if depth[k] >= 0 and (k // 10) % 2 == 0:
            d.line([x[k], y[k], x[k + 1], y[k + 1]], fill=LINE, width=3)
    nx, ny, _ = project(np.array([0.0, 1.0, 0.0]))
    d.text((nx, cy - r - 14), "upright", font=font(30, True), fill=INK, anchor="md")
    d.text((nx, cy + r + 14), "upside down", font=font(30, True), fill=INK, anchor="ma")
    return image


def frame(base: Image.Image, shown: list, upto: int, last: int, caption: bool = True) -> Image.Image:
    image = base.copy()
    d = ImageDraw.Draw(image)
    for points, colour in shown:
        x, y, depth = project(points[: upto + 1])
        pale = tuple(int(0.45 * c + 0.55 * 255) for c in UP)
        for k in range(len(x) - 1):
            if depth[k] >= 0 and depth[k + 1] >= 0:
                d.line([x[k], y[k], x[k + 1], y[k + 1]], fill=pale, width=4)
        sx, sy, sd = project(points[0])
        if sd >= 0:
            d.ellipse([sx - 5, sy - 5, sx + 5, sy + 5], fill=pale)
        if depth[-1] >= 0:
            if colour:           # classified correctly: filled
                d.ellipse([x[-1] - 14, y[-1] - 14, x[-1] + 14, y[-1] + 14], fill=UP, outline="white", width=3)
            else:                # classified incorrectly: hollow
                d.ellipse([x[-1] - 13, y[-1] - 13, x[-1] + 13, y[-1] + 13], fill="white", outline=UP, width=5)
    step = upto // SUB
    level = min(step // 3 + 1, 10) if step else 0
    text = "start" if step == 0 else f"landscape {level} of 10"
    if caption:
        d.text((SIZE / 2, SIZE - 14), text, font=font(28), fill=GREY, anchor="md")
    return image


def main() -> None:
    shown = paths()
    last = len(shown[0][0]) - 1
    base = backdrop()
    (OUT / "sphere").mkdir(parents=True, exist_ok=True)
    frames = [frame(base, shown, k, last, caption=False) for k in range(last + 1)]    # no "landscape k of 10" on the slide
    for k, f in enumerate(frames):
        f.save(OUT / "sphere" / f"{k:03d}.png")
    frame(base, shown, last, last, caption=False).save(OUT / "sphere_flow.png")      # the slide: the end, no caption
    small = [f.resize((450, 450), Image.LANCZOS) for f in frames]
    durations = [600] + [100] * (len(small) - 2) + [2500]
    small[0].save(OUT / "sphere_flow.gif", save_all=True, append_images=small[1:], duration=durations, loop=0)
    right = sum(c for _, c in shown)
    print(f"{len(shown)} paths, {len(frames)} frames: classified correctly {right}, incorrectly {len(shown) - right}")


if __name__ == "__main__":
    main()
