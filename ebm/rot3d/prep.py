"""ModelNet10 meshes -> one cloud of surface points per object, for the renderer of views.py.

Every object is centred on its bounding box, scaled to radius 1 and stored in the frame of
an upright view: x to the right, y up (the object's top), z towards the viewer. The points of
an object are independent draws, so the first n of them are a cloud of n points.

Needs numpy only. From energen/, after `python -I ebm/fetch.py --root ./data modelnet10`:
    python -m ebm.rot3d.prep --root ./data --points 65536
Writes <root>/ModelNet10/{cloud_points.npy, cloud_normals.npy, cloud.json}.
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

FOLDER = "ModelNet10"
FILES = ("cloud_points.npy", "cloud_normals.npy", "cloud.json")


def read_off(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices [V, 3] and triangles [F, 3]. Some files have the counts on the line of 'OFF'."""
    text = path.read_text()
    head, body = text.split("\n", 1)
    head = head.strip()[3:].strip()
    if not head:
        head, body = body.split("\n", 1)
    n_v, n_f = (int(s) for s in head.split()[:2])
    numbers = np.array(body.split(), dtype=np.float64)
    vertices = numbers[:3 * n_v].reshape(n_v, 3)
    rest = numbers[3 * n_v:].astype(np.int64)
    if len(rest) == 4 * n_f and (rest[::4] == 3).all():
        return vertices, rest.reshape(n_f, 4)[:, 1:]
    triangles, i = [], 0                         # polygons with more than three corners: a fan
    for _ in range(n_f):
        n = rest[i]
        corners = rest[i + 1:i + 1 + n]
        triangles += [(corners[0], corners[j], corners[j + 1]) for j in range(1, n - 1)]
        i += 1 + n
    return vertices, np.array(triangles, dtype=np.int64)


def cloud(job: tuple[str, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """`points` points spread evenly over the surface, and the direction each bit of surface faces."""
    path, seed, points = job
    vertices, triangles = read_off(Path(path))
    rng = np.random.default_rng(seed)
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(triangles), points, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random((points, 1))), rng.random((points, 1))
    at = (1 - r1) * a[pick] + r1 * (1 - r2) * b[pick] + r1 * r2 * c[pick]
    normals = cross[pick] / area[pick, None]
    at = at - (vertices.min(0) + vertices.max(0)) / 2
    at = at / np.linalg.norm(at, axis=1).max()
    # the files have z up and y into the picture: (x, y, z) -> (x, z, -y)
    upright = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)
    return upright(at).astype(np.float16), np.round(127 * upright(normals)).astype(np.int8)


def present(root: str | Path, points: int = 0) -> bool:
    """Whether the clouds are there, with at least `points` points per object."""
    folder = Path(root) / FOLDER
    if not all((folder / f).exists() for f in FILES):
        return False
    return json.loads((folder / "cloud.json").read_text())["points"] >= points


def prepare(root: str | Path, points: int, workers: int = 8) -> bool:
    """Make the clouds unless they are there; True if they were made."""
    if present(root, points):
        return False
    folder = Path(root) / FOLDER
    meshes = folder / FOLDER                     # the archive unpacks to ModelNet10/ModelNet10/<class>/{train,test}/*.off
    classes = sorted(p.name for p in meshes.iterdir() if p.is_dir() and (p / "train").is_dir())
    jobs, labels, split, names = [], [], [], []
    for label, name in enumerate(classes):
        for part in ("train", "test"):
            for path in sorted((meshes / name / part).glob("*.off")):
                jobs.append((str(path), len(jobs), points))
                labels.append(label)
                split.append(part)
                names.append(path.stem)
    print(f"{len(jobs)} objects in {len(classes)} classes, {points} points each", flush=True)
    with Pool(workers) as pool:
        out = pool.map(cloud, jobs, chunksize=16)
    # whole or not at all: the names the renderer looks for appear only when every file is written
    for file, array in (("cloud_points.npy", np.stack([o[0] for o in out])), ("cloud_normals.npy", np.stack([o[1] for o in out]))):
        with open(folder / (file + ".part"), "wb") as f:
            np.save(f, array)
    (folder / "cloud.json.part").write_text(json.dumps({"points": points, "classes": classes, "labels": labels, "split": split, "names": names}))
    for file in FILES:
        (folder / (file + ".part")).replace(folder / file)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ModelNet10 meshes -> clouds of surface points")
    p.add_argument("--root", default="./data")
    p.add_argument("--points", type=int, default=65536)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    made = prepare(args.root, args.points, args.workers)
    print(f"clouds under {Path(args.root) / FOLDER}: {'made' if made else 'already there'}")
