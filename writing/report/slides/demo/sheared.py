"""The sheared digit strips under the generalization plot of the conclusion slide.

Uses the exact upright digit '4' of the unturning strip (`results/psychophysics/measurements.npz`),
enlarged finely to 256 px and transformed with the same `shear_and_rotate` operator as the 3-seed
Shepard test across gamma in [0.0, 0.3, 0.6, 0.9, 1.2] at 0 deg (upright) and 120 deg (OOD rotation).

    demo/python.sh demo/sheared.py          # writes figures/sheared/*.png and shears.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
ENERGEN = HERE.parents[1] / "energen"
OUT = HERE.parent / "figures" / "sheared"
FINE = 256
GAMMAS = [0.0, 0.3, 0.6, 0.9, 1.2]


def save(name: str, picture: np.ndarray) -> None:
    shade = np.clip(picture, 0.0, 1.0) / max(0.65, float(picture.max()))
    image = Image.fromarray(np.uint8(255 * (1 - np.clip(shade, 0.0, 1.0))))
    image.save(OUT / f"{name}.png")


def disc_mask_np(s: int) -> np.ndarray:
    yy, xx = np.ogrid[:s, :s]
    rad = np.sqrt(((xx + 0.5) - s / 2) ** 2 + ((yy + 0.5) - s / 2) ** 2)
    return np.clip((s / 2) - rad + 0.5, 0.0, 1.0).astype(np.float32)


def transform(large: np.ndarray, gamma: float, deg: float) -> np.ndarray:
    t = torch.from_numpy(large)[None, None]
    s = t.shape[-1]
    c, sn = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    a = torch.tensor([[1.0, gamma], [0.0, 1.0]]) @ torch.tensor([[c, -sn], [sn, c]])
    th = torch.cat([a, torch.zeros(2, 1)], dim=1)[None]
    grid = F.affine_grid(th, [1, 1, s, s], align_corners=False)
    warped = F.grid_sample(t, grid, mode="bicubic", padding_mode="zeros", align_corners=False)[0, 0].numpy()
    return np.clip(warped, 0.0, 1.0) * disc_mask_np(s)


def main() -> None:
    d = np.load(ENERGEN / "results/psychophysics/measurements.npz", allow_pickle=True)
    upright = np.float32(d["dec2d_upright_gt"])
    large = np.asarray(Image.fromarray(upright, mode="F").resize((FINE, FINE), Image.BICUBIC), dtype=np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    for deg_tag, deg in (("0", 0.0), ("120", 120.0)):
        for k, g in enumerate(GAMMAS):
            save(f"shear_{deg_tag}_{k}", transform(large, g, deg))
    labels = [f"γ={g:.1f}" if k == 0 else f"{g:.1f}" for k, g in enumerate(GAMMAS)]
    (OUT / "shears.json").write_text(json.dumps(labels, ensure_ascii=False))
    print(f"wrote {len(list(OUT.glob('*.png')))} pictures to {OUT}")


if __name__ == "__main__":
    main()
