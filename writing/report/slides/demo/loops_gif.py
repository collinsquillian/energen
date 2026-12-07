"""pages/loops.gif: the heading-loops slide (deck/loops.typ) as an animation, played in a loop.

presenterm shows a GIF as a still picture, so in the deck slide 10 is pages/loops.png and demo/flow.py (started by
present.sh) plays these frames over it while the slide is shown (pages/.loops-frames, the part that moves in
pages/.loops-at.json). The GIF is the same animation as a file, for anywhere else.

    demo/python.sh demo/loops_gif.py        (called by build.sh when deck/*.typ or figures/heading_loops is newer)

typst sets deck/loops_anim.typ, one page per heading (36, 10 degrees apart), at the resolution of the other pages;
then the still slide (pages/loops.png, the loops whole) closes the turn and is held a moment before the next one.
All frames share one palette, so no colour flickers from frame to frame.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

DECK = Path(__file__).resolve().parent.parent
STEP, HOLD = 220, 1600                       # milliseconds a heading is shown, and the whole turn at the end


def number() -> tuple[int, int]:
    """The slide's number in the deck and the number of slides, as the deck's footer counts them."""
    ids = re.findall(r'^#(slide|strip|cover)\("([a-z0-9-]+)"', (DECK / "deck" / "deck.typ").read_text(), re.M)
    names = [name for _, name in ids]
    return names.index("loops") + 1, len(names)


def index(frame: Image.Image, colours: np.ndarray) -> Image.Image:
    """A frame in the palette `colours` [256, 3], each colour of it mapped to the nearest one exactly
    (Pillow's own mapping rounds, which turned the white ground into a light grey)."""
    rgb = np.asarray(frame, dtype=np.int32)
    packed = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    unique, inverse = np.unique(packed, return_inverse=True)
    u = np.stack([unique >> 16, (unique >> 8) & 255, unique & 255], 1)
    nearest = np.concatenate([((u[i:i + 4096, None, :] - colours[None]) ** 2).sum(2).argmin(1) for i in range(0, len(u), 4096)])
    out = Image.fromarray(nearest[inverse].reshape(packed.shape).astype(np.uint8), "P")
    out.putpalette(colours.astype(np.uint8).reshape(-1).tolist())
    return out


def main() -> None:
    n, total = number()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["typst", "compile", "--root", str(DECK), "--ppi", "222", "--input", f"number={n}", "--input", f"total={total}",
                        str(DECK / "deck" / "loops_anim.typ"), f"{tmp}/frame-{{0p}}.png"], check=True)
        frames = [Image.open(p).convert("RGB") for p in sorted(Path(tmp).glob("frame-*.png"))]
    still = DECK / "pages" / "loops.png"
    if still.exists():
        frames.append(Image.open(still).convert("RGB").resize(frames[0].size))
    # one palette for all: from a strip of a few frames side by side
    pick = frames[:: max(1, len(frames) // 6)]
    sample = Image.new("RGB", (pick[0].width // 4 * len(pick), pick[0].height // 4))
    for i, f in enumerate(pick):
        sample.paste(f.resize((f.width // 4, f.height // 4)), (i * f.width // 4, 0))
    # the deck's own colours are kept exactly (white, ink, greys, the box, the marker, every heading's colour);
    # median cut picks the rest (the shading of the objects, the edges of lines and letters)
    reads = json.loads((DECK / "figures" / "heading_loops" / "reads.json").read_text())
    fixed = ["#ffffff", "#000000", "#1a1a1a", "#6c757d", "#f1f3f5", "#a8e6cf", "#d6dbe1", "#e8eaed", "#d5dbe1"] + reads["colours"]
    fixed = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in dict.fromkeys(fixed)]
    rest = sample.quantize(colors=256 - len(fixed), method=Image.Quantize.MEDIANCUT).getpalette()[: 3 * (256 - len(fixed))]
    colours = np.array([v for c in fixed for v in c] + rest, dtype=np.int32).reshape(-1, 3)
    out = [index(f, colours) for f in frames]
    # for demo/flow.py, which plays them over the page in the deck (presenterm shows a GIF still): the frames, and the
    # box of what moves in them, as shares of the page's width and height
    keep = DECK / "pages" / ".loops-frames"
    keep.mkdir(exist_ok=True)
    for old in keep.glob("*.png"):
        old.unlink()
    base = np.asarray(frames[-1], dtype=np.int16)
    moving = np.zeros(base.shape[:2], dtype=bool)
    for k, f in enumerate(frames):
        f.save(keep / f"{k:03d}.png", compress_level=1)
        moving |= np.abs(np.asarray(f, dtype=np.int16) - base).sum(2) > 24
    ys, xs = np.nonzero(moving)
    pad = 6
    box = [max(xs.min() - pad, 0) / base.shape[1], max(ys.min() - pad, 0) / base.shape[0],
           min(xs.max() + pad, base.shape[1]) / base.shape[1], min(ys.max() + pad, base.shape[0]) / base.shape[0]]
    (DECK / "pages" / ".loops-at.json").write_text(json.dumps([round(v, 5) for v in box]))
    durations = [STEP] * (len(out) - 1) + [HOLD]
    path = DECK / "pages" / "loops.gif"
    out[0].save(path, save_all=True, append_images=out[1:], duration=durations, loop=0, optimize=False, disposal=1)
    print(f"wrote pages/loops.gif: {len(out)} frames, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
