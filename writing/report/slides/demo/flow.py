"""The geometry slide's sphere, playing on its own: while the slide is shown, the descent on the sphere loops in place.

presenterm cannot play a picture, and it runs a block only on Ctrl+E. So this runs beside it, started by present.sh
in the deck's own terminal: it learns which slide is shown from presenterm's speaker-note events, and while it is
the geometry slide it draws the frames of demo/sphere.py (figures/sphere/) over the sphere of the page, with Kitty's
graphics protocol, again and again. On another slide it takes its pictures away.

The events: presenterm publishes them (config.yaml, speaker_notes.publish_address) to this, which passes each one on
to where the notes window listens (listen_address), so ./notes.sh works as before. Without this running the notes
window gets nothing: start the deck with ./present.sh.

The page is where presenterm shows a typeset page (`shown`), the sphere where build.sh found it on the page
(pages/.sphere-at.json). A frame is the page cut to the sphere's cells with the frame drawn into it, so it covers the
still sphere of the page exactly. What happens is logged to pages/.flow.log.

    demo/python.sh demo/flow.py serve <pid of presenterm>     (present.sh does this)
"""
from __future__ import annotations

import base64
import fcntl
import json
import math
import os
import re
import select
import socket
import struct
import sys
import tempfile
import termios
import time
from pathlib import Path

from PIL import Image

DECK = Path(__file__).resolve().parent.parent
FRAMES = DECK / "figures" / "sphere"
LOG = DECK / "pages" / ".flow.log"
LIVE = DECK / "pages" / ".live"                             # a live block has the terminal (demo/page.py)
PORT = int(os.environ.get("DECK_FLOW_PORT", 59417))         # another for a test beside a running deck
HERE, NOTES = ("127.0.0.1", PORT), ("127.0.0.1", PORT + 1)  # config.yaml: publish_address, listen_address
W_PT, H_PT = 964.0, 600.0                                   # the page (deck/theme.typ)
SETTLE, STEP, HOLD = 0.35, 0.10, 2.5                        # seconds: presenterm draws the page, a frame, the end held
IDS = (9301, 9302)                                          # Kitty image ids, used in turn
LOOP_STEP, LOOP_HOLD = 0.22, 1.6                            # the heading loops (slide 10): a heading, the whole turn


def note(text: str) -> None:
    with LOG.open("a") as log:
        log.write(f"{time.strftime('%H:%M:%S')}  {text}\n")


def shown(cols: int, rows: int, cell: tuple[float, float]) -> tuple[int, int, int, int]:
    """Where presenterm shows a typeset page, in cells (column, row, columns, rows), asked of presenterm itself: it runs
    out of sight on a deck of one page (the front matter of slides.md, pages/geometry.png; every page is that size) in a
    pseudo-terminal of this size, and where it places the picture is read from what it writes. Its rule keeps three or
    four rows free depending on the size, so it is not guessed. Remembered per size."""
    key = (cols, rows, round(cell[0], 3), round(cell[1], 3))
    if key not in _shown:
        try:
            _shown[key] = _ask_presenterm(cols, rows, cell)
        except Exception as error:                          # the box of the live slides' pane, close to it
            note(f"presenterm not asked ({error!r}): the page is guessed")
            wide = int(0.95 * cols)
            _shown[key] = ((cols - wide) // 2, 1, wide, rows - 2)
        note(f"a page is shown at cells {_shown[key]} of {cols} x {rows}")
    return _shown[key]


_shown: dict = {}


def _ask_presenterm(cols: int, rows: int, cell: tuple[float, float]) -> tuple[int, int, int, int]:
    import pty
    text = (DECK / "slides.md").read_text()
    front = text[: text.index("\n---", 4) + 5]             # the front matter: its theme sets the margins
    folder = Path(tempfile.mkdtemp(prefix="deck-ask-"))
    (folder / "page.md").write_text(front + f"\n![image:width:100%]({DECK / 'pages' / 'geometry.png'})\n")
    (folder / "config.yaml").write_text("defaults:\n  theme: light\n")
    wide, high = round(cols * cell[0]), round(rows * cell[1])
    pid, fd = pty.fork()
    if pid == 0:
        os.environ["TERM"] = "xterm-kitty"
        os.execvp("presenterm", ["presenterm", "-c", str(folder / "config.yaml"), "--image-protocol", "kitty-local",
                                 str(folder / "page.md")])
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, wide, high))
        out, end = b"", time.time() + 10
        while time.time() < end and b"a=T" not in out:
            if not select.select([fd], [], [], 0.05)[0]:
                continue
            data = os.read(fd, 1 << 20)
            out += data
            for q in re.finditer(rb"\x1b_G[^;\x1b]*a=q[^;\x1b]*", data):          # the terminal's answers
                os.write(fd, b"\x1b_Gi=" + re.search(rb"i=(\d+)", q.group(0)).group(1) + b";OK\x1b\\")
            if b"\x1b[6n" in data:
                os.write(fd, b"\x1b[1;1R")
            if b"\x1b[c" in data or b"\x1b[0c" in data:
                os.write(fd, b"\x1b[?62;22c")
            if b"\x1b[14t" in data:
                os.write(fd, f"\x1b[4;{high};{wide}t".encode())
            if b"\x1b[16t" in data:
                os.write(fd, f"\x1b[6;{round(cell[1])};{round(cell[0])}t".encode())
    finally:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        os.close(fd)
    # follow the cursor up to the picture
    row = col = 0
    for m in re.finditer(rb"\x1b\[([0-9;]*)([HEGd])|\x1b_G([^;\x1b]*a=T[^;\x1b]*)", out):
        if m.group(3):
            c, r = (int(re.search(rb"%s=(\d+)" % k, m.group(3)).group(1)) for k in (b"c", b"r"))
            return col, row, c, r
        n = [int(x) for x in m.group(1).split(b";") if x] or [1]
        kind = m.group(2)
        if kind == b"H":
            row, col = n[0] - 1, (n[1] - 1 if len(n) > 1 else 0)
        elif kind == b"E":
            row, col = row + n[0], 0
        elif kind == b"G":
            col = n[0] - 1
        elif kind == b"d":
            row = n[0] - 1
    raise RuntimeError("presenterm placed no picture")


def where() -> tuple[float, float, float]:
    """The sphere's left and top on the page as shares of its width and height, and its side in points."""
    at, side = json.loads((DECK / "pages" / ".sphere-at.json").read_text())
    pt = lambda text: float(text.removesuffix("pt"))
    return pt(at["x"]) / W_PT, pt(at["y"]) / H_PT, pt(side)


def the_slide(page: str = "pages/geometry.png") -> int:
    """The number presenterm's events give the slide that shows `page`: from 1, skipped slides not counted
    (checked against presenterm 0.16: on the second slide shown it sends "slide": 2)."""
    slides = [s for s in (DECK / "slides.md").read_text().split("<!-- end_slide -->") if "<!-- skip_slide -->" not in s]
    return 1 + next(i for i, s in enumerate(slides) if f"]({page})" in s)


def frames(cols: int, rows: int, cell: tuple[float, float], folder: Path) -> tuple[tuple[int, int, int, int], list[Path]]:
    """The sphere's cells (row, column, rows, columns) and a PNG for every frame, the page cut to them with the frame in."""
    c_page, r_page, c_wide, r_high = shown(cols, rows, cell)
    x_page, y_page = c_page * cell[0], r_page * cell[1]
    wide, high = round(c_wide * cell[0]), round(r_high * cell[1])
    backdrop = Image.open(DECK / "pages" / "geometry.png").convert("RGB").resize((wide, high), Image.LANCZOS)
    x, y, side = where()
    x0, y0, size = x_page + x * wide, y_page + y * high, round(side / W_PT * wide)
    c0, r0 = int(x0 // cell[0]), int(y0 // cell[1])
    c1, r1 = math.ceil((x0 + size) / cell[0]), math.ceil((y0 + size) / cell[1])
    under = backdrop.crop((round(c0 * cell[0] - x_page), round(r0 * cell[1] - y_page),
                           round(c1 * cell[0] - x_page), round(r1 * cell[1] - y_page)))
    offset = (round(x0 - c0 * cell[0]), round(y0 - r0 * cell[1]))
    out = []
    for k, path in enumerate(sorted(FRAMES.glob("*.png"))):
        cut = under.copy()
        cut.paste(Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS), offset)
        out.append(folder / f"{k:03d}.png")
        cut.save(out[-1], compress_level=1)
    return (r0, c0, r1 - r0, c1 - c0), out


def page_frames(cols: int, rows: int, cell: tuple[float, float], folder: Path) -> tuple[tuple[int, int, int, int], list[Path]]:
    """The heading loops of slide 10: whole pages (pages/.loops-frames, written by demo/loops_gif.py), cut to the cells
    of the part that moves (pages/.loops-at.json: its box on the page, as shares of its width and height)."""
    c_page, r_page, c_wide, r_high = shown(cols, rows, cell)
    x_page, y_page = c_page * cell[0], r_page * cell[1]
    wide, high = round(c_wide * cell[0]), round(r_high * cell[1])
    x0, y0, x1, y1 = json.loads((DECK / "pages" / ".loops-at.json").read_text())
    c0, r0 = int((x_page + x0 * wide) // cell[0]), int((y_page + y0 * high) // cell[1])
    c1, r1 = math.ceil((x_page + x1 * wide) / cell[0]), math.ceil((y_page + y1 * high) / cell[1])
    box = (round(c0 * cell[0] - x_page), round(r0 * cell[1] - y_page), round(c1 * cell[0] - x_page), round(r1 * cell[1] - y_page))
    out = []
    for k, path in enumerate(sorted((DECK / "pages" / ".loops-frames").glob("*.png"))):
        out.append(folder / f"{k:03d}.png")
        Image.open(path).convert("RGB").resize((wide, high), Image.LANCZOS).crop(box).save(out[-1], compress_level=1)
    return (r0, c0, r1 - r0, c1 - c0), out


class Sphere:
    """The frames, drawn into the terminal presenterm runs in (its stdout, which this shares). By default the sphere
    of the geometry slide; with `cut`, `ids`, `step` and `hold` another animation (the heading loops)."""

    def __init__(self, cut=None, ids=IDS, step=STEP, hold=HOLD, name="sphere"):
        self.cut, self.name, self.size = cut or frames, name, None
        self.folder = Path(tempfile.mkdtemp(prefix=f"deck-{name}-"))
        self.ids, self.step, self.hold = ids, step, hold
        self.k, self.turn, self.drawn = 0, 0, False
        self.fit()

    def fit(self) -> None:
        """The frames for the terminal as it is now. Kitty opens the deck in a window and only then goes full screen,
        so the size at the start is not the size of the talk: the frames are made again whenever it changes."""
        size = struct.unpack("HHHH", fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\0" * 8))
        if size == self.size:
            return
        rows, cols, wide, high = size
        self.box, self.paths = self.cut(cols, rows, (wide / cols, high / rows), self.folder)
        self.size = size
        note(f"{self.name}: {len(self.paths)} frames at cells {self.box} of {cols} x {rows}")

    def _write(self, text: str) -> None:
        os.write(sys.stdout.fileno(), text.encode())

    def draw(self) -> None:
        """The next frame, on top of the page; the one before it is taken away in the same update."""
        row, col, rows, cols = self.box
        name = base64.standard_b64encode(str(self.paths[self.k]).encode()).decode()
        new, old = self.ids[self.turn], self.ids[1 - self.turn]
        self._write(f"\x1b[?2026h\x1b7\x1b[{row + 1};{col + 1}H"
                    f"\x1b_Ga=T,f=100,t=f,i={new},p=1,c={cols},r={rows},C=1,z=1,q=2;{name}\x1b\\"
                    f"\x1b_Ga=d,d=I,i={old},q=2\x1b\\\x1b8\x1b[?2026l")
        self.turn, self.drawn = 1 - self.turn, True
        self.k = (self.k + 1) % len(self.paths)

    def wait(self) -> float:
        """How long the frame just drawn stays: the last one is held, then it starts again."""
        return self.hold if self.k == 0 else self.step

    def clear(self) -> None:
        if self.drawn:
            self._write("".join(f"\x1b_Ga=d,d=I,i={i},q=2\x1b\\" for i in self.ids))
        self.k, self.drawn = 0, False


def serve(presenterm: int) -> None:
    if not sys.stdout.isatty() or not (os.environ.get("KITTY_WINDOW_ID") or "kitty" in os.environ.get("TERM", "")):
        note("not in Kitty: only passing the speaker-note events on")
        players = {}
    else:
        players = {the_slide(): Sphere()}
        try:                                                # slide 10: the heading loops, the moving part of its page
            players[the_slide("pages/loops.png")] = Sphere(page_frames, ids=(9303, 9304), step=LOOP_STEP, hold=LOOP_HOLD, name="loops")
        except (StopIteration, OSError, ValueError) as error:
            note(f"loops: not played ({error!r})")
    note(f"listening on {HERE[0]}:{HERE[1]}, animations on slides {sorted(players)} (from 1)")
    sphere = None
    inbox = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    inbox.bind(HERE)
    outbox = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    on, due = False, None
    while True:
        try:
            os.kill(presenterm, 0)
        except OSError:
            break
        wait = 1.0 if not on else max(due - time.perf_counter(), 0.0)
        if not on:                                          # idle: keep the frames fitted to the window
            for player in players.values():
                player.fit()
        if select.select([inbox], [], [], min(wait, 1.0))[0]:
            data = inbox.recv(65536)
            outbox.sendto(data, NOTES)                      # the notes window gets every event
            found = re.search(rb'"slide"\s*:\s*(\d+)', data)
            if found:
                slide = int(found.group(1))
                now = players.get(slide)
                if now is not sphere:
                    note(f"slide {slide}: {'playing' if now is not None else 'stopped'}")
                    if sphere is not None:
                        sphere.clear()
                    sphere = now
                    if sphere is not None:
                        due = time.perf_counter() + SETTLE  # presenterm draws the page first
                on = sphere is not None
            continue
        if on and time.perf_counter() >= due:
            if LIVE.exists():                               # a live block has the terminal
                due = time.perf_counter() + 0.5
                continue
            if sphere.k == 0:                               # a new round: the window may have changed size
                sphere.fit()
            sphere.draw()
            due = time.perf_counter() + sphere.wait()
    for player in players.values():
        player.clear()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "serve":
        try:
            serve(int(sys.argv[2]))
        except Exception as error:                          # never in the way of the deck: say why, and stop
            note(f"stopped: {error!r}")
            raise
    else:
        raise SystemExit(__doc__)
