"""A live slide as a terminal session, in the terminal itself.

A live block marked `+acquire_terminal` is given the whole terminal by presenterm while it runs.
This module draws the slide there as a terminal session: a dark pane in which the lines of the block are echoed after a `>>>` prompt as they run, and
their output printed below them. The text is the terminal's own (Kitty's face, colours set with
escape codes, its own cursor); only the pictures are pictures, put on the cells of the grid with
Kitty's graphics protocol, as `kitty icat` puts them:

    >>> watch(digits, ebm.descend(digits), also=cnn)
    input   [6 pictures]                 the views as given
             +150°   -120°   ...
    CNN      5       6       ...         one pass
    EBM     [6 pictures, turning back]   the descent
             4       7       ...
    landscape  7/10  70%|███████▌   |  step 21/30  σ 12.3°
    >>> █

A slide is a `Console` (its layout: rows of pictures and lines, in the order they are printed) that
makes a `Screen` (cells and pictures) for every frame; where the frames go is `Kitty` (the
terminal, with only what changed sent again) or `File` (LIVE_SAVE: the last frame drawn as a
picture of the same grid, the page of the PDF). `open()` is None where pictures cannot be shown
(another terminal, tmux, a pipe); the live slides then fall back to character cells (term.py).

A key pressed while it plays jumps to the last frame; the next key returns to the deck. Ctrl+E,
while it plays or on the last frame, runs the block again (read anew from slides.md). presenterm
runs a block that took the terminal only once, until the deck is reloaded: so when a block hands
the terminal back, slides.md is touched, presenterm reloads it, and Ctrl+E on the slide runs the
block again.

    demo/python.sh demo/page.py code live3d      # the code of that block of slides.md, runnable
"""
from __future__ import annotations

import atexit
import base64
import fcntl
import os
import re
import select
import struct
import sys
import tempfile
import termios
import time
import tty
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DECK = Path(__file__).resolve().parent.parent
GREY, INK, WHITE = (108, 117, 125), (26, 26, 26), (255, 255, 255)
# the pane: a dark terminal
BG, FG, DIM, FAINT = (24, 26, 31), (226, 229, 233), (128, 135, 146), (88, 94, 105)
SPEED = float(os.environ.get("LIVE_SPEED", "1"))
BEGAN = time.time()
LOCK = DECK / "pages" / ".live"                         # there while a live block has the terminal (watch.sh waits for it)
# Ctrl+E, the key that runs a block in the deck, runs it again while it has the terminal: the code is read anew
# from slides.md, so an edit saved meanwhile is run. For the first half second it is taken for the press that
# started the block. Ctrl+R (watch.sh sends it to the deck after a rebuild) is not a key of the audience's.
AGAIN, NOT_KEYS, SETTLE = b"\x05", b"\x05\x12", 0.5
# The grid of the deck's window (kitty.conf, fullscreen on the built-in display), for the picture of the PDF.
GRID, GRID_PIXELS = (106, 33), (2892, 1800)

_FACES = {"term": [(str(Path.home() / "Library/Fonts/SF-Mono-Regular.otf"), 0), ("/System/Library/Fonts/Menlo.ttc", 0)],
          "term-bold": [(str(Path.home() / "Library/Fonts/SF-Mono-Bold.otf"), 0), ("/System/Library/Fonts/Menlo.ttc", 1)]}
_fonts: dict = {}


def font(face: str, pixels: float):
    key = (face, round(pixels))
    if key not in _fonts:
        for path, index in _FACES[face]:
            try:
                _fonts[key] = ImageFont.truetype(path, key[1], index=index)
                break
            except OSError:
                continue
        else:                                               # not a Mac: any face will do
            _fonts[key] = ImageFont.load_default(key[1])
    return _fonts[key]


_marker: list = []


def block(marker: str) -> tuple[list[str], int, int]:
    """The live block of slides.md that imports from `marker`: its lines, its slide and the number of slides."""
    _marker[:] = [marker]
    slides = [slide for slide in (DECK / "slides.md").read_text().split("<!-- end_slide -->") if "<!-- skip_slide -->" not in slide and "Build step:" not in slide]
    for number, slide in enumerate(slides, 1):
        found = re.search(r"```python[^\n]*\n(.*?)```", slide, re.S)
        if found and f"from {marker} import" in found.group(1):
            return found.group(1).rstrip("\n").split("\n"), number, len(slides)
    raise SystemExit(f"slides.md has no live block that imports from {marker}")


# --- a frame: cells and pictures -----------------------------------------------------------

class Screen:
    """One frame as a terminal holds it: rows x cols cells (a character, its colour, its ground, bold or not),
    pictures put on blocks of cells, and where the cursor is (None: hidden). Rows and columns count from 0."""

    def __init__(self, cols: int, rows: int):
        self.cols, self.rows = cols, rows
        self.cells = [[(" ", INK, WHITE, False)] * cols for _ in range(rows)]
        self.pictures: dict[str, tuple[int, int, int, int, Image.Image]] = {}
        self.cursor: tuple[int, int] | None = None

    def copy(self) -> "Screen":
        other = Screen.__new__(Screen)
        other.cols, other.rows = self.cols, self.rows
        other.cells, other.pictures, other.cursor = [list(row) for row in self.cells], dict(self.pictures), self.cursor
        return other

    def fill(self, row: int, col: int, cols: int, rows: int, ground) -> None:
        for r in range(max(row, 0), min(row + rows, self.rows)):
            for c in range(max(col, 0), min(col + cols, self.cols)):
                self.cells[r][c] = (" ", self.cells[r][c][1], ground, False)

    def text(self, row: int, col: int, text: str, colour=FG, bold: bool = False) -> int:
        """Text from a cell on, on the ground that is there. Returns the cell after it."""
        if 0 <= row < self.rows:
            for ch in text:
                if 0 <= col < self.cols:
                    self.cells[row][col] = (ch, colour, self.cells[row][col][2], bold)
                col += 1
        return col

    def picture(self, key: str, row: int, col: int, cols: int, rows: int, image: Image.Image) -> None:
        self.pictures[key] = (row, col, cols, rows, image)

    def line(self, row: int) -> str:
        """A row as escape codes: runs of one style."""
        out, style = [], None
        for ch, fg, bg, bold in self.cells[row]:
            if (fg, bg, bold) != style:
                style = (fg, bg, bold)
                out.append(f"\x1b[0;{'1;' if bold else ''}38;2;{fg[0]};{fg[1]};{fg[2]};48;2;{bg[0]};{bg[1]};{bg[2]}m")
            out.append(ch)
        return "".join(out) + "\x1b[0m"


_BLOCKS = {"█": 8, "▉": 7, "▊": 6, "▋": 5, "▌": 4, "▍": 3, "▎": 2, "▏": 1}


def draw(screen: Screen, size: tuple[int, int]) -> Image.Image:
    """A screen as a picture of `size` pixels, as Kitty draws it: the face of kitty.conf on the cell grid,
    block elements filling their cells. For the PDF, and to look at a frame without a terminal."""
    cw, ch = size[0] / screen.cols, size[1] / screen.rows
    image = Image.new("RGB", size, WHITE)
    paint = ImageDraw.Draw(image)
    advance = font("term", 100).getlength("0") / 100
    faces = {bold: font("term-bold" if bold else "term", cw / advance) for bold in (False, True)}
    box = lambda r, c, w=1.0: [round(c * cw), round(r * ch), round((c + w) * cw) - 1, round((r + 1) * ch) - 1]
    for r, row in enumerate(screen.cells):
        for c, (text, fg, bg, bold) in enumerate(row):
            if bg != WHITE:
                paint.rectangle(box(r, c), fill=bg)
            if text in _BLOCKS:
                paint.rectangle(box(r, c, _BLOCKS[text] / 8), fill=fg)
            elif text == "░":
                paint.rectangle(box(r, c), fill=tuple(round(b + (f - b) * 0.25) for f, b in zip(fg, bg)))
            elif text != " ":
                paint.text(((c + 0.5) * cw, (r + 0.5) * ch), text, font=faces[bold], fill=fg, anchor="mm")
    for row, col, cols, rows, picture in screen.pictures.values():
        x0, y0 = round(col * cw), round(row * ch)
        image.paste(picture.resize((round((col + cols) * cw) - x0, round((row + rows) * ch) - y0), Image.LANCZOS), (x0, y0))
    if screen.cursor is not None:
        paint.rectangle(box(*screen.cursor), fill=FG)
    return image


# --- the slide as a terminal session --------------------------------------------------------

class Console:
    """The layout of a live slide: the pane from the second row (where presenterm starts a slide), the slide number
    on the last row. In the pane the lines of the block, then the parts of `layout`, in
    the order they are printed:

        ("gap",)                         an empty line
        ("pictures", key, label)         a row of `count` pictures, `label` in the column of labels
        ("under", key, label)            a line of texts, one under each picture
        ("progress",)                    the bar of the landscapes
        ("summary",)                     a line of texts
        ("prompt",)                      the prompt after the block, with the cursor

    `frame` is given what is known so far, by key; what is not given is not printed yet."""

    LABEL, PAD = 8, 2                                       # cells: the column of labels, the pane's inner margin
    REST = 20                                               # cells kept for the text after the bar

    def __init__(self, deck_id: str, marker: str, layout: list[tuple], count: int, grid: tuple[int, int], cell: tuple[float, float]):
        self.deck_id, self.marker, self.layout, self.count = deck_id, marker, layout, count
        self.cols, self.rows = grid
        self.cell = cell                                    # pixels of a cell
        code, self.number, self.total = block(marker)
        self.hidden = [line.startswith("/// ") for line in code]
        self.code = [line for line in code if not line.startswith("/// ")]
        self.more = _continued(self.code)                   # lines that go on a statement: `...` as their prompt
        self.echoed = 0                                     # lines of code shown so far
        # the pane: as wide as presenterm shows a typeset slide (95% of the columns, centred)
        self.wide = int(0.95 * self.cols)
        self.left = (self.cols - self.wide) // 2
        self.top, self.bottom = 1, self.rows - 1            # rows of the pane: [top, bottom)
        self.x0 = self.left + self.PAD
        inner = self.wide - 2 * self.PAD
        # the pictures: as many rows as the pane leaves them, a tile as wide as tall in pixels
        y0 = self.top + 1
        lines = len(self.code) + sum(1 for part in layout if part[0] != "pictures")
        rows_of_pictures = sum(1 for part in layout if part[0] == "pictures")
        self.pitch = (inner - self.LABEL + 2) // count      # cells from one picture to the next
        tall = (self.bottom - y0 - lines) // max(rows_of_pictures, 1)
        self.tile_rows = max(2, min(tall, int((self.pitch - 2) * cell[0] / cell[1])))
        self.tile_cols = min(self.pitch - 2, round(self.tile_rows * cell[1] / cell[0]))
        self.place, row = {}, y0 + len(self.code)
        for part in layout:
            self.place[part[1] if len(part) > 1 else part[0]] = row
            row += self.tile_rows if part[0] == "pictures" else 1
        self.base = self._base()

    def _base(self) -> Screen:
        screen = Screen(self.cols, self.rows)
        screen.fill(self.top, self.left, self.wide, self.bottom - self.top, BG)
        number = f"{self.number} / {self.total}"
        screen.text(self.rows - 1, self.left + self.wide - len(number), number, GREY)
        return screen

    def _fit(self, image: Image.Image, cols: int, rows: int, ground) -> Image.Image:
        """A picture made to fill `cols` x `rows` cells: scaled to fit, centred on `ground`."""
        wide, tall = round(cols * self.cell[0]), round(rows * self.cell[1])
        scale = min(wide / image.size[0], tall / image.size[1])
        inner = image.resize((max(1, round(image.size[0] * scale)), max(1, round(image.size[1] * scale))),
                             Image.LANCZOS if scale < 1 else Image.BICUBIC)
        out = Image.new("RGB", (wide, tall), ground)
        out.paste(inner, ((wide - inner.size[0]) // 2, (tall - inner.size[1]) // 2))
        return out

    def picture(self, values) -> Image.Image:
        """Values in [0, 1] (1: ink), any size, as a tile: light ink on the pane's dark ground."""
        v = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)[..., None]
        low, high = np.asarray(BG), np.asarray(FG)
        return self._fit(Image.fromarray(np.uint8(low + v * (high - low) + 0.5), "RGB"), self.tile_cols, self.tile_rows, BG)

    def shown(self, line: int) -> int:
        """How many of the shown lines of code are echoed when line `line` (1 = the first, hidden ones counted) runs:
        those up to it, and the rest of its statement (a REPL runs a statement once all its lines are in)."""
        n = sum(1 for hidden in self.hidden[:line] if not hidden)
        while 0 < n < len(self.code) and self.more[n]:
            n += 1
        return n

    def middle(self, i: int) -> float:
        """The cell in the middle of picture i."""
        return self.x0 + self.LABEL + i * self.pitch + (self.pitch - 2) / 2

    def frame(self, shown: int, done: bool = False, **parts) -> Screen:
        """shown: lines of code echoed so far. parts, by the keys of the layout: a row of pictures (from `picture`),
        a row of (text, right) under the pictures (right True, False or None: not known yet), `progress` as
        (landscape, landscapes, share done, the text after the bar), `summary` as [(text, bold)].
        done: the block has ended, a fresh prompt waits."""
        s = self.base.copy()
        for n, line in enumerate(self.code[:shown]):
            at = s.text(self.top + 1 + n, self.x0, "... " if self.more[n] else ">>> ", DIM)
            code, _, comment = line.partition("  #")
            at = s.text(self.top + 1 + n, at, code, FG)
            if comment:
                s.text(self.top + 1 + n, at, "  #" + comment, DIM)
        if shown and not done:                              # the line that runs: the cursor waits at its end
            s.cursor = (self.top + shown, self.x0 + 4 + len(self.code[shown - 1]))
        for part in self.layout:
            kind, key = part[0], (part[1] if len(part) > 1 else part[0])
            row, label = self.place[key], (part[2] if len(part) > 2 else "")
            got = parts.get(key)
            if kind == "pictures" and got is not None:
                s.text(row + (self.tile_rows - 1) // 2, self.x0, label, FG, bold=True)
                for i, tile in enumerate(got):
                    col = self.x0 + self.LABEL + i * self.pitch + (self.pitch - 2 - self.tile_cols) // 2
                    s.picture(f"{key}{i}", row, col, self.tile_cols, self.tile_rows, tile)
            elif kind == "under" and got is not None:
                s.text(row, self.x0, label, FG, bold=True)
                for i, (text, right) in enumerate(got):     # a final read in white, one on the way in grey
                    s.text(row, round(self.middle(i) - len(text) / 2), text, DIM if right is None else FG, bold=right is not None)
            elif kind == "progress" and got is not None:
                level, levels, share, rest = got
                head = f"landscape {level:2d}/{levels} {round(100 * share):3d}%|"
                wide = max(self.LABEL + self.count * self.pitch - 2 - len(head) - 3 - self.REST, 10)
                eighths = round(max(0.0, min(1.0, share)) * wide * 8)
                full, part8 = divmod(eighths, 8)
                bar = "█" * full + (" ▏▎▍▌▋▊▉"[part8] if part8 and full < wide else "")
                at = s.text(row, self.x0, head, FG)
                at = s.text(row, at, bar, FG)
                at = s.text(row, at, "░" * (wide - len(bar)), FAINT)
                at = s.text(row, at, "|", FG)
                s.text(row, at + 2, rest, DIM)
            elif kind == "summary" and got is not None:
                at = self.x0
                for text, bold in got:
                    at = s.text(row, at, text, FG if bold else DIM, bold=bold) + 3
            elif kind == "prompt" and done:
                s.text(row, self.x0, ">>> ", DIM)
                s.cursor = (row, self.x0 + 4)
        return s


def _continued(lines: list[str]) -> list[bool]:
    """For each line: does it go on a statement that an earlier line opened (a bracket not yet closed)?"""
    depth, out = 0, []
    for line in lines:
        out.append(depth > 0)
        code = re.sub(r'"[^"]*"|\'[^\']*\'|#.*$', "", line)
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
    return out


# --- where the frames go --------------------------------------------------------------------

class File:
    """LIVE_SAVE: the last frame, drawn as a picture of the deck's grid (the page of the PDF)."""
    last_only = True
    skipped = again = False

    def __init__(self, path: str):
        self.path, self.grid = path, GRID
        self.cell = (GRID_PIXELS[0] / GRID[0], GRID_PIXELS[1] / GRID[1])
        self.screen = None

    def show(self, screen: Screen, wait: float = 0.0, keys: bool = True) -> None:
        self.screen = screen

    def close(self) -> None:
        if self.screen is not None:
            draw(self.screen, GRID_PIXELS).save(self.path)


class Kitty:
    """The terminal itself: text with escape codes, pictures with Kitty's graphics protocol. A frame sends only
    the rows and pictures that changed since the one before, inside a synchronized update (no tearing)."""
    last_only = False

    def __init__(self):
        rows, cols, wide, high = struct.unpack("HHHH", fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\0" * 8))
        if not (wide and high):
            raise OSError("the terminal does not say how many pixels it has")
        self.grid, self.cell = (cols, rows), (wide / cols, high / rows)
        self.count, self.skipped, self.closed, self.again = 0, False, False, False
        self.lines: list[str | None] = [None] * rows       # what each row shows now
        self.placed: dict[str, tuple] = {}                  # picture key -> (its place, the image, the id it was sent with)
        self.next_id = 7000
        self.started = time.perf_counter()
        self.log = os.environ.get("LIVE_LOG")
        self.keys = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())
        # the alternate screen, white, no wrapping at the right edge, the cursor hidden and light (it is on the dark pane)
        self._write(f"\x1b[?1049h\x1b[?7l\x1b[?25l\x1b]12;#{FG[0]:02x}{FG[1]:02x}{FG[2]:02x}\x1b\\\x1b[48;2;255;255;255m\x1b[2J")
        LOCK.write_text(str(os.getpid()))
        atexit.register(self._restore)                      # also when the block ends early (an error, Ctrl+C)

    def _write(self, text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    def _note(self, text: str) -> None:
        if self.log:
            with Path(self.log).open("a") as log:      # (open is this module's own)
                log.write(f"{time.time() - BEGAN:7.2f} s  {text}\n")

    def _paint(self, screen: Screen) -> None:
        out = ["\x1b[?2026h\x1b[?25l"]
        for r in range(screen.rows):
            line = screen.line(r)
            if line != self.lines[r]:
                out.append(f"\x1b[{r + 1};1H{line}")
                self.lines[r] = line
        for key, (row, col, cols, rows, image) in screen.pictures.items():
            before = self.placed.get(key)
            if before is not None and before[0] == (row, col, cols, rows) and before[1] is image:
                continue
            with tempfile.NamedTemporaryFile(prefix="tty-graphics-protocol-", suffix=".rgb", delete=False) as raw:
                raw.write(image.tobytes())                  # Kitty reads the file and deletes it
            name = base64.standard_b64encode(raw.name.encode()).decode()
            self.next_id += 1
            out.append(f"\x1b[{row + 1};{col + 1}H\x1b_Ga=T,f=24,t=t,s={image.size[0]},v={image.size[1]},"
                       f"i={self.next_id},c={cols},r={rows},C=1,q=2;{name}\x1b\\")
            if before is not None:
                out.append(f"\x1b_Ga=d,d=I,i={before[2]},q=2\x1b\\")
            self.placed[key] = ((row, col, cols, rows), image, self.next_id)
        for key in [k for k in self.placed if k not in screen.pictures]:
            out.append(f"\x1b_Ga=d,d=I,i={self.placed.pop(key)[2]},q=2\x1b\\")
        if screen.cursor is not None:
            out.append(f"\x1b[{screen.cursor[0] + 1};{screen.cursor[1] + 1}H\x1b[?25h")
        out.append("\x1b[?2026l")
        self._write("".join(out))

    def show(self, screen: Screen, wait: float = 0.0, keys: bool = True) -> None:
        """Draw a frame and wait. With `keys`, a key pressed meanwhile is the wish to see the end, and Ctrl+E the
        wish to run the block again: the frames left are then not drawn, and `close` runs it."""
        if self.again:
            return
        began = time.perf_counter()
        self.count += 1
        self._paint(screen)
        if self.count == 1:
            self._note(f"first frame at {time.time():.2f}; {self.grid[0]} x {self.grid[1]} cells of {self.cell[0]:.1f} x {self.cell[1]:.1f} px")
        left = max(wait * SPEED - (time.perf_counter() - began), 0.0)
        if not keys:
            time.sleep(left)
        elif not self.skipped:
            key = self._key(left)
            if key == "again":
                self.again = self.skipped = True            # Ctrl+E: no more frames, `close` runs the block again
                self._note(f"Ctrl+E at frame {self.count}: run again")
            elif key:
                self.skipped = True                         # a key: straight to the last frame
                self._note(f"a key at frame {self.count}: to the last frame")

    def _key(self, wait: float | None) -> str | None:
        """Wait for a key, at most `wait` seconds (None: for as long as it takes): "again" for Ctrl+E, "key" for
        any other, None when the time is up. Other bytes of NOT_KEYS do not count."""
        until = None if wait is None else time.perf_counter() + wait
        while True:
            left = None if until is None else max(until - time.perf_counter(), 0.0)
            if not select.select([sys.stdin], [], [], left)[0]:
                return None
            got = b""
            while select.select([sys.stdin], [], [], 0.02)[0]:  # a key may be several bytes
                got += os.read(sys.stdin.fileno(), 64)
            if AGAIN in got and time.perf_counter() - self.started > SETTLE:
                return "again"
            if got.strip(NOT_KEYS):
                return "key"
            self._note(f"ignored {got!r} at frame {self.count}")

    def close(self) -> None:
        """The last frame stays until a key is pressed: then back to the deck, or with Ctrl+E the block runs again."""
        if not self.again and not self.log:
            try:
                self.again = self._key(None) == "again"
            except BaseException:
                self._restore()
                raise
        if self.again:
            self._run_again()
            return
        self._note(f"closed after {self.count} frames")
        self._restore()

    def _run_again(self) -> None:
        """Run the live block again in this terminal, as read from slides.md now. The trained runs stay loaded
        (`load` keeps them), so it starts at once. Its own `close` hands the terminal back."""
        self.again = self.skipped = False
        self.started = time.perf_counter()
        self._note("run again")
        old = _console[0]
        _console[0] = Console(old.deck_id, old.marker, old.layout, old.count, self.grid, self.cell)
        _console[0].echoed = 1
        self.show(_console[0].frame(1), keys=False)
        source = "\n".join(line.removeprefix("/// ") for line in block(old.marker)[0])
        exec(compile(source, "snippet.py", "exec"), {"__name__": "__main__"})

    def _restore(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._write("\x1b_Ga=d,d=A,q=2\x1b\\\x1b]112\x1b\\\x1b[?25l\x1b[?7h\x1b[0m\x1b[2J\x1b[?1049l")
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.keys)
        LOCK.unlink(missing_ok=True)
        # presenterm runs a block that took the terminal only once, until the deck is reloaded: a touch of slides.md
        # makes it reload (on the same slide), so Ctrl+E runs the block again after it has ended.
        os.utime(DECK / "slides.md")


_out: list = []


def open():
    """Where a live slide can draw: a file (LIVE_SAVE), Kitty, or None (character cells then).
    The same one every time it is asked: the console opens it before the model is loaded, the replay goes on in it."""
    if not _out:
        _out.append(_open())
    return _out[0]


def _open():
    if os.environ.get("LIVE_SAVE"):
        return File(os.environ["LIVE_SAVE"])
    kitty = os.environ.get("KITTY_WINDOW_ID") or "kitty" in os.environ.get("TERM", "")
    if kitty and not os.environ.get("TMUX") and os.environ.get("LIVE_CELLS") != "1" and sys.stdout.isatty() and sys.stdin.isatty():
        try:
            return Kitty()
        except OSError:
            return None
    return None


_console: list = []


def console(deck_id: str, marker: str, layout: list[tuple], count: int):
    """The console of the slide whose block runs, the same one every time, or None where pictures cannot be shown.
    The first call draws it at once, with the first line of the block running: a live block calls this before it
    imports torch and loads the runs, which takes a few seconds. Only the first slide to ask gets one (live3d
    imports live, whose own call then gets None)."""
    if not _console:
        out = open()
        if out is None:
            return None
        _console.append(Console(deck_id, marker, layout, count, out.grid, out.cell))
        if isinstance(out, Kitty):
            _console[0].echoed = 1
            out.show(_console[0].frame(1), keys=False)
    return _console[0] if _console[0].marker == marker else None


def _block_line() -> int | None:
    """The line of the live block (1 = its first, hidden ones counted) that is running now, if a block runs."""
    frame = sys._getframe(1)
    while frame is not None:
        if Path(frame.f_code.co_filename).name in ("snippet.py", "<string>") and frame.f_code.co_name == "<module>":
            return frame.f_lineno
        frame = frame.f_back
    return None


def echo(marker: str) -> None:
    """Echo the lines of the block up to the one that runs. The slide modules call it from what a block calls."""
    line = _block_line()
    if line is None or not _console or _console[0].marker != marker or not isinstance(open(), Kitty):
        return
    shown = _console[0].shown(line)
    if shown > _console[0].echoed:
        _console[0].echoed = shown
        open().show(_console[0].frame(shown), keys=False)


def running(c: Console) -> int:
    """For `watch`: the lines of code shown while the replay runs (all of them when no block runs, e.g. by hand)."""
    line = _block_line()
    return len(c.code) if line is None else max(c.shown(line), c.echoed)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "code":
        print("\n".join(line.removeprefix("/// ") for line in block(sys.argv[2])[0]))
    else:
        raise SystemExit(__doc__)
