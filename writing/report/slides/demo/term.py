"""A screen of character cells for the live slides: pictures, curves and text, redrawn in place.

The live slides draw real pictures where the terminal can show them (Kitty, page.py). This is
what they fall back to anywhere else: a block that redraws its screen is an animation, and
nothing here needs an image protocol: a picture is drawn with six pixels per cell (the sextant characters, 2 x 3,
in two colours a cell). `Tiles` is the layout both live slides use.

    screen = Screen(96, 18)
    h, w = screen.pixels(28, 14)       # the pixels a picture of 28 x 14 cells has
    screen.picture(0, 0, image)        # [h][w] values in [0, 1]
    screen.text(34, 2, "level 3 of 10", BLUE, bold=True)
    screen.show(0.1)                   # draw, then wait a tenth of a second

Outside a terminal (a pipe, a file) only `screen.close()` prints: the last frame, once, and
pictures fall back to two pixels per cell (the half block), which every font has; the
sextants are drawn by the terminal itself (Kitty does) and are missing from most fonts.
LIVE_SPEED scales every wait (0: none; export-pdf.sh sets it, a PDF has no use for the waits).
LIVE_FINE=0 forces the half blocks, LIVE_FINE=2 the sextants.
"""
from __future__ import annotations

import os
import sys
import time

NAVY, BLUE, RED, GREY = (29, 53, 87), (31, 111, 208), (200, 68, 60), (108, 117, 125)
INK, PAPER, MIST, PALE = (26, 26, 26), (255, 255, 255), (241, 243, 245), (176, 190, 205)
GREEN, ORANGE = (42, 157, 110), (224, 142, 43)

SPEED = float(os.environ.get("LIVE_SPEED", "1"))
FINE = os.environ.get("LIVE_FINE", "1")
BARS = " ▁▂▃▄▅▆▇█"


def _sextant(on: list[bool]) -> str:
    """The character with these six parts filled (left to right, top to bottom)."""
    v = sum(1 << i for i, k in enumerate(on) if k)
    if v in (0, 21, 42, 63):
        return {0: " ", 21: "▌", 42: "▐", 63: "█"}[v]
    return chr(0x1FB00 + v - 1 - (v > 21) - (v > 42))


def mix(a, b, w: float):
    """The colour a share w of the way from a to b."""
    return tuple(round(x + (y - x) * w) for x, y in zip(a, b))


class Screen:
    def __init__(self, cols: int, rows: int, paper=PAPER):
        self.cols, self.rows, self.paper = cols, rows, paper
        self.live = sys.stdout.isatty()
        self.fine = FINE == "2" or (self.live and FINE != "0")
        self.clear()
        if self.live:
            sys.stdout.write("\x1b[?25l\x1b[2J")

    def clear(self) -> None:
        self.cells = [[(" ", INK, self.paper, False)] * self.cols for _ in range(self.rows)]

    def text(self, x: int, y: int, s: str, fg=INK, bg=None, bold: bool = False) -> None:
        for i, ch in enumerate(s):
            if 0 <= x + i < self.cols and 0 <= y < self.rows:
                self.cells[y][x + i] = (ch, fg, self.paper if bg is None else bg, bold)

    def centred(self, x: int, y: int, width: int, s: str, fg=INK, bold: bool = False) -> None:
        self.text(x + max(width - len(s), 0) // 2, y, s, fg, bold=bold)

    def pixels(self, cols: int, rows: int) -> tuple[int, int]:
        """(height, width) in pixels of a picture that fills cols x rows cells."""
        return (3 * rows, 2 * cols) if self.fine else (2 * rows, cols)

    def picture(self, x: int, y: int, image, ink=INK, paper=PAPER) -> None:
        """image[r][c] in [0, 1] (0: paper, 1: ink), of the size `pixels` gives for its cells."""
        shade = lambda v: mix(paper, ink, min(max(float(v), 0.0), 1.0))
        if not self.fine:                           # two pixels a cell, one above the other, each its own colour
            for r in range(0, len(image) - 1, 2):
                for c in range(len(image[r])):
                    if 0 <= x + c < self.cols and 0 <= y + r // 2 < self.rows:
                        self.cells[y + r // 2][x + c] = ("▀", shade(image[r][c]), shade(image[r + 1][c]), False)
            return
        # Six pixels a cell, 2 x 3, but only two colours: the six values are split at the middle of
        # their range, and each half is drawn in its mean.
        for r in range(0, len(image) - 2, 3):
            for c in range(0, len(image[r]) - 1, 2):
                if not (0 <= x + c // 2 < self.cols and 0 <= y + r // 3 < self.rows):
                    continue
                six = [image[r + i][c + j] for i in range(3) for j in range(2)]
                low, high = min(six), max(six)
                if high - low < 0.04:
                    self.cells[y + r // 3][x + c // 2] = (" ", INK, shade(sum(six) / 6), False)
                    continue
                on = [v > (low + high) / 2 for v in six]
                mean = lambda keep: sum(v for v, k in zip(six, on) if k == keep) / max(on.count(keep), 1)
                self.cells[y + r // 3][x + c // 2] = (_sextant(on), shade(mean(True)), shade(mean(False)), False)

    def bar(self, x: int, y: int, width: int, share: float, fg=BLUE, rest=MIST) -> None:
        """A horizontal bar filled to `share` of its width, to an eighth of a cell."""
        eighths = round(min(max(share, 0.0), 1.0) * width * 8)
        for i in range(width):
            part = min(max(eighths - 8 * i, 0), 8)
            self.cells[y][x + i] = (" ▏▎▍▌▋▊▉█"[part], fg, rest, False)

    def show(self, wait: float = 0.0) -> None:
        if not self.live:
            return
        sys.stdout.write("".join(f"\x1b[{r + 1};1H{line}" for r, line in enumerate(self._lines())))
        sys.stdout.flush()
        if wait * SPEED > 0:
            time.sleep(wait * SPEED)

    def close(self) -> None:
        """The last frame stays. Outside a terminal it is printed here, once."""
        if self.live:
            self.show()
            if SPEED > 0 and sys.stdin.isatty():        # the block has the terminal to itself: wait for a key
                import termios, tty
                keys = termios.tcgetattr(sys.stdin.fileno())
                try:
                    tty.setcbreak(sys.stdin.fileno())
                    sys.stdin.read(1)
                finally:
                    termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, keys)
                    sys.stdout.write("\x1b[0m\x1b[?25h\x1b[2J\x1b[H")
        else:
            print("\n".join(self._lines()))
        sys.stdout.flush()

    def _lines(self) -> list[str]:
        lines = []
        for row in self.cells:
            out, style = [], None
            for ch, fg, bg, bold in row:
                if (fg, bg, bold) != style:
                    style = (fg, bg, bold)
                    out.append(f"\x1b[0;{'1;' if bold else ''}38;2;{fg[0]};{fg[1]};{fg[2]};48;2;{bg[0]};{bg[1]};{bg[2]}m")
                out.append(ch)
            lines.append("".join(out) + "\x1b[0m")
        return lines


class Tiles:
    """The screen of a live slide: a row of examples as given, the same examples as the model has turned them,
    and under each what two networks read. 96 x 18 cells (as wide as presenterm's PDF export takes):

        rows 0-6    the views as given          rows 8-14   the model's un-turned views, redrawn every step
        row  7      the pose of each            rows 15-16  what the one-pass network and the descent read
        row  17     where the descent stands
    """

    COLS, ROWS, LABEL, WIDE, HIGH = 96, 18, 7, 14, 7

    def __init__(self, count: int = 6, ink=INK, paper=PAPER):
        self.screen, self.count, self.ink, self.paper = Screen(self.COLS, self.ROWS), count, ink, paper
        self.size = self.screen.pixels(self.WIDE, self.HIGH)        # the pixels of one tile

    def draw(self, given, poses, now, labels, first, second, status, wait: float = 0.0, last: bool = False) -> None:
        """given, now: one picture a tile (of `size`); poses: its caption; labels: the four row names;
        first, second: per tile (text, right) with right True, False or None (not known yet); status: [(text, colour, bold)]."""
        s = self.screen
        s.clear()
        for row, name in zip((3, 11, 15, 16), labels):
            s.text(0, row, name, GREY if row == 3 else INK)
        for i in range(self.count):
            at = self.LABEL + i * (self.WIDE + 1)
            s.picture(at, 0, given[i], self.ink, self.paper)
            s.centred(at, 7, self.WIDE, poses[i], GREY)
            s.picture(at, 8, now[i], self.ink, self.paper)
            for row, reads in ((15, first), (16, second)):
                if reads is not None:
                    text, right = reads[i]
                    mark = "" if right is None else " ✓" if right else " ✗"
                    colour = GREY if right is None else INK if right else RED
                    s.centred(at, row, self.WIDE, text + mark, colour, bold=right is not None)
        at = 0
        for text, colour, bold in status:
            s.text(at, 17, text, colour, bold=bold)
            at += len(text) + 3
        s.close() if last else s.show(wait)
