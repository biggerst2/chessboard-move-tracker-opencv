"""pieces.py, the reader of piece looks: learn how the pieces look on the start position (or a known FEN position) at
one cell size, then read random positions of random games, with the last move highlighted as each theme draws it, at
that size, 0.8 and 1.25 times it, with and without coordinates, on every theme of synth and of tests/desktop.py. No
square may be read wrongly as sure. Also the files: store, load, never overwrite, a damaged file, the newest look that
fits; a grid that is off; another piece set; a look that lacks letters; and the read time on a 1080p screen.

Files go to tests\\_tmp_pieces and are deleted afterwards."""
import functools
import os
import shutil
import time
import unittest

import cv2
import numpy as np

from helpers import Timed
from desktop import _wood
from chess_tracker import pieces as P
from chess_tracker import synth
from chess_tracker.movegen import Board
from chess_tracker.synth import THEME_NAMES, random_game, render_position
from chess_tracker.tracker import Orientation

THEMES = THEME_NAMES + ["wood", "wood2"]
CELL = 32.0
TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_pieces")


def render(theme, board, white_at, cell, last=None, coords=True, seed=0):
    """A board as the theme draws it, the last move highlighted; a fractional cell is drawn larger and resized."""
    c0 = int(np.ceil(cell))
    base = "brown_board" if theme.startswith("wood") else theme
    img = render_position(board, base, white_at, cell=c0, last_move=last, coords=coords)
    if theme.startswith("wood"):
        img = _wood(img, np.random.default_rng(seed), theme == "wood2", c0)
    n = int(round(8 * cell))
    return img if n == 8 * c0 else cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)


def noisy(img, rng, sigma=1.0):
    return np.clip(img + rng.standard_normal(img.shape) * sigma + 0.5, 0, 255).astype(np.uint8)


@functools.lru_cache(maxsize=None)
def position(seed):
    """A random position of a random game and its last move (the same for every theme, so made once)."""
    moves = random_game(seed + 500)
    k = 1 + (seed * 7) % len(moves)
    b = Board()
    for m in moves[:k]:
        b.push(m)
    return b, moves[k - 1]


def tally(reading, board, white_at):
    """(squares read wrongly as sure, every square sure)."""
    o = Orientation(white_at)
    got = reading.squares(white_at)
    wrong = [s for s in range(64) if reading.sure[int(o.cell_of_sq[s])] and got[s] != board.squares[s]]
    return wrong, reading.all_sure()


def grid_of(img):
    return 0.0, 0.0, img.shape[1] / 8, img.shape[0] / 8


class TestBar(Timed, unittest.TestCase):
    """The bar on a sample of 30 positions per theme: 10 at the learning size, 10 at 0.8 and 10 at 1.25 times it,
    half of them with coordinates. No wrong sure square anywhere; every position fully sure at the learning size and
    at least 8 of 10 at the other sizes."""

    def test_every_theme(self):
        for theme in THEMES:
            with self.subTest(theme=theme):
                rng = np.random.default_rng(7)
                looks = {}
                for coords in (True, False):
                    img = noisy(render(theme, Board(), "bottom", CELL, coords=coords), rng)
                    look = P.learn(img, grid_of(img), Board(), "bottom")
                    self.assertTrue(look.complete, look.letters)
                    self.assertTrue(P.check(img, grid_of(img), look, Board(), "bottom"))
                    looks[coords] = look
                full = {1.0: 0, 0.8: 0, 1.25: 0}
                for seed in range(30):
                    b, last = position(seed)
                    k = (1.0, 0.8, 1.25)[seed % 3]
                    coords = seed % 2 == 0
                    wa = ("bottom", "top")[(seed // 2) % 2]
                    pic = noisy(render(theme, b, wa, CELL * k, last, coords, seed + 1), rng)
                    wrong, sure = tally(P.read(pic, grid_of(pic), looks[coords]), b, wa)
                    self.assertEqual(wrong, [], f"{theme} x{k} seed {seed}: read wrongly as sure")
                    full[k] += sure
                self.assertEqual(full[1.0], 10, f"{theme}: fully sure at the learning size {full}")
                self.assertGreaterEqual(min(full[0.8], full[1.25]), 8, f"{theme}: fully sure {full}")


class TestLearning(Timed, unittest.TestCase):
    def test_learn_from_a_fen_position(self):
        """A mid-game position with its last move highlighted learns every letter it has on squares that are not
        highlighted, reads its own picture, and reads other positions without a wrong sure square."""
        rng = np.random.default_rng(3)
        moves = random_game(903)
        fb = Board()
        for m in moves[:12]:
            fb.push(m)
        fb = Board(fb.fen())                                    # the position as a pasted FEN gives it
        for theme in ("brown_board", "contrast", "wood2"):
            with self.subTest(theme=theme):
                img = noisy(render(theme, fb, "bottom", CELL, moves[11], True, 0), rng)
                look = P.learn(img, grid_of(img), fb, "bottom")
                self.assertTrue(look.complete, look.letters)
                self.assertTrue(P.check(img, grid_of(img), look, fb, "bottom"))
                full = 0
                for seed in range(8):
                    b, last = position(seed + 40)
                    pic = noisy(render(theme, b, "bottom", CELL, last, True, seed + 1), rng)
                    wrong, sure = tally(P.read(pic, grid_of(pic), look), b, "bottom")
                    self.assertEqual(wrong, [], f"{theme} seed {seed}")
                    full += sure
                self.assertGreaterEqual(full, 7)

    def test_look_that_lacks_letters(self):
        """A position without queens, knights and bishops: what it lacks is never read as sure, so no piece of a
        colour it lacks a letter of is sure, and no square is wrong."""
        rng = np.random.default_rng(4)
        fb = Board("r3k2r/pppp1ppp/8/8/8/8/PPPP1PPP/R3K2R w KQkq - 0 1")
        img = noisy(render("green_board", fb, "bottom", CELL, None, True, 0), rng)
        look = P.learn(img, grid_of(img), fb, "bottom")
        self.assertEqual(sorted(look.letters), sorted("KRPkrp"))
        self.assertFalse(look.complete)
        for seed in range(6):
            b, last = position(seed)
            pic = noisy(render("green_board", b, "bottom", CELL, last, True, seed + 1), rng)
            r = P.read(pic, grid_of(pic), look)
            wrong, _ = tally(r, b, "bottom")
            self.assertEqual(wrong, [])
            self.assertFalse(any(r.sure[c] and r.cells[c] != "." for c in range(64)))

    def test_misplaced_grid(self):
        """A grid two px off or two percent too large: the borders between the squares show it, nothing is sure, and
        learn refuses it."""
        rng = np.random.default_rng(5)
        img = noisy(render("brown_board", Board(), "bottom", CELL), rng)
        look = P.learn(img, grid_of(img), Board(), "bottom")
        for grid in ((2.0, 0.0, CELL, CELL), (0.0, 0.0, CELL * 1.02, CELL * 1.02)):
            r = P.read(img, grid, look)
            self.assertFalse(r.aligned)
            self.assertFalse(r.sure.any())
            with self.assertRaises(ValueError):
                P.learn(img, grid, Board(), "bottom")
        r = P.read(img, (0.5, 0.0, CELL, CELL), look)
        self.assertTrue(r.aligned and r.all_sure())
        # a grid a square to the left: its first column lies off the picture and is never sure
        r = P.read(img, (-CELL, 0.0, CELL, CELL), look)
        self.assertFalse(any(r.sure[row * 8] for row in range(8)))
        with self.assertRaises(ValueError):
            P.learn(img, (-CELL, 0.0, CELL, CELL), Board(), "bottom")

    def test_another_piece_set_is_never_read(self):
        """Pieces of another set (synth's shapes) on a board whose look holds the glyphs: no wrong sure square."""
        rng = np.random.default_rng(6)
        img = noisy(render("brown_board", Board(), "bottom", CELL), rng)
        look = P.learn(img, grid_of(img), Board(), "bottom")
        saved = synth._glyph_masks
        synth._glyph_masks = lambda p, cell: synth._shape_masks("KQRBNP".index(p.upper()), cell, p.isupper())
        try:
            for seed in range(4):
                b, last = position(seed)
                pic = noisy(render("brown_board", b, "bottom", CELL, last, True, seed), rng)
                r = P.read(pic, grid_of(pic), look)
                wrong, sure = tally(r, b, "bottom")
                self.assertEqual(wrong, [])
                self.assertFalse(sure)
        finally:
            synth._glyph_masks = saved


class TestFiles(Timed, unittest.TestCase):
    def setUp(self):
        shutil.rmtree(TMP, ignore_errors=True)
        os.makedirs(TMP)
        rng = np.random.default_rng(8)
        self.img = noisy(render("brown_board", Board(), "bottom", CELL), rng)
        self.look = P.learn(self.img, grid_of(self.img), Board(), "bottom", when=1_700_000_000.0)

    def tearDown(self):
        shutil.rmtree(TMP, ignore_errors=True)

    def test_store_and_load(self):
        path = P.save(self.look, TMP)
        self.assertTrue(os.path.dirname(path) == TMP and os.path.basename(path).startswith("pjas_"))
        self.assertLess(os.path.getsize(path), 100_000)
        back = P.load(path)
        self.assertEqual(back.letters, self.look.letters)
        np.testing.assert_allclose(back.colours, self.look.colours, atol=0.01)
        self.assertTrue(np.array_equal(back.zone, self.look.zone))
        self.assertTrue(P.check(self.img, grid_of(self.img), back, Board(), "bottom"))
        b, last = position(2)
        pic = render("brown_board", b, "bottom", CELL, last)
        a, c = P.read(pic, grid_of(pic), self.look), P.read(pic, grid_of(pic), back)
        self.assertEqual(a.cells, c.cells)
        self.assertTrue(np.array_equal(a.sure, c.sure))

    def test_never_overwrite(self):
        first = P.save(self.look, TMP)
        with open(first, "rb") as f:
            before = f.read()
        second = P.save(self.look, TMP)                        # the same colours and the same second
        self.assertNotEqual(first, second)
        with open(first, "rb") as f:
            self.assertEqual(f.read(), before)
        stem = os.path.basename(first)[:-4]
        taken = os.path.join(TMP, stem + "_3.npz")
        with open(taken, "wb") as f:
            f.write(b"not ours")
        third = P.save(self.look, TMP)
        self.assertNotIn(third, (first, second, taken))
        with open(taken, "rb") as f:
            self.assertEqual(f.read(), b"not ours")
        self.assertEqual(len(os.listdir(TMP)), 4)

    def test_damaged_file_is_skipped(self):
        good = P.save(self.look, TMP)
        with open(os.path.join(TMP, "pjas_000000_ffffff_20200101_000000.npz"), "wb") as f:
            f.write(b"PK\x03\x04 broken")
        with open(good, "rb") as f:
            data = f.read()
        with open(os.path.join(TMP, "pjas_000000_ffffff_20200101_000001.npz"), "wb") as f:
            f.write(data[: len(data) // 2])
        lines = []
        looks = P.load_all(TMP, log=lines.append)
        self.assertEqual([lk.path for lk in looks], [good])
        self.assertEqual(len(lines), 2)
        self.assertTrue(all("skipped" in line and "pjas_000000_ffffff" in line for line in lines))
        with self.assertRaises(ValueError):
            P.load(os.path.join(TMP, "pjas_000000_ffffff_20200101_000000.npz"))

    def test_newest_look_that_fits(self):
        older = P.save(self.look, TMP)
        newer_look = P.learn(self.img, grid_of(self.img), Board(), "bottom", when=1_800_000_000.0)
        newer = P.save(newer_look, TMP)
        rng = np.random.default_rng(9)
        other = noisy(render("green_board", Board(), "bottom", CELL), rng)
        P.save(P.learn(other, grid_of(other), Board(), "bottom", when=1_900_000_000.0), TMP)
        found = P.looks_for(self.img, grid_of(self.img), TMP)
        self.assertEqual([lk.path for lk in found], [newer, older])
        self.assertEqual(P.newest_look(self.img, grid_of(self.img), TMP).path, newer)
        self.assertEqual(len(P.load_all(TMP)), 3)
        b = render("blue", Board(), "bottom", CELL)
        self.assertIsNone(P.newest_look(b, grid_of(b), os.path.join(TMP, "none")))


class TestSpeed(Timed, unittest.TestCase):
    def test_read_on_a_1080p_screen(self):
        """A board of 800 px on a 1920 x 1080 picture: read() takes under 100 ms (the median of five reads)."""
        rng = np.random.default_rng(10)
        canvas = np.full((1080, 1920, 3), 240, np.uint8)
        x0, y0, cell = 300, 90, 100.0
        pic = canvas.copy()
        pic[y0:y0 + 800, x0:x0 + 800] = render("green_board", Board(), "bottom", cell)
        grid = (x0, y0, cell, cell)
        look = P.learn(noisy(pic, rng), grid, Board(), "bottom")
        b, last = position(7)
        pic = canvas.copy()
        pic[y0:y0 + 800, x0:x0 + 800] = render("green_board", b, "bottom", cell, last)
        pic = noisy(pic, rng)
        r = P.read(pic, grid, look)
        self.assertEqual(r.squares("bottom"), b.squares)
        self.assertTrue(r.all_sure())
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            P.read(pic, grid, look)
            times.append(time.perf_counter() - t0)
        self.assertLess(float(np.median(times)), 0.100, f"read took {np.median(times) * 1000:.0f} ms")


if __name__ == "__main__":
    unittest.main()
