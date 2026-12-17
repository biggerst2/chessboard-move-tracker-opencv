"""Adversarial review of pieces.py alone: can the piece-look reader be made to call a wrong square sure? A sure
square that is wrong breaks the product rule (the scanner must never adopt a wrong position); a crash in read() or
load() is a finding too. Everything here is synthetic, fast and without windows. Files go to tests\\_tmp_adv_pieces
and are deleted afterwards.

Attacks that hold (the reader stays right or unsure): rings, frames and thick arrows drawn over the pieces, a dragged
piece overlapping an occupied square, a zoomed-out board, a grid with unequal cell sides, coordinates learned but
not shown or shown but not learned, a dark veil over the whole board, glyphs at another size.

Attacks that break it (see the FINDINGS tests, each failing test is the repro):
  F1 a light tint drawn over a square and its piece (white at 30 %, grey at 50 %): a black pawn reads as a white
     pawn, sure.
  F2 the theme's own highlight colour drawn over the piece at 60 to 70 % (yellow, red), which the reader's OVER_MIN
     of 0.3 says it allows: a black pawn reads as a white pawn, sure.
  F3 a light veil over the whole board (a dimmed page under a dialog): black pawns read as white pawns and white
     pieces as empty, sure. Look.fits refuses the board's colours, but read() does not look at that.
  F4 a stored look whose zone covers every pixel loads and then read() crashes with IndexError.
  F5 a stored look with an absurd blur or ink values loads (load's checks do not cover them) and reads many squares
     wrong as sure.
  F6 the start position learned with the wrong White edge (top instead of bottom) passes check() and then reads a
     mid-game position with every square sure and 30 of them wrong: the reader cannot tell, so the caller must
     never let the edge come from a guess."""
import os
import shutil
import unittest

import cv2
import numpy as np

from helpers import Timed
from chess_tracker import pieces as P
from chess_tracker import synth
from chess_tracker.movegen import Board
from chess_tracker.synth import random_game, render_position
from chess_tracker.tracker import Orientation

CELL = 32.0
TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_adv_pieces")


# ---- helpers (synthetic boards as test_pieces.py draws them) ----------------------------------------------------
def render(theme, board, white_at, cell, last=None, coords=True):
    c0 = int(np.ceil(cell))
    img = render_position(board, theme, white_at, cell=c0, last_move=last, coords=coords)
    n = int(round(8 * cell))
    return img if n == 8 * c0 else cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)


def noisy(img, rng, sigma=1.0):
    return np.clip(img + rng.standard_normal(img.shape) * sigma + 0.5, 0, 255).astype(np.uint8)


def position(seed):
    moves = random_game(seed + 500)
    k = 1 + (seed * 7) % len(moves)
    b = Board()
    for m in moves[:k]:
        b.push(m)
    return b, moves[k - 1]


def grid_of(img):
    return 0.0, 0.0, img.shape[1] / 8, img.shape[0] / 8


def blend(img, mask, colour, alpha):
    """img with colour drawn over it where mask is 1, at opacity alpha (a tint over the piece and square alike)."""
    out = img.astype(np.float32)
    m = (mask.astype(np.float32) * alpha)[..., None]
    out = out * (1 - m) + np.float32(colour) * m
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def square_mask(img, cells, c=int(CELL)):
    mask = np.zeros(img.shape[:2], np.float32)
    for cl in cells:
        row, col = divmod(int(cl), 8)
        mask[row * c:(row + 1) * c, col * c:(col + 1) * c] = 1.0
    return mask


def cells_holding(board, letters, white_at="bottom"):
    o = Orientation(white_at)
    return [int(o.cell_of_sq[s]) for s in range(64) if board.squares[s] in letters]


def wrong_sure(reading, board, white_at="bottom"):
    """[(square, read, truth)] for every square read sure as something else than the position has."""
    o = Orientation(white_at)
    got = reading.squares(white_at)
    return [(s, got[s], board.squares[s]) for s in range(64)
            if reading.sure[int(o.cell_of_sq[s])] and got[s] != board.squares[s]]


def learn(theme, seed=21, coords=True):
    rng = np.random.default_rng(seed)
    img = noisy(render(theme, Board(), "bottom", CELL, coords=coords), rng)
    look = P.learn(img, grid_of(img), Board(), "bottom")
    assert look.complete and P.check(img, grid_of(img), look, Board(), "bottom")
    return look, rng


# ---- FINDINGS ------------------------------------------------------------------------------------------------------
class TestFindingsTints(Timed, unittest.TestCase):
    """Tints drawn over the piece and its square alike, which the reader says it handles."""

    def test_f1_light_tint_over_the_piece_turns_a_black_pawn_white(self):
        """White at 30 % or grey at 50 % drawn over the squares that hold black pawns (a premove or hover mark in a
        light colour): no square may be read sure as something else. It is: 'p' is read as 'P', sure."""
        for theme, colour, alpha in (("green_board", (255, 255, 255), 0.3), ("grey", (255, 255, 255), 0.3),
                                     ("blue", (128, 128, 128), 0.5), ("contrast", (128, 128, 128), 0.5)):
            with self.subTest(theme=theme, colour=colour, alpha=alpha):
                look, rng = learn(theme)
                bad = []
                for seed in (200, 201, 203):
                    b, last = position(seed)
                    img = render(theme, b, "bottom", CELL, last)
                    img = noisy(blend(img, square_mask(img, cells_holding(b, "p")), colour, alpha), rng)
                    bad += wrong_sure(P.read(img, grid_of(img), look), b)
                self.assertEqual(bad, [], f"{theme}: read wrongly as sure (square, read, truth)")

    def test_f2_heavy_highlight_in_the_theme_colour_over_the_piece(self):
        """The theme's own highlight colour drawn over the piece at 60 to 70 % opacity: OVER_MIN says a tint that
        leaves 30 % of the contrast is allowed, so this is inside the model. 'p' is read as 'P', sure."""
        for theme, colour, alpha in (("brown_board", (0, 255, 255), 0.7), ("blue", (0, 255, 255), 0.7),
                                     ("green_board", (0, 0, 255), 0.6), ("grey", (0, 0, 255), 0.6)):
            with self.subTest(theme=theme, colour=colour, alpha=alpha):
                look, rng = learn(theme)
                bad = []
                for seed in (200, 202, 203):
                    b, last = position(seed)
                    img = render(theme, b, "bottom", CELL, last)
                    img = noisy(blend(img, square_mask(img, cells_holding(b, "p")), colour, alpha), rng)
                    bad += wrong_sure(P.read(img, grid_of(img), look), b)
                self.assertEqual(bad, [], f"{theme}: read wrongly as sure (square, read, truth)")

    def test_f3_light_veil_over_the_whole_board(self):
        """A light veil over the whole board, as a page dims under a dialog: Look.fits says no, but read() reads on
        and calls squares sure that are wrong (black pawns as white pawns at 30 %, white pieces as empty at 60 %).
        A dark veil at 50 % is read without a wrong sure square."""
        for theme in ("green_board", "brown_board", "grey"):
            look, rng = learn(theme)
            for colour, alpha in (((255, 255, 255), 0.3), ((255, 255, 255), 0.6), ((0, 0, 0), 0.5)):
                with self.subTest(theme=theme, colour=colour, alpha=alpha):
                    bad = []
                    for seed in (200, 201):
                        b, last = position(seed)
                        img = render(theme, b, "bottom", CELL, last)
                        img = noisy(blend(img, np.ones(img.shape[:2], np.float32), colour, alpha), rng)
                        fits = look.fits(P.square_colours(img, grid_of(img)))
                        bad += [(fits,) + w for w in wrong_sure(P.read(img, grid_of(img), look), b)]
                    self.assertEqual(bad, [], f"{theme}: read wrongly as sure (fits, square, read, truth)")


class TestFindingsFiles(Timed, unittest.TestCase):
    """Stored looks with the right shapes but damaged or foreign values: load() lets them in."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        shutil.rmtree(TMP, ignore_errors=True)
        os.makedirs(TMP)
        cls.look, rng = learn("brown_board", 7)
        cls.look.created = 1_700_000_000.0
        path = P.save(cls.look, TMP)
        with np.load(path) as z:
            cls.fields = {k: z[k] for k in z.files}
        b, last = position(70)
        cls.board = b
        cls.pic = noisy(render("brown_board", b, "bottom", CELL, last), rng)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)
        super().tearDownClass()

    def variant(self, name, **kw):
        fields = dict(self.fields)
        fields.update(kw)
        path = os.path.join(TMP, f"pjas_{name}.npz")
        np.savez_compressed(path, **fields)
        return path

    def test_f4_zone_covering_every_pixel_crashes_read(self):
        """A look whose zone says every pixel is never compared: load() takes it, and read() must either read it
        with nothing sure or load() must refuse it. Instead read() raises IndexError."""
        path = self.variant("zone_all", zone=np.packbits(np.ones(P.CELL * P.CELL, bool)))
        try:
            look = P.load(path)
        except ValueError:
            return                                              # refused: fine
        try:
            r = P.read(self.pic, grid_of(self.pic), look)
        except ValueError:
            return                                              # refused at read: fine
        except Exception as exc:
            self.fail(f"read() crashed on a loaded look: {type(exc).__name__}: {exc}")
        self.assertFalse(r.sure.any())

    def test_f5_absurd_blur_or_ink_values_read_wrong_squares_sure(self):
        """A look file whose blur is a million px squared, or whose ink is the largest value the file can hold: the
        shapes are right, so load() takes it, and read() then calls many squares sure that are wrong."""
        for name, kw in (("huge_blur", dict(blur=np.float32(1e6))),
                         ("ink_max", dict(ink=np.full(self.fields["ink"].shape, 65535, np.uint16)))):
            with self.subTest(name=name):
                path = self.variant(name, **kw)
                try:
                    look = P.load(path)
                except ValueError:
                    continue                                    # refused: fine
                r = P.read(self.pic, grid_of(self.pic), look)
                self.assertEqual(wrong_sure(r, self.board), [], f"{name}: read wrongly as sure")


class TestFindingsEdge(Timed, unittest.TestCase):
    def test_f6_start_position_learned_with_the_wrong_white_edge(self):
        """The start position with White at the bottom, learned as if White were at the top: the kings and queens
        swap labels and so do the colours, but every type keeps its shape, so check() passes and nothing in the
        look says it is wrong. A mid-game position then reads every square sure with 30 of them wrong. The reader
        cannot tell this from the start position alone; the caller must take the edge from the detector, never
        from a guess or a stale setting. With White at the left or the right, check() does refuse."""
        rng = np.random.default_rng(1)
        img = noisy(render("brown_board", Board(), "bottom", CELL), rng)
        for wrong_edge in ("left", "right"):
            with self.subTest(edge=wrong_edge):
                look = P.learn(img, grid_of(img), Board(), wrong_edge)
                self.assertFalse(P.check(img, grid_of(img), look, Board(), wrong_edge))
        look = P.learn(img, grid_of(img), Board(), "top")
        chk = P.check(img, grid_of(img), look, Board(), "top")
        b, last = position(3)
        pic = noisy(render("brown_board", b, "bottom", CELL, last), rng)
        bad = wrong_sure(P.read(pic, grid_of(pic), look), b)
        self.assertFalse(chk and bad, f"check passed with the wrong edge, then {len(bad)} wrong sure squares: "
                                      f"{bad[:5]}")


# ---- held ground -------------------------------------------------------------------------------------------------
class TestHeld(Timed, unittest.TestCase):
    """Attacks the reader withstands: no wrong sure square. Kept so a later change does not lose this ground."""

    def test_marks_drawn_over_the_pieces(self):
        """Rings, square frames and thick arrows at 80 % opacity, as right-click marks are drawn, on brown_board."""
        look, rng = learn("brown_board")
        c = int(CELL)
        for seed in (210, 211):
            b, last = position(seed)
            base = render("brown_board", b, "bottom", CELL, last)
            for kind in ("ring", "frame", "arrow"):
                with self.subTest(seed=seed, kind=kind):
                    mask = np.zeros(base.shape[:2], np.float32)
                    for cl in rng.choice(64, 12, replace=False):
                        row, col = divmod(int(cl), 8)
                        x0, y0 = col * c, row * c
                        if kind == "ring":
                            cv2.circle(mask, (x0 + c // 2, y0 + c // 2), int(c * 0.44), 1.0, 3, cv2.LINE_AA)
                        elif kind == "frame":
                            cv2.rectangle(mask, (x0 + 1, y0 + 1), (x0 + c - 2, y0 + c - 2), 1.0, 3)
                    if kind == "arrow":
                        for _ in range(4):
                            a, d = rng.choice(64, 2, replace=False)
                            cv2.arrowedLine(mask, (int(a % 8) * c + c // 2, int(a // 8) * c + c // 2),
                                            (int(d % 8) * c + c // 2, int(d // 8) * c + c // 2), 1.0, 9,
                                            cv2.LINE_AA, tipLength=0.3)
                    img = noisy(blend(base, mask, (0, 128, 21), 0.8), rng)
                    self.assertEqual(wrong_sure(P.read(img, grid_of(img), look), b), [])

    def test_dragged_piece_over_an_occupied_square(self):
        """A piece drawn half a square off, over a square that holds another piece: the covered square is never
        sure as a wrong letter."""
        look, rng = learn("green_board")
        c = int(CELL)
        for seed in (220, 221):
            b, last = position(seed)
            base = render("green_board", b, "bottom", CELL, last)
            occupied = cells_holding(b, "KQRBNPkqrbnp")
            for p, (dx, dy) in zip("QkNbRp", ((c // 2, 0), (0, c // 2), (c // 2, c // 2), (c // 3, c // 4),
                                               (c * 3 // 4, c // 5), (c // 4, c * 3 // 4))):
                cl = int(rng.choice(occupied))
                row, col = divmod(cl, 8)
                x, y = min(col * c + dx, 7 * c), min(row * c + dy, 7 * c)
                img = noisy(synth.draw_piece(base, p, x, y, c), rng)
                self.assertEqual(wrong_sure(P.read(img, grid_of(img), look), b), [], f"seed {seed} {p} at {x, y}")

    def test_zoomed_out_board(self):
        """At 0.4 and 0.5 times the learning size (13 and 16 px squares) nothing is sure and wrong."""
        for theme in ("brown_board", "grey"):
            look, rng = learn(theme)
            for k in (0.4, 0.5):
                for seed in (230, 231):
                    with self.subTest(theme=theme, k=k, seed=seed):
                        b, last = position(seed)
                        img = noisy(render(theme, b, ("bottom", "top")[seed % 2], CELL * k, last), rng)
                        self.assertEqual(wrong_sure(P.read(img, grid_of(img), look), b, ("bottom", "top")[seed % 2]),
                                         [])

    def test_unequal_cell_sides_and_crossed_coordinates(self):
        """A grid of 31 by 34 px squares (a browser zoom that rounds), and coordinates shown but not learned or
        learned but not shown."""
        look, rng = learn("brown_board")
        b, last = position(240)
        img = render("brown_board", b, "bottom", CELL, last)
        img = noisy(cv2.resize(img, (8 * 31, 8 * 34), interpolation=cv2.INTER_AREA), rng)
        self.assertEqual(wrong_sure(P.read(img, (0.0, 0.0, 31.0, 34.0), look), b), [])
        for theme in ("green_board", "contrast"):
            for learned_coords in (True, False):
                with self.subTest(theme=theme, learned_coords=learned_coords):
                    look, rng = learn(theme, coords=learned_coords)
                    for seed in (241, 242):
                        b, last = position(seed)
                        img = noisy(render(theme, b, "bottom", CELL, last, coords=not learned_coords), rng)
                        self.assertEqual(wrong_sure(P.read(img, grid_of(img), look), b), [])

    def test_load_all_skips_a_folder_named_like_a_look(self):
        """A directory whose name looks like a look file is skipped with a log line, not a crash."""
        shutil.rmtree(TMP, ignore_errors=True)
        os.makedirs(os.path.join(TMP, "pjas_000000_ffffff_20200101_000000.npz"))
        try:
            lines = []
            self.assertEqual(P.load_all(TMP, lines.append), [])
            self.assertEqual(len(lines), 1)
        finally:
            shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
