"""Adversarial review: cases outside the spec's own test list. Tests marked FINDING fail against the delivered code."""
import unittest

import cv2
import numpy as np

from helpers import CRAFTED, OPERA, Timed, config_for, run_frames
from chess_tracker.movegen import Board, Move, sq_index
from chess_tracker.synth import (CameraSim, FrameMaker, THEMES, THEME_NAMES, _glyph_masks, cell_of, draw_piece,
                                 hand_overlay, random_game, render_position)
from chess_tracker.tracker import MoveTracker, TrackerConfig

CELL = 32


def uci(moves):
    return [m.uci() for m in moves]


def mv(events):
    return [e.uci for e in events if e.kind == "move"]


def kinds(events, kind):
    return [e for e in events if e.kind == kind]


def play_san(board, *sans):
    for s in sans:
        board.push(board.parse_san(s))
    return board


class Scene:
    """Frames from render_position (+ CameraSim) with a chosen theme, view, camera and per-frame post-process."""

    def __init__(self, condition="camera", seed=3, theme=None, white_at="bottom", post=None, cam=None, corners=None,
                 config=None, start_frames=6):
        self.condition, self.white_at = condition, white_at
        self.maker = FrameMaker(condition, seed)
        if cam is not None:
            self.maker.cam = cam
        self.theme = theme or ("brown_board" if condition != "camera" else ("brown_board", "grey")[seed % 2])
        self.settled = 4 if condition == "camera" else 3
        self.post = post or (lambda img: img)
        self.tracker = MoveTracker(self.maker.corners if corners is None else corners, config or config_for(condition))
        self.events, self.board = [], Board()
        self.show(self.render(self.board), start_frames)

    def render(self, board, last=None):
        hl = self.condition == "highlight"
        return render_position(board, self.theme, self.white_at, last_move=last if hl else None, coords=hl, check_glow=hl)

    def show(self, img, n=None):
        ev = run_frames(self.tracker, (self.post(self.maker(img)) for _ in range(n or self.settled)))
        self.events += ev
        return ev

    def push(self, move, n=None):
        if isinstance(move, str):
            move = self.board.parse_san(move)
        self.board.push(move)
        return self.show(self.render(self.board, move), n)

    def play(self, moves):
        ev = []
        for m in moves:
            ev += self.push(m)
        return ev

    def with_squares(self, **changes):
        b = self.board.copy()
        for name, piece in changes.items():
            b.squares[sq_index(name)] = piece
        return b

    def moves(self):
        return uci(self.tracker.moves)


def render_under_highlight(board, theme, last, white_at="bottom"):
    """Real brown_board / green-board: the last-move tint is painted under the piece, not over it."""
    b = board.copy()
    piece = b.squares[last.to_sq]
    b.squares[last.to_sq] = "."
    img = render_position(b, theme, white_at, last_move=last, coords=True, check_glow=True)
    r, c = cell_of(last.to_sq, white_at)
    return draw_piece(img, piece, c * CELL, r * CELL, CELL)


def nudged(board, theme, sq, dx, dy):
    """The piece on sq drawn displaced by (dx, dy) cells; nothing else changes."""
    b = board.copy()
    piece = b.squares[sq]
    b.squares[sq] = "."
    img = render_position(b, theme, coords=False)
    r, c = cell_of(sq)
    return draw_piece(img, piece, int(c * CELL + dx * CELL), int(r * CELL + dy * CELL), CELL)


def render_tall(board, theme, height, base=0.8):
    """Pieces as sprites `height` cells tall standing at 0.8 of their cell, leaning away from a camera at the
    bottom edge: the top spills (height - base) cells into the cell behind."""
    light, dark, _, _ = THEMES[theme]
    n = 8 * CELL
    img = np.empty((n, n, 3), np.float32)
    for sq in range(64):
        r, c = cell_of(sq)
        img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = dark if (sq % 8 + sq // 8) % 2 == 0 else light
    H = int(round(height * CELL))
    for row in range(8):
        for col in range(8):
            p = board.squares[next(s for s in range(64) if cell_of(s) == (row, col))]
            if p == ".":
                continue
            fill, outline = _glyph_masks(p, CELL)
            fill = cv2.resize(fill, (CELL, H), interpolation=cv2.INTER_LINEAR)
            y1 = int(round(row * CELL + base * CELL))
            y0 = y1 - H
            cut = max(0, -y0)
            reg = img[y0 + cut:y1, col * CELL:(col + 1) * CELL]
            fm = fill[cut:][..., None]
            if p.isupper():
                om = cv2.resize(outline, (CELL, H), interpolation=cv2.INTER_LINEAR)[cut:][..., None]
                reg[:] = (reg * (1 - fm) + 255.0 * fm) * (1 - om)
            else:
                reg[:] = reg * (1 - fm)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def strong_cam(seed, narrow):
    """CameraSim whose top edge is `narrow` (0..1) shorter than the bottom edge (spec: 10-30%)."""
    cam = CameraSim(seed)
    w, h = cam.canvas
    bw = min(w * 0.62, h * 0.82)
    tw, bh = bw * (1 - narrow), bw * 0.78
    cx, cy = w / 2, h / 2
    quad = np.float32([[cx - tw / 2, cy - bh / 2], [cx + tw / 2, cy - bh / 2], [cx + bw / 2, cy + bh / 2],
                       [cx - bw / 2, cy + bh / 2]])
    cam.corners = quad
    cam.H = cv2.getPerspectiveTransform(np.float32([[0, 0], [255, 0], [255, 255], [0, 255]]), quad)
    return cam


class Post:
    """Switchable per-frame transform: an affine warp of the whole frame (camera bump) or a tone change."""

    def __init__(self):
        self.M = self.tone = None

    def __call__(self, img):
        if self.M is not None:
            img = cv2.warpAffine(img, self.M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        if self.tone is not None:
            img = np.clip(self.tone(img.astype(np.float32)) + 0.5, 0, 255).astype(np.uint8)
        return img


def shift_matrix(dx, dy):
    return np.float32([[1, 0, dx], [0, 1, dy]])


class TestTakeBacks(Timed, unittest.TestCase):
    """Take-backs without an intermediate stable frame (the piece goes back and the new move follows at once)."""

    def two_ply_takeback_then_new_move(self, condition):
        sc = Scene(condition)
        sc.play(["e4", "e5", "Bc4", "Bc5"])
        self.assertEqual(sc.moves(), ["e2e4", "e7e5", "f1c4", "f8c5"])
        truth = play_san(Board(), "e4", "e5", "Bb5")      # both bishop moves taken back, 3. Bb5 played instead
        sc.show(sc.render(truth))
        self.assertNotIn("c4b5", mv(sc.events), f"the take-back was committed as 'Bb5 Bf8': {sc.moves()}")
        self.assertIn(sc.moves(), (["e2e4", "e7e5", "f1b5"], ["e2e4", "e7e5", "f1c4", "f8c5"]))

    def test_two_ply_takeback_then_new_move_screen(self):  # FINDING F1
        self.two_ply_takeback_then_new_move("clean")

    def test_two_ply_takeback_then_new_move_camera(self):  # FINDING F1
        self.two_ply_takeback_then_new_move("camera")

    def test_one_ply_takeback_then_new_move_and_reply(self):  # FINDING F2
        """3. Bc4 taken back, 3. Bb5 Nc6 played before the board settles: the record must not read Bc4 Nc6 Bb5."""
        sc = Scene("clean")
        sc.play(["e4", "e5", "Bc4"])
        truth = play_san(Board(), "e4", "e5", "Bb5", "Nc6")
        sc.show(sc.render(truth))
        self.assertIn(sc.moves(), (["e2e4", "e7e5", "f1b5", "b8c6"], ["e2e4", "e7e5", "f1c4"]), sc.moves())

    def test_one_ply_takeback_then_new_move_same_side(self):
        """3. Bc4 taken back and 3. Bb5 played before the board settles: retract + Bb5 (passes)."""
        for condition in ("clean", "camera"):
            with self.subTest(condition=condition):
                sc = Scene(condition)
                sc.play(["e4", "e5", "Bc4"])
                ev = sc.show(sc.render(play_san(Board(), "e4", "e5", "Bb5")))
                self.assertEqual([(e.kind, e.uci, e.plies) for e in ev], [("retract", "", 1), ("move", "f1b5", 0)])


class TestOnlineBoards(Timed, unittest.TestCase):
    def test_highlight_painted_under_the_piece(self):  # FINDING F3
        """BrownBoard and green-board paint the last-move tint under the piece. Every theme, Opera plies 1-12."""
        for theme in THEME_NAMES:
            with self.subTest(theme=theme):
                maker = FrameMaker("highlight", 5)
                tr = MoveTracker(maker.corners, TrackerConfig())
                board, events = Board(), []
                events += run_frames(tr, (maker(render_position(board, theme)) for _ in range(6)))
                for m in OPERA[:12]:
                    board.push(m)
                    events += run_frames(tr, (maker(render_under_highlight(board, theme, m)) for _ in range(3)))
                self.assertEqual(mv(events), uci(OPERA[:12]), f"{theme}: {[e.message for e in kinds(events, 'uncertain')][:2]}")

    def test_selection_dots_then_move(self):
        """A selected knight with brown_board legal-move dots, stable for 6 frames, then the move (passes)."""
        sc = Scene("highlight", seed=0)
        e4 = sc.board.parse_san("e4")
        sc.push(e4)
        img = sc.render(sc.board, e4).copy()
        for m in sc.board.legal_moves():
            if m.from_sq == sq_index("g8"):
                r, c = cell_of(m.to_sq)
                cv2.circle(img, (c * CELL + 16, r * CELL + 16), 5, (60, 60, 60), -1, cv2.LINE_AA)
        r, c = cell_of(sq_index("g8"))
        cell = img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
        cell[:] = (cell * 0.6 + np.float32((0, 199, 155)) * 0.4).astype(np.uint8)
        self.assertEqual(mv(sc.show(img, 6)), [])
        self.assertEqual(mv(sc.push("Nf6")), ["g8f6"])

    def test_cursor_resting_on_empty_square(self):
        """A mouse pointer resting on d5 while Nf6 is played: no wrong commit; commits once it leaves (passes)."""
        sc = Scene("clean", seed=0)
        sc.push("e4")
        nf6 = sc.board.parse_san("Nf6")
        sc.board.push(nf6)
        img = sc.render(sc.board, nf6).copy()
        r, c = cell_of(sq_index("d5"))
        pts = np.int32([[c * CELL + 12, r * CELL + 10], [c * CELL + 12, r * CELL + 26], [c * CELL + 16, r * CELL + 22],
                        [c * CELL + 23, r * CELL + 20]])
        cv2.fillPoly(img, [pts], (255, 255, 255))
        cv2.polylines(img, [pts], True, (0, 0, 0), 1)
        self.assertEqual(mv(sc.show(img, 6)), [])
        self.assertEqual(mv(sc.show(sc.render(sc.board, nf6))), ["g8f6"])

    def test_en_passant_pair_is_reported_ambiguous_and_resolvable(self):
        """f7-f5 e5xf6 e.p. in one stable frame equals f7-f6 e5xf6 in cells and occupancy: honest uncertain, then
        resolve() commits the operator's pick (passes; spec-allowed)."""
        sc = Scene("clean", seed=2)
        sc.play(["e4", "a6", "e5", "a5", "Nc3"])
        truth = sc.board.copy()
        play_san(truth, "f5", "exf6")
        ev = sc.show(sc.render(truth))
        self.assertEqual(mv(ev), [])
        unc = kinds(ev, "uncertain")
        self.assertEqual(len(unc), 1)
        texts = [t for t, _ in unc[0].candidates]
        self.assertIn("f5 exf6", texts)
        self.assertEqual(mv(sc.tracker.resolve(texts.index("f5 exf6"))), ["f7f5", "e5f6"])
        self.assertEqual(sc.tracker.board.fen(), truth.fen())


class TestPhysicalBoard(Timed, unittest.TestCase):
    def test_camera_themes_and_views(self):
        """Themes and views the suite never puts in front of the camera (passes)."""
        for theme, white_at in (("contrast", "bottom"), ("blue", "left"), ("green_board", "right"), ("grey", "top")):
            with self.subTest(theme=theme, white_at=white_at):
                sc = Scene("camera", seed=4, theme=theme, white_at=white_at)
                sc.play(OPERA[:16])
                self.assertEqual(sc.tracker.orientation.white_edge, white_at)
                self.assertEqual(sc.moves(), uci(OPERA[:16]))
                self.assertEqual(kinds(sc.events, "uncertain"), [])

    def test_screen_views_left_right(self):
        for white_at in ("left", "right"):
            with self.subTest(white_at=white_at):
                sc = Scene("highlight", seed=1, white_at=white_at)
                sc.play(OPERA[:16])
                self.assertEqual(sc.moves(), uci(OPERA[:16]))

    def test_strong_perspective(self):
        """Top edge 55% narrower than the bottom edge (spec renders 10-30%) (passes)."""
        sc = Scene("camera", seed=8, cam=strong_cam(8, 0.55))
        sc.play(OPERA[:20])
        self.assertEqual(sc.moves(), uci(OPERA[:20]))

    def test_corner_click_error(self):
        """Calibration corners 5 px off (passes)."""
        maker = FrameMaker("camera", 11)
        corners = maker.corners + np.random.default_rng(1).uniform(-5, 5, (4, 2)).astype(np.float32)
        sc = Scene("camera", seed=11, corners=corners)
        sc.play(OPERA[:16])
        self.assertEqual(sc.moves(), uci(OPERA[:16]))

    def test_tall_pieces_spill_half_cell(self):
        """Sprites 1.35 cells tall: the top spills 0.55 cells into the cell behind (passes)."""
        self.tall_game(1.35)

    def test_tall_pieces_spill_0_7_cell(self):  # FINDING F7 (spec claims spill <= 1 cell is handled)
        self.tall_game(1.5)

    def tall_game(self, height):
        maker = FrameMaker("camera", 6)
        tr = MoveTracker(maker.corners, config_for("camera"))
        board, events = Board(), []
        events += run_frames(tr, (maker(render_tall(board, "brown_board", height)) for _ in range(6)))
        for m in OPERA[:16]:
            board.push(m)
            events += run_frames(tr, (maker(render_tall(board, "brown_board", height)) for _ in range(4)))
        self.assertEqual(mv(events), uci(OPERA[:16]), f"height {height}: {[e.message for e in kinds(events, 'uncertain')][:1]}")

    def test_king_first_castling(self):
        sc = Scene("camera")
        sc.play(CRAFTED[:6])
        ev = sc.show(sc.render(sc.with_squares(e1=".", g1="K")), 6)
        self.assertEqual(mv(ev), [])
        self.assertEqual(mv(sc.push("O-O")), ["e1g1"])

    def test_rook_first_then_king_and_reply_together(self):
        """Rook on f1 for 4 frames (one short of the suspicious delay), then the king and Black's reply at once."""
        for condition in ("clean", "camera"):
            with self.subTest(condition=condition):
                sc = Scene(condition)
                sc.play(CRAFTED[:6])
                sc.show(sc.render(sc.with_squares(h1=".", f1="R")), 4)
                truth = play_san(sc.board.copy(), "O-O", "O-O")
                sc.show(sc.render(truth))
                self.assertEqual(sc.moves(), uci(CRAFTED[:8]))

    def test_special_pairs(self):
        """Both castles, promotion + reply, capture + recapture, each in one stable frame (passes)."""
        sc = Scene("camera", seed=4)
        sc.play(CRAFTED[:6])
        truth = play_san(sc.board.copy(), "O-O", "O-O")
        self.assertEqual(mv(sc.show(sc.render(truth))), ["e1g1", "e8g8"])
        sc.board = truth
        sc.play(CRAFTED[8:18])
        truth = sc.board.copy()
        truth.push(CRAFTED[18])
        truth.push(CRAFTED[19])
        self.assertEqual(mv(sc.show(sc.render(truth))), ["b7a8q", "c8b7"])
        sc = Scene("camera", seed=4)
        sc.play(["e4", "d5"])
        truth = play_san(sc.board.copy(), "exd5", "Qxd5")
        self.assertEqual(mv(sc.show(sc.render(truth))), ["e4d5", "d8d5"])

    def test_mixed_one_and_two_plies(self):
        """A camera game where 40% of the stable frames arrive after two plies (passes)."""
        moves = random_game(21)
        rng = np.random.default_rng(21)
        sc = Scene("camera", seed=21)
        i = 0
        while i < len(moves):
            n = 2 if (rng.random() < 0.4 and i + 1 < len(moves)) else 1
            for m in moves[i:i + n]:
                sc.board.push(m)
            sc.show(sc.render(sc.board))
            i += n
        self.assertEqual(sc.moves(), uci(moves))
        self.assertEqual(kinds(sc.events, "uncertain"), [])

    def test_hand_rests_forty_frames_over_the_move(self):
        sc = Scene("camera")
        sc.push("e4")
        truth = play_san(sc.board.copy(), "e5")
        hand = hand_overlay(sc.render(truth), [cell_of(sq_index("e5")), cell_of(sq_index("e7"))], np.random.default_rng(5))
        ev = sc.show(hand, 40)
        self.assertEqual(mv(ev), [])
        self.assertGreaterEqual(len(kinds(ev, "uncertain")), 1)
        self.assertEqual(mv(sc.push("e5")), ["e7e5"])


class TestDisturbances(Timed, unittest.TestCase):
    def test_small_nudge_is_reanchored(self):
        """The e4 pawn nudged within its cell: re-anchor; Black's move with the pawn still nudged commits (passes)."""
        for frac in (0.12, 0.3):
            with self.subTest(frac=frac):
                sc = Scene("camera")
                sc.push("e4")
                ev = sc.show(nudged(sc.board, sc.theme, sq_index("e4"), 0, -frac), 6)
                self.assertEqual([e.kind for e in ev], ["reanchor"])
                sc.board.push(sc.board.parse_san("Nf6"))
                self.assertEqual(mv(sc.show(nudged(sc.board, sc.theme, sq_index("e4"), 0, -frac), 6)), ["g8f6"])

    def test_reanchored_piece_straightened_during_next_move(self):  # FINDING F5 (variant)
        """After the re-anchor the player straightens the pawn while playing Nf6: nothing ever commits again."""
        sc = Scene("camera")
        sc.push("e4")
        self.assertEqual([e.kind for e in sc.show(nudged(sc.board, sc.theme, sq_index("e4"), 0, -0.3), 6)], ["reanchor"])
        sc.push("Nf6")
        sc.show(sc.render(sc.board), 8)
        sc.push("Nc3")
        self.assertEqual(sc.moves(), ["e2e4", "g8f6", "b1c3"], [e.candidates[:2] for e in kinds(sc.events, "uncertain")][:1])

    def test_knocked_pawn_plus_move_screen(self):  # FINDING F8 (minor)
        """The e4 pawn knocked 60% toward e5, nobody touched it, Black plays Nf6: 'e4e5' must not be committed."""
        sc = Scene("clean")
        sc.push("e4")
        sc.show(nudged(sc.board, sc.theme, sq_index("e4"), 0, -0.6), 6)
        sc.board.push(sc.board.parse_san("Nf6"))
        sc.show(nudged(sc.board, sc.theme, sq_index("e4"), 0, -0.6), 6)
        self.assertNotIn("e4e5", mv(sc.events), sc.moves())

    def test_move_with_neighbour_nudged(self):  # FINDING F5
        """Black plays Nf6 and the hand nudges the c7 pawn 15% of a cell. Three plies later the pawn is put back:
        the tracker must catch up (or at least offer the true line to resolve())."""
        sc = Scene("camera")
        sc.push("e4")
        truth = ["e2e4", "g8f6", "b1c3", "d7d5"]
        for san in ("Nf6", "Nc3", "d5"):
            sc.board.push(sc.board.parse_san(san))
            sc.show(nudged(sc.board, sc.theme, sq_index("c7"), 0.15, 0), 6)
        # honest so far: nothing wrong committed (the fixed tracker may already have committed the true plies)
        self.assertEqual(sc.moves(), truth[:len(sc.moves())])
        sc.show(sc.render(sc.board), 6)
        texts = [h.text() for h in sc.tracker._last_hyps]
        self.assertTrue(sc.moves() == truth or "Nf6 Nc3 d5" in texts,
                        f"stuck: moves={sc.moves()} candidates={texts}")

    def test_exposure_affine_darkening(self):
        """Gain 0.75 between plies 8 and 9 (pure affine, no clipping) (passes)."""
        post = Post()
        sc = Scene("camera", seed=9, post=post)
        sc.play(OPERA[:8])
        post.tone = lambda f: f * 0.75
        sc.play(OPERA[8:14])
        self.assertEqual(sc.moves(), uci(OPERA[:14]))

    def test_exposure_curve_change(self):  # FINDING F6 (spec covers affine only)
        """A mild gamma change (0.75) between plies 8 and 9, no clipping: the tracker never commits again."""
        for condition in ("camera", "clean"):
            with self.subTest(condition=condition):
                post = Post()
                sc = Scene(condition, seed=9, post=post)
                sc.play(OPERA[:8])
                post.tone = lambda f: 255.0 * (f / 255.0) ** 0.75
                sc.play(OPERA[8:14])
                self.assertEqual(sc.moves(), uci(OPERA[:14]), [e.message for e in kinds(sc.events, "uncertain")][:1])

    def bumped_camera(self, M, plies=8):
        post = Post()
        sc = Scene("camera", seed=10, post=post)
        sc.play(OPERA[:4])
        post.M = M
        sc.show(sc.render(sc.board), 80)       # the operator leaves the board alone for 80 frames
        sc.play(OPERA[4:4 + plies])
        return sc

    def test_camera_bump_3px(self):
        sc = self.bumped_camera(shift_matrix(3, 2))
        self.assertEqual(sc.moves(), uci(OPERA[:12]))

    def test_camera_bump_5px(self):  # FINDING F4
        sc = self.bumped_camera(shift_matrix(5, 3))
        self.assertEqual(sc.moves(), uci(OPERA[:12]), [e.message for e in kinds(sc.events, "uncertain")][:1])

    def test_camera_bump_12px_is_reported(self):  # FINDING F4 (silent)
        """A 12 px bump is beyond the shift correction; the tracker may stay uncertain but must say so."""
        sc = self.bumped_camera(shift_matrix(12, 0))
        self.assertGreaterEqual(len(kinds(sc.events, "uncertain")), 1, "no event of any kind in 112 frames")


if __name__ == "__main__":
    unittest.main()
