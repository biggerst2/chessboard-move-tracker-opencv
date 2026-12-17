"""Partial moves, hands, rook-first castling, two plies at once, take-backs, promotion swap, check glow."""
import unittest

import numpy as np

from helpers import CRAFTED, OPERA, Timed, assert_reconstructed, config_for, run_frames, run_game
from chess_tracker.movegen import Board, sq_index
from chess_tracker.synth import (FrameMaker, condition_theme, draw_piece, game_frames, hand_overlay, random_game,
                                 render_for)
from chess_tracker.tracker import MoveTracker


class Scene:
    """Hand-built frame lists: render_position (+ CameraSim) for any board, fed straight to a tracker."""

    def __init__(self, condition="camera", seed=3):
        self.condition = condition
        self.maker = FrameMaker(condition, seed)
        self.theme = condition_theme(condition, seed)
        self.settled = 4 if condition == "camera" else 3
        self.tracker = MoveTracker(self.maker.corners, config_for(condition))
        self.events = []
        self.board = Board()
        self.show(self.image(self.board), 6)

    def image(self, board, last=None):
        return render_for(board, self.condition, self.theme, "bottom", last)

    def show(self, img, n=None):
        ev = run_frames(self.tracker, (self.maker(img) for _ in range(n or self.settled)))
        self.events += ev
        return ev

    def push(self, move, n=None):
        self.board.push(move)
        return self.show(self.image(self.board, move), n)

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


def moves_of(events):
    return [e.uci for e in events if e.kind == "move"]


def kinds(events, kind):
    return [e for e in events if e.kind == kind]


def ambiguous_alternatives(base, m1, m2):
    """Other legal pairs (queen promotions only, as the tracker) with the same changed cells and occupancy."""
    def signature(seq):
        b = base.copy()
        for m in seq:
            b.push(m)
        return tuple(x != y for x, y in zip(base.squares, b.squares)), tuple(p != "." for p in b.squares)

    want = signature((m1, m2))
    changed = {s for s in range(64) if want[0][s]}
    alts = []
    for a in base.legal_moves():
        if a.promo not in (None, "q") or a.from_sq not in changed:
            continue
        b1 = base.copy()
        b1.push(a)
        for c in b1.legal_moves():
            if c.promo in (None, "q") and c.from_sq in changed and (a, c) != (m1, m2) and signature((a, c)) == want:
                alts.append((a, c))
    return alts


def pair_text(base, seq):
    b, out = base.copy(), []
    for m in seq:
        out.append(b.san(m))
        b.push(m)
    return " ".join(out)


class TestRobustness(Timed, unittest.TestCase):
    # 1 / 9 -------------------------------------------------------------------------------------
    def lifted_piece(self, condition):
        sc = Scene(condition)
        self.assertEqual(moves_of(sc.push(sc.board.parse_san("e4"))), ["e2e4"])
        self.assertEqual(moves_of(sc.show(sc.image(sc.with_squares(e7=".")), 8)), [])
        self.assertEqual(moves_of(sc.push(sc.board.parse_san("e5"))), ["e7e5"])
        sc.push(sc.board.parse_san("Nf3"))
        self.assertEqual(moves_of(sc.show(sc.image(sc.with_squares(d7=".")), 8)), [])
        self.assertEqual([m.uci() for m in sc.tracker.moves], ["e2e4", "e7e5", "g1f3"])
        self.assertEqual(kinds(sc.events, "retract") + kinds(sc.events, "reanchor"), [])

    def test_lifted_piece_camera(self):
        self.lifted_piece("camera")

    def test_lifted_piece_screen(self):
        self.lifted_piece("clean")

    def test_dragged_piece(self):
        """Screen drag: g8 empty, the knight under the cursor straddles f6/g6/f5/g5 -> no move fits, wait."""
        sc = Scene("highlight", seed=0)
        e4 = sc.board.parse_san("e4")
        sc.push(e4)
        dragged = draw_piece(sc.image(sc.with_squares(g8="."), e4), "n", int(5.5 * 32), int(2.5 * 32))
        ev = sc.show(dragged, 8)
        self.assertEqual(moves_of(ev), [])
        self.assertGreaterEqual(len(kinds(ev, "uncertain")), 1)
        self.assertEqual(moves_of(sc.push(sc.board.parse_san("Nf6"))), ["g8f6"])

    # 2 -----------------------------------------------------------------------------------------
    def test_capture_in_progress(self):
        sc = Scene("camera")
        self.assertEqual(moves_of(sc.play(OPERA[:7])), [m.uci() for m in OPERA[:7]])  # ... 4. dxe5
        self.assertEqual(moves_of(sc.show(sc.image(sc.with_squares(f3=".")), 8)), [])
        self.assertEqual(moves_of(sc.show(sc.image(sc.with_squares(f3=".", g4=".")), 8)), [])
        self.assertEqual(moves_of(sc.push(OPERA[7])), ["g4f3"])
        self.assertEqual(len(sc.tracker.moves), 8)

    # 3 / 9 -------------------------------------------------------------------------------------
    def rook_first_castling(self, condition):
        sc = Scene(condition)
        sc.play(CRAFTED[:6])
        rook_only = sc.image(sc.with_squares(h1=".", f1="R"))
        ev = sc.show(rook_only, 3)
        ev += sc.push(sc.board.parse_san("O-O"))
        self.assertEqual(moves_of(ev), ["e1g1"])
        self.assertNotIn("h1f1", moves_of(sc.events))
        # counter-test: a real rook move is still tracked after the confirmation delay
        sc2 = Scene(condition)
        sc2.play(CRAFTED[:6])
        self.assertEqual(moves_of(sc2.show(rook_only, 8)), ["h1f1"])

    def test_rook_first_castling_camera(self):
        self.rook_first_castling("camera")

    def test_rook_first_castling_screen(self):
        self.rook_first_castling("clean")

    def test_correction_path(self):
        """Without the confirmation delay Rf1 is committed; the king move then reads as take-back + O-O."""
        sc = Scene("clean")
        sc.tracker.config.confirm_frames_suspicious = 1
        sc.play(CRAFTED[:6])
        ev = sc.show(sc.image(sc.with_squares(h1=".", f1="R")), 3)
        self.assertEqual(moves_of(ev), ["h1f1"])
        ev = sc.push(sc.board.parse_san("O-O"))
        self.assertEqual([(e.kind, e.uci, e.plies) for e in ev], [("retract", "", 1), ("move", "e1g1", 0)])
        self.assertEqual(moves_of(sc.push(CRAFTED[7])), [CRAFTED[7].uci()])  # 4...O-O, read against the new rep
        self.assertEqual([m.uci() for m in sc.tracker.moves], [m.uci() for m in CRAFTED[:8]])

    # 4 -----------------------------------------------------------------------------------------
    def test_hand_between_positions(self):
        tracker, events = run_game(OPERA, "camera", 4, hand_frames=2)
        assert_reconstructed(self, tracker, events, OPERA)

    def test_resting_hand(self):
        sc = Scene("camera")
        sc.push(sc.board.parse_san("e4"))
        cells = [(1, 3), (1, 4), (1, 5), (2, 3), (2, 4)]
        hand = hand_overlay(sc.image(sc.board), cells, np.random.default_rng(5))
        ev = sc.show(hand, 6)
        self.assertGreaterEqual(len(kinds(ev, "uncertain")), 1)
        self.assertEqual(moves_of(ev), [])
        self.assertEqual(moves_of(sc.push(sc.board.parse_san("e5"))), ["e7e5"])

    # 5 -----------------------------------------------------------------------------------------
    def test_two_plies_between_stable_frames(self):
        for seed in (11, 12, 13):
            with self.subTest(seed=seed):
                moves = random_game(seed)
                b, first = Board(), None
                for i in range(0, len(moves) - 1, 2):
                    alts = ambiguous_alternatives(b, moves[i], moves[i + 1])
                    if alts:
                        first = (i, b.copy(), alts)
                        break
                    b.push(moves[i])
                    b.push(moves[i + 1])
                if first is None:
                    tracker, events = run_game(moves, "highlight", seed, pairs=True)
                    assert_reconstructed(self, tracker, events, moves)
                    continue
                i, base, alts = first
                maker = FrameMaker("highlight", seed)
                tracker = MoveTracker(maker.corners, config_for("highlight"))
                frames = list(game_frames(moves[:i + 2], "highlight", seed, pairs=True, maker=maker))
                events = run_frames(tracker, (f for f, k in frames if k <= i))
                assert_reconstructed(self, tracker, events, moves[:i])
                tail = run_frames(tracker, (f for f, k in frames if k > i))
                self.assertEqual(moves_of(tail), [])
                unc = kinds(tail, "uncertain")
                self.assertGreaterEqual(len(unc), 1)
                texts = [t for t, _ in unc[0].candidates]
                self.assertIn(pair_text(base, moves[i:i + 2]), texts)
                self.assertTrue(any(pair_text(base, a) in texts for a in alts), (texts, alts))
                # the operator picks the right candidate by hand
                picked = tracker.resolve(texts.index(pair_text(base, moves[i:i + 2])))
                self.assertEqual(moves_of(picked), [m.uci() for m in moves[i:i + 2]])
                self.assertEqual(tracker.state, "tracking")

    # 6 -----------------------------------------------------------------------------------------
    def test_take_back(self):
        sc = Scene("camera")
        sc.play(OPERA[:5])
        p4 = Board()
        for m in OPERA[:4]:
            p4.push(m)
        ev = sc.show(sc.image(p4, OPERA[3]))
        self.assertEqual([(e.kind, e.plies) for e in ev], [("retract", 1)])
        self.assertEqual(len(sc.tracker.moves), 4)
        sc.board = p4.copy()
        self.assertEqual(moves_of(sc.push(OPERA[4])), ["d2d4"])
        self.assertEqual(moves_of(sc.push(OPERA[5])), ["c8g4"])
        ev = sc.show(sc.image(p4, OPERA[3]))
        self.assertEqual([(e.kind, e.plies) for e in ev], [("retract", 2)])
        self.assertEqual([m.uci() for m in sc.tracker.moves], [m.uci() for m in OPERA[:4]])
        self.assertEqual(kinds(sc.events, "uncertain"), [])

    # 7 -----------------------------------------------------------------------------------------
    def test_promotion_swap(self):
        sc = Scene("camera")
        sc.play(CRAFTED[:18])
        promo = CRAFTED[18]  # 10. bxa8=Q, first shown with the pawn still on a8
        self.assertEqual(promo.uci(), "b7a8q")
        sc.board.push(promo)
        ev = sc.show(sc.image(sc.with_squares(a8="P"), promo))
        self.assertEqual(moves_of(ev), ["b7a8q"])
        ev = sc.show(sc.image(sc.board, promo))
        self.assertEqual([e.kind for e in ev], ["reanchor"])
        self.assertEqual(moves_of(sc.push(CRAFTED[19])), ["c8b7"])
        self.assertEqual(kinds(sc.events, "uncertain"), [])
        self.assertEqual(len(sc.tracker.moves), 20)

    # 8 -----------------------------------------------------------------------------------------
    def test_check_glow(self):
        sc = Scene("highlight", seed=2)
        sc.play(OPERA[:21])  # 11. Bxb5+ is rendered with the red glow on e8
        self.assertTrue(sc.board.in_check())
        self.assertEqual(moves_of(sc.push(OPERA[21])), ["b8d7"])
        self.assertEqual(kinds(sc.events, "uncertain"), [])
        self.assertEqual([m.uci() for m in sc.tracker.moves], [m.uci() for m in OPERA[:22]])


if __name__ == "__main__":
    unittest.main()
