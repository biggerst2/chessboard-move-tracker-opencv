"""Regression tests for the fixes after the adversarial review (SPEC section 0, items 10-17)."""
import unittest

import numpy as np

from helpers import OPERA, Timed, config_for, run_frames
from test_adversarial import Post, Scene, kinds, mv, play_san, render_tall, shift_matrix, uci
from chess_tracker import vision as V
from chess_tracker.movegen import Board
from chess_tracker.synth import FrameMaker, render_position
from chess_tracker.tracker import MoveTracker


class TestFixes(Timed, unittest.TestCase):
    def test_two_ply_takeback_and_new_move(self):
        """1. Nf3 Nf6 taken back and 1. Nc3 played before the board settles: retract 2 + Nc3, Black to move."""
        for condition in ("clean", "camera"):
            with self.subTest(condition=condition):
                sc = Scene(condition)
                sc.play(["Nf3", "Nf6"])
                ev = sc.show(sc.render(play_san(Board(), "Nc3")))
                self.assertEqual([(e.kind, e.uci, e.plies) for e in ev], [("retract", "", 2), ("move", "b1c3", 0)])
                self.assertEqual(sc.tracker.board.turn, "b")

    def test_takeback_lookalikes_are_offered_and_resolvable(self):
        """A forward pair and a take-back line that give the same picture: uncertain with both, resolve() repairs."""
        cases = ((["e4", "e5", "Bc4", "Bc5"], ("e4", "e5", "Bb5"), "Bb5 Bf8", "<<<< Bb5"),
                 (["e4", "e5", "Bc4"], ("e4", "e5", "Bb5", "Nc6"), "Nc6 Bb5", "<< Bb5 Nc6"))
        for played, truth_san, forward, takeback in cases:
            with self.subTest(truth=" ".join(truth_san)):
                sc = Scene("clean")
                sc.play(played)
                truth = play_san(Board(), *truth_san)
                ev = sc.show(sc.render(truth))
                self.assertEqual(mv(ev), [])
                texts = [t for t, _ in kinds(ev, "uncertain")[0].candidates]
                self.assertIn(forward, texts)
                self.assertIn(takeback, texts)
                sc.tracker.resolve(texts.index(takeback))
                self.assertEqual(sc.tracker.board.fen(), truth.fen())

    def test_later_moves_settle_a_lookalike(self):
        """Nobody calls resolve(): the next pictures prove which line happened (the side to move differs)."""
        cases = ((["e4", "e5", "Bc4", "Bc5"], ("e4", "e5", "Bb5"), [("Nc6",)]),        # it was the take-back
                 (["e4", "e5", "Bc4"], ("e4", "e5", "Bb5", "Nc6"), [("Nf3",)]),         # it was the take-back
                 (["e4", "e5", "Bc4"], ("e4", "e5", "Bc4", "Nc6", "Bb5"), [("Nf6",)]),  # it was the pair
                 # a further pair fits both lines (in either order); the single ply after it decides
                 (["e4", "e5", "Bc4"], ("e4", "e5", "Bc4", "Nc6", "Bb5"), [("Nf6", "Nf3"), ("Nxe4",)]))
        for condition in ("clean", "camera"):
            for played, truth_san, after in cases:
                with self.subTest(condition=condition, truth=" ".join(truth_san), after=after):
                    sc = Scene(condition)
                    sc.play(played)
                    before = sc.moves()
                    truth = play_san(Board(), *truth_san)
                    sc.show(sc.render(truth))
                    self.assertEqual(sc.moves(), before)  # the look-alike picture alone commits nothing
                    for step in after:
                        sc.show(sc.render(play_san(truth, *step)))
                    self.assertEqual(sc.tracker.board.fen(), truth.fen())
                    b, want = Board(), []
                    for s in truth_san + sum(after, ()):
                        want.append(b.parse_san(s))
                        b.push(want[-1])
                    self.assertEqual(sc.moves(), uci(want))

    def test_camera_bump_beyond_correction_is_named(self):
        post = Post()
        sc = Scene("camera", seed=10, post=post)
        sc.play(OPERA[:4])
        post.M = shift_matrix(12, 0)
        sc.show(sc.render(sc.board), 40)
        msgs = [e.message for e in kinds(sc.events, "uncertain")]
        self.assertTrue(msgs and all(m.startswith("camera moved") for m in msgs), msgs)
        self.assertEqual(sc.moves(), uci(OPERA[:4]))

    def test_exposure_with_clipping_camera(self):
        """Gain 1.15 or offset -40 (white or black pieces clip) between plies 8 and 9, camera."""
        for name, tone in (("gain", lambda f: f * 1.15), ("offset", lambda f: f - 40)):
            with self.subTest(tone=name):
                post = Post()
                sc = Scene("camera", seed=9, post=post)
                sc.play(OPERA[:8])
                post.tone = tone
                sc.play(OPERA[8:14])
                self.assertEqual(sc.moves(), uci(OPERA[:14]))

    def test_tall_pieces_spill_0_8_cell(self):
        """Sprites 1.6 cells tall standing at 0.8 of the cell: the top reaches 0.8 cell into the cell behind."""
        maker = FrameMaker("camera", 6)
        tr = MoveTracker(maker.corners, config_for("camera"))
        board, events = Board(), []
        events += run_frames(tr, (maker(render_tall(board, "brown_board", 1.6)) for _ in range(6)))
        for m in OPERA[:16]:
            board.push(m)
            events += run_frames(tr, (maker(render_tall(board, "brown_board", 1.6)) for _ in range(4)))
        self.assertEqual(mv(events), uci(OPERA[:16]))

    def test_fit_tone_inverts_gamma(self):
        img = render_position(Board(), "brown_board").astype(np.float32).mean(axis=2)
        curved = 255.0 * (img / 255.0) ** 0.75
        back = V.apply_tone(curved, V.fit_tone(curved, img))
        self.assertLess(float(np.abs(back - img).mean()), 1.0)


if __name__ == "__main__":
    unittest.main()
