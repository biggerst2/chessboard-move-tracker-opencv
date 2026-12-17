"""Whole games, move for move, in the clean, highlight and camera conditions (SPEC section 8)."""
import unittest

from helpers import CRAFTED, OPERA, Timed, assert_reconstructed, run_game
from chess_tracker.synth import random_game

GAMES = {"opera": (OPERA, 10), "crafted": (CRAFTED, 13)}
GAMES.update({f"random{s}": (random_game(s), s) for s in range(1, 7)})


class TestGames(Timed, unittest.TestCase):
    def play(self, moves, condition, seed, white_at="bottom"):
        tracker, events = run_game(moves, condition, seed, white_at=white_at)
        assert_reconstructed(self, tracker, events, moves)
        self.assertEqual(tracker.orientation.white_edge, white_at)
        return tracker

    def test_random_games_are_long(self):
        for name, (moves, _) in GAMES.items():
            if name.startswith("random"):
                self.assertTrue(50 <= len(moves) <= 60, name)

    def test_opera_black_at_bottom_highlight(self):
        tracker = self.play(OPERA, "highlight", 21, white_at="top")
        self.assertTrue(" ".join(tracker.pgn().split()).endswith("Rd8# 1-0"))

    def test_random7_black_at_bottom_camera(self):
        self.play(random_game(7), "camera", 7, white_at="top")


def _make(moves, condition, seed):
    def test(self):
        self.play(moves, condition, seed)
    return test


for _name, (_moves, _seed) in GAMES.items():
    for _cond in ("clean", "highlight", "camera"):
        setattr(TestGames, f"test_{_name}_{_cond}", _make(_moves, _cond, _seed))

if __name__ == "__main__":
    unittest.main()
