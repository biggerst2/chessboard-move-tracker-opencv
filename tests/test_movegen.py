import os
import unittest

from helpers import Timed
from chess_tracker.movegen import Board, Move, game_result, pgn, replay_san, sq_index
from chess_tracker.synth import CRAFTED_SAN, OPERA_SAN

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
POS3 = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
POS4 = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"
POS5 = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
SLOW = os.environ.get("CHESS_TRACKER_SLOW") == "1"


def tokens(text):
    return [t for t in text.split() if not t.rstrip(".").isdigit()]


class TestPerft(Timed, unittest.TestCase):
    def check(self, fen, counts):
        for depth, want in enumerate(counts, 1):
            with self.subTest(fen=fen, depth=depth):
                self.assertEqual(Board(fen).perft(depth), want)

    def test_start(self):
        self.check(START, [20, 400, 8902])

    def test_kiwipete(self):
        self.check(KIWIPETE, [48, 2039])

    def test_position3(self):
        self.check(POS3, [14, 191, 2812])

    def test_position4(self):
        self.check(POS4, [6, 264])

    def test_position5(self):
        self.check(POS5, [44, 1486])

    @unittest.skipUnless(SLOW, "set CHESS_TRACKER_SLOW=1")
    def test_slow(self):
        self.assertEqual(Board(START).perft(4), 197281)
        self.assertEqual(Board(KIWIPETE).perft(3), 97862)


class TestNotation(Timed, unittest.TestCase):
    def test_san_round_trip(self):
        for text in (OPERA_SAN, CRAFTED_SAN):
            b = Board()
            for tok in tokens(text):
                m = b.parse_san(tok)
                self.assertEqual(b.san(m), tok)
                b.push(m)

    def test_opera_mate_and_pgn(self):
        moves = replay_san(OPERA_SAN)
        b = Board()
        for m in moves:
            b.push(m)
        self.assertTrue(b.is_checkmate())
        self.assertFalse(b.is_stalemate())
        text = pgn(moves)
        self.assertTrue(" ".join(text.split()).endswith("Rd8# 1-0"), text)
        self.assertIn('[Result "1-0"]', text)
        self.assertTrue(all(len(line) <= 80 for line in text.splitlines()))

    def test_parse_variants(self):
        b = Board()
        self.assertEqual(b.parse_san("e4"), Move(sq_index("e2"), sq_index("e4")))
        self.assertEqual(b.parse_uci("g1f3"), Move(sq_index("g1"), sq_index("f3")))
        b = Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        self.assertEqual(b.parse_san("0-0").uci(), "e1g1")
        self.assertEqual(b.parse_san("O-O-O+").uci(), "e1c1")
        with self.assertRaises(ValueError):
            b.parse_san("Nf3")

    def test_disambiguation(self):
        b = Board("4k3/8/8/8/8/8/8/R4RK1 w - - 0 1")
        self.assertEqual(b.san(Move(sq_index("a1"), sq_index("d1"))), "Rad1")
        b = Board("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1")
        self.assertEqual(b.san(Move(sq_index("a1"), sq_index("a3"))), "R1a3")
        b = Board("k7/8/8/8/8/2Q5/8/2Q1Q1K1 w - - 0 1")
        self.assertEqual(b.san(Move(sq_index("c1"), sq_index("d2"))), "Qc1d2")
        self.assertEqual(b.san(Move(sq_index("c3"), sq_index("d2"))), "Q3d2")
        self.assertEqual(b.san(Move(sq_index("e1"), sq_index("d2"))), "Qed2")

    def test_fen_round_trip(self):
        for fen in (START, KIWIPETE, POS3, POS4, POS5):
            self.assertEqual(Board.from_fen(fen).fen(), fen)


class TestRules(Timed, unittest.TestCase):
    def test_en_passant(self):
        b = Board("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
        ucis = {m.uci() for m in b.legal_moves()}
        self.assertIn("e5f6", ucis)
        self.assertNotIn("e5d6", ucis)
        m = b.parse_uci("e5f6")
        self.assertEqual(b.changed_squares(m), frozenset(map(sq_index, ("e5", "f6", "f5"))))
        b.push(m)
        self.assertEqual(b.squares[sq_index("f5")], ".")

    def test_changed_squares(self):
        b = Board("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        self.assertEqual(b.changed_squares(b.parse_uci("e1g1")), frozenset(map(sq_index, ("e1", "f1", "g1", "h1"))))
        b = Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
        self.assertEqual(b.changed_squares(b.parse_uci("e5d6")), frozenset(map(sq_index, ("e5", "d6", "d5"))))

    def test_promotion(self):
        b = Board("8/P7/8/8/8/8/8/2k4K w - - 0 1")
        self.assertEqual({m.uci() for m in b.legal_moves() if m.from_sq == sq_index("a7")},
                         {"a7a8q", "a7a8r", "a7a8b", "a7a8n"})
        m = b.parse_san("a8=Q")
        self.assertEqual(b.san(m), "a8=Q")
        b.push(m)
        self.assertEqual(b.squares[sq_index("a8")], "Q")

    def test_castling_rights(self):
        b = Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        b.push(b.parse_uci("h1h2"))
        self.assertEqual(b.castling, "Qkq")
        b.push(b.parse_uci("e8e7"))
        self.assertEqual(b.castling, "Q")
        b = Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        b.push(b.parse_uci("a1a8"))  # captures the rook on a8
        self.assertEqual(b.castling, "Kk")

    def test_castling_legality(self):
        cases = {"5r2/8/8/8/8/8/8/4K2R w K - 0 1": "through check",
                 "4r3/8/8/8/8/8/8/4K2R w K - 0 1": "out of check",
                 "6r1/8/8/8/8/8/8/4K2R w K - 0 1": "into check",
                 "4k3/8/8/8/8/8/8/4K1NR w K - 0 1": "blocked"}
        for fen, why in cases.items():
            with self.subTest(why):
                self.assertNotIn("e1g1", {m.uci() for m in Board(fen).legal_moves()})
        self.assertIn("e1g1", {m.uci() for m in Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1").legal_moves()})

    def test_stalemate(self):
        b = Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertTrue(b.is_stalemate())
        self.assertEqual(game_result(b), "1/2-1/2")
        self.assertEqual(game_result(Board()), "*")


if __name__ == "__main__":
    unittest.main()
