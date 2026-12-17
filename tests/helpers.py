"""Shared helpers: run a synthetic game through the tracker and check the reconstruction."""
import gc
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chess_tracker.movegen import Board, replay_san  # noqa: E402
from chess_tracker.synth import FrameMaker, game_frames, CRAFTED_SAN, OPERA_SAN  # noqa: E402
from chess_tracker.tracker import MoveTracker, TrackerConfig  # noqa: E402

OPERA = replay_san(OPERA_SAN)
CRAFTED = replay_san(CRAFTED_SAN)


def camera_config(**kw) -> TrackerConfig:
    return TrackerConfig(stable_frames=3, near_edge="bottom", **kw)


def config_for(condition: str, **kw) -> TrackerConfig:
    return camera_config(**kw) if condition == "camera" else TrackerConfig(**kw)


def run_frames(tracker, frames):
    events = []
    for frame in frames:
        events += tracker.update(frame)
    return events


def run_game(moves, condition, seed, white_at="bottom", hand_frames=0, pairs=False, config=None):
    maker = FrameMaker(condition, seed)
    tracker = MoveTracker(maker.corners, config or config_for(condition))
    frames = (f for f, _ in game_frames(moves, condition, seed, white_at=white_at, hand_frames=hand_frames,
                                        pairs=pairs, maker=maker))
    return tracker, run_frames(tracker, frames)


def assert_reconstructed(test, tracker, events, moves):
    want = [m.uci() for m in moves]
    move_events = [e for e in events if e.kind == "move"]
    for i, e in enumerate(move_events):
        test.assertLess(i, len(want), f"extra move event {e}")
        test.assertEqual(e.uci, want[i], f"wrong commit at ply {i + 1}: {e}")
    test.assertEqual([e for e in events if e.kind == "retract"], [], "unexpected take-back")
    test.assertEqual([e for e in events if e.kind == "uncertain"], [], "uncertain events")
    test.assertEqual(len(move_events), len(moves))
    test.assertEqual([m.uci() for m in tracker.moves], want)


class Timed:
    """Mixin: print the elapsed time of each test class (budgets in SPEC section 8). Garbage left by earlier tests
    is collected first, in the main thread: a Tk object collected later in a scanner thread aborts the process
    (Tcl_AsyncDelete)."""

    @classmethod
    def setUpClass(cls):
        gc.collect()
        cls._t0 = time.time()

    @classmethod
    def tearDownClass(cls):
        print(f"\n[{cls.__name__}] {time.time() - cls._t0:.1f} s", file=sys.stderr)
