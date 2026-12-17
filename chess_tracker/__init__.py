"""chess_tracker: follow a chess game on a board seen by a camera or on screen, from the start position.

No piece recognition: every move is the one legal move that explains which squares changed.
"""
from .movegen import Board, Move, pgn
from .tracker import Event, MoveTracker, Orientation, TrackerConfig, detect_orientation

__all__ = ["Board", "Move", "pgn", "Event", "MoveTracker", "Orientation", "TrackerConfig", "detect_orientation"]
