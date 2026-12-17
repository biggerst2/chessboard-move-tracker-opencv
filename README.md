# Chessboard move tracker (OpenCV)

## What it is

A Python library I wrote that follows a chess game on a board seen by a camera or shown on a screen, from the start position, and writes the moves as PGN. It finds the board, watches for stable frames, and accepts a change only when exactly one legal move (or a clear short sequence) explains it. It never guesses: an ambiguous change is reported as uncertain and resolved by later moves. A separate module analyses a finished, saved game with a UCI engine (Stockfish) and marks inaccuracies, mistakes and blunders.

This repository is a curated copy of the core library and its tests. The desktop window, the screen-following loop and its interface code are not included.

## Architecture

- `chess_tracker/movegen.py`: my own legal move generator in pure Python: FEN, legal moves, SAN, perft and PGN output.
- `chess_tracker/vision.py`: board warp, per-cell features, change scores, noise estimate and occupancy fit (numpy and OpenCV).
- `chess_tracker/detect.py`: finds a board in the start position on a screenshot without clicks, by grouping long axis-aligned edge runs into equally spaced 8x8 grids.
- `chess_tracker/tracker.py`: `MoveTracker` turns stable frames into the one legal move (or pair, take-back or re-anchor) that explains the change.
- `chess_tracker/recover.py`: catch-up after an interruption. It searches sequences of up to a few legal plies from the last known position that match the squares the board shows as changed, and adopts a position only when one candidate fits clearly.
- `chess_tracker/pieces.py`: learns how each piece looks on one board style from a picture with a known position, then reads positions square by square; a square that is not clearly one class is reported as not sure.
- `chess_tracker/midgame.py`: starts from the middle of a game, from a board read square by square or a pasted FEN, and decides which edge White is on.
- `chess_tracker/sources.py`: frame sources (image folder, screen region, camera).
- `chess_tracker/synth.py`: synthetic boards for the tests: themes, glyph pieces, a camera simulator, hands over the board and frame streams.
- `chess_tracker/engine.py`, `chess_tracker/analysis.py`: a small UCI client with timeouts and hang detection, and the post-game analysis. Moves are judged with the open-source brown_board winning-chances curve and thresholds; the output is an annotated PGN and a short text summary per side (in Swedish). `run_analysis.py` is a command-line entry point.

About 5,700 lines in the package and 2,100 in the tests included here.

## What I ran and what happened

- The test suite uses rendered and simulated images only. For this copy I reran `test_movegen` (17 tests, 1 skipped, OK) and `test_vision` (7 tests, OK). The other included test files (adversarial frames, piece reading, tracker games and robustness, about 70 tests) were part of the original suite, which took about twelve minutes on my machine; I did not rerun them here.
- My original notes state that real cameras were never tested, that screen following was tested only with rendered screenshots (not real browsers or scaled displays), and that the analysis was tested with a fake engine and with Stockfish at depth 8, not a full depth-25 run in the tests.
- So the tracker is validated on synthetic data only. Its accuracy on real camera footage is unvalidated.

## Repository layout

```
chess_tracker/   the library (see Architecture)
tests/           unittest suite; helpers.py and desktop.py build synthetic frames and fake desktop screenshots
samples/         make_demo.py renders a demo frame from a tracked synthetic game
run_analysis.py  post-game analysis from the command line
```

## How to run

- Python 3.11, `pip install -r requirements.txt` (numpy, opencv-python, Pillow).
- Tests: `python -m unittest discover -s tests -v`.
- Analysis: a Stockfish binary is not included. Put its path in `engine.json` (`{"path": "...", "depth": 25}`) next to the package or pass `--engine PATH`, then `python run_analysis.py game.pgn`.
- Piece reading needs a learned piece look; none is included.
- `synth.py` uses a Windows symbol font (`C:\Windows\Fonts\seguisym.ttf`) to draw glyph pieces; on other systems that path must be changed.

## Limitations

- Assumes a still camera at least 45 degrees above the board, with the four corners clicked during calibration (the calibration tool is not part of this copy).
- Two different moves can sometimes lead to the same position; the tracker then marks the move as uncertain in its log.
- Board flips are followed only when the board stays in place at the same size, and were tested only with rendered boards.
- User-facing messages and many log texts are in Swedish.
- Validated on synthetic images only.
