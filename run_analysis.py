"""Post-game analysis of a saved PGN with a UCI engine (see chess_tracker/analysis.py).

python run_analysis.py [PGN] [--depth N] [--engine PATH] [--threads N] [--hash-mb MB] [--config engine.json]
Without a PGN the newest game in partier/ is analysed."""
import argparse
import sys

from chess_tracker import analysis


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pgn", nargs="?")
    p.add_argument("--depth", type=int)
    p.add_argument("--engine")
    p.add_argument("--threads", type=int)
    p.add_argument("--hash-mb", dest="hash_mb", type=int)
    p.add_argument("--config")
    return analysis.cli(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
