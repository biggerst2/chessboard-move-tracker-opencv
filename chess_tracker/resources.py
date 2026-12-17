"""Where the bundled files sit, whether the app runs from source or as a PyInstaller build.

From source the web page and the engine live in the repository, next to this package (neither is included here).
When the app is frozen by PyInstaller those same files are unpacked next to the program, under sys._MEIPASS,
in the same tree. resource_root() returns the folder that tree starts at, so every resource path is built the
same way in both cases and the source behaviour is unchanged.

The build keeps the repository layout under the root, so the web page is chess_tracker\\web, Stockfish is
engine\\sf19, exactly as from source."""
from __future__ import annotations

import os
import sys

# This package's folder (…\chess_tracker) and, from source, the repository root one level above it.
PKG = os.path.dirname(os.path.abspath(__file__))
SOURCE_ROOT = os.path.dirname(PKG)


def resource_root() -> str:
    """The folder the bundled resources sit under. PyInstaller's unpack folder when the app is frozen, the
    repository root when it runs from source. Every web and engine path is built relative to this, so the two
    cases resolve to the same tree and nothing changes when run from source."""
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", SOURCE_ROOT)
    return SOURCE_ROOT


def web_dir() -> str:
    """The web UI folder (index.html, style.css, app.js), inside the chess_tracker package tree."""
    return os.path.join(resource_root(), "chess_tracker", "web")


def engine_dir() -> str:
    """The engine folder that holds sf19 (Stockfish)."""
    return os.path.join(resource_root(), "engine")
