"""Fake desktop screenshots for the scanner tests: a gradient wallpaper, window chrome, panels, text, a fake move
list with striped rows, buttons, icons, a noisy photo, a small chess-diagram thumbnail (cells under 16 px), a
calendar, table or empty checkerboard grid that is not a board, and a board from the synth renderer (flat themes
or wood, with or without coordinates, with or without a frame, integer or fractional cell size)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from chess_tracker.movegen import Board
from chess_tracker.synth import THEME_NAMES, THEMES, random_game, render_position

WOOD = ("wood", "wood2")
ALL_THEMES = THEME_NAMES + list(WOOD)
WORDS = ("brown_board analysis play game move time clock white black draw check mate opening rating blitz rapid "
         "classical puzzle study board tournament friends news settings profile inbox sign out search arena "
         "swiss team forum video stream learn practice coordinates openings endgame").split()
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass
class BoardSpec:
    theme: str = "brown_board"
    cell: float = 64.0          # px; a fraction is rendered larger and resized (anti-aliased cell edges)
    coords: bool = True
    frame: int = 0              # frame width in px (0 = no frame)
    white_at: str = "bottom"
    plies: int = 0              # 0 = start position, else that many plies of random_game(seed)


def _colour(rng, lo=0, hi=256):
    return tuple(int(v) for v in rng.integers(lo, hi, 3))


def mid_game(seed: int, plies: int = 24) -> Board:
    b = Board()
    for m in random_game(seed)[:plies]:
        b.push(m)
    return b


def _wood(base: np.ndarray, rng, per_cell: bool, cell: int) -> np.ndarray:
    """Replace the brown_board light and dark cell colours by grained wood (pieces and coordinates stay)."""
    light, dark = THEMES["brown_board"][:2]
    n = base.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    period = rng.uniform(5.0, 9.0)
    if per_cell:
        grain = np.zeros((n, n), np.float32)
        for r in range(8):
            for c in range(8):
                sl = (slice(r * cell, (r + 1) * cell), slice(c * cell, (c + 1) * cell))
                t = yy[sl] if rng.random() < 0.5 else xx[sl]
                grain[sl] = np.sin(2 * np.pi * (t + 4 * np.sin((xx[sl] + yy[sl]) / 29.0)) / period
                                   + rng.uniform(0, 6.3)) + rng.uniform(-0.4, 0.4)
    else:
        grain = np.sin(2 * np.pi * (yy + 6 * np.sin(xx / 53.0 + rng.uniform(0, 6.3))) / period)
        grain += 0.5 * np.sin(xx / 97.0 + yy / 151.0)
    noise = rng.standard_normal((n, n)).astype(np.float32) * 3.5
    out = base.astype(np.float32)
    for col, wood in ((light, (150, 196, 228)), (dark, (74, 119, 168))):
        mask = np.all(base == np.array(col, np.uint8), axis=2)
        tex = np.float32(wood)[None, None, :] + (11.0 * grain + noise)[..., None]
        out[mask] = tex[mask]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def render_board(spec: BoardSpec, rng, seed: int = 0):
    """Board image with its frame; returns (image, (ox, oy) of the playing area in it, playing area size in px)."""
    board = mid_game(seed, spec.plies) if spec.plies else Board()
    c0 = int(np.ceil(spec.cell))
    theme = "brown_board" if spec.theme in WOOD else spec.theme
    img = render_position(board, theme, spec.white_at, cell=c0, coords=spec.coords)
    if spec.theme in WOOD:
        img = _wood(img, rng, spec.theme == "wood2", c0)
    n = int(round(8 * spec.cell))
    if n != 8 * c0:
        img = cv2.resize(img, (n, n), interpolation=cv2.INTER_AREA)
    if not spec.frame:
        return img, (0, 0), n
    fw = spec.frame
    colour = _colour(rng, 40, 120) if rng.random() < 0.5 else (60, 90, 130)
    out = np.empty((n + 2 * fw, n + 2 * fw, 3), np.uint8)
    out[:] = colour
    out[fw:fw + n, fw:fw + n] = img
    if fw >= 12:  # coordinates in the frame, centred on the files and ranks
        scale, files = fw / 40.0, "abcdefgh"
        for k in range(8):
            f = files[k] if spec.white_at == "bottom" else files[7 - k]
            r = str(8 - k) if spec.white_at == "bottom" else str(k + 1)
            cv2.putText(out, f, (int(fw + (k + 0.4) * n / 8), n + 2 * fw - fw // 4), FONT, scale, (220, 220, 220),
                        1, cv2.LINE_AA)
            cv2.putText(out, r, (fw // 4, int(fw + (k + 0.6) * n / 8)), FONT, scale, (220, 220, 220), 1,
                        cv2.LINE_AA)
    return out, (fw, fw), n


def _text(img, rng, x, y, words=4, scale=None, colour=None):
    s = scale or rng.uniform(0.4, 0.8)
    t = " ".join(rng.choice(WORDS, size=int(words)))
    cv2.putText(img, t, (int(x), int(y)), FONT, s, colour or _colour(rng, 0, 90), 1, cv2.LINE_AA)


def _free(rect, taken, margin=6):
    x, y, w, h = rect
    for (a, b, c, d) in taken:
        if x < a + c + margin and a < x + w + margin and y < b + d + margin and b < y + h + margin:
            return False
    return True


def _place(rng, size, wh, taken, top=96, tries=200):
    W, H = size
    w, h = wh
    for _ in range(tries):
        if W - w <= 0 or H - h - top <= 0:
            return None
        x, y = int(rng.integers(0, W - w)), int(rng.integers(top, H - h))
        if _free((x, y, w, h), taken):
            return x, y
    return None


def _calendar(rng, cell):
    cols, rows = 7, 6
    head = int(cell * 0.6)
    img = np.empty((head + rows * cell + 1, cols * cell + 1, 3), np.uint8)
    img[:] = (250, 250, 250)
    img[:head] = (235, 225, 210)
    line = _colour(rng, 120, 200)
    for c in range(cols):
        cv2.putText(img, "MTWTFSS"[c], (c * cell + cell // 3, int(head * 0.7)), FONT, 0.5, (60, 60, 60), 1,
                    cv2.LINE_AA)
    for r in range(rows):
        for c in range(cols):
            y, x = head + r * cell, c * cell
            if c >= 5:
                img[y:y + cell, x:x + cell] = (238, 238, 245)
            day = r * 7 + c - 2
            if 1 <= day <= 31:
                cv2.putText(img, str(day), (x + 4, y + 16), FONT, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    for r in range(rows + 1):
        img[head + r * cell] = line
    for c in range(cols + 1):
        img[head:, c * cell] = line
    return img


def _table(rng, cell, n=None):
    n = n or int(rng.integers(8, 11))
    img = np.empty((n * cell + 1, n * cell + 1, 3), np.uint8)
    a, b = _colour(rng, 215, 256), _colour(rng, 190, 240)
    for r in range(n):
        img[r * cell:(r + 1) * cell] = a if r % 2 else b  # striped rows
        for c in range(n):
            if rng.random() < 0.6:
                cv2.putText(img, str(int(rng.integers(1, 999))), (c * cell + 3, r * cell + cell // 2 + 4), FONT,
                            0.4, (30, 30, 30), 1, cv2.LINE_AA)
    line = _colour(rng, 60, 160)
    for k in range(n + 1):
        img[k * cell] = line
        img[:, k * cell] = line
    return img


def _checker(rng, cell):
    """An empty 8x8 board diagram: two alternating colours, no pieces."""
    light, dark = THEMES[THEME_NAMES[int(rng.integers(len(THEME_NAMES)))]][:2]
    img = np.empty((8 * cell, 8 * cell, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            img[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = dark if (r + c) % 2 else light
    return img


def make_desktop(seed: int, size=(1920, 1080), spec: BoardSpec | None = None, grid: str | None = "calendar",
                 thumb: str | None = "start", game_seed: int | None = None):
    """A fake desktop screenshot (BGR). Returns (image, truth): truth holds the board's playing-area corners
    (TL, TR, BR, BL pixel centres) and cell size, or None without a board."""
    rng = np.random.default_rng(seed)
    W, H = size
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    c0, c1 = np.float32(_colour(rng, 20, 235)), np.float32(_colour(rng, 20, 235))
    img = np.broadcast_to(c0 * (1 - yy) + c1 * yy, (H, W, 3)).astype(np.uint8).copy()
    taken = []
    # window chrome: title bar, tabs, address bar
    img[:32] = _colour(rng, 30, 80)
    for k in range(int(rng.integers(3, 8))):
        x = 8 + k * 190
        cv2.rectangle(img, (x, 4), (x + 180, 31), _colour(rng, 60, 120), -1)
        _text(img, rng, x + 8, 23, 2, 0.45, (230, 230, 230))
    img[32:72] = _colour(rng, 200, 250)
    cv2.rectangle(img, (120, 38), (W - 200, 66), (255, 255, 255), -1)
    cv2.rectangle(img, (120, 38), (W - 200, 66), (180, 180, 180), 1)
    _text(img, rng, 130, 58, 3, 0.5, (40, 40, 40))
    # the board's place first, so that the grid and the thumbnail never hide under it
    truth, board_img, at = None, None, None
    if spec is not None:
        board_img, (ox, oy), n = render_board(spec, rng, game_seed if game_seed is not None else seed)
        at = _place(rng, size, board_img.shape[1::-1], [])
        if at is None:
            raise ValueError("board does not fit")
        taken.append((at[0], at[1], board_img.shape[1], board_img.shape[0]))
        x0, y0 = at[0] + ox, at[1] + oy
        corners = np.float32([[x0, y0], [x0 + n - 1, y0], [x0 + n - 1, y0 + n - 1], [x0, y0 + n - 1]])
        truth = {"corners": corners, "cell": n / 8.0, "rect": taken[0]}
    # panels with text lines (they may run under the board: the board is drawn last)
    for _ in range(int(rng.integers(3, 7))):
        w, h = int(rng.integers(200, 700)), int(rng.integers(120, 500))
        x, y = int(rng.integers(0, W - w)), int(rng.integers(80, H - h))
        cv2.rectangle(img, (x, y), (x + w, y + h), _colour(rng, 150, 256), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), _colour(rng, 60, 200), 1)
        for ty in range(y + 24, y + h - 8, int(rng.integers(18, 30))):
            _text(img, rng, x + 10, ty, int(rng.integers(2, 7)))
    # a horizontal gradient strip and a noisy "photo"
    w, h = int(rng.integers(200, 500)), int(rng.integers(60, 200))
    x, y = int(rng.integers(0, W - w)), int(rng.integers(80, H - h))
    xx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    a, b = np.float32(_colour(rng)), np.float32(_colour(rng))
    img[y:y + h, x:x + w] = (a * (1 - xx) + b * xx).astype(np.uint8)
    w, h = int(rng.integers(150, 400)), int(rng.integers(100, 300))
    x, y = int(rng.integers(0, W - w)), int(rng.integers(80, H - h))
    photo = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3)).astype(np.uint8), (0, 0), 2.0)
    img[y:y + h, x:x + w] = cv2.normalize(photo, None, 0, 255, cv2.NORM_MINMAX)
    # a fake move list with striped rows
    rows, rh = int(rng.integers(10, 25)), int(rng.integers(22, 32))
    w = int(rng.integers(180, 300))
    x, y = int(rng.integers(0, W - w)), int(rng.integers(80, max(81, H - rows * rh)))
    for r in range(rows):
        if y + (r + 1) * rh >= H:
            break
        img[y + r * rh:y + (r + 1) * rh, x:x + w] = (246, 246, 246) if r % 2 else (232, 232, 232)
        cv2.putText(img, f"{r + 1}.", (x + 6, y + r * rh + rh - 8), FONT, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
        for k, mv in enumerate(rng.choice(["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "O-O", "Qxd8+", "exd5"], 2)):
            cv2.putText(img, mv, (x + 50 + k * 70, y + r * rh + rh - 8), FONT, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    # buttons and icons
    for _ in range(int(rng.integers(4, 10))):
        w, h = int(rng.integers(70, 160)), int(rng.integers(26, 40))
        x, y = int(rng.integers(0, W - w)), int(rng.integers(80, H - h))
        col = _colour(rng, 40, 220)
        cv2.rectangle(img, (x + 6, y), (x + w - 6, y + h), col, -1)
        cv2.circle(img, (x + 6, y + h // 2), h // 2, col, -1, cv2.LINE_AA)
        cv2.circle(img, (x + w - 6, y + h // 2), h // 2, col, -1, cv2.LINE_AA)
        _text(img, rng, x + 12, y + h // 2 + 5, 1, 0.5, (255, 255, 255))
    for _ in range(int(rng.integers(10, 30))):
        x, y, r = int(rng.integers(10, W - 40)), int(rng.integers(80, H - 40)), int(rng.integers(6, 16))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), r, _colour(rng), -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), _colour(rng), -1)
    # a regular grid that is not a board, and a chess-diagram thumbnail with cells under 16 px
    if grid:
        cell = int(rng.integers(30, 70))
        g = {"calendar": _calendar, "table": _table, "checker": _checker}[grid](rng, cell)
        at_g = _place(rng, size, g.shape[1::-1], taken)
        if at_g is not None:
            img[at_g[1]:at_g[1] + g.shape[0], at_g[0]:at_g[0] + g.shape[1]] = g
            taken.append((at_g[0], at_g[1], g.shape[1], g.shape[0]))
    if thumb:
        tb = Board() if thumb == "start" else mid_game(seed + 99, 20)
        t = render_position(tb, THEME_NAMES[int(rng.integers(len(THEME_NAMES)))], cell=int(rng.integers(9, 15)),
                            coords=False)
        at_t = _place(rng, size, t.shape[1::-1], taken)
        if at_t is not None:
            img[at_t[1]:at_t[1] + t.shape[0], at_t[0]:at_t[0] + t.shape[1]] = t
            taken.append((at_t[0], at_t[1], t.shape[1], t.shape[0]))
    if board_img is not None:
        img[at[1]:at[1] + board_img.shape[0], at[0]:at[0] + board_img.shape[1]] = board_img
    return img, truth


def case_spec(seed: int):
    """The seeded detection cases: themes, coordinates, frames, cell sizes 24-110 px, both sides at the bottom,
    1920x1080 and 2560x1440, integer and fractional cells, and the clutter that goes with them."""
    rng = np.random.default_rng(1000 + seed)
    size = ((1920, 1080), (2560, 1440))[seed % 2]
    theme = ALL_THEMES[seed % len(ALL_THEMES)]
    cell = float(rng.uniform(24, 110))
    if seed % 3:
        cell = float(round(cell))  # integer cells; every third case keeps a fraction
    frame = int(rng.integers(8, 36)) if (seed // 2) % 2 else 0
    spec = BoardSpec(theme=theme, cell=cell, coords=(seed % 5) != 2, frame=frame,
                     white_at=("bottom", "top")[(seed // 4) % 2])
    grid = ("calendar", "table", "checker")[seed % 3]
    thumb = ("start", "mid")[(seed // 3) % 2]
    return size, spec, grid, thumb
