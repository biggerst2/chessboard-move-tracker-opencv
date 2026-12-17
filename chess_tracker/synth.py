"""Synthetic boards for the tests: themes, glyph pieces, a camera simulator, hands and frame streams."""
from __future__ import annotations

import random

import cv2
import numpy as np

from .movegen import Board, Move

FONT_PATH = r"C:\Windows\Fonts\seguisym.ttf"
OPERA_SAN = ("1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6 7. Qb3 Qe7 8. Nc3 c6 9. Bg5 b5 "
             "10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8 13. Rxd7 Rxd7 14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 "
             "17. Rd8#")
CRAFTED_SAN = ("1. e4 e5 2. Nf3 Nf6 3. Bc4 Bc5 4. O-O O-O 5. c3 d6 6. b4 Bb6 7. b5 c5 8. bxc6 Qe7 9. cxb7 Nc6 "
               "10. bxa8=Q Bb7 11. Qxb7")


def _bgr(hex_rgb: str):
    return (int(hex_rgb[4:6], 16), int(hex_rgb[2:4], 16), int(hex_rgb[0:2], 16))


# name -> (light BGR, dark BGR, highlight BGR, highlight alpha); hex values are RGB
THEMES = {
    "brown_board": (_bgr("f0d9b5"), _bgr("b58863"), _bgr("9bc700"), 0.41),
    "green_board": (_bgr("eeeed2"), _bgr("769656"), _bgr("ffff33"), 0.5),
    "blue": (_bgr("dee3e6"), _bgr("8ca2ad"), _bgr("ffff33"), 0.5),
    "grey": (_bgr("e0e0e0"), _bgr("8c8c8c"), _bgr("ffff33"), 0.5),
    "contrast": (_bgr("ffffff"), _bgr("303030"), _bgr("9bc700"), 0.41),
}
THEME_NAMES = list(THEMES)


def cell_of(sq: int, white_at: str = "bottom"):
    """(row, col) of a square in the rendered image for the given edge holding White's back rank."""
    f, r = sq % 8, sq // 8
    return {"bottom": (7 - r, f), "top": (r, 7 - f), "left": (f, r), "right": (7 - f, 7 - r)}[white_at]


# ---- glyphs -------------------------------------------------------------------------------
_MASKS: dict = {}
_FONT_OK = None


def _font(size):
    global _FONT_OK
    try:
        from PIL import ImageFont
        f = ImageFont.truetype(FONT_PATH, size)
        _FONT_OK = True
        return f
    except Exception:
        _FONT_OK = False
        return None


def _glyph_masks(piece: str, cell: int):
    """(fill, outline) float32 masks in [0,1]; outline is None for black pieces."""
    key = (piece, cell)
    if key in _MASKS:
        return _MASKS[key]
    idx = "KQRBNP".index(piece.upper())
    font = _font(int(cell * 0.85))
    if font is not None:
        from PIL import Image, ImageDraw
        filled, hollow = chr(0x265A + idx), chr(0x2654 + idx)
        x0, y0, x1, y1 = font.getbbox(filled)
        org = ((cell - (x1 - x0)) / 2 - x0, (cell - (y1 - y0)) / 2 - y0)

        def draw(ch):
            im = Image.new("L", (cell, cell), 0)
            ImageDraw.Draw(im).text(org, ch, fill=255, font=font)
            return np.asarray(im, np.float32) / 255.0

        fill = draw(filled)
        outline = draw(hollow) if piece.isupper() else None
    else:
        fill, outline = _shape_masks(idx, cell, piece.isupper())
    _MASKS[key] = (fill, outline)
    return fill, outline


def _shape_masks(idx: int, cell: int, white: bool):
    """Fallback pieces without the font: K circle, Q diamond, R square, B triangle, N cross, P small circle."""
    c, r = cell // 2, int(cell * 0.36)
    shapes = {
        0: lambda im, col, th: cv2.circle(im, (c, c), r, col, th, cv2.LINE_AA),
        1: lambda im, col, th: cv2.polylines(im, [np.int32([[c, c - r], [c + r, c], [c, c + r], [c - r, c]])], True, col,
                                             th, cv2.LINE_AA) if th > 0 else
        cv2.fillPoly(im, [np.int32([[c, c - r], [c + r, c], [c, c + r], [c - r, c]])], col, cv2.LINE_AA),
        2: lambda im, col, th: cv2.rectangle(im, (c - r + 2, c - r + 2), (c + r - 2, c + r - 2), col, th, cv2.LINE_AA),
        3: lambda im, col, th: cv2.polylines(im, [np.int32([[c, c - r], [c + r, c + r], [c - r, c + r]])], True, col,
                                             th, cv2.LINE_AA) if th > 0 else
        cv2.fillPoly(im, [np.int32([[c, c - r], [c + r, c + r], [c - r, c + r]])], col, cv2.LINE_AA),
        4: lambda im, col, th: (cv2.rectangle(im, (c - r, c - 3), (c + r, c + 3), col, th),
                                cv2.rectangle(im, (c - 3, c - r), (c + 3, c + r), col, th)),
        5: lambda im, col, th: cv2.circle(im, (c, c + 2), r // 2 + 2, col, th, cv2.LINE_AA),
    }
    fill = np.zeros((cell, cell), np.uint8)
    shapes[idx](fill, 255, -1)
    outline = None
    if white:
        outline = np.zeros((cell, cell), np.uint8)
        shapes[idx](outline, 255, 2)
        outline = outline.astype(np.float32) / 255.0
    return fill.astype(np.float32) / 255.0, outline


# ---- rendering ----------------------------------------------------------------------------
def _composite(region: np.ndarray, piece: str, cell: int) -> None:
    """Draw a piece in place on a float32 (cell, cell, 3) region: white = white fill + black outline."""
    fill, outline = _glyph_masks(piece, cell)
    fm = fill[..., None]
    if piece.isupper():
        region[:] = (region * (1 - fm) + 255.0 * fm) * (1 - outline[..., None])
    else:
        region[:] = region * (1 - fm)


def draw_piece(img_bgr: np.ndarray, piece: str, x: int, y: int, cell: int = 32) -> np.ndarray:
    """A copy of the image with a piece drawn with its top-left corner at pixel (x, y), e.g. a dragged piece."""
    out = img_bgr.astype(np.float32)
    _composite(out[y:y + cell, x:x + cell], piece, cell)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def render_position(board: Board, theme: str = "brown_board", white_at: str = "bottom", cell: int = 32,
                    last_move: Move | None = None, coords: bool = True, check_glow: bool = False) -> np.ndarray:
    light, dark, tint, alpha = THEMES[theme]
    n = 8 * cell
    img = np.empty((n, n, 3), np.float32)
    glow_sq = board.king_sq(board.turn) if check_glow and board.in_check() else None
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32)
    rad = np.sqrt((yy - (cell - 1) / 2) ** 2 + (xx - (cell - 1) / 2) ** 2) / (cell / 2)
    glow = (0.6 * np.clip(1.0 - rad, 0.0, 1.0))[..., None]
    for sq in range(64):
        row, col = cell_of(sq, white_at)
        f, r = sq % 8, sq // 8
        cell_img = img[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell]
        cell_img[:] = dark if (f + r) % 2 == 0 else light
        if board.squares[sq] != ".":
            _composite(cell_img, board.squares[sq], cell)
        if last_move is not None and sq in (last_move.from_sq, last_move.to_sq):
            cell_img[:] = cell_img * (1 - alpha) + np.float32(tint) * alpha
        if sq == glow_sq:
            cell_img[:] = cell_img * (1 - glow) + np.float32((0, 0, 255)) * glow
    out = np.clip(img + 0.5, 0, 255).astype(np.uint8)
    if coords:
        scale = cell / 4 / 22.0
        files = "abcdefgh"
        for k in range(8):
            # file letters along the bottom edge, rank digits along the left edge, in the opposite colour
            sq_b = next(s for s in range(64) if cell_of(s, white_at) == (7, k))
            sq_l = next(s for s in range(64) if cell_of(s, white_at) == (k, 0))
            for sq, text, (x, y) in ((sq_b, files[sq_b % 8], ((k + 1) * cell - int(cell * 0.28), n - 3)),
                                     (sq_l, str(sq_l // 8 + 1), (2, k * cell + int(cell * 0.3)))):
                col = light if (sq % 8 + sq // 8) % 2 == 0 else dark
                cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
    return out


def add_noise(img: np.ndarray, sigma: float, rng) -> np.ndarray:
    noisy = img.astype(np.float32) + rng.standard_normal(img.shape, dtype=np.float32) * sigma
    return np.clip(noisy + 0.5, 0, 255).astype(np.uint8)


class CameraSim:
    """A fixed perspective camera over the rendered board with clutter, blur, noise, drift, jitter and JPEG."""

    def __init__(self, seed: int, canvas=(480, 360), cell: int = 32):
        self.rng = np.random.default_rng(seed + 7919)
        self.canvas = canvas
        w, h = canvas
        n = 8 * cell
        bw = min(w * 0.62, h * 0.82)
        tw = bw * (1 - self.rng.uniform(0.10, 0.30))
        bh = bw * 0.78
        cx, cy = w / 2 + self.rng.uniform(-30, 30), h / 2 + self.rng.uniform(-30, 30)
        quad = np.float32([[cx - tw / 2, cy - bh / 2], [cx + tw / 2, cy - bh / 2],
                           [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]])
        quad += self.rng.uniform(-15, 15, (4, 2)).astype(np.float32)
        quad[:, 0] = np.clip(quad[:, 0], 4, w - 5)
        quad[:, 1] = np.clip(quad[:, 1], 4, h - 5)
        self.corners = quad
        src = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]])
        self.H = cv2.getPerspectiveTransform(src, quad)
        bg = np.empty((h, w, 3), np.uint8)
        bg[:] = self.rng.integers(60, 200, 3)
        for _ in range(30):
            col = tuple(int(v) for v in self.rng.integers(0, 256, 3))
            x, y = (int(v) for v in self.rng.integers(0, (w, h)))
            a, b = (int(v) for v in self.rng.integers(10, 80, 2))
            if self.rng.random() < 0.5:
                cv2.rectangle(bg, (x - a, y - b), (x + a, y + b), col, -1)
            else:
                cv2.ellipse(bg, (x, y), (a, b), float(self.rng.uniform(0, 180)), 0, 360, col, -1)
        self.bg = bg

    def project(self, board_bgr: np.ndarray, t: int) -> np.ndarray:
        w, h = self.canvas
        img = cv2.warpPerspective(board_bgr, self.H, (w, h), dst=self.bg.copy(), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_TRANSPARENT).astype(np.float32)
        img *= 1.0 + 0.15 * np.sin(2 * np.pi * t / 300.0)
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        img += self.rng.standard_normal(img.shape, dtype=np.float32) * 4.0
        img = np.clip(img + 0.5, 0, 255).astype(np.uint8)
        dx, dy = (int(v) for v in self.rng.integers(-2, 3, 2))
        img = np.roll(img, (dy, dx), axis=(0, 1))
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def hand_overlay(img_bgr: np.ndarray, cells, rng, corners=None, cell: int = 32) -> np.ndarray:
    """Skin-coloured ellipse centred on the (row, col) cells; through the board->image homography if corners."""
    rows, cols = zip(*cells)
    cx, cy = (np.mean(cols) + 0.5) * cell, (np.mean(rows) + 0.5) * cell
    ax, ay = rng.uniform(1.5, 3.0, 2) * cell / 2
    col = tuple(int(v) for v in np.clip(np.array((120, 160, 220)) + rng.integers(-20, 21, 3), 0, 255))
    pts = cv2.ellipse2Poly((int(cx), int(cy)), (int(ax), int(ay)), int(rng.uniform(0, 180)), 0, 360, 8)
    pts = pts.astype(np.float32)
    if corners is not None:
        n = 8 * cell
        src = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]])
        H = cv2.getPerspectiveTransform(src, np.float32(corners))
        pts = cv2.perspectiveTransform(pts[None], H)[0]
    out = img_bgr.copy()
    cv2.fillPoly(out, [np.round(pts).astype(np.int32)], col, cv2.LINE_AA)
    return out


# ---- frame streams --------------------------------------------------------------------------
def condition_theme(condition: str, seed: int) -> str:
    if condition == "highlight":
        return THEME_NAMES[seed % len(THEME_NAMES)]
    if condition == "camera":
        return ("brown_board", "grey")[seed % 2]
    return "brown_board"


class FrameMaker:
    """Turns rendered boards into condition frames (noise / camera) with a running frame clock."""

    def __init__(self, condition: str, seed: int):
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self.cam = CameraSim(seed) if condition == "camera" else None
        self.t = 0

    def __call__(self, board_img: np.ndarray) -> np.ndarray:
        self.t += 1
        if self.cam is not None:
            return self.cam.project(board_img, self.t)
        if self.condition == "highlight":
            return add_noise(board_img, 1.0, self.rng)
        return board_img.copy()

    @property
    def corners(self):
        if self.cam is not None:
            return self.cam.corners
        return np.float32([[0, 0], [255, 0], [255, 255], [0, 255]])


def render_for(board: Board, condition: str, theme: str, white_at: str, last_move=None) -> np.ndarray:
    hl = condition == "highlight"
    return render_position(board, theme, white_at, last_move=last_move if hl else None, coords=hl, check_glow=hl)


def game_frames(moves, condition: str, seed: int, white_at: str = "bottom", settled=None, hand_frames: int = 0,
                pairs: bool = False, maker: FrameMaker | None = None, start_frames: int = 6):
    """Yield (frame_bgr, plies_on_board) for a whole game, starting from the initial position.

    The start position is shown for start_frames frames (the tracker calibrates on its first quiet frames)."""
    maker = maker or FrameMaker(condition, seed)
    settled = settled or (4 if condition == "camera" else 3)
    theme = condition_theme(condition, seed)
    rng = np.random.default_rng(seed + 1)
    board = Board()
    prev_img, prev_k = None, 0
    for k in range(len(moves) + 1):
        if k:
            board.push(moves[k - 1])
        if pairs and k % 2 == 1 and k != len(moves):
            continue
        last = moves[k - 1] if k else None
        img = render_for(board, condition, theme, white_at, last)
        if k and hand_frames:
            for h in range(hand_frames):
                base, plies = (prev_img, prev_k) if h % 2 == 0 else (img, k)
                centre = cell_of(last.to_sq, white_at) if h % 2 == 0 else tuple(int(v) for v in rng.integers(0, 8, 2))
                yield maker(hand_overlay(base, [centre], rng)), plies
        for _ in range(max(settled, start_frames) if k == 0 else settled):
            yield maker(img), k
        prev_img, prev_k = img, k


def random_game(seed: int, min_plies: int = 50, max_plies: int = 60) -> list:
    """Uniform random legal moves (promotions to a queen only); retried with seed+1000 if the game ends early."""
    s = seed
    while True:
        rnd = random.Random(s)
        n = rnd.randint(min_plies, max_plies)
        b, moves = Board(), []
        while len(moves) < n:
            legal = [m for m in b.legal_moves() if m.promo in (None, "q")]
            if not legal:
                break
            m = rnd.choice(legal)
            moves.append(m)
            b.push(m)
        if len(moves) >= min_plies:
            return moves
        s += 1000
