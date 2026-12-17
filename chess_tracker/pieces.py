"""Piece looks: how every piece looks on one board look, learned from a picture whose position is known, and any
position read square by square on the same look later (numpy + cv2). A square that is not clearly one class is
reported as not sure; the reader never guesses.

API (the scanner builds on it; keep it stable)
    grid     (X0, Y0, sx, sy) in edge coordinates as detect.find_grids and search_board give it, or a
             detect.Detection.
    learn(picture, grid, board, white_at) -> Look
             The look of the pieces on a picture whose position is known (board, White at the white_at edge): the
             start position, or a pasted FEN once its board is found. It uses whatever pieces stand on squares that
             are not highlighted; Look.letters says which it learned (Look.complete: all twelve). Raises ValueError
             when the borders between the squares are not where the grid says or the grid runs off the picture.
    read(picture, grid, look) -> PieceReading
             Every square of the grid read with the look: .cells (64 letters in screen order, cell = row * 8 + col,
             row 0 at the top, "." empty), .margin (64,), .cost (64,), .sure (64 bools), .all_sure(),
             .squares(white_at) (64 letters, a1 first), .placement(white_at) (the same as one string), .aligned
             (False: the borders between the squares are not where the grid says, and no square is sure). A square
             off the picture is never sure; a grid with no part on the picture raises ValueError.
    check(picture, grid, look, board, white_at) -> Check
             Does the look read this known position right with every square sure (the start position, or the
             learning picture itself)? A Check is truthy when it does and counts .wrong and .unsure squares. Store a
             look only after it reads its own learning picture this way.
    square_colours(picture, grid) -> (2, 3) BGR of the light and of the dark squares.
    save(look, folder=FOLDER) -> path
             Writes the look to a new small .npz file in folder (pjasstilar next to the program) and returns its
             path. An existing file is never overwritten, and no file is ever deleted.
    load(path) -> Look                  raises ValueError when the file is damaged or holds values that learn() never
                                        gives (a zone beyond the corners, ink, blur or colours out of range, white
                                        pieces that are not the lighter ones).
    inks_in_order(look)                 are the look's white pieces the lighter ones (learned with the right edge)?
    shapes_fit(picture, grid, board, white_at) -> str
             "" unless a piece of the position (a pasted FEN) has clearly the shape of another type on the picture.
    load_all(folder=FOLDER, log=None)   every stored look, the newest first; a damaged file is skipped and
                                        log(text) gets one line naming it.
    looks_for(picture, grid, folder=FOLDER, log=None)
             the stored looks whose square colours fit the grid's, the newest first: the first is the one to use.
    newest_look(picture, grid, folder=FOLDER, log=None) -> Look or None, the first of looks_for.
    Look.fits(colours) tells whether a board's square colours (as square_colours gives them) fit a look.

What is never sure. A square whose best class is not clearly better than the second, or fits worse than GATE of
the way to the nearest other class; every square when the grid is off; on a look that lacks a letter, every piece of
that letter's colour (it may be the missing letter), and an empty square unless it fits within PARTIAL of the gate.
Every square when the board's square colours are more than VEIL of their gap from the look's (a page dimmed or lit
under a dialog changes the pieces' contrast too, so a light veil can make a black pawn look like a white one), and
every square of a look whose white pieces are not the lighter ones (a look learned with White's edge the wrong way
round: the reader cannot tell it from the start position, so it refuses to read with it). A square whose piece is
best read under a tint drawn over it that leaves less than OVER_MIN of its contrast. A square that a faint drawing of
another letter fits better than its best class, as a heavier tint over it (or a veil of the square's own colour)
would leave that letter (_faint: a contrast between FAINT and OVER_MIN that explains FAINT_FIT of the square's
difference from its background; texture and other pieces explain far less).

How it learns. Every square is warped to CELL px from the picture (edge to edge, a board larger than the warp is
blurred first as an area average would), and its own background is the median of a band inside its sides. A piece
is ink over the square: every pixel shows its ink (premultiplied colour) plus the part of the background it does not
cover. A letter's template is that ink and cover per pixel, made from every instance of the letter on a plain
square. Instances on both square colours give both directly. One coloured background gives them for grey ink from
the three channels. One grey background cannot tell a pixel's ink from its background (white ink on a white square,
a hole in a piece), so the cover is kept as the interval of every mix of white ink, black ink and background that
shows that grey; drawn on another background the template allows that whole interval. In the start position that is
the kings and the queens: when the types seen on both colours show that a black piece is black ink over its shape and
a white one white ink over that shape with black ink beyond and over it, the black twin gives the shape and the
interval narrows to what every overlap of shape and outline inside a pixel allows (_twins). Outside the silhouette of
the letter and of its type there is only background. Marks in the corners of the squares on the board's edge that are
neither piece nor square (coordinates) make a zone, the same in every square, that is never compared. How blurred the
picture is, and whether the squares are where the grid says, comes from the borders between its squares.

How it reads. read() draws every template on each square's own background (the board's square colours laid out and
blurred as the picture is, so a square's sides blend with its neighbours), both blurred alike (the sharper of the
picture and the learning picture more), lets the template move up to SHIFT px to fit (one Lucas-Kanade step) and its
edges lie EDGE px off (a glyph drawn at another size differs a little), and prices the pixels where the square
differs beyond its background's own grain (a pixel costs at most 1; the grain is one per square colour, from the
median or for a texture such as wood the 90th percentile of the band's deviation). A square is tinted when its
background stands out from its colour by more than TINT_LOW of the colour gap, or by GRAIN_K times the grain of the
squares of its colour when that is more (wood), at most TINT. On a tinted square the tint may lie under the
piece, or over the piece and its square alike: then it leaves some contrast between OVER_MIN and the most a real tint
colour allows on the colour under it (the square's colour, and if that is not sure a colour of the theme's own
nearby), fitted for every class; a tint that cannot leave OVER_MIN is only read under the piece.
Empty is the background alone. Every square gets the class with the lowest cost. No threshold is fixed in pixels: the
best class is drawn on a plain square of that colour (on a highlighted square, as it was fitted there), and the costs
every class gets on that drawing are the distances between the classes. A square is sure only if its best cost is at
most GATE of the distance to the nearest other class and the second best costs at least MARGIN of their distance
more.

A look is stored as one small .npz file per look in FOLDER, named after the board's two square colours and the time
it was made. A look keeps its prepared templates and distances between reads, so reading the same board again is
faster; read() works the letters on a few threads of its own (numpy releases the interpreter on arrays)."""
from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import RING, SILHOUETTE, corners_to_grid
from .movegen import Board, sq_name
from .tracker import Orientation

CELL = 32               # px per square in the warp
WARP = 8 * CELL
LETTERS = "KQRBNPkqrbnp"
CLASSES = "." + LETTERS  # index 0 is the empty square
NC = len(CLASSES)
BLUR = 1.0              # px: a square and a template are blurred alike before they are compared
UNIT = 0.25             # a pixel costs 1 when it is off by this part of the gap between the white and black inks
GRAIN = 2.5             # a pixel's difference counts beyond this many times the background band's median deviation
TEXTURE = 1.2           # or beyond this many times its 90th percentile (a texture such as wood grain)
SHIFT = 0.75            # px: the farthest a template moves to fit a square
EDGE = 0.3              # px: an edge of a template may lie this far off (glyphs drawn at another size differ a little)
GATE = 0.3              # sure: the best class costs at most this part of its distance to the nearest other class
MARGIN = 0.5            # sure: the second best costs at least this part of its distance to the best one more
TINT = 0.12             # a square whose background is this far from its colour (in colour gaps) is tinted ...
TINT_LOW = 0.03         # ... or this far, when that is more than GRAIN_K times the grain of the squares of its colour
GRAIN_K = 3.0           # ... (a texture such as wood moves the backgrounds about twice its grain)
VEIL = 0.1              # nothing is sure when the board's square colours are farther than this from the look's (gaps)
INK_ORDER = 16.0        # gray levels: a look's white pieces are at least this much lighter than its black pieces
MIN_PIX = 64            # a look compares at least this many pixels of a square (its zone leaves the rest)
BLUR_MAX = 16.0         # px * px: the most blur a look can have learned from the borders between its squares
SHAPE_MARGIN = 0.25     # shapes_fit: a piece's silhouette overlaps another type's this much more than its own's
OVER_MIN = 0.3          # a tint drawn over a piece leaves at least this part of the piece's contrast
FAINT = 0.05            # ... a piece seen fainter, down to this part, makes its square not sure (an empty square gives
                        # every letter less than a tenth of this)
FAINT_FIT = 0.85        # ... when its drawing so explains this part of the square's difference from its background
UNDER = 0.35            # the colour under such a tint is within this part of the colour gap of the square's colour
CHROMA = 20.0           # a background with less colour (BGR max - min) is grey: grey ink is not told from it by colour
INK_NOISE = 4.0         # gray levels: a pixel this near a grey background may be background or ink of its grey
TWIN = 0.1              # the white piece of a type covers at least what the black one covers, this much less
MARK = (3, 0.08, 0.4)   # a mark: at least this many px, at most this part of a square, within this part of a corner
SAME_COLOURS = 0.25     # a look fits a board whose square colours are within this part of their colour gap
PRE = 0.35              # a board larger than the warp is blurred by this times sqrt(f * f - 1) px first (f > 1)
GRID_TOL = 0.75         # px: the borders between the squares lie at most this far from where the grid puts them
DEAD_MAX = 0.4          # the grain allowance is at most this part of the difference at which a pixel costs 1
MIN_DIST = 4.0          # a square is never sure when its best class is nearer than this to another class
PARTIAL = 0.5           # a look that lacks letters: an empty square is sure within this part of the usual gate
VERSION = 2
FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pjasstilar")


def _bands():
    """The band inside a square's sides that shows its own background, and the inner part that is compared."""
    b0 = max(1, int(round(RING[0] * CELL)))
    b1 = max(b0 + 1, int(round(RING[1] * CELL)))
    ring = np.zeros((CELL, CELL), bool)
    ring[b0:b1, b0:CELL - b0] = ring[CELL - b1:CELL - b0, b0:CELL - b0] = True
    ring[b0:CELL - b0, b0:b1] = ring[b0:CELL - b0, CELL - b1:CELL - b0] = True
    inner = np.zeros((CELL, CELL), bool)
    inner[b0:CELL - b0, b0:CELL - b0] = True
    return ring, inner


RING_MASK, INNER = _bands()
SIDES = [RING_MASK & m for m in (np.arange(CELL)[:, None] < CELL // 4 + np.zeros((1, CELL)),
                                 np.arange(CELL)[:, None] >= CELL - CELL // 4 + np.zeros((1, CELL)),
                                 np.arange(CELL)[None, :] < CELL // 4 + np.zeros((CELL, 1)),
                                 np.arange(CELL)[None, :] >= CELL - CELL // 4 + np.zeros((CELL, 1)))]
_c = np.arange(CELL)
_near = (_c < MARK[2] * CELL + 1) | (_c >= (1.0 - MARK[2]) * CELL - 1)
CORNERS = _near[:, None] & _near[None, :]                   # where a mark's box can lie (a zone lies inside)
GRAY = np.float32([0.114, 0.587, 0.299])                   # BGR -> gray
KERNEL = np.ones((3, 3), np.uint8)
PARITY = np.array([(c // 8 + c % 8) % 2 for c in range(64)])  # colour class of every cell (0: the top-left square's)


@dataclass
class Look:
    """How the pieces look on one board look."""
    colours: np.ndarray     # (2, 3) BGR of the light and of the dark squares
    letters: str            # the piece letters learned (a pasted position may lack some)
    ink: np.ndarray         # (12, CELL, CELL, 3) float32 by LETTERS: premultiplied BGR of the piece's ink
    cover: np.ndarray       # (12, CELL, CELL) float32: the part of the background the piece covers (an interval's
                            # middle)
    spread: np.ndarray      # (12, CELL, CELL) float32: half the width of that interval (0 where it is known)
    base: np.ndarray        # (12, 3) float32: the background the ink was seen on (the interval is about it)
    ref: np.ndarray         # (2,) gray of the black and of the white ink
    zone: np.ndarray        # (CELL, CELL) bool: pixels never compared (marks such as coordinates)
    blur: float = 0.0       # px * px: the variance of the blur on the learning picture's borders between squares
    cell: float = 0.0       # px of a square on the screen when learned
    white_at: str = "bottom"
    created: float = 0.0
    path: str = ""          # the file it came from or went to ("" while it is only in memory)
    _prep: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def gap(self) -> float:
        return float(np.linalg.norm(self.colours[0] - self.colours[1]))

    @property
    def complete(self) -> bool:
        return len(self.letters) == len(LETTERS)

    def fits(self, colours) -> bool:
        """Do a board's square colours (2, 3), light and dark as square_colours gives them, fit this look?"""
        c = np.asarray(colours, np.float64)
        return max(float(np.linalg.norm(c[k] - self.colours[k])) for k in (0, 1)) <= SAME_COLOURS * self.gap

    @property
    def name(self) -> str:
        return os.path.basename(self.path) if self.path else "(not stored)"


@dataclass
class PieceReading:
    """Every square of a grid read with a look, in screen order: cell = row * 8 + col, row 0 at the top."""
    cells: list             # 64 letters, "." for empty
    margin: np.ndarray      # (64,) the second best class's cost minus the best one's
    cost: np.ndarray        # (64,) the best class's cost
    sure: np.ndarray        # (64,) bool
    costs: np.ndarray = field(default=None, repr=False)  # (64, 13) every class's cost (inf: not learned)
    gate: np.ndarray = field(default=None, repr=False)   # (64,) the largest best cost that is sure
    need: np.ndarray = field(default=None, repr=False)   # (64,) the smallest margin that is sure
    aligned: bool = True    # False: the borders between the squares are not where the grid says, so nothing is sure

    def all_sure(self) -> bool:
        return bool(self.sure.all())

    def squares(self, white_at: str) -> list:
        """64 letters by square (a1 = 0) with White at this edge."""
        o = Orientation(white_at)
        return [self.cells[int(o.cell_of_sq[s])] for s in range(64)]

    def placement(self, white_at: str) -> str:
        return "".join(self.squares(white_at))


@dataclass
class Check:
    """Does a look read a known position right? Truthy when every square is sure and right."""
    ok: bool
    wrong: int              # squares read sure as another letter than the position has
    unsure: int             # squares not sure

    def __bool__(self) -> bool:
        return self.ok


# ---- the squares of a grid ---------------------------------------------------------------------------------------
def _grid(grid) -> tuple:
    if hasattr(grid, "corners"):
        return tuple(float(v) for v in corners_to_grid(grid.corners))
    X0, Y0, sx, sy = (float(v) for v in grid)
    return X0, Y0, sx, sy


def _bgr(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img, dtype=np.uint8)


def _warp(picture: np.ndarray, grid: tuple) -> np.ndarray:
    """(WARP, WARP, 3) float32: the board warped edge to edge (a warp pixel's centre u + 0.5 is X0 - 0.5 + (u + 0.5)
    * sx / CELL on the picture). A board larger than the warp is blurred first, as an area average would."""
    X0, Y0, sx, sy = grid
    img = _bgr(picture)
    H, W = img.shape[:2]
    xa, ya = max(int(np.floor(X0)) - 3, 0), max(int(np.floor(Y0)) - 3, 0)
    xb, yb = min(int(np.ceil(X0 + 8 * sx)) + 3, W), min(int(np.ceil(Y0 + 8 * sy)) + 3, H)
    if xb - xa < 8 or yb - ya < 8 or sx <= 0 or sy <= 0:
        raise ValueError("the grid is not on the picture")
    crop = img[ya:yb, xa:xb]
    fx, fy = sx / CELL, sy / CELL
    if fx > 1.0 or fy > 1.0:
        crop = cv2.GaussianBlur(crop, (0, 0), sigmaX=max(PRE * np.sqrt(max(fx * fx - 1.0, 0.0)), 0.01),
                                sigmaY=max(PRE * np.sqrt(max(fy * fy - 1.0, 0.0)), 0.01))
    m = np.float32([[fx, 0, X0 - 0.5 + 0.5 * fx - xa], [0, fy, Y0 - 0.5 + 0.5 * fy - ya]])
    out = cv2.warpAffine(crop, m, (WARP, WARP), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out.astype(np.float32)


@dataclass
class _Squares:
    cells: np.ndarray       # (64, CELL, CELL, 3) float32 BGR
    back: np.ndarray        # (64, 3) BGR of the square's own background
    grain: np.ndarray       # (64,) how much the background itself varies (its texture and noise)
    colours: np.ndarray     # (2, 3) BGR of the plain squares by PARITY
    gap: float
    tinted: np.ndarray      # (64,) bool: the background is off its class colour (a highlight, a glow)
    cell: float             # px of a square on the picture
    blur: float             # px * px: the variance of the blur on the borders between plain squares
    warp: np.ndarray        # (WARP, WARP, 3) float32: the whole board
    aligned: bool | None    # do the borders between the squares lie where the grid says (None: too few to tell)
    shown: np.ndarray       # (64,) bool: the square lies on the picture (within half a px)


def _shown(picture: np.ndarray, grid: tuple) -> np.ndarray:
    """(64,) bool by cell: does the square lie on the picture, within half a px?"""
    X0, Y0, sx, sy = grid
    H, W = np.asarray(picture).shape[:2]
    col, row = np.arange(64) % 8, np.arange(64) // 8
    return ((X0 + col * sx >= -0.5) & (X0 + (col + 1) * sx <= W + 0.5) & (Y0 + row * sy >= -0.5)
            & (Y0 + (row + 1) * sy <= H + 0.5))


def _split(img: np.ndarray) -> np.ndarray:
    """(WARP, WARP, ...) -> (64, CELL, CELL, ...) in screen order."""
    tail = img.shape[2:]
    return img.reshape((8, CELL, 8, CELL) + tail).swapaxes(1, 2).reshape((64, CELL, CELL) + tail)


def _backdrop(colours: np.ndarray, sigma: float) -> np.ndarray:
    """(64, CELL, CELL, 3): every square's colour (64, 3) laid out as the board and blurred by sigma px as a whole,
    so a square's sides blend with its neighbours as the picture's do."""
    board = np.ascontiguousarray(np.repeat(np.repeat(np.asarray(colours, np.float32).reshape(8, 8, 3), CELL, axis=0),
                                           CELL, axis=1))
    if sigma > 0.05:
        board = cv2.GaussianBlur(board, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    return _split(board)


def _squares(picture, grid) -> _Squares:
    g = _grid(grid)
    warp = _warp(picture, g)
    cells = _split(warp)
    ring = cells[:, RING_MASK]                                   # (64, k, 3)
    back = np.median(ring, axis=1)
    grain = np.median(np.linalg.norm(ring - back[:, None], axis=2), axis=1)
    colours = np.array([np.median(back[PARITY == k], axis=0) for k in (0, 1)])
    gap = max(float(np.linalg.norm(colours[0] - colours[1])), 1.0)
    # tinted: off its colour beyond what the grain of the squares of that colour moves a background (a texture such
    # as wood moves every square's a little; a flat theme's squares lie on their colour, and then a light tint that
    # barely moves a light square, but takes much of its piece's contrast, counts)
    rough = np.array([float(np.median(grain[PARITY == k])) for k in (0, 1)])
    limit = np.minimum(np.maximum(TINT_LOW * gap, GRAIN_K * rough), TINT * gap)
    tinted = np.linalg.norm(back - colours[PARITY], axis=1) > limit[PARITY]
    blur, aligned = _borders(cells, back, tinted)
    return _Squares(cells, back, grain, colours, gap, tinted, (g[2] + g[3]) / 2, blur, warp, aligned,
                    _shown(picture, g))


def _borders(cells: np.ndarray, back: np.ndarray, tinted: np.ndarray):
    """The blur of the picture and the place of the squares' borders, from the borders between two plain squares
    whose middle third is a clean step between the two backgrounds: (the median variance of the step's slope
    (px * px), and whether the borders lie where the grid says: a line fitted to the steps' places across the board
    (along each axis, at least 4 borders) is within GRID_TOL px of the grid between the outermost borders seen; None
    when too few borders are clean)."""
    g, b = cells @ GRAY, back @ GRAY
    a0, a1, k = CELL // 3, CELL - CELL // 3, 4
    left = np.array([r * 8 + c - 1 for r in range(8) for c in range(1, 8)])
    top = np.array([(c - 1) * 8 + r for r in range(8) for c in range(1, 8)])
    p = np.concatenate([left, top])
    q = np.concatenate([left + 1, top + 8])
    axis = np.repeat([0, 1], len(left))
    index = np.tile(np.arange(1, 8), 16)                       # the border between squares index - 1 and index
    v = np.concatenate([np.concatenate([g[left, a0:a1, -k:], g[left + 1, a0:a1, :k]], axis=2).mean(axis=1),
                        np.concatenate([g[top, -k:, a0:a1], g[top + 8, :k, a0:a1]], axis=1).mean(axis=2)])
    step = b[q] - b[p]
    ok = (~tinted[p] & ~tinted[q] & (np.abs(step) >= 12.0) & (np.abs(v[:, 0] - b[p]) <= 0.1 * np.abs(step))
          & (np.abs(v[:, -1] - b[q]) <= 0.1 * np.abs(step)))
    v, axis, index = v[ok], axis[ok], index[ok]
    if not len(v):
        return 0.25, None
    d = np.diff((v - v[:, :1]) / (v[:, -1:] - v[:, :1]), axis=1)
    good = (d >= -0.08).all(axis=1) & (np.clip(d, 0.0, None).sum(axis=1) > 0)
    d, axis, index = np.clip(d[good], 0.0, None), axis[good], index[good]
    if not len(d):
        return 0.25, None
    x = np.arange(d.shape[1]) + 0.5
    m = (d * x).sum(axis=1) / d.sum(axis=1)
    blur = float(np.median((d * (x[None] - m[:, None]) ** 2).sum(axis=1) / d.sum(axis=1)))
    off = m - (k - 0.5)                                         # where the step is, from where the grid puts it
    aligned = None
    for a in (0, 1):
        at, o = index[axis == a], off[axis == a]
        if len(o) < 4:
            continue
        if len(set(at.tolist())) < 2:
            far = abs(float(np.median(o)))
        else:
            # the line through the borders, judged only between the outermost borders seen (not extrapolated)
            slope, cut = np.polyfit(at - 4.0, o, 1)
            far = max(abs(cut + slope * (at.min() - 4.0)), abs(cut + slope * (at.max() - 4.0)))
        aligned = (aligned is not False) and bool(far <= GRID_TOL)
    return blur, aligned


def _light_dark(colours: np.ndarray) -> np.ndarray:
    """(2, 3) by parity -> light first."""
    return colours if colours[0] @ GRAY >= colours[1] @ GRAY else colours[::-1].copy()


def square_colours(picture: np.ndarray, grid) -> np.ndarray:
    """BGR of the light and of the dark squares of the grid, (2, 3)."""
    return _light_dark(_squares(picture, grid).colours)


def _silhouette(fg: np.ndarray) -> np.ndarray:
    """Every inner pixel that cannot be reached from the band near the sides through background pixels (a gap of a
    pixel in an outline is closed first)."""
    closed = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, KERNEL) > 0
    like = (~closed & INNER).astype(np.uint8)
    _, lab = cv2.connectedComponents(like, connectivity=4)
    sides = set(np.unique(lab[RING_MASK]).tolist()) - {0}
    return INNER & ~np.isin(lab, list(sides))


def _blur(a: np.ndarray, sigma: float = BLUR) -> np.ndarray:
    """Every square (n, CELL, CELL[, 3]) blurred by sigma px on its own."""
    return np.array([cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE) for x in a])


def _dilate(mask: np.ndarray, px: int = 1) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), KERNEL, iterations=px) > 0 if px > 0 else mask.copy()


# ---- learning ----------------------------------------------------------------------------------------------------
def _marks(sq: _Squares, fg: np.ndarray, letters: list, types: dict) -> np.ndarray:
    """(CELL, CELL) bool: the corners where some square on the board's edge shows a mark that is neither its piece
    nor its background (a coordinate). On an empty square that is anything unlike its background; on an occupied
    one, such pixels more than two px from the shape its piece's type has on most squares. A mark must hold pixels
    unlike the background beyond twice the grain it may have (wood grain is no mark). Every mark's box, a px larger,
    counts in every square."""
    zone = np.zeros((CELL, CELL), bool)
    lo, hi = MARK[2] * CELL, (1.0 - MARK[2]) * CELL
    far = np.linalg.norm(sq.cells - sq.back[:, None, None, :], axis=3) > 2.0 * GRAIN * sq.grain[:, None, None]
    for c in range(64):
        if sq.tinted[c] or 0 < c // 8 < 7 and 0 < c % 8 < 7:
            continue
        other = fg[c] if letters[c] == "." else fg[c] & ~_dilate(types[letters[c].upper()], 2)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(other.astype(np.uint8), connectivity=8)
        strong = np.bincount(lab[far[c] & other], minlength=n)
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            corner = (x + w <= lo or x >= hi) and (y + h <= lo or y >= hi)
            if MARK[0] <= area <= MARK[1] * CELL * CELL and corner and strong[i] >= 2:
                zone[max(y - 1, 0):y + h + 1, max(x - 1, 0):x + w + 1] = True
    return zone & INNER


def _template(O: np.ndarray, B: np.ndarray, region: np.ndarray, ref, gap: float):
    """A letter from its instances O (n, C, C, 3) on backgrounds B (n, 3): [its mean look (C, C, 3) on the mean
    background (3,), the interval of its cover per pixel, low and high (C, C), and whether the cover is known]. Outside
    region there is only background."""
    Om, Bm = O.mean(axis=0), B.mean(axis=0)
    spread = max((float(np.linalg.norm(a - b)) for a in B for b in B), default=0.0)
    exact = True
    if spread >= 0.25 * gap:
        # two background colours: per pixel, the background's part t that fits every instance best
        dB = B - Bm
        t = np.einsum("nyxk,nk->yx", O - Om, dB) / max(float((dB * dB).sum()), 1e-6)
        low = high = 1.0 - np.clip(t, 0.0, 1.0)
    elif float(Bm.max() - Bm.min()) >= CHROMA:
        # one coloured background: grey ink f and the background's part t, from the three channels
        sb, sbb = float(Bm.sum()), float((Bm * Bm).sum())
        si, sbi = Om.sum(axis=2), Om @ Bm
        t = (3 * sbi - sb * si) / max(3 * sbb - sb * sb, 1e-6)
        low = high = 1.0 - np.clip(t, 0.0, 1.0)
    else:
        exact = False
        # one grey background: a pixel is some mix of the white ink, the black ink and the background. The most
        # background it can hold mixes the background with the ink on the other side of its grey; a pixel as grey
        # as the background may hold all background or none
        lo, hi = (float(v) for v in ref)
        g, b = Om @ GRAY, float(Bm @ GRAY)
        up = (np.maximum(hi, g) - g + INK_NOISE) / (max(hi - b, 0.0) + INK_NOISE)
        down = (g - np.minimum(lo, g) + INK_NOISE) / (max(b - lo, 0.0) + INK_NOISE)
        low = 1.0 - np.clip(np.where(g >= b, up, down), 0.0, 1.0)
        high = np.ones_like(low)
    low = np.where(region, low, 0.0).astype(np.float32)
    high = np.where(region, high, 0.0).astype(np.float32)
    return [Om.astype(np.float32), Bm.astype(np.float32), low, high, exact]


def _twins(seen: dict, ref) -> None:
    """Narrow the covers of letters seen only on one grey square colour (in the start position the kings and the
    queens), in place. When the types learned exactly on both colours show that a black piece is black ink over its
    shape, and a white piece white ink over the same shape with only black ink beyond it and over it (its outline),
    the black twin's cover is that shape and the white piece's darkening of it its outline, and both covers follow
    from what each was seen as. Otherwise the white piece of a type covers at least what the black one covers, TWIN
    less."""
    lo, hi = (float(v) for v in ref)
    span = max(hi - lo, 16.0)
    errs = []
    for t in "KQRBNP":
        if t in seen and t.lower() in seen and seen[t][4] and seen[t.lower()][4]:
            (Ow, bw, Aw, _, _), (Ob, bb, Ab, _, _) = seen[t], seen[t.lower()]
            Fw = (Ow - (1.0 - Aw)[..., None] * bw) @ GRAY      # premultiplied gray ink
            Fb = (Ob - (1.0 - Ab)[..., None] * bb) @ GRAY
            body, beyond = Ab > 0.5, (Ab < 0.1) & (Aw > 0.5)
            errs += [np.abs(Fb[body] / Ab[body] - lo) / span, np.abs(Fw[beyond] / Aw[beyond] - lo) / span]
    errs = np.concatenate(errs) if errs else np.zeros(0)
    rule = errs.size >= 20 and float(np.percentile(errs, 90)) < 0.25
    for t in "KQRBNP":
        if t not in seen or t.lower() not in seen or (seen[t][4] and seen[t.lower()][4]):
            continue
        W, B = seen[t], seen[t.lower()]
        fm = None
        if rule:
            if B[4]:
                fm = B[2]
            else:
                b = float(B[1] @ GRAY)
                if b - lo >= 24.0:
                    fm = np.where(B[3] > 0, np.clip((b - B[0] @ GRAY) / (b - lo), 0.0, 1.0), 0.0)
                    B[2] = B[3] = fm.astype(np.float32)
                    B[4] = True
        if fm is not None and not W[4]:
            # a pixel of the white piece is its shape's part fm, of which x is under its outline (black), the outline's
            # part o beyond, and background: g = lo o + hi (fm - x) + b (1 - fm - o + x), cover A = fm + o - x. How
            # fm and the outline overlap inside a pixel is not seen, so A is the interval every overlap allows:
            # A >= fm, A >= o, A <= fm + o with o = (hi A + b (1 - A) - g) / (hi - lo), within INK_NOISE gray
            b, g = float(W[1] @ GRAY), W[0] @ GRAY
            eps = INK_NOISE
            low = np.maximum(fm, 0.0)
            high = np.ones_like(fm)
            if b - lo > eps:
                low = np.maximum(low, (b - g - eps) / (b - lo))
                high = np.minimum(high, (fm * (hi - lo) + b - g + eps) / (b - lo))
            if hi - b > eps:
                low = np.maximum(low, (g - b - eps) / (hi - b))
                high = np.minimum(high, (hi - lo - b + g + eps) / (hi - b))
            low, high = np.clip(low, 0.0, 1.0), np.clip(high, 0.0, 1.0)
            high = np.maximum(high, low)
            inside = W[3] > 0
            W[2] = np.where(inside, low, 0.0).astype(np.float32)
            W[3] = np.where(inside, high, 0.0).astype(np.float32)
        elif not W[4]:
            W[2] = np.minimum(np.maximum(W[2], B[2] - TWIN), W[3])


def _ink(Om: np.ndarray, Bm: np.ndarray, low: np.ndarray, high: np.ndarray):
    """A letter's ink (C, C, 3), cover (C, C) and the cover's half width from its mean look Om on background Bm and
    its cover's interval: the cover is the interval's middle, the ink what that cover leaves of the look."""
    cover = (low + high) / 2.0
    ink = np.where((high > 0)[..., None], np.clip(Om - (1.0 - cover)[..., None] * Bm, -255.0, 255.0), 0.0)
    return ink.astype(np.float32), cover.astype(np.float32), ((high - low) / 2.0).astype(np.float32)


def learn(picture: np.ndarray, grid, board: Board, white_at: str, when: float | None = None) -> Look:
    """The look of the pieces on a picture of a board whose position (board, White at white_at) is known. Raises
    ValueError when the borders between the squares are not where the grid says."""
    sq = _squares(picture, grid)
    if sq.aligned is False:
        raise ValueError("the borders between the squares are not where the grid says")
    if not sq.shown.all():
        raise ValueError("the grid runs off the picture")
    o = Orientation(white_at)
    letters = [board.squares[int(o.sq_of_cell[c])] for c in range(64)]
    plain = ~sq.tinted
    tol = float(np.clip(SILHOUETTE[0] * sq.gap, SILHOUETTE[1], SILHOUETTE[2]))
    dist = np.linalg.norm(sq.cells - sq.back[:, None, None, :], axis=3)
    fg = (dist > tol) & INNER[None]
    # a piece's silhouette stands out beyond the grain of its square too (wood grain is not a piece)
    sil = np.array([_silhouette(f) for f in fg & (dist > 2.0 * GRAIN * sq.grain[:, None, None])])
    types = {}
    for t in "KQRBNP":
        kind = [c for c in range(64) if letters[c] != "." and letters[c].upper() == t and plain[c]]
        if kind:
            types[t] = sil[kind].mean(axis=0) > 0.5 if len(kind) > 1 else sil[kind[0]]
    zone = _marks(sq, fg, letters, types)
    gray = sq.cells @ GRAY
    keep = sil & ~zone[None]
    white = [c for c in range(64) if letters[c].isupper() and plain[c]]
    black = [c for c in range(64) if letters[c].islower() and plain[c]]
    lit = gray[white][keep[white]] if white else np.zeros(0)
    dim = gray[black][keep[black]] if black else np.zeros(0)
    hi = float(np.percentile(lit, 95)) if lit.size else 255.0
    lo = float(np.percentile(dim, 5)) if dim.size else 0.0
    ref = np.array([min(lo, hi - 16.0), max(hi, lo + 16.0)])
    n = len(LETTERS)
    seen = {}
    for p in LETTERS:
        own = [c for c in range(64) if letters[c] == p and plain[c]]
        if own:
            mine = sil[own].mean(axis=0) > 0.5 if len(own) > 2 else sil[own].any(axis=0)
            region = _dilate((mine | types[p.upper()]) & ~zone, 1) & ~zone
            seen[p] = _template(sq.cells[own], sq.back[own], region, ref, sq.gap)
    _twins(seen, ref)
    ink = np.zeros((n, CELL, CELL, 3), np.float32)
    cover = np.zeros((n, CELL, CELL), np.float32)
    spread = np.zeros((n, CELL, CELL), np.float32)
    base = np.zeros((n, 3), np.float32)
    have = ""
    for i, p in enumerate(LETTERS):
        if p in seen:
            Om, base[i], low, high, _ = seen[p]
            ink[i], cover[i], spread[i] = _ink(Om, base[i], low, high)
            have += p
    return Look(_light_dark(sq.colours).copy(), have, ink, cover, spread, base, ref, zone, float(sq.blur),
                float(sq.cell), white_at, float(time.time() if when is None else when))


# ---- reading -----------------------------------------------------------------------------------------------------
@dataclass
class _Prep:
    pix: np.ndarray         # (P,) the compared pixels of a square, flattened
    k: np.ndarray           # (m,) class index of every learned letter
    F: np.ndarray           # (m, P, 3) blurred ink at the compared pixels
    A: np.ndarray           # (m, P) blurred cover
    S: np.ndarray           # (m, P) blurred half width of the cover
    gF: np.ndarray          # (m, 2, P, 3) gradient of F along x and y
    gA: np.ndarray          # (m, 2, P) gradient of A
    Fg: np.ndarray          # (m, P) gray of F
    gFg: np.ndarray         # (m, 2, P) gray of gF
    w: np.ndarray           # (m, P) weight of a pixel in the alignment (0 where the cover is not known)
    base: np.ndarray        # (m, 3)
    scale: float            # colour distance at which a pixel costs 1
    parts: list             # per letter: its support (the compared pixels where it is not plain background) and its
                            # arrays cut to it
    ref: np.ndarray         # (2,) gray of the black and of the white ink
    dist: dict = field(default_factory=dict)  # distances between the classes by square colours and grain


def _prepare(look: Look, sigma: float) -> _Prep:
    """The look's templates blurred by sigma px (rounded to 0.05) at the compared pixels, kept on the look."""
    sigma = round(float(sigma) * 20.0) / 20.0
    if sigma in look._prep:
        return look._prep[sigma]
    if len(look._prep) >= 8:
        look._prep.clear()
    key = sigma
    idx = [LETTERS.index(p) for p in look.letters]
    if not idx:
        raise ValueError("the look has no pieces")
    F, A, S = _blur(look.ink[idx], sigma), _blur(look.cover[idx], sigma), _blur(look.spread[idx], sigma)
    gF = np.stack([np.gradient(F, axis=2), np.gradient(F, axis=1)], axis=1)   # (m, 2, C, C, 3): along x, along y
    gA = np.stack([np.gradient(A, axis=2), np.gradient(A, axis=1)], axis=1)
    pix = np.flatnonzero((INNER & ~_dilate(look.zone, 1)).ravel())
    if len(pix) < MIN_PIX:
        raise ValueError("the look's zone leaves too few pixels of a square to compare")

    def px3(a):
        return np.ascontiguousarray(a.reshape(a.shape[:-3] + (CELL * CELL, 3))[..., pix, :], dtype=np.float32)

    def px1(a):
        return np.ascontiguousarray(a.reshape(a.shape[:-2] + (CELL * CELL,))[..., pix], dtype=np.float32)

    Fp, Ap, Sp, gFp, gAp = px3(F), px1(A), px1(S), px3(gF), px1(gA)
    Fg, gFg, w = Fp @ GRAY, gFp @ GRAY, (Sp < 0.1).astype(np.float32)
    parts = []
    for j in range(len(idx)):
        active = ((A[j] > 1e-3) | (np.abs(F[j]).max(axis=2) > 0.25) | (S[j] > 1e-3)).astype(np.uint8)
        where = cv2.dilate(active, KERNEL).ravel()[pix] > 0
        s = np.flatnonzero(where)
        gFs = np.ascontiguousarray(gFp[j][:, s])
        parts.append((s, Fp[j][s], Ap[j][s], Sp[j][s], gFs, np.ascontiguousarray(gAp[j][:, s]), Fg[j][s],
                      gFg[j][:, s], w[j][s], bool(Sp[j].any()), (gFs * gFs).sum(axis=(0, 2))))
    prep = _Prep(pix, np.array([1 + i for i in idx], int), Fp, Ap, Sp, gFp, gAp, Fg, gFg, w,
                 look.base[idx].astype(np.float32), UNIT * max(float(look.ref[1] - look.ref[0]), 16.0) * np.sqrt(3.0),
                 parts, np.asarray(look.ref, np.float64))
    look._prep[key] = prep
    return prep


def _price(e: np.ndarray, dead: np.ndarray, scale: float) -> np.ndarray:
    """e (n, P) colour distances -> (n, P) the cost of every pixel: the part beyond dead, in units of scale, at most
    1."""
    return np.minimum(np.maximum(e - dead[:, None], 0.0), scale) / scale


def _costs(O, back, dead, prep: _Prep, otol=None):
    """O (n, P, 3) blurred squares at the compared pixels on backgrounds back (n, P, 3), dead (n,) -> (n, 13) the
    cost of every class drawn on each square's own background (inf: not learned). otol (n, P, 3) is how far a pixel
    of each square may be off (a drawing of a class with an interval). A class is worked out only where its
    template is not plain background; elsewhere it costs what empty costs."""
    n = len(O)
    costs = np.full((n, NC), np.inf, np.float32)
    R = O - back                                                # the square minus its own background
    e0 = np.abs(R) if otol is None else np.maximum(np.abs(R) - otol, 0.0)
    px0 = _price(np.sqrt(np.einsum("npc,npc->np", e0, e0)), dead, prep.scale)
    total = px0.sum(axis=1)
    costs[:, 0] = total
    Rg, bg = R @ GRAY, back @ GRAY
    own = back[:, len(prep.pix) // 2]                          # the colour inside each square, away from its sides
    oo = (own * own).sum(axis=1)

    def one(j):
        s, F0, A0, S0, gF, gA, Fg, gFg, w, wide, gFF = prep.parts[j]
        bs, bgs = back[:, s], bg[:, s]
        # the piece on the square's own background, moved by d: back + T(x - d), T = F - A back; d from the gray
        # residual, one Lucas-Kanade step
        d = _shift(gFg[0][None] - gA[0][None] * bgs, gFg[1][None] - gA[1][None] * bgs,
                   Rg[:, s] - (Fg[None] - A0[None] * bgs), w)
        A = A0[None] + d @ gA                                   # (n, p)
        r = A[..., None] * bs
        r += R[:, s]
        r -= F0
        r -= np.tensordot(d, gF, axes=(1, 0))                   # the ink moved by d
        tol = S0[None, :, None] * np.abs(bs - prep.base[j]) if wide else None
        if otol is not None:
            tol = otol[:, s] if tol is None else tol + otol[:, s]
        if tol is not None:
            r = np.maximum(np.abs(r) - tol, 0.0)
        e = np.sqrt(np.einsum("npc,npc->np", r, r))
        if EDGE > 0:
            # an edge of the drawing may lie EDGE px off: |grad (F - A back)| in colour, both axes, with the colour
            # inside the square for back
            gb = np.tensordot(gF, own, axes=(2, 1))             # (2, p, n)
            g2 = (gFF[:, None] - 2.0 * (gA[..., None] * gb).sum(axis=0) + (gA * gA).sum(axis=0)[:, None] * oo[None])
            e = np.maximum(e - EDGE * np.sqrt(np.maximum(g2.T, 0.0)), 0.0)
        inside = _price(e, dead, prep.scale).sum(axis=1)
        costs[:, prep.k[j]] = total - px0[:, s].sum(axis=1) + inside

    if n >= 8 and len(prep.k) > 1:
        list(_pool().map(one, range(len(prep.k))))              # numpy lets the letters run side by side
    else:
        for j in range(len(prep.k)):
            one(j)
    return costs


_POOL = []


def _pool():
    """A few threads for the letters of a reading (numpy releases the interpreter while it works on arrays)."""
    if not _POOL:
        from concurrent.futures import ThreadPoolExecutor
        _POOL.append(ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) - 1)),
                                        thread_name_prefix="pieces"))
    return _POOL[0]


def _shift(gx, gy, r, w) -> np.ndarray:
    """(n, 2): the move of a template (gray gradients gx, gy (n, P)) that fits the residual r (n, P) best, pixels
    weighted by w ((P,) or (n, P)), at most SHIFT px."""
    wx, wy = gx * w, gy * w
    a11 = (wx * gx).sum(axis=1) + 100.0
    a12 = (wx * gy).sum(axis=1)
    a22 = (wy * gy).sum(axis=1) + 100.0
    b1 = (wx * r).sum(axis=1)
    b2 = (wy * r).sum(axis=1)
    det = a11 * a22 - a12 * a12
    d = np.stack([(a22 * b1 - a12 * b2) / det, (a11 * b2 - a12 * b1) / det], axis=1)
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    return d * np.minimum(1.0, SHIFT / np.maximum(norm, 1e-9))


def _contrast(back: np.ndarray, under: np.ndarray) -> np.ndarray:
    """The most contrast a tint drawn over a square can leave (1 - its alpha), from the square's background back (3,)
    and the colour under the tint, under (..., 3): back = (1 - alpha) under + alpha tint, and the tint is a colour
    (every channel 0 to 255), so alpha is at least what the channel that moved most toward 0 or 255 needs. It is
    exact when a channel of the tint is 0 or 255, as highlights are; a grey tint leaves less (_fit_contrast)."""
    up = np.where(back > under, (back - under) / np.maximum(255.0 - under, 1.0), 0.0)
    down = np.where(back < under, (under - back) / np.maximum(under, 1.0), 0.0)
    return np.clip(1.0 - np.maximum(up.max(axis=-1), down.max(axis=-1)), 0.0, 1.0)


def _fit_contrast(y: np.ndarray, prep: _Prep, U: np.ndarray, back0: np.ndarray) -> tuple:
    """For a tint drawn over the piece and its square: (the contrast it leaves for every class (m,), whether a tint
    can leave OVER_MIN at all (m,)). The contrast is the least squares fit of the square minus its background, y (P,
    3), as a (F - A U) for each class's ink F and cover A on the colour U (m, 3) under the tint, at most what a tint
    can leave (_contrast): a grey tint leaves less than that most. A class whose fit is below OVER_MIN is drawn with
    the most instead: it is then as far from the others as a tint lets it be, so that a piece drawn faint does not
    pass for an empty square."""
    top = _contrast(back0, U)
    ok = top >= OVER_MIN
    most = np.maximum(top, OVER_MIN)
    T = prep.F - prep.A[..., None] * U[:, None, :]
    a = np.einsum("pc,mpc->m", y, T) / np.maximum(np.einsum("mpc,mpc->m", T, T), 1e-6)
    return np.where(a >= OVER_MIN, np.minimum(a, most), most).astype(np.float32), ok


def _tinted(o, back, colour, back0, gap: float, dead: float, prep: _Prep, otol=None, free: bool = False):
    """One tinted square (o and back (P, 3): the square and its own background as the board shows it; colour (3,)
    its plain colour and back0 (3,) its own background colour): every class with the tint under the piece (drawn on
    the square's own background) and with a tint drawn over the piece and its square alike, the cheaper of the two.
    Over the piece the square shows back + a (F - A U)(x - d): U is the colour under the tint, and a the contrast the
    tint leaves on it (_fit_contrast: fitted for every class, at least OVER_MIN; a tint that cannot leave that much
    is not read over the piece). U is the plain colour, or with free a colour fitted for every class within UNDER
    colour gaps of it that keeps at least half the plain colour's gray distance to either ink (a theme may tint a
    colour of its own). Returns the costs (13,), the drawings (13, P, 3) and their tolerances (13, P, 3)."""
    m, P = len(prep.k), len(prep.pix)
    costs = np.full(NC, np.inf, np.float32)
    draws = np.empty((NC, P, 3), np.float32)
    tols = np.zeros((NC, P, 3), np.float32)
    ot = np.zeros((P, 3), np.float32) if otol is None else otol
    dead1 = np.array([dead], np.float32)
    y = o - back
    e0 = np.maximum(np.abs(y) - ot, 0.0)
    costs[0] = _price(np.sqrt((e0 * e0).sum(axis=1))[None], dead1, prep.scale).sum()
    draws[0] = back
    bg = back @ GRAY
    # under the piece
    d = _shift(prep.gFg[:, 0] - prep.gA[:, 0] * bg[None], prep.gFg[:, 1] - prep.gA[:, 1] * bg[None],
               (y @ GRAY)[None] - (prep.Fg - prep.A * bg[None]), prep.w)
    F = prep.F + d[:, 0, None, None] * prep.gF[:, 0] + d[:, 1, None, None] * prep.gF[:, 1]
    A = prep.A + d[:, 0, None] * prep.gA[:, 0] + d[:, 1, None] * prep.gA[:, 1]
    under = F + (1.0 - A[..., None]) * back[None]
    t_under = prep.S[..., None] * np.abs(back[None] - prep.base[:, None, :])
    e_under = sum(((prep.gF[:, ax] - prep.gA[:, ax][..., None] * back[None]) ** 2).sum(axis=2) for ax in (0, 1))
    # over the piece: per class the colour under the tint U (y = a F - a A U, so U = sum A (a F - y) / (a sum A A)) and
    # the contrast a it leaves, from the plain colour on, two rounds; then the move
    colour = np.asarray(colour, np.float32)
    U = np.tile(colour, (m, 1))
    a, can = _fit_contrast(y, prep, U, back0)
    AA = (prep.A * prep.A).sum(axis=1)
    lo, hi = (float(v) for v in prep.ref)
    cg = float(colour @ GRAY)
    floor, ceil = lo + 0.5 * (cg - lo), hi - 0.5 * (hi - cg)
    for _ in range(2 if free else 0):
        num = np.einsum("mp,mpc->mc", prep.A, a[:, None, None] * prep.F - y[None])
        U = np.where(AA[:, None] > 1.0, num / np.maximum(a[:, None] * AA[:, None], 1e-6), colour[None])
        U = np.clip(U, colour - UNDER * gap, colour + UNDER * gap)
        ug = U @ GRAY
        t = np.where(ug < floor, (cg - floor) / np.maximum(cg - ug, 1e-6),
                     np.where(ug > ceil, (ceil - cg) / np.maximum(ug - cg, 1e-6), 1.0))
        U = (colour[None] + np.clip(t, 0.0, 1.0)[:, None] * (U - colour[None])).astype(np.float32)
        a, can = _fit_contrast(y, prep, U, back0)
    Ug, aa = U @ GRAY, a[:, None]
    d = _shift(aa * (prep.gFg[:, 0] - prep.gA[:, 0] * Ug[:, None]), aa * (prep.gFg[:, 1] - prep.gA[:, 1] * Ug[:, None]),
               (y @ GRAY)[None] - aa * (prep.Fg - prep.A * Ug[:, None]), prep.w)
    F = prep.F + d[:, 0, None, None] * prep.gF[:, 0] + d[:, 1, None, None] * prep.gF[:, 1]
    A = prep.A + d[:, 0, None] * prep.gA[:, 0] + d[:, 1, None] * prep.gA[:, 1]
    over = back[None] + aa[..., None] * (F - A[..., None] * U[:, None, :])
    t_over = aa[..., None] * prep.S[..., None] * np.abs(U[:, None, :] - prep.base[:, None, :])
    e_over = aa * aa * sum(((prep.gF[:, ax] - prep.gA[:, ax][..., None] * U[:, None, :]) ** 2).sum(axis=2)
                           for ax in (0, 1))
    for draw, tol, g2, allowed in ((under, t_under, e_under, np.ones(m, bool)), (over, t_over, e_over, can)):
        r = np.maximum(np.abs(o[None] - draw) - tol - ot[None], 0.0)
        e = np.maximum(np.sqrt(np.einsum("mpc,mpc->mp", r, r)) - EDGE * np.sqrt(g2), 0.0)
        c = _price(e, np.repeat(dead1, m), prep.scale).sum(axis=1)
        better = allowed & (c < costs[prep.k])
        costs[prep.k[better]] = c[better]
        draws[prep.k[better]] = draw[better]
        tols[prep.k[better]] = tol[better]
    return costs, draws, tols


def _distances(sq: _Squares, prep: _Prep, dead: np.ndarray) -> np.ndarray:
    """(2, 13, 13) by PARITY: the cost every class gets on a plain square of that colour showing a class, as near
    as that class's interval lets it come."""
    dd = [float(np.median(dead[PARITY == p])) for p in (0, 1)]
    key = (tuple(np.round(sq.colours.ravel() / 8.0).astype(int)), tuple(round(v, 2) for v in dd))
    if key in prep.dist:
        return prep.dist[key]
    out = np.full((2, NC, NC), np.inf, np.float32)
    known = np.concatenate([[0], prep.k])
    m = len(known)
    for p in (0, 1):
        plain = sq.colours[p].astype(np.float32)
        O = np.empty((m, len(prep.pix), 3), np.float32)
        O[0] = plain
        O[1:] = prep.F + (1.0 - prep.A[..., None]) * plain
        otol = np.zeros_like(O)
        otol[1:] = prep.S[..., None] * np.abs(plain - prep.base)[:, None, :]
        out[p][known] = _costs(O, np.broadcast_to(plain, O.shape), np.full(m, dd[p], np.float32), prep, otol=otol)
    if len(prep.dist) > 64:
        prep.dist.clear()
    prep.dist[key] = out
    return out


def read(picture: np.ndarray, grid, look: Look) -> PieceReading:
    """Every square of the grid read with the look: the best class, its margin to the second best and whether it
    is sure."""
    sq = _squares(picture, grid)
    more = round((sq.blur - look.blur) * 10.0) / 10.0            # px * px, in steps of 0.1 (pictures alike share work)
    sigma_t = float(np.sqrt(BLUR * BLUR + max(more, 0.0)))
    sigma_o = float(np.sqrt(BLUR * BLUR + max(-more, 0.0)))
    prep = _prepare(look, sigma_t)
    seen = float(np.sqrt(sq.blur + sigma_o * sigma_o))         # how blurred the picture is after sigma_o
    O = _split(cv2.GaussianBlur(sq.warp, (0, 0), sigma_o, borderType=cv2.BORDER_REPLICATE))
    back = _backdrop(sq.back, seen)
    # a pixel's difference counts beyond the grain of the squares' own background: GRAIN times the band's median
    # deviation, or for a texture (wood) TEXTURE times its 90th percentile as compared (the median of the four sides,
    # so a piece that reaches one side does not count), the same for every square of a colour (its 75th percentile)
    dev = np.linalg.norm(O - back, axis=3)
    q90 = np.median(np.stack([np.percentile(dev[:, s & ~look.zone], 90, axis=1) for s in SIDES]), axis=0)
    each = np.minimum(np.maximum(GRAIN * sq.grain, TEXTURE * q90), DEAD_MAX * prep.scale)
    # rounded up to a step of 10 percent, so that boards alike share their distances between the classes
    steps = np.ceil(np.log(np.maximum([np.percentile(each[PARITY == p], 75) for p in (0, 1)], 0.5)) / np.log(1.1))
    dead = (1.1 ** steps).astype(np.float32)[PARITY]
    O = O.reshape(64, CELL * CELL, 3)[:, prep.pix]
    back = back.reshape(64, CELL * CELL, 3)[:, prep.pix]
    costs = _costs(O, back, dead, prep)
    D = _distances(sq, prep, dead)
    near = D[PARITY, np.argmin(costs, axis=1)]                    # (64, 13) distances from each best class
    out = _verdict(costs, near)
    for i in np.flatnonzero(sq.tinted):
        # a tinted square, with the grain of its own background (its distances are its own): the plain colour under
        # the tint, and if that is not sure a colour of the theme's own
        args = (back[i], sq.colours[PARITY[i]], sq.back[i], sq.gap, float(each[i]), prep)
        for free in (False, True):
            c, draws, tols = _tinted(O[i], *args, free=free)
            b = int(np.argmin(c))
            row = _verdict(c[None], _tinted(draws[b], *args, otol=tols[b], free=free)[0][None])
            if free is False or row[3][0]:
                for v, w in zip(out, row):
                    v[i] = w[0]
                out[4][i] = c
            if row[3][0] or b == 0:         # sure, or empty: a colour under the tint only frees the pieces
                break
        if out[0][i] == 0 and float(_contrast(sq.back[i], sq.colours[PARITY[i]])) < OVER_MIN:
            out[3][i] = False               # a tint this heavy drawn over a piece would all but hide it
    best, margin, c1, sure, costs, gate, need = out
    sure &= ~_faint(O, back, sq, dead, prep, best, c1)
    if _veiled(sq.colours, look) or not inks_in_order(look):
        # the board's colours are not the look's (a veil over the page changes the pieces' contrast as well), or the
        # look's white pieces are not the lighter ones (learned with White's edge the wrong way round)
        sure[:] = False
    if not look.complete:
        # a colour the look lacks a letter of: a piece of it may be that letter, however well another fits; and a
        # square read as empty may hold a small piece the look lacks (a pawn is about half the smallest other piece)
        for missing in {p.isupper() for p in LETTERS if p not in look.letters}:
            sure &= ~np.array([b > 0 and CLASSES[int(b)].isupper() == missing for b in best])
        sure &= ~((best == 0) & (c1 > PARTIAL * gate))
    sure &= sq.shown                        # a square off the picture is not seen
    if sq.aligned is False:
        sure[:] = False                     # the squares are not where the grid says: nothing is sure
    return PieceReading([CLASSES[int(b)] for b in best], margin, c1, sure, costs, gate, need, sq.aligned is not False)


def _faint(O: np.ndarray, back: np.ndarray, sq: _Squares, dead: np.ndarray, prep: _Prep, best: np.ndarray,
           c1: np.ndarray) -> np.ndarray:
    """(64,) bool: the squares that a piece seen faint fits better than their best class. A tint drawn over a piece
    and its square that leaves less than OVER_MIN of the piece's contrast, or a veil of the square's own colour (it
    leaves the square's background as it is), shows the piece faint: back + a (F - A U), U the colour under the tint
    (a tinted square's plain colour, else its own background) and a the contrast left. For every letter a is the least
    squares fit. A letter other than the best class whose fit lies between FAINT and OVER_MIN, explains at least
    FAINT_FIT of the square's difference from its background (a faint piece is that letter's drawing scaled down; a
    texture or another piece fits a letter's drawing far less) and costs less there than the best class means that
    such a tint may hide the square's piece, so the square is not sure (the reader reads nothing through a tint that
    heavy). An empty square gives every letter a contrast near 0."""
    y = O - back                                                    # (64, P, 3)
    U = np.where(sq.tinted[:, None, None], sq.colours[PARITY].astype(np.float32)[:, None, :], back)
    # with T = F - A U for every square and letter: y.T and T.T as products of small matrices (64, P*3) x (P*3, m)
    m = len(prep.k)
    F = prep.F.reshape(m, -1).astype(np.float64)
    A = prep.A.astype(np.float64)
    y2, U2 = y.reshape(64, -1).astype(np.float64), U.reshape(64, -1).astype(np.float64)
    yT = y2 @ F.T - (y * U).sum(axis=2) @ A.T
    TT = ((F * F).sum(axis=1)[None] - 2.0 * (U2 @ (prep.F * prep.A[..., None]).reshape(m, -1).T)
          + (U * U).sum(axis=2) @ (A * A).T)
    a = yT / np.maximum(TT, 1e-6)
    fit = yT * a / np.maximum((y2 * y2).sum(axis=1), 1e-6)[:, None]   # the part of y the fit explains
    cand = (a >= FAINT) & (a < OVER_MIN) & (fit >= FAINT_FIT) & (prep.k[None, :] != best[:, None])
    out = np.zeros(64, bool)
    for n, j in zip(*np.nonzero(cand)):
        if out[n]:
            continue
        r = np.abs(y[n] - a[n, j] * (prep.F[j] - prep.A[j][:, None] * U[n]))
        if prep.S[j].any():                                         # a letter with an interval: its width allowed
            r = np.maximum(r - a[n, j] * prep.S[j][:, None] * np.abs(U[n] - prep.base[j][None]), 0.0)
        e = np.sqrt((r * r).sum(axis=1))
        out[n] = float(_price(e[None], dead[n:n + 1], prep.scale).sum()) < float(c1[n])
    return out


def _veiled(colours: np.ndarray, look: Look) -> bool:
    """Are a board's square colours (2, 3, by PARITY) farther than VEIL of the look's colour gap from the look's?"""
    c = _light_dark(np.asarray(colours, np.float64))
    return max(float(np.linalg.norm(c[k] - look.colours[k])) for k in (0, 1)) > VEIL * max(look.gap, 1.0)


def inks_in_order(look: Look) -> bool:
    """Are the look's white pieces lighter than its black pieces, by INK_ORDER gray levels or more (the gray of each
    letter's ink where it covers most of its pixel)? A look learned with White's edge the wrong way round has them
    the other way: every site draws White's pieces light. True when a colour has no letter."""
    gray = []
    for white in (True, False):
        vals = []
        for i, p in enumerate(LETTERS):
            if p in look.letters and p.isupper() == white:
                c = look.cover[i]
                mask = c > 0.5
                if mask.any():
                    vals.append(float(((look.ink[i] @ GRAY)[mask] / c[mask]).mean()))
        gray.append(float(np.mean(vals)) if vals else None)
    return gray[0] is None or gray[1] is None or gray[0] >= gray[1] + INK_ORDER


def _verdict(costs: np.ndarray, near: np.ndarray):
    """costs (n, 13) of every class on n squares, near (n, 13) the distances from each square's best class to every
    class -> (best, margin, best cost, sure, costs, gate, need), each (n,) but costs: a square is sure when its best
    cost is at most GATE of the distance to the nearest other class (at least MIN_DIST) and the second best costs at
    least MARGIN of its distance more."""
    n = len(costs)
    order = np.argsort(costs, axis=1, kind="stable")
    best, second = order[:, 0], order[:, 1]
    rows = np.arange(n)
    c1, c2 = costs[rows, best], costs[rows, second]
    near = near.copy()
    near[rows, best] = np.inf
    nearest = np.min(near, axis=1)
    gate = GATE * nearest
    need = MARGIN * near[rows, second]
    margin = c2 - c1
    sure = (np.isfinite(c1) & (c1 <= gate) & np.isfinite(need) & (margin >= need) & (margin > 0)
            & (nearest >= MIN_DIST))
    return [best, margin, c1, sure, costs.copy(), gate, need]


def shapes_fit(picture: np.ndarray, grid, board: Board, white_at: str) -> str:
    """Do the pieces of a position said to be on this picture (a pasted FEN) have the shapes it says? Every site draws
    a piece type with one outline in both colours, so a piece whose silhouette is clearly more like the other colour's
    pieces of another type than like those of its own type (by SHAPE_MARGIN of their overlap) is not the piece said
    (a queen pasted as a bishop). Returns "" when nothing contradicts the position, else why. A king and a queen are
    too alike to be told apart so."""
    sq = _squares(picture, grid)
    o = Orientation(white_at)
    letters = [board.squares[int(o.sq_of_cell[c])] for c in range(64)]
    tol = float(np.clip(SILHOUETTE[0] * sq.gap, SILHOUETTE[1], SILHOUETTE[2]))
    dist = np.linalg.norm(sq.cells - sq.back[:, None, None, :], axis=3)
    fg = (dist > tol) & INNER[None]
    cells = [c for c in range(64) if letters[c] != "." and not sq.tinted[c]]
    sil = {c: _silhouette(fg[c] & (dist[c] > 2.0 * GRAIN * sq.grain[c])) for c in cells}

    def overlap(a, b):
        return float((a & b).sum()) / max(float((a | b).sum()), 1.0)

    for c in cells:
        p = letters[c]
        by = {}
        for d in cells:
            if letters[d].isupper() != p.isupper():
                by.setdefault(letters[d].upper(), []).append(overlap(sil[c], sil[d]))
        own = max(by.get(p.upper(), [0.0]))
        if p.upper() not in by:
            continue
        for t, v in by.items():
            if t != p.upper() and max(v) > own + SHAPE_MARGIN:
                return f"the piece on {sq_name(int(o.sq_of_cell[c]))} said to be {p} has the shape of a {t}"
    return ""


def check(picture: np.ndarray, grid, look: Look, board: Board, white_at: str) -> Check:
    """Does the look read this known position (board, White at white_at) right, every square sure?"""
    r = read(picture, grid, look)
    got = r.squares(white_at)
    o = Orientation(white_at)
    sure = [bool(r.sure[int(o.cell_of_sq[s])]) for s in range(64)]
    wrong = sum(1 for s in range(64) if sure[s] and got[s] != board.squares[s])
    unsure = sum(1 for s in range(64) if not sure[s])
    return Check(wrong == 0 and unsure == 0, wrong, unsure)


# ---- the files ---------------------------------------------------------------------------------------------------
def _hex(bgr) -> str:
    b, g, r = (int(round(float(v))) for v in bgr)
    return f"{r:02x}{g:02x}{b:02x}"


def save(look: Look, folder: str = FOLDER) -> str:
    """Write the look to a new file in folder and return its path. An existing file is never touched."""
    os.makedirs(folder, exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, version=np.int32(VERSION), colours=look.colours.astype(np.float32),
                        letters=np.array(look.letters), ink=np.round(look.ink + 256.0).astype(np.uint16),
                        cover=np.round(look.cover * 255).astype(np.uint8),
                        spread=np.round(look.spread * 255).astype(np.uint8), base=look.base.astype(np.float32),
                        ref=look.ref.astype(np.float32), zone=np.packbits(look.zone.ravel()),
                        blur=np.float32(look.blur), cell=np.float32(look.cell), white_at=np.array(look.white_at),
                        created=np.float64(look.created))
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(look.created))
    stem = f"pjas_{_hex(look.colours[0])}_{_hex(look.colours[1])}_{stamp}"
    k = 1
    while True:
        path = os.path.join(folder, stem + (".npz" if k == 1 else f"_{k}.npz"))
        try:
            with open(path, "xb") as f:
                f.write(buf.getvalue())
            look.path = path
            return path
        except FileExistsError:
            k += 1


def load(path: str) -> Look:
    """One stored look; raises ValueError if the file is damaged."""
    try:
        with open(path, "rb") as fh, np.load(fh, allow_pickle=False) as z:
            if int(z["version"]) != VERSION:
                raise ValueError(f"version {int(z['version'])}")
            zone = np.unpackbits(z["zone"])[:CELL * CELL].reshape(CELL, CELL).astype(bool)
            look = Look(z["colours"].astype(np.float64), str(z["letters"]),
                        z["ink"].astype(np.float32) - 256.0, z["cover"].astype(np.float32) / 255.0,
                        z["spread"].astype(np.float32) / 255.0, z["base"].astype(np.float32),
                        z["ref"].astype(np.float64), zone, float(z["blur"]), float(z["cell"]), str(z["white_at"]),
                        float(z["created"]), path)
    except Exception as exc:  # a damaged file raises many kinds (zipfile.BadZipFile, KeyError, ValueError, ...)
        raise ValueError(f"{type(exc).__name__}: {exc}") from exc
    n = len(LETTERS)
    if (look.colours.shape != (2, 3) or look.ink.shape != (n, CELL, CELL, 3) or look.cover.shape != (n, CELL, CELL)
            or look.spread.shape != (n, CELL, CELL) or look.base.shape != (n, 3) or look.ref.shape != (2,)
            or not look.letters or any(p not in LETTERS for p in look.letters)
            or len(set(look.letters)) != len(look.letters)
            or not (np.isfinite(look.colours).all() and np.isfinite(look.base).all() and np.isfinite(look.ref).all()
                    and np.isfinite(look.blur))
            or look.white_at not in ("bottom", "top", "left", "right")):
        raise ValueError("the arrays do not have the right shapes")
    # values that learn() can never give: a damaged or foreign file
    colour = [look.colours, look.base, look.ref]
    why = ("colours out of 0 to 255" if any(float(a.min()) < 0.0 or float(a.max()) > 255.0 for a in colour) else
           "the white ink is not lighter than the black ink" if look.ref[1] <= look.ref[0] else
           "ink out of range" if float(np.abs(look.ink).max()) > 255.0 else
           "a spread beyond half the cover" if float(look.spread.max()) > 0.5 + 1.0 / 255 else
           "a blur out of range" if not 0.0 <= look.blur <= BLUR_MAX else
           "a cell size out of range" if not (np.isfinite(look.cell) and 0.0 <= look.cell <= 1000.0) else
           "marks outside the corners of a square" if (look.zone & ~CORNERS).any() else
           "the white pieces are not lighter than the black pieces" if not inks_in_order(look) else "")
    if why:
        raise ValueError(f"the values are not a look's: {why}")
    return look


def load_all(folder: str = FOLDER, log=None) -> list:
    """Every stored look in folder, the newest first. A damaged file is skipped, and log(text) says which."""
    if not folder or not os.path.isdir(folder):
        return []
    out = []
    for name in sorted(os.listdir(folder)):
        if not (name.startswith("pjas_") and name.endswith(".npz")):
            continue
        path = os.path.join(folder, name)
        try:
            out.append(load(path))
        except ValueError as exc:
            if log is not None:
                log(f"piece look {name} skipped, the file is damaged: {exc}")
    out.sort(key=lambda lk: (lk.created, lk.path), reverse=True)
    return out


def fitting(looks: list, colours) -> list:
    """The looks whose square colours fit a board's (light, dark), the newest first as given."""
    return [lk for lk in looks if lk.fits(colours)]


def looks_for(picture: np.ndarray, grid, folder: str = FOLDER, log=None) -> list:
    """The stored looks whose square colours fit the grid's, the newest first."""
    return fitting(load_all(folder, log), square_colours(picture, grid))


def newest_look(picture: np.ndarray, grid, folder: str = FOLDER, log=None):
    """The newest stored look that fits the grid's square colours, or None."""
    found = looks_for(picture, grid, folder, log)
    return found[0] if found else None
